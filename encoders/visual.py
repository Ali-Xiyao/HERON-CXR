"""Load the single-image BioViL-T encoder used for both radiographs."""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

import torch
from torch import nn

HUB_ID = "microsoft/BiomedVLP-BioViL-T"
CHECKPOINT_NAME = "biovil_t_image_model_proj_size_128.pt"
CHECKPOINT_SHA256 = (
    "b2399d73dc2a68b9f3a1950e864ae0ecd24093fb07aa459d7e65807ebdc0fb77"
)
CHECKPOINT_BYTES = 109_745_561
BIOVIL_WIDTH = 256
RESNET_STRIDE = 32
DILATED_STRIDE = 16
DEEP_DILATED_STRIDE = 8
OUTPUT_STRIDES = (RESNET_STRIDE, DILATED_STRIDE, DEEP_DILATED_STRIDE)
PIXEL_SCALE = 255.0


def checkpoint_path(hub_cache: Path | None = None) -> Path:
    """Locate the pinned BioViL-T weights in the local Hugging Face cache."""
    root = Path(
        hub_cache
        or os.environ.get("HF_HUB_CACHE")
        or Path(os.environ.get("HF_HOME", Path.home() / ".cache/huggingface")) / "hub"
    )
    pattern = (
        f"models--{HUB_ID.replace('/', '--')}/snapshots/*/{CHECKPOINT_NAME}"
    )
    matches = sorted(root.glob(pattern))
    if not matches:
        raise FileNotFoundError(
            f"BioViL-T image checkpoint not found under {root}. Expected "
            f"{CHECKPOINT_NAME} in the hub cache; this module does not download."
        )
    return matches[0]


def sha256(path: Path, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint(path: Path | None = None) -> Path:
    """Check the checkpoint size and SHA-256 before loading weights."""
    path = Path(path) if path is not None else checkpoint_path()
    size = path.stat().st_size
    if size != CHECKPOINT_BYTES:
        raise ValueError(f"{path} is {size:,} bytes, expected {CHECKPOINT_BYTES:,}")
    actual = sha256(path)
    if actual != CHECKPOINT_SHA256:
        raise ValueError(f"{path} hashes to {actual}, expected {CHECKPOINT_SHA256}")
    return path


def load_state(path: Path | None = None, *, verify: bool = True) -> dict:
    path = verify_checkpoint(path) if verify else Path(path or checkpoint_path())
    state = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict):
        raise TypeError(f"{path} holds {type(state).__name__}, expected a state dict")
    return state


class BioVilTTrunk(nn.Module):
    """ResNet-50 and a 1 × 1 projection produce 256-dimensional spatial features."""

    def __init__(self, *, output_stride: int = RESNET_STRIDE) -> None:
        super().__init__()
        from torchvision.models import resnet50

        if int(output_stride) not in OUTPUT_STRIDES:
            raise ValueError(
                f"output_stride must be {RESNET_STRIDE} (published), "
                f"{DILATED_STRIDE} (heron-cxr.dilate.v1) or "
                f"{DEEP_DILATED_STRIDE} (heron-cxr.dilate8.v1), got "
                f"{output_stride}; ResNet-50 has only two stages below layer4 "
                f"whose stride can be traded for dilation, and dilating "
                f"layer2 as well would put the whole trunk at stride 4"
            )
        self.output_stride = int(output_stride)
        # Stride 16 replaces the final downsampling stage with dilated convolutions.
        self.encoder = resnet50(
            weights=None,
            replace_stride_with_dilation=[
                False,
                self.output_stride <= DEEP_DILATED_STRIDE,
                self.output_stride <= DILATED_STRIDE,
            ],
        )
        self.backbone_to_vit = nn.Conv2d(2048, BIOVIL_WIDTH, kernel_size=1, bias=False)
        self.missing_previous_emb = nn.Parameter(
            torch.zeros(1, BIOVIL_WIDTH, 1, 1)
        )

    @property
    def embed_dim(self) -> int:
        return BIOVIL_WIDTH

    def feature_map(self, pixels: torch.Tensor) -> torch.Tensor:
        """``(B, 3, H, W)`` in [0, 1] -> ``(B, 256, ceil(H/stride), ceil(W/stride))``."""
        net = self.encoder
        x = net.maxpool(net.relu(net.bn1(net.conv1(pixels))))
        x = net.layer4(net.layer3(net.layer2(net.layer1(x))))
        return self.backbone_to_vit(x)

    def forward(self, pixels: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``(patch_tokens (B, N, 256), global (B, 256))``.

        The global vector is the mean over patches rather than a CLS token,
        because this encoder has no CLS token and inventing one would mean a
        randomly initialised parameter in a trunk described as frozen.
        """
        grid = self.feature_map(pixels)
        tokens = grid.flatten(2).transpose(1, 2)
        return tokens, tokens.mean(dim=1)

    def grid_size(self, image_size: int) -> int:
        """The derived grid, at whichever stride this instance was built at.

        Read off ``self`` rather than the module constant, because a dilated
        trunk that reported the published stride would announce 11x11 and hand
        the core 441 tokens.  ``BioVilPrefix`` probes the real grid and refuses
        a mismatch, so the two have to agree -- this is the half that has to
        follow the instance.
        """
        stride = self.output_stride
        if image_size % stride:
            # Not an error: ResNet's convolutions round, so 336 gives 11 and
            # not 10.5.  Reported through the same helper the callers use so
            # that the grid a run announces is the grid it computed on.
            return -(-image_size // stride)
        return image_size // stride


def _strip(state: dict, prefix: str) -> dict:
    return {
        key[len(prefix):]: value
        for key, value in state.items()
        if key.startswith(prefix)
    }


def load_trunk(
    path: Path | None = None,
    *,
    verify: bool = True,
    device="cpu",
    output_stride: int = RESNET_STRIDE,
) -> BioVilTTrunk:
    """Load the encoder weights strictly, freeze its parameters, and enter evaluation mode."""
    state = load_state(path, verify=verify)
    trunk = BioVilTTrunk(output_stride=output_stride)
    encoder = _strip(state, "encoder.")
    keep = {
        key: value
        for key, value in encoder.items()
        if not key.startswith("vit_pooler.")
    }
    trunk.load_state_dict(keep, strict=True)
    trunk.eval()
    for parameter in trunk.parameters():
        parameter.requires_grad_(False)
    return trunk.to(device)


def unit_scale_pixels(pixels: torch.Tensor) -> torch.Tensor:
    """Scale three-channel uint8 radiographs to [0, 1]."""
    return pixels.float() / PIXEL_SCALE
