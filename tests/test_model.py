"""End-to-end tensor checks, independent of images, reports, or trained weights."""

import torch

from encoders.visual import BioVilTTrunk
from model import HERON
from objective import class_balanced_weights, progression_loss


def test_visual_encoder_produces_the_paper_grid():
    torch.manual_seed(17)
    trunk = BioVilTTrunk(output_stride=16).eval()
    with torch.inference_mode():
        tokens, pooled = trunk(torch.rand(1, 3, 416, 416))
    assert tokens.shape == (1, 26 * 26, 256)
    torch.testing.assert_close(pooled, tokens.mean(dim=1))


def test_uniform_coupling_uses_only_other_rows_of_the_same_pair():
    torch.manual_seed(28)
    core = HERON().core.eval()
    logits = torch.randn(4, 5)
    finding = torch.randn(4, 512)
    pairs = torch.tensor([7, 7, 7, 8])
    with torch.no_grad():
        assert torch.equal(core.decide(logits, finding, pairs), logits)
        core.gamma.fill_(0.75)
        refined = core.decide(logits, finding, pairs)
        p = logits.softmax(dim=-1)
        for i in range(3):
            neighbors = [j for j in range(3) if j != i]
            features = torch.cat([p[i], p[neighbors].mean(0), core.nbr_query(finding[i])])
            expected = logits[i] + core.gamma * core.offset_head(features)
            torch.testing.assert_close(refined[i], expected)
        assert torch.equal(refined[3], logits[3])


def test_report_mask_and_objective_on_a_mixed_batch():
    torch.manual_seed(43)
    model = HERON().eval()
    assert sum(p.numel() for p in model.parameters()) == 3_153_708
    # Activate both residuals to exercise the paths after initialization.
    with torch.no_grad():
        model.report_pooler.out.weight.normal_(std=0.02)
        model.core.gamma.fill_(0.5)
    current, prior = torch.randn(2, 3, 4, 256).unbind()
    names = torch.randn(3, 512)
    sentences = torch.randn(3, 2, 512)
    mask = torch.ones(3, 2, dtype=torch.bool)
    images = torch.tensor([True, True, False])
    reports = torch.tensor([True, False, True])
    pairs = torch.tensor([0, 0, 1])
    args = (mask, images, reports, pairs)
    out = model(current, prior, names, sentences, *args)
    changed = sentences.clone()
    changed[1] += 100
    hidden = model(current, prior, names, changed, *args)
    torch.testing.assert_close(hidden.logits, out.logits, rtol=0, atol=0)
    loss = progression_loss(out, torch.tensor([0, 1, 4]), images,
                            class_balanced_weights([10, 8, 6, 4, 2]))
    loss.backward()
    for parameter in (model.core.gamma, model.report_pooler.key.weight, model.core.endpoint.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().sum() > 0
