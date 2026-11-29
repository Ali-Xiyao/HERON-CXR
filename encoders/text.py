"""Embed finding names and prior sentences with the frozen BiomedCLIP text tower."""
from __future__ import annotations

import torch

FINDING_PROMPT = "chest x-ray finding: {finding}"


def tokenize(tokenizer, prompts: list[str]) -> torch.Tensor:
    """Tokenize at the model context length, handling both tokenizer interfaces."""
    try:
        return tokenizer(prompts)
    except AttributeError:
        inner = tokenizer.tokenizer
        encoded = inner(
            prompts,
            padding="max_length",
            truncation=True,
            max_length=tokenizer.context_length,
            return_tensors="pt",
        )
        return encoded["input_ids"]


@torch.no_grad()
def encode_findings(
    model, tokenizer, findings, *, device: str | torch.device = "cpu"
) -> torch.Tensor:
    """Frozen text-tower embeddings ``e_f``, one row per finding.

    Six rows, computed once.  They are cached to disk rather than recomputed
    per run so that the text tower -- which is otherwise never needed -- does
    not have to be loadable at training time.
    """
    prompts = [FINDING_PROMPT.format(finding=name) for name in findings]
    tokens = tokenize(tokenizer, prompts).to(device)
    embeddings = model.encode_text(tokens)
    return embeddings.float().cpu()

@torch.no_grad()
def encode_sentences(model, tokenizer, sentences, *, device="cpu", batch_size=256):
    """Return one sequence of frozen 512-dimensional features in sentence order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    blocks = []
    for start in range(0, len(sentences), batch_size):
        tokens = tokenize(tokenizer, sentences[start:start + batch_size]).to(device)
        blocks.append(model.encode_text(tokens).float().cpu().to(torch.float16))
    return torch.cat(blocks) if blocks else torch.empty((0, 512), dtype=torch.float16)
