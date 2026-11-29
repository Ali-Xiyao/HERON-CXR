"""Class-balanced progression loss and auxiliary endpoint supervision."""

import torch
import torch.nn.functional as F

from model import CLASSES, ProgressionOutput


def class_balanced_weights(counts, beta=0.9999):
    """Normalize effective-number weights to sum to the number of classes."""
    if not 0.0 <= beta < 1.0:
        raise ValueError("beta must be in [0, 1)")
    n = torch.as_tensor(counts, dtype=torch.float64)
    if n.shape != (len(CLASSES),) or (n <= 0).any():
        raise ValueError("Supply a positive training count for each class in CLASSES order")
    effective = (1.0 - beta ** n) / (1.0 - beta)
    weights = 1.0 / effective
    return (weights * len(CLASSES) / weights.sum()).to(torch.float32)


def progression_loss(output: ProgressionOutput, labels, prior_available, weights):
    """Combine five-class focal loss and masked endpoint loss over a batch."""
    log_probs = F.log_softmax(output.logits, dim=-1)
    log_pt = log_probs.gather(-1, labels[:, None]).squeeze(-1)
    focal = log_pt.expm1().neg().pow(2.0)
    classification = (-focal * log_pt * weights.to(log_pt)[labels]).mean()

    # New implies prior absence. Resolved implies current absence.
    # Improved and Worse imply presence at both examinations.
    prior_target = (labels != CLASSES.index("New")).to(output.endpoint_p.dtype)
    current_target = (labels != CLASSES.index("Resolved")).to(output.endpoint_c.dtype)
    chi = prior_available.to(output.endpoint_p.dtype)
    per_row = chi * F.binary_cross_entropy_with_logits(
        output.endpoint_p, prior_target, reduction="none"
    ) + F.binary_cross_entropy_with_logits(output.endpoint_c, current_target, reduction="none")

    # Stable includes persistent presence and persistent absence.
    equality = (output.endpoint_p.sigmoid() - output.endpoint_c.sigmoid()).square()
    endpoint = torch.where(labels == CLASSES.index("Stable"), chi * equality, per_row).mean()
    return classification + 0.1 * endpoint
