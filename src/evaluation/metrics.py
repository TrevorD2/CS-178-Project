import torch
import torch.nn.functional as F


def cross_entropy(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """
    logits: (B, num_classes), raw scores. 
    y: (B,) correct integer labels.
    returns: loss as a 0D tensor.
    """
    return F.cross_entropy(logits, y)


def accuracy(outputs: torch.Tensor, y: torch.Tensor) -> float:
    """
    outputs: 
        (B, num_classes) scores (for grad models), or
        (B,) predicted labels.
    y: (B,) correct integer labels.
    returns: accuracy (correct predicted # / total #)
    """
    preds = outputs.argmax(dim=-1) if outputs.ndim == 2 else outputs
    return (preds == y).float().mean().item()