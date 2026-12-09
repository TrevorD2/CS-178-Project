import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .metrics import accuracy, cross_entropy


def collect_ouputs(
    model, loader: DataLoader, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Runs model on every batch in loader.
    returns: (ouputs, labels) for the whole dataset
    """
    if isinstance(model, nn.Module):
        model.eval()

    all_outputs, all_labels = [], []
    with torch.no_grad():
        for X, y in loader:
            outputs = torch.as_tensor(model(X.to(device)))
            all_outputs.append(outputs.cpu())
            all_labels.append(y)

    return torch.cat(all_outputs), torch.cat(all_labels)


def evaluate(model, loader: DataLoader, device: str = "cpu") -> dict:
    """
    returns: accuracy, loss (None if model gives labels only),
    predicted labels, and true labels
    """
    outputs, labels = collect_ouputs(model, loader, device)
    has_logits = outputs.ndim == 2

    return {
        "accuracy": accuracy(outputs, labels),
        "loss": cross_entropy(outputs, labels).item() if has_logits else None,
        "preds": outputs.argmax(dim=-1) if has_logits else outputs,
        "labels": labels
    }


# mock test of eval.py (10 labels, random selection, accuracy should sit ~0.1)
# run from root directory with `python -m src.evaluation.eval`
if __name__ == "__main__":
    torch.manual_seed(0)
    X = torch.zeros(1000, 32)
    y = torch.randint(0, 10, (1000,))
    loader = DataLoader(list(zip(X, y)), batch_size=64)

    fake_model = lambda batch: torch.randn(len(batch), 10)
    results = evaluate(fake_model, loader)
    print(results["accuracy"], results["loss"], results["preds"].shape)