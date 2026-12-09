import argparse
import yaml
from pathlib import Path
from types import SimpleNamespace
import os

import torch
import torch.nn as nn
from torchinfo import summary

import src.models as models
from src.dataset import get_dataloaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_config(name: str, path=Path("configs/")):
    with open(path / str(name + ".yaml"), 'r') as f:
        raw =  yaml.safe_load(f)

    return SimpleNamespace(**raw)

def _load_model(name: str):
    cfg = _load_config(name)

    model_cls = getattr(models, cfg.model)

    return model_cls(**cfg.params), cfg

def _unique_path(base_dir: Path, name: str):
    base_dir.mkdir(exist_ok=True)
    
    suffix = ""
    cnt = 0

    while True:
        if cnt != 0: suffix = f"_{cnt}"

        candidate = base_dir / f"{name}{suffix}"

        try:
            candidate.mkdir(exist_ok=False)
            return candidate
        except FileExistsError:
            cnt += 1


def _save(model, cfg, metrics, cfg_name=None):

    name = cfg_name if cfg_name != None else model.__class__.__name__.lower()
    dir = _unique_path(Path("output"), name)
    
    torch.save(model.state_dict(), dir / f"{name}.pth")

    with open(dir / f"{name}_config.yaml", "w") as f:
        yaml.safe_dump(vars(cfg), f, sort_keys=False)

    with open(dir / f"{name}_metrics.txt", "w", encoding="utf-8") as f:
        f.write(
            f"Summary:\n{summary(model, verbose=0)}\n"
            f"Train loss: {metrics[0]}\n"
            f"Train acc: {metrics[1]}\n"
            f"Val loss: {metrics[2]}\n"
            f"Val acc: {metrics[3]}"  
        )



def train(config_name: str):
    model, cfg = _load_model(config_name)
    model.to(device)

    num_epochs = cfg.epochs
    batch_size = cfg.batch_size
    lr = float(cfg.lr)
    
    print(summary(model, verbose=0))
    train, val, _ = get_dataloaders(batch_size=batch_size)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    for epoch in range(num_epochs):
        train_metrics = torch.zeros(2) # [loss, accuracy]
        val_metrics = torch.zeros(2) # [loss, accuracy]

        model.train()
        for img, label in train:
            img, label = img.to(device), label.to(device)

            outputs = model(img)

            loss = criterion(outputs, label)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            train_metrics += torch.tensor([label.size(0) * loss.detach(), sum(outputs.detach().argmax(dim=-1) == label.detach())])


        model.eval()

        with torch.no_grad():
            for img, label in val:
                img, label = img.to(device), label.to(device)
    
                outputs = model(img)
    
                loss = criterion(outputs, label)

                val_metrics += torch.tensor([label.size(0) * loss.detach(), sum(outputs.detach().argmax(dim=-1) == label.detach())])

        train_metrics /= len(train.dataset)
        val_metrics /= len(val.dataset)

        print(
            f"Epoch {epoch+1}/{num_epochs} | "
            f"Train Loss: {train_metrics[0]:.4f} | "
            f"Train Acc: {train_metrics[1]:.4f} | "
            f"Val Loss: {val_metrics[0]:.4f} | "
            f"Val Acc: {val_metrics[1]:.4f} | "
        )

    _save(model, cfg, torch.cat([train_metrics, val_metrics], dim=0), cfg_name=config_name)


def parse_args():
    parser = argparse.ArgumentParser(description="Train a model from a YAML config.")
    parser.add_argument(
        "--config",
        "-c",
        type=str,
        default="vit",
        help="Config name without .yaml extension (e.g. 'vit' for configs/vit.yaml)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(args.config)