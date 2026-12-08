import torch
import torch.nn as nn
from torchinfo import summary

import src.models as models
from src.dataset import get_dataloaders

EPOCHS = 10
BATCH_SIZE = 64

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def train():
    train, val, _ = get_dataloaders(batch_size=BATCH_SIZE)


    model = models.ViT(
        num_classes=10, 
        d_model=64, 
        num_layers=4, 
        nheads=2, 
        d_ff=128, 
        patch_size=4, 
        img_dims=train.dataset[0][0].shape, 
        dropout=0.1
    )
    model.to(device)

    print(summary(model))

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    for epoch in range(EPOCHS):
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
            f"Epoch {epoch+1}/{EPOCHS} | "
            f"Train Loss: {train_metrics[0]:.4f} | "
            f"Train Acc: {train_metrics[1]:.4f} | "
            f"Val Loss: {val_metrics[0]:.4f} | "
            f"Val Acc: {val_metrics[1]:.4f} | "
        )

    torch.save(model.state_dict(), f"models/{model.__class__.__name__}.pth")


if __name__ == '__main__':
    train()