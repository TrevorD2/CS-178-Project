from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

from .load_data import load_data

class CifarDataset(Dataset):
    def __init__(self, data: np.ndarray, labels: np.ndarray) -> None:
        self.data = data     # (N, 32, 32, 3) uint8
        self.labels = labels # (N,)
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        # image --> (3, 32, 32) float32
        image = torch.from_numpy(self.data[idx]).permute(2, 0, 1).float() / 255.0
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        return image, label

def get_dataloaders(dir: Path = Path("data"), batch_size: int = 64):
    train, valid, test = load_data(dir)
    
    def make_dataloader(split, shuffle: bool):
        if split is None: # valid is None when VALID_SPLIT == 0
            return None
        
        X, y = split
        return DataLoader(CifarDataset(X, y), batch_size=batch_size, shuffle=shuffle)
    
    train_dataloader = make_dataloader(train, True)
    valid_dataloader = make_dataloader(valid, False)
    test_dataloader = make_dataloader(test, False)
    
    return train_dataloader, valid_dataloader, test_dataloader

#execute inside root directory with `python -m src.dataset.dataloader`
if __name__ == '__main__':
    train_dl, valid_dl, test_dl = get_dataloaders()
    X, y = next(iter(train_dl))
    print(X.shape, X.dtype, y.shape, y.dtype)  # [64, 3, 32, 32] float32 [128] int64