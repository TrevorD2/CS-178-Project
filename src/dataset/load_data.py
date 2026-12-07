from io import BytesIO
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

HF_ROOT = "hf://datasets/uoft-cs/cifar10/"
splits = {'train': 'plain_text/train-00000-of-00001.parquet', 'test': 'plain_text/test-00000-of-00001.parquet'}

# % of train data to be split into valid, will be taken from train split
# => test = 10k, train = 50k * (1 - valid_split)
VALID_SPLIT = 0.2
SEED = 42

assert 0 <= VALID_SPLIT < 1 # ensure non-zero train set

Split = tuple[np.ndarray, np.ndarray] #(X, y)

def to_numpy(data: pd.DataFrame) -> Split:
    X = np.stack([np.array(Image.open(BytesIO(row["bytes"]))) for row in data["img"]])
    y = data["label"].to_numpy()
    return X, y

def load_data(dir: Path, overwrite: bool = False) -> tuple[Split, Split | None, Split]:
    """
    loads CIFAR-10 dataset
    dir : path to save / load dataset
    overwrite : whether to overwrite existing [dir] with hf data 

    returns [train, valid, test], each as (X, y); valid is None if VALID_SPLIT == 0
    """
    if not dir: raise ValueError("load_dataset : Must specify path to save / load dataset")

    path = dir / "cifar10.npz"

    if overwrite or not path.exists(): # Fetch from hf
        dir.mkdir(parents=True, exist_ok=True)

        train = pd.read_parquet(HF_ROOT + splits["train"])
        test = pd.read_parquet(HF_ROOT + splits["test"])
        valid = None
        if VALID_SPLIT > 0:
            train, valid = train_test_split(train, test_size=VALID_SPLIT, random_state=SEED)

        arrays = {}
        for name, df in [("train", train), ("valid", valid), ("test", test)]:
            if df is not None:
                arrays[f"X_{name}"], arrays[f"y_{name}"] = to_numpy(df)
        
        np.savez_compressed(path, **arrays)
        
    with np.load(path) as f:
        def get(name) -> Split:
            if f"X_{name}" not in f:
                return None
            return f[f"X_{name}"], f[f"y_{name}"]
        
        return get("train"), get("valid"), get("test")

#execute inside root directory with `python -m src.dataset.load_data`
if __name__ == '__main__':
    (X_train, y_train), (X_valid, y_valid), (X_test, y_test) = load_data(Path('data'))
    print(f"{X_train=}")