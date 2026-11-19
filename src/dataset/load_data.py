import pandas as pd
from sklearn.model_selection import train_test_split
from pathlib import Path
import os

splits = {'train': 'plain_text/train-00000-of-00001.parquet', 'test': 'plain_text/test-00000-of-00001.parquet'}

# % of total data to be split into valid, will be taken from train split
# => test = 10k, train = 50k - valid_split * 60k
VALID_SPLIT = 0.2
SEED = 42

assert 0 <= VALID_SPLIT < 5/6 # ensure non-zero train set


def load_data(dir: Path, overwrite: bool = False) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    loads CIFAR-10 dataset
    path : path to save / load dataset
    overwrite : whether to overwrite existing [dir] with hf data 

    returns [train, valid, test]
    """
    if not dir: raise ValueError("load_dataset : Must specify path to save / load dataset")

    if overwrite or not Path(dir / "train.parquet").exists(): # Fetch from hf
        if not dir.exists(): os.mkdir(dir)

        train, valid = train_test_split(pd.read_parquet("hf://datasets/uoft-cs/cifar10/" + splits["train"]), test_size=VALID_SPLIT, random_state=SEED)
        test = pd.read_parquet("hf://datasets/uoft-cs/cifar10/" + splits["test"])

        train.to_parquet(dir / "train.parquet")
        valid.to_parquet(dir / "valid.parquet")
        test.to_parquet(dir / "test.parquet")

    else: # try to load from path
        train = pd.read_parquet(dir / "train.parquet")

        valid = None

        if Path(dir / "valid.parquet").exists():
            valid = pd.read_parquet(dir / "valid.parquet")

        test = pd.read_parquet(dir / "test.parquet")        

    return (train, valid, test)

#execute inside root directory with `python -m src.dataset.load_data`
if __name__ == '__main__':
    load_data(Path('data'))