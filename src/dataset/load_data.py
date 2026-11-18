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


# Highly recommend caching and then loading from local, as getting data from hf is roughly 35x slower
def load_dataset(*, from_path: bool = False, cache: bool = False, path: Path = None) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    loads CIFAR-10 dataset
    from_path : set true to load dataset from local path, if false, get from hf
    cache : when getting dataset from hf, choose whether to save locally
    path : path to save / load dataset

    returns [train, valid, test]
    """
    if from_path and cache: raise ValueError("load_dataset : Cannot specify from_path and cache")
    if (cache or from_path) and not path: raise ValueError("load_dataset : Must specify path to save / load dataset")
    if from_path and path.exists(): # try to load from path
        train = pd.read_parquet(path / "train.parquet")

        valid = None

        if Path(path / "valid.parquet").exists():
            valid = pd.read_parquet(path / "valid.parquet")

        test = pd.read_parquet(path / "test.parquet")

    else:
        train, valid = train_test_split(pd.read_parquet("hf://datasets/uoft-cs/cifar10/" + splits["train"]), test_size=VALID_SPLIT, random_state=SEED)
        test = pd.read_parquet("hf://datasets/uoft-cs/cifar10/" + splits["test"])

        if cache:
            if not path.exists(): os.mkdir(path)
            train.to_parquet(path / "train.parquet")
            valid.to_parquet(path / "valid.parquet")
            test.to_parquet(path / "test.parquet")

    return (train, valid, test)

