"""
Generate commands to pipe into distrib_slurm
"""
import os
from pathlib import Path

OUT = Path("cmds.txt")
CFG_PATH = Path("configs/")

cmds = []

for cfg in os.listdir(CFG_PATH):
    cmds.append(f"python -m src.train -c {cfg.split('.')[0]}")


with open(OUT, "w") as f:
    f.write("\n".join(cmds))