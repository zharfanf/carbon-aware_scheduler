import sys
from pathlib import Path

import matplotlib
from matplotlib.figure import Figure
import evaluate

matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
original = Figure.savefig

def save(self, path, *args, **kwargs):
    original(self, path, *args, **kwargs)
    if Path(path).suffix == ".png":
        original(self, Path(path).with_suffix(".pdf"), *args, **kwargs)

Figure.savefig = save
sys.argv = ["evaluate.py", "--plot-only", *sys.argv[1:]]
evaluate.main()
