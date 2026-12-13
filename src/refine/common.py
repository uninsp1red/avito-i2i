from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs"
sys.path.insert(0, str(HERE.parent / "cangen"))
from data import ROOT as ROOT, CACHE, H as H

FOLDS = (0,)


def folder(h):
    assert h in FOLDS
    p = CACHE / f"refine_{h}"
    p.mkdir(exist_ok=True)
    return p
