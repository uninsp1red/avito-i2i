from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
LOG = HERE / "logs"
sys.path.insert(0, str(HERE.parent / "semantic"))
from setup_data import CACHE as CACHE, H as H, folder

sid = folder
