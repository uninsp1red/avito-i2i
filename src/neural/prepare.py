"""Dense item indices within (microcategory, region), fit on the previous week only."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "src/cache"
H = 3_600_000_000
