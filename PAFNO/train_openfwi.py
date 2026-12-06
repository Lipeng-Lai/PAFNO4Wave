import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from utils.experiment import launch


if __name__ == "__main__":
    cfg = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "configs/openfwi/PAFNO.yaml"
    launch(cfg, "openfwi", True)
