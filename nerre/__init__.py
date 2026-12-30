"""NER, entity linking and relation extraction on clinical text."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CKPT_DIR = ROOT / "checkpoints"
RESULT_DIR = ROOT / "results"

LABELS = ["O", "B-Chemical", "I-Chemical", "B-Disease", "I-Disease"]
