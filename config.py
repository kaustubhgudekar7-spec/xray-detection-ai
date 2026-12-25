"""Shared settings. Class order matters: index 1 is the 'disease present' class."""
from pathlib import Path

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

IMG_SIZE = 160
SEED = 42

TASKS = {
    "pneumonia": {"title": "Pneumonia (chest X-ray)", "classes": ["NORMAL", "PNEUMONIA"]},
    "fracture": {"title": "Fracture (bone X-ray)", "classes": ["not fractured", "fractured"]},
}
