from pathlib import Path
import yaml

def load_config(path="configs/config.yaml"):
    with open(path) as f:
        return yaml.safe_load(f)

def ensure_dirs():
    for p in ["data/raw", "data/processed", "notebooks", "configs"]:
        Path(p).mkdir(parents=True, exist_ok=True)