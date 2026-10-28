# src/config.py
from pathlib import Path
import yaml


def load_config(config_path):
    """Load the YAML config and resolve paths relative to the project root."""
    config_path = Path(config_path).resolve()
    with open(config_path) as f:
        config = yaml.safe_load(f)
    root = config_path.parents[1]
    for key, rel in config["paths"].items():
        config["paths"][key] = root / rel
    return config