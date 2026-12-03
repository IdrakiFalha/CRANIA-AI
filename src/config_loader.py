"""Configuration loader module for CRANIA-AI.
Reads all CT Head model parameters dynamically from JSON files without hardcoding.
"""

import json
from pathlib import Path
from typing import Any, Dict


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"


def load_config(path: Path | str) -> Dict[str, Any]:
    """Load and parse JSON configuration file."""
    config_file = Path(path)
    if not config_file.exists():
        raise FileNotFoundError(f"File konfigurasi tidak ditemukan: {config_file}")
    with open(config_file, "r", encoding="utf-8") as f:
        return json.load(f)


def load_head_config(mode: str = "triase") -> Dict[str, Any]:
    """Load CT Head configuration based on mode:

    - 'triase': model/kepala/config.json (High sensitivity)
    - 'seimbang': model/kepala/config_youden.json (Youden J index)
    """
    mode_clean = mode.lower().strip()
    if mode_clean in ("seimbang", "youden"):
        config_path = MODEL_DIR / "kepala" / "config_youden.json"
    else:
        config_path = MODEL_DIR / "kepala" / "config.json"

    config = load_config(config_path)
    config["mode_name"] = (
        "Seimbang (Youden)" if mode_clean in ("seimbang", "youden") else "Triase (Sensitivitas Tinggi)"
    )
    return config
