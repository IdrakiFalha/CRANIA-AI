"""Configuration loader module for SCOPE-AI.
Reads all model parameters dynamically from config.json files without hardcoding.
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
    config["mode_name"] = "Seimbang (Youden)" if mode_clean in ("seimbang", "youden") else "Triase (Sensitivitas Tinggi)"
    return config


def load_abdomen_config() -> Dict[str, Any]:
    """Load CT Abdomen configuration from model/abdomen/config.json."""
    config_path = MODEL_DIR / "abdomen" / "config.json"
    config = load_config(config_path)
    
    # Verification check per instructions
    run_name = config.get("run")
    img_size = config.get("img_size")
    if run_name != "model_ratic_v2b" or img_size != 320:
        raise ValueError(
            f"Verifikasi konfigurasi abdomen gagal: run='{run_name}' (diharapkan 'model_ratic_v2b'), "
            f"img_size={img_size} (diharapkan 320)."
        )
    return config
