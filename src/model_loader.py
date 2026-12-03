"""Model loader module for SCOPE-AI.
Constructs PyTorch model architecture and loads weights with strict=True.
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import timm

from .config_loader import BASE_DIR, load_abdomen_config, load_head_config


def build_and_load_model(
    checkpoint_path: Path | str,
    config: Dict[str, Any],
    num_classes: int,
) -> nn.Module:
    """Build the model architecture from config and load weights with strict=True.

    Raises RuntimeError if weights do not match strictly.
    """
    ckpt_file = Path(checkpoint_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint model tidak ditemukan: {ckpt_file}")

    arch = config.get("arch", "efficientnet_b0")
    if arch != "efficientnet_b0":
        raise ValueError(f"Arsitektur '{arch}' belum didukung, diharapkan 'efficientnet_b0'.")

    # Construct model using timm
    model = timm.create_model(
        arch,
        pretrained=False,
        num_classes=num_classes,
        in_chans=3,
    )

    # Load checkpoint
    ckpt = torch.load(str(ckpt_file), map_location="cpu")
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
    elif isinstance(ckpt, dict) and "model" in ckpt:
        state_dict = ckpt["model"]
    elif isinstance(ckpt, dict):
        state_dict = ckpt
    else:
        raise TypeError(f"Format checkpoint tidak dikenali: {type(ckpt)}")

    # Load with strict=True
    try:
        model.load_state_dict(state_dict, strict=True)
    except Exception as e:
        raise RuntimeError(
            f"Gagal memuat state_dict dengan strict=True pada {ckpt_file.name}: {e}"
        ) from e

    model.eval()
    return model


def load_head_model(mode: str = "triase") -> Tuple[nn.Module, Dict[str, Any]]:
    """Load the CT Head model (RSNA ICH 6 labels) and corresponding config."""
    config = load_head_config(mode=mode)
    num_classes = len(config["labels"])  # 6 classes
    ckpt_path = BASE_DIR / "model" / "kepala" / "best.pt"
    model = build_and_load_model(ckpt_path, config, num_classes=num_classes)
    return model, config


def load_abdomen_model() -> Tuple[nn.Module, Dict[str, Any]]:
    """Load the CT Abdomen model (RATIC active extravasation 1 output) and config."""
    config = load_abdomen_config()
    num_classes = 1  # 1 output
    ckpt_path = BASE_DIR / "model" / "abdomen" / "best.pt"
    model = build_and_load_model(ckpt_path, config, num_classes=num_classes)
    return model, config
