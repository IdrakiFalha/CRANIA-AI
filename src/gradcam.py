"""Custom Grad-CAM implementation for PyTorch CNNs (EfficientNet-B0).
Generates class activation heatmaps to highlight anatomical regions influencing predictions.
"""

from typing import Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn


def find_target_layer(model: nn.Module) -> nn.Module:
    """Automatically find the last convolutional layer before pooling."""
    if hasattr(model, "conv_head") and isinstance(model.conv_head, nn.Conv2d):
        return model.conv_head
    
    # Fallback search for the last Conv2d layer in the module hierarchy
    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Tidak ditemukan layer konvolusi (Conv2d) pada model.")
    return last_conv


class GradCAM:
    """Grad-CAM generator using PyTorch hooks."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.model.eval()
        self.target_layer = target_layer or find_target_layer(model)
        self.activations: Optional[torch.Tensor] = None
        self.gradients: Optional[torch.Tensor] = None

        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output

        def backward_hook(module, grad_input, grad_output):
            # grad_output[0] has shape (B, C, H, W)
            self.gradients = grad_output[0]

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int = 0,
    ) -> np.ndarray:
        """Generate normalized 2D Grad-CAM heatmap for a single input tensor.

        Args:
            input_tensor: (1, 3, H, W) float tensor
            class_idx: index of target class

        Returns:
            heatmap: (H, W) float32 numpy array normalized to [0, 1]
        """
        self.model.zero_grad()
        self.activations = None
        self.gradients = None

        # Ensure batch dimension
        if input_tensor.dim() == 3:
            input_tensor = input_tensor.unsqueeze(0)

        # Forward pass (enable grad for backward hook)
        input_tensor.requires_grad_(True)
        logits = self.model(input_tensor)

        # Handle 1-output vs multi-output logits
        if logits.shape[-1] == 1:
            score = logits[0, 0]
        else:
            score = logits[0, class_idx]

        # Backward pass
        score.backward(retain_graph=False)

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Gagal menangkap activations atau gradients untuk Grad-CAM.")

        # Pool gradients across spatial dimensions: (B, C, 1, 1)
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)
        # Weighted combination of activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        # Apply ReLU
        cam = torch.relu(cam)

        cam_np = cam.squeeze().detach().cpu().numpy()

        # Normalize to [0, 1]
        max_val = np.max(cam_np)
        min_val = np.min(cam_np)
        if max_val - min_val > 1e-8:
            heatmap = (cam_np - min_val) / (max_val - min_val)
        else:
            heatmap = np.zeros_like(cam_np)

        # Resize to input tensor spatial dimensions
        h, w = input_tensor.shape[2], input_tensor.shape[3]
        heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(heatmap_resized, 0.0, 1.0)


def overlay_gradcam(
    display_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.55,
    colormap: int = cv2.COLORMAP_JET,
) -> np.ndarray:
    """Overlay Grad-CAM heatmap on top of display RGB image.
    Uses high heatmap alpha so the colour activation (red=high, blue=low) is vivid
    and clearly visible over the CT scan – matching the reference visualization style.

    Args:
        display_rgb: (H, W, 3) float in [0, 1] or uint8 in [0, 255]
        heatmap: (H, W) float in [0, 1]
        alpha: heatmap blend weight (0=CT only, 1=heatmap only). Default 0.55 → vivid overlay.

    Returns:
        blended_rgb: (H, W, 3) uint8 image in [0, 255]
    """
    if display_rgb.max() <= 1.0:
        base_uint8 = (display_rgb * 255).astype(np.uint8)
    else:
        base_uint8 = display_rgb.astype(np.uint8)

    # Build heat mask: only blend where there is meaningful activation
    # (suppress flat-background blue noise from JET colormap on near-zero regions)
    heat_mask = (heatmap >= 0.15).astype(np.float32)
    heat_smooth = cv2.GaussianBlur(heat_mask, (11, 11), 0)

    heatmap_uint8 = (heatmap * 255).astype(np.uint8)
    # Apply JET colormap (returns BGR)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # Per-pixel blend: more heatmap where activation is high, more CT elsewhere
    alpha_map = (heat_smooth * alpha)[..., np.newaxis]  # (H, W, 1)
    blended = (colored_rgb.astype(np.float32) * alpha_map +
               base_uint8.astype(np.float32) * (1.0 - alpha_map))
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_surgical_target(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    min_activation: float = 0.3,
) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
    """Draw a surgical localization crosshair target over the maximum activation focus.

    Matches the trauma console HUD target indicator seen in surgical navigation.
    Returns:
        (annotated_rgb, (max_x, max_y))
    """
    out = img_rgb.copy()
    if heatmap is None or np.max(heatmap) < min_activation:
        return out, None

    # Find coordinates of maximum activation
    max_y, max_x = np.unravel_index(np.argmax(heatmap), heatmap.shape)

    # Draw glowing concentric rings
    # Outer cyan ring
    cv2.circle(out, (int(max_x), int(max_y)), 22, (0, 229, 255), 1, cv2.LINE_AA)
    # Middle red target ring
    cv2.circle(out, (int(max_x), int(max_y)), 14, (255, 40, 40), 2, cv2.LINE_AA)
    # Inner solid dot
    cv2.circle(out, (int(max_x), int(max_y)), 4, (255, 60, 60), -1, cv2.LINE_AA)

    # Subtle crosshairs
    cv2.line(out, (int(max_x) - 28, int(max_y)), (int(max_x) - 16, int(max_y)), (0, 229, 255), 1, cv2.LINE_AA)
    cv2.line(out, (int(max_x) + 16, int(max_y)), (int(max_x) + 28, int(max_y)), (0, 229, 255), 1, cv2.LINE_AA)
    cv2.line(out, (int(max_x), int(max_y) - 28), (int(max_x), int(max_y) - 16), (0, 229, 255), 1, cv2.LINE_AA)
    cv2.line(out, (int(max_x), int(max_y) + 16), (int(max_x), int(max_y) + 28), (0, 229, 255), 1, cv2.LINE_AA)

    return out, (int(max_x), int(max_y))

