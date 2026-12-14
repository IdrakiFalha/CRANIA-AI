"""Custom Grad-CAM implementation for CRANIA-AI PyTorch CNNs (EfficientNet-B0).
Generates class activation heatmaps with leak-free hook lifecycle management.
"""

from typing import Any, Dict, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn

from .model_loader import MODEL_INFERENCE_LOCK


def find_target_layer(model: nn.Module) -> nn.Module:
    """Find the final post-activation spatial feature layer before global pooling.

    For timm EfficientNet-B0, `bn2` (BatchNormAct2d with SiLU) sits directly
    before `global_pool -> classifier`. Hooking `bn2` rather than pre-activation
    `conv_head` prevents negative pre-SiLU air activations from creating spurious
    background glow outside the cranium.
    """
    if hasattr(model, "bn2") and isinstance(model.bn2, nn.Module):
        return model.bn2
    if hasattr(model, "conv_head") and isinstance(model.conv_head, nn.Conv2d):
        return model.conv_head

    last_conv = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Tidak ditemukan layer konvolusi (Conv2d) pada model.")
    return last_conv


def compute_cranial_mask(
    display_rgb: np.ndarray,
    hu: Optional[np.ndarray] = None,
    flip_h: bool = False,
) -> Optional[np.ndarray]:
    """Build a binary mask (uint8 0/1) of the cranial/head contour at display resolution.

    Excludes external air and detached CT table arcs while keeping internal
    sinuses, ventricles, and peripheral subdural/epidural margins filled.
    Returns None for synthetic blank or uniform images so unit tests stay untouched.
    """
    h, w = int(display_rgb.shape[0]), int(display_rgb.shape[1])

    if hu is not None and hu.ndim == 2:
        fg_src = (hu > -300.0).astype(np.uint8)
        fg = cv2.resize(fg_src, (w, h), interpolation=cv2.INTER_NEAREST)
        if flip_h:
            fg = np.fliplr(fg)
    else:
        disp = display_rgb.astype(np.float32)
        if disp.max() > 1.0:
            disp = disp / 255.0
        fg = (np.max(disp, axis=2) > 0.06).astype(np.uint8)

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opened = cv2.morphologyEx(fg, cv2.MORPH_OPEN, open_kernel)

    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    largest = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(largest))
    img_area = float(h * w)
    if area < 0.015 * img_area or area > 0.96 * img_area:
        return None

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(mask, [largest], -1, 1, thickness=-1)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, open_kernel)
    return mask


def apply_cranial_mask(
    heatmap: np.ndarray,
    cranial_mask: Optional[np.ndarray],
) -> np.ndarray:
    """Zero out Grad-CAM activation outside the cranium and re-normalize inside."""
    if cranial_mask is None:
        return np.clip(heatmap.astype(np.float32), 0.0, 1.0)

    mask_f = (cranial_mask > 0).astype(np.float32)
    if mask_f.shape != heatmap.shape[:2]:
        mask_f = cv2.resize(
            mask_f,
            (heatmap.shape[1], heatmap.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )

    masked = np.clip(heatmap.astype(np.float32), 0.0, 1.0) * mask_f
    max_val = float(np.max(masked))
    if max_val > 1e-6:
        masked = masked / max_val
    return np.clip(masked, 0.0, 1.0)


def select_head_gradcam_class(
    slice_probs_1d: np.ndarray,
    config: Dict[str, Any],
) -> Tuple[int, str]:
    """Select Grad-CAM target class for a single Head CT slice.

    Picks the highest-scoring specific hemorrhage subtype that meets or exceeds
    its own configured threshold; falls back to 'any' otherwise.
    """
    labels = config["labels"]
    thresholds = config["thresholds"]

    passing_subtypes = []
    for idx, name in enumerate(labels):
        if name == "any":
            continue
        score = float(slice_probs_1d[idx])
        if score >= float(thresholds[name]):
            passing_subtypes.append((score, idx, name))

    if passing_subtypes:
        passing_subtypes.sort(key=lambda x: x[0], reverse=True)
        _, best_idx, best_name = passing_subtypes[0]
        return best_idx, best_name

    any_idx = labels.index("any")
    return any_idx, "any"


class GradCAM:
    """Stateless-hook Grad-CAM generator safe for cached @st.cache_resource models."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer or find_target_layer(model)

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_idx: int = 0,
    ) -> np.ndarray:
        """Generate normalized 2D Grad-CAM heatmap for a single input tensor.

        Uses forward-only hook + torch.autograd.grad w.r.t. target layer activations
        (avoiding register_full_backward_hook view/in-place version conflicts and
        parameter .grad races on shared @st.cache_resource models), protected by
        MODEL_INFERENCE_LOCK across concurrent Streamlit threads.
        """
        with MODEL_INFERENCE_LOCK:
            self.model.eval()
            activations: Optional[torch.Tensor] = None

            def forward_hook(module, inp, output):
                nonlocal activations
                # Clone output so downstream in-place activations (e.g. BatchNormAct2d SiLU)
                # never mutate the saved tensor version counter
                out_clean = output.clone()
                activations = out_clean
                return out_clean

            fwd_handle = self.target_layer.register_forward_hook(forward_hook)

            try:
                with torch.enable_grad():
                    x = input_tensor.detach().clone()
                    if x.dim() == 3:
                        x = x.unsqueeze(0)
                    x.requires_grad_(True)

                    logits = self.model(x)
                    if logits.shape[-1] == 1:
                        score = logits[0, 0]
                    else:
                        score = logits[0, class_idx]

                    if activations is None:
                        raise RuntimeError("Gagal menangkap activations untuk Grad-CAM.")

                    gradients = torch.autograd.grad(
                        outputs=score,
                        inputs=activations,
                        retain_graph=False,
                        create_graph=False,
                    )[0]
            finally:
                fwd_handle.remove()

            weights = torch.mean(gradients, dim=(2, 3), keepdim=True)
            cam = torch.sum(weights * activations, dim=1, keepdim=True)
            cam = torch.relu(cam)

            cam_np = cam.squeeze().detach().cpu().numpy()

        max_val = np.max(cam_np)
        min_val = np.min(cam_np)
        if max_val - min_val > 1e-8:
            heatmap = (cam_np - min_val) / (max_val - min_val)
        else:
            heatmap = np.zeros_like(cam_np)

        h, w = x.shape[2], x.shape[3]
        heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        return np.clip(heatmap_resized, 0.0, 1.0)


def overlay_gradcam(
    display_rgb: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.55,
    colormap: int = cv2.COLORMAP_JET,
    cranial_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Overlay Grad-CAM heatmap on top of display RGB image."""
    if display_rgb.max() <= 1.0:
        base_uint8 = (display_rgb * 255).astype(np.uint8)
    else:
        base_uint8 = display_rgb.astype(np.uint8)

    eff_heatmap = apply_cranial_mask(heatmap, cranial_mask)
    heat_mask = (eff_heatmap >= 0.15).astype(np.float32)
    heat_smooth = cv2.GaussianBlur(heat_mask, (11, 11), 0)
    if cranial_mask is not None:
        mask_f = (cranial_mask > 0).astype(np.float32)
        if mask_f.shape != heat_smooth.shape:
            mask_f = cv2.resize(
                mask_f,
                (heat_smooth.shape[1], heat_smooth.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        heat_smooth = heat_smooth * mask_f

    heatmap_uint8 = (eff_heatmap * 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(heatmap_uint8, colormap)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    alpha_map = (heat_smooth * alpha)[..., np.newaxis]
    blended = (
        colored_rgb.astype(np.float32) * alpha_map
        + base_uint8.astype(np.float32) * (1.0 - alpha_map)
    )
    return np.clip(blended, 0, 255).astype(np.uint8)


def draw_surgical_target(
    img_rgb: np.ndarray,
    heatmap: np.ndarray,
    min_activation: float = 0.3,
    cranial_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
    """Draw localization crosshair marker over the maximum activation focus inside cranium."""
    out = img_rgb.copy()
    if heatmap is None:
        return out, None

    eff_heatmap = apply_cranial_mask(heatmap, cranial_mask)
    if np.max(eff_heatmap) < min_activation:
        return out, None

    search_map = eff_heatmap
    if cranial_mask is not None:
        mask_u8 = (cranial_mask > 0).astype(np.uint8)
        if mask_u8.shape != eff_heatmap.shape[:2]:
            mask_u8 = cv2.resize(
                mask_u8,
                (eff_heatmap.shape[1], eff_heatmap.shape[0]),
                interpolation=cv2.INTER_NEAREST,
            )
        # Inset interior mask (~6px from outer scalp/border) so crosshair sits inside the skull
        inset_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))
        inner_mask = cv2.erode(
            mask_u8,
            inset_kernel,
            iterations=1,
            borderType=cv2.BORDER_CONSTANT,
            borderValue=0,
        )
        inner_map = eff_heatmap * inner_mask.astype(np.float32)
        if float(np.max(inner_map)) >= min_activation:
            search_map = inner_map
        else:
            search_map = eff_heatmap * mask_u8.astype(np.float32)

    if float(np.max(search_map)) < min_activation:
        return out, None

    max_y, max_x = np.unravel_index(np.argmax(search_map), search_map.shape)

    cv2.circle(out, (int(max_x), int(max_y)), 22, (0, 229, 255), 1, cv2.LINE_AA)
    cv2.circle(out, (int(max_x), int(max_y)), 14, (255, 40, 40), 2, cv2.LINE_AA)
    cv2.circle(out, (int(max_x), int(max_y)), 4, (255, 60, 60), -1, cv2.LINE_AA)

    cv2.line(out, (int(max_x) - 28, int(max_y)), (int(max_x) - 16, int(max_y)), (0, 229, 255), 1, cv2.LINE_AA)
    cv2.line(out, (int(max_x) + 16, int(max_y)), (int(max_x) + 28, int(max_y)), (0, 229, 255), 1, cv2.LINE_AA)
    cv2.line(out, (int(max_x), int(max_y) - 28), (int(max_x), int(max_y) - 16), (0, 229, 255), 1, cv2.LINE_AA)
    cv2.line(out, (int(max_x), int(max_y) + 16), (int(max_x), int(max_y) + 28), (0, 229, 255), 1, cv2.LINE_AA)

    return out, (int(max_x), int(max_y))


def render_slice_overlay_layer(
    base_display_img: np.ndarray,
    heatmap: np.ndarray,
    mode: str = "target",
    alpha: float = 0.55,
    cranial_mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render the exact uint8 RGB layer requested by the active viewer mode.

    Modes:
        - 'orig': clean base CT image without heatmap or crosshair
        - 'gradcam': Grad-CAM overlay without crosshair marker
        - 'target': Grad-CAM overlay + localization crosshair marker
        - 'heatmap': standalone JET colormap of the normalized heatmap
    """
    if base_display_img.max() <= 1.0:
        orig_u8 = (np.clip(base_display_img, 0.0, 1.0) * 255.0).astype(np.uint8)
    else:
        orig_u8 = base_display_img.astype(np.uint8)

    if mode == "orig":
        return orig_u8

    eff_heatmap = apply_cranial_mask(heatmap, cranial_mask)
    if mode == "heatmap":
        hm_u8 = (np.clip(eff_heatmap, 0.0, 1.0) * 255.0).astype(np.uint8)
        hm_bgr = cv2.applyColorMap(hm_u8, cv2.COLORMAP_JET)
        hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)
        if cranial_mask is not None:
            mask_3 = (cranial_mask > 0)[..., np.newaxis]
            hm_rgb = np.where(mask_3, hm_rgb, 0).astype(np.uint8)
        return hm_rgb

    blended = overlay_gradcam(
        base_display_img,
        eff_heatmap,
        alpha=float(np.clip(alpha, 0.0, 1.0)),
        cranial_mask=cranial_mask,
    )
    if mode == "gradcam":
        return blended

    annotated, _ = draw_surgical_target(
        blended,
        eff_heatmap,
        min_activation=0.25,
        cranial_mask=cranial_mask,
    )
    return annotated

