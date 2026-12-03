"""Inference and aggregation logic for SCOPE-AI.
Processes batches of slices, applies sigmoid activations, compares against thresholds,
and executes clinical patient-level aggregation.
"""

from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn as nn


def run_batch_inference(
    model: nn.Module,
    tensor_list: List[np.ndarray],
    batch_size: int = 16,
) -> np.ndarray:
    """Run model inference in CPU batches with torch.no_grad().

    Args:
        model: PyTorch model in eval mode
        tensor_list: list of (3, H, W) numpy float arrays
        batch_size: batch size for CPU inference

    Returns:
        probabilities: (N_slices, num_classes) numpy array in [0, 1]
    """
    model.eval()
    all_probs = []

    with torch.no_grad():
        for i in range(0, len(tensor_list), batch_size):
            batch_slice = tensor_list[i : i + batch_size]
            batch_tensors = torch.from_numpy(np.stack(batch_slice, axis=0)).float()
            logits = model(batch_tensors)
            probs = torch.sigmoid(logits).cpu().numpy()
            all_probs.append(probs)

    return np.vstack(all_probs)


def compute_consecutive_runs(slice_indices: List[int]) -> Tuple[int, List[int]]:
    """Compute longest consecutive run from a list of positive slice indices.

    Returns:
        (longest_run_length, best_run_slice_indices)
    """
    if not slice_indices:
        return 0, []
    sorted_pos = sorted(slice_indices)
    max_run: List[int] = []
    current_run: List[int] = [sorted_pos[0]]

    for i in range(1, len(sorted_pos)):
        if sorted_pos[i] == sorted_pos[i - 1] + 1:
            current_run.append(sorted_pos[i])
        else:
            if len(current_run) > len(max_run):
                max_run = current_run
            current_run = [sorted_pos[i]]

    if len(current_run) > len(max_run):
        max_run = current_run

    return len(max_run), max_run


def aggregate_abdomen_results(
    slice_probs: np.ndarray,
    config: Dict[str, Any],
) -> Dict[str, Any]:
    """Aggregate slice-level predictions for CT Abdomen trauma.

    - Patient score = mean of top 3 slice scores.
    - Patient decision compared against threshold_pasien_top3mean.
    """
    scores = slice_probs.squeeze(axis=-1)  # shape (N,)
    n_slices = len(scores)

    th_slice = float(config["threshold_slice"])
    th_patient = float(config["threshold_pasien_top3mean"])

    # Sorted slice indices descending
    sorted_indices = np.argsort(scores)[::-1].tolist()

    # Top 3 mean (or top N if fewer than 3 slices)
    k = min(3, n_slices)
    top_k_indices = sorted_indices[:k]
    top3_mean = float(np.mean(scores[top_k_indices])) if n_slices > 0 else 0.0

    top3_details = [(int(idx), float(scores[idx])) for idx in top_k_indices]

    is_positive = top3_mean >= th_patient
    status_text = (
        "Terdeteksi kecurigaan ekstravasasi aktif"
        if is_positive
        else "Tidak terdeteksi ekstravasasi aktif"
    )

    return {
        "modality": "abdomen",
        "slice_scores": scores.tolist(),
        "sorted_indices": sorted_indices,
        "patient_score": top3_mean,
        "threshold_patient": th_patient,
        "threshold_slice": th_slice,
        "top3_slices": top3_details,
        "is_positive": is_positive,
        "status_text": status_text,
        "top_slices": sorted_indices[: min(6, n_slices)],
        "pilot_warning": "Model pilot, kinerja terbatas, hanya untuk demonstrasi. Bukan alat diagnosis.",
    }


def aggregate_head_results(
    slice_probs: np.ndarray,
    config: Dict[str, Any],
    min_positive_slices: int = 2,
) -> Dict[str, Any]:
    """Aggregate multi-label predictions for CT Head (RSNA ICH).

    - Slice decision based on 'any' label >= thresholds['any'].
    - Specific hemorrhage subtypes only displayed if 'any' >= threshold.
    - Patient decision: positive if longest consecutive run of positive slices >= min_positive_slices (MIN_RUN).
    """
    labels = config["labels"]  # ['epidural', 'intraparenchymal', 'intraventricular', 'subarachnoid', 'subdural', 'any']
    thresholds = config["thresholds"]
    n_slices = len(slice_probs)

    any_idx = labels.index("any")
    any_scores = slice_probs[:, any_idx]
    any_threshold = float(thresholds["any"])

    # Slices with any >= threshold
    positive_slice_indices = [
        i for i, s in enumerate(any_scores) if s >= any_threshold
    ]

    # Longest consecutive run of positive slices (consecutive slice continuity)
    longest_run, best_run_slices = compute_consecutive_runs(positive_slice_indices)
    is_patient_positive = longest_run >= min_positive_slices

    status_text = (
        "Terdeteksi kecurigaan perdarahan intrakranial"
        if is_patient_positive
        else "Tidak terdeteksi perdarahan"
    )

    # Sort slices by 'any' score descending
    sorted_indices = np.argsort(any_scores)[::-1].tolist()

    # Format subtype results per slice
    slice_details = []
    for i in range(n_slices):
        s_dict = {}
        for l_idx, l_name in enumerate(labels):
            s_dict[l_name] = float(slice_probs[i, l_idx])
        
        is_slice_pos = slice_probs[i, any_idx] >= any_threshold
        # Find active subtypes if slice is positive
        active_subtypes = []
        if is_slice_pos:
            for l_name in labels:
                if l_name != "any" and s_dict[l_name] >= float(thresholds[l_name]):
                    active_subtypes.append((l_name, s_dict[l_name]))
            active_subtypes.sort(key=lambda x: x[1], reverse=True)

        slice_details.append({
            "slice_idx": i,
            "any_score": float(any_scores[i]),
            "is_positive": is_slice_pos,
            "subtypes": s_dict,
            "active_subtypes": active_subtypes,
        })

    return {
        "modality": "kepala",
        "labels": labels,
        "thresholds": thresholds,
        "any_scores": any_scores.tolist(),
        "sorted_indices": sorted_indices,
        "positive_slice_indices": positive_slice_indices,
        "num_positive_slices": len(positive_slice_indices),
        "min_positive_slices": min_positive_slices,
        "longest_run": longest_run,
        "best_run_slices": best_run_slices,
        "is_positive": is_patient_positive,
        "status_text": status_text,
        "slice_details": slice_details,
        "top_slices": sorted_indices[: min(6, n_slices)],
        "aggregation_note": (
            f"Aturan agregasi: Pasien dinyatakan positif jika panjang deret slice berurutan (longest run) "
            f"memiliki probabilitas 'any' ≥ {any_threshold:.4f} minimal {min_positive_slices} slice berturut-turut."
        ),
    }
