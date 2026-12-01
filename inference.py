"""Overlapping inference with only one patch resident on the model's device."""
from itertools import product

import numpy as np
import torch


def window_starts(length, patch_size, overlap):
    if length <= 0 or patch_size <= 0 or not 0 <= overlap < patch_size:
        raise ValueError("Require length > 0, patch_size > 0 and 0 <= overlap < patch_size")
    if length <= patch_size:
        return [0]
    starts = list(range(0, length - patch_size + 1, patch_size - overlap))
    if starts[-1] != length - patch_size:
        starts.append(length - patch_size)
    return starts


def blend_weights(shape):
    """A positive Gaussian window, including at the outer volume boundaries."""
    axes = [np.exp(-2 * np.linspace(-1, 1, size, dtype=np.float32) ** 2) for size in shape]
    return axes[0][:, None, None] * axes[1][None, :, None] * axes[2][None, None, :]


@torch.inference_mode()
def predict_volume(model, volume, device, patch_size=128, overlap=32):
    """Predict a normalized (D, H, W) array and blend probabilities on the CPU.

    The caller selects eval mode and normalizes the entire volume once. Use
    patch_size=None for the original whole-volume path. Sliding windows change
    boundary context and are not numerically identical to whole-volume inference.
    """
    volume = np.asarray(volume, dtype=np.float32)
    if volume.ndim != 3 or any(size == 0 for size in volume.shape):
        raise ValueError("Expected a nonempty 3D volume")
    if not np.isfinite(volume).all():
        raise ValueError("Input volume contains NaN or infinity")
    if patch_size is None:
        tensor = torch.from_numpy(np.ascontiguousarray(volume))[None, None].to(device)
        prediction = model(tensor)
        if tuple(prediction.shape) != (1, 1, *volume.shape):
            raise ValueError(f"Unexpected model output shape: {tuple(prediction.shape)}")
        probability = prediction[0, 0].float().cpu().numpy()
        if not np.isfinite(probability).all():
            raise ValueError("Model produced NaN or infinity")
        return probability

    starts = [window_starts(size, patch_size, overlap) for size in volume.shape]
    shape = tuple(min(size, patch_size) for size in volume.shape)

    weights = blend_weights(shape)
    total = np.zeros(volume.shape, dtype=np.float32)
    denominator = np.zeros_like(total)
    for start in product(*starts):
        region = tuple(slice(offset, offset + size) for offset, size in zip(start, shape))
        patch = torch.from_numpy(np.ascontiguousarray(volume[region]))[None, None].to(device)
        prediction = model(patch)
        if tuple(prediction.shape) != (1, 1, *shape):
            raise ValueError(f"Unexpected model output shape: {tuple(prediction.shape)}")
        probability = prediction[0, 0].float().cpu().numpy()
        if not np.isfinite(probability).all():
            raise ValueError(f"Model produced NaN or infinity for patch starting at {start}")
        total[region] += probability * weights
        denominator[region] += weights
        del prediction, patch
    if np.any(denominator <= 0):
        raise RuntimeError("Sliding windows did not cover the entire volume")
    total /= denominator
    return total
