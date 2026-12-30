"""
RASC-MRI Stage 10A
Canonical corrected synthetic degradation operators.

Resolution:
    factor=2 -> downsample to 1/2 dimensions
    factor=3 -> downsample to 1/3 dimensions
    fractional factors in (0,1) remain supported.

Bias field:
    bias_log_amplitude takes precedence.
    Legacy strength and bias_strength remain supported.

This module does not modify historical experiments or checkpoints.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import gaussian_filter


def _validate_image(image):
    image = np.asarray(image, dtype=np.float32)

    if image.ndim != 3:
        raise ValueError(f"Expected 3D image, got shape {image.shape}")

    if not np.isfinite(image).all():
        raise ValueError("Image contains NaN or infinity")

    if min(image.shape) < 12:
        raise ValueError(f"Image dimensions too small: {image.shape}")

    return image


def resolve_downsample_scale(params):
    """
    Interpret the Stage 4B factor as a downsampling divisor when > 1.
    Preserve fractional scale values when in (0,1).
    """
    if "factor" in params:
        raw = float(params["factor"])
    elif "downsample_factor" in params:
        raw = float(params["downsample_factor"])
    else:
        raise ValueError("Resolution parameters require factor or downsample_factor")

    if not np.isfinite(raw) or raw <= 0:
        raise ValueError(f"Invalid resolution factor: {raw}")

    scale = 1.0 / raw if raw >= 1.0 else raw

    if not (0.0 < scale < 1.0):
        raise ValueError(f"Invalid effective downsampling scale: {scale}")

    return float(scale)


def resolve_bias_log_amplitude(params):
    """
    Read the canonical Stage 4B parameter first.
    Legacy parameter names are supported for compatibility.
    """
    if "bias_log_amplitude" in params:
        value = float(params["bias_log_amplitude"])
    elif "bias_strength" in params:
        value = float(params["bias_strength"])
    elif "strength" in params:
        value = float(params["strength"])
    else:
        raise ValueError(
            "Bias-field parameters require bias_log_amplitude, "
            "bias_strength, or strength"
        )

    if not np.isfinite(value) or value < 0:
        raise ValueError(f"Invalid bias log amplitude: {value}")

    return value


def apply_gaussian_noise(image, params, rng):
    image = _validate_image(image)
    sigma = float(params.get("sigma", params.get("noise_sigma", 0.05)))

    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("Invalid Gaussian noise sigma")

    noise = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    return np.clip(image + noise, 0.0, 1.0).astype(np.float32)


def apply_rician_noise(image, params, rng):
    image = _validate_image(image)
    sigma = float(params.get("sigma", params.get("noise_sigma", 0.05)))

    if sigma < 0 or not np.isfinite(sigma):
        raise ValueError("Invalid Rician noise sigma")

    n1 = rng.normal(0.0, sigma, image.shape).astype(np.float32)
    n2 = rng.normal(0.0, sigma, image.shape).astype(np.float32)

    result = np.sqrt(np.square(image + n1) + np.square(n2))
    return np.clip(result, 0.0, 1.0).astype(np.float32)


def apply_gaussian_blur(image, params, rng):
    image = _validate_image(image)
    sigma = float(params.get("sigma", params.get("sigma_mm", 1.0)))

    if sigma <= 0 or not np.isfinite(sigma):
        raise ValueError("Invalid Gaussian blur sigma")

    return gaussian_filter(image, sigma=sigma).clip(0, 1).astype(np.float32)


def apply_resolution_proxy(image, params, rng):
    image = _validate_image(image)
    scale = resolve_downsample_scale(params)

    tensor = torch.from_numpy(
        np.ascontiguousarray(image[None, None])
    ).float()

    original_shape = image.shape
    small_shape = [
        max(4, int(round(d * scale)))
        for d in original_shape
    ]

    small = F.interpolate(
        tensor,
        size=small_shape,
        mode="trilinear",
        align_corners=False,
    )

    restored = F.interpolate(
        small,
        size=original_shape,
        mode="trilinear",
        align_corners=False,
    )

    output = restored[0, 0].cpu().numpy()
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def apply_bias_field(image, params, rng):
    image = _validate_image(image)
    amplitude = resolve_bias_log_amplitude(params)

    random_field = rng.normal(
        0.0, 1.0, image.shape
    ).astype(np.float32)

    smooth = gaussian_filter(
        random_field,
        sigma=max(3.0, min(image.shape) / 8.0),
    )

    smooth -= smooth.mean()
    smooth /= smooth.std() + 1e-6

    log_bias = amplitude * smooth
    bias = np.exp(np.clip(log_bias, -1.0, 1.0))

    output = image * bias
    return np.clip(output, 0.0, 1.0).astype(np.float32)


def apply_degradation(image, kind, params, rng):
    functions = {
        "gaussian_noise": apply_gaussian_noise,
        "rician_noise": apply_rician_noise,
        "gaussian_blur": apply_gaussian_blur,
        "resolution_proxy": apply_resolution_proxy,
        "bias_field": apply_bias_field,
    }

    if kind not in functions:
        raise ValueError(f"Unsupported degradation type: {kind}")

    return functions[kind](image, params, rng)


def self_test():
    """
    Deterministic synthetic tests.
    No participant MRI or project data is accessed.
    """
    rng = np.random.default_rng(20261230)

    x = np.zeros((48, 48, 48), dtype=np.float32)
    x[8:40, 8:40, 8:40] = 0.7
    x[16:32, 16:32, 16:32] = 0.9

    scale2 = resolve_downsample_scale({"factor": 2})
    scale3 = resolve_downsample_scale({"factor": 3})

    assert np.isclose(scale2, 0.5)
    assert np.isclose(scale3, 1.0 / 3.0)
    assert scale3 < scale2

    out2 = apply_resolution_proxy(
        x, {"factor": 2}, np.random.default_rng(10)
    )
    out3 = apply_resolution_proxy(
        x, {"factor": 3}, np.random.default_rng(10)
    )

    assert out2.shape == x.shape
    assert out3.shape == x.shape
    assert np.isfinite(out2).all()
    assert np.isfinite(out3).all()
    assert not np.allclose(out2, out3)

    amp_low = resolve_bias_log_amplitude(
        {"bias_log_amplitude": 0.15}
    )
    amp_high = resolve_bias_log_amplitude(
        {"bias_log_amplitude": 0.30}
    )

    assert np.isclose(amp_low, 0.15)
    assert np.isclose(amp_high, 0.30)

    bias_low = apply_bias_field(
        x, {"bias_log_amplitude": 0.15},
        np.random.default_rng(100)
    )
    bias_high = apply_bias_field(
        x, {"bias_log_amplitude": 0.30},
        np.random.default_rng(100)
    )

    assert bias_low.shape == x.shape
    assert bias_high.shape == x.shape
    assert np.isfinite(bias_low).all()
    assert np.isfinite(bias_high).all()
    assert not np.allclose(bias_low, bias_high)

    print("RASC-MRI STAGE 10A SELF-TEST: PASS")
    print(f"Resolution factor 2 -> scale {scale2:.6f}")
    print(f"Resolution factor 3 -> scale {scale3:.6f}")
    print(f"Bias low -> log amplitude {amp_low:.3f}")
    print(f"Bias high -> log amplitude {amp_high:.3f}")
    print("Distinct resolution outputs: YES")
    print("Distinct bias-field outputs: YES")
    print("Output shape and finite-value checks: PASS")


if __name__ == "__main__":
    self_test()
