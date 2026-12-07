from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageOps
from scipy import ndimage

BACKGROUND_RGB = {"white": (255, 255, 255), "green": (0, 255, 0), "magenta": (255, 0, 255)}


def remove_flat_background(image: Image.Image, tolerance: float, feather: float,
                           intended_background: str) -> tuple[Image.Image, dict[str, Any]]:
    """Border-connected color keying, NOT a learned segmentation model.

    Preserves enclosed same-colored details. Does not solve glass, hair, shadows,
    or subjects indistinguishable from the background. QA must remain conservative.
    """
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    height, width = rgb.shape[:2]
    border = np.concatenate((rgb[0], rgb[-1], rgb[1:-1, 0], rgb[1:-1, -1]))
    background = np.median(border, axis=0)
    distance = np.linalg.norm(rgb - background, axis=2)
    border_deviation = np.linalg.norm(border - background, axis=1)
    candidates = distance <= tolerance + feather
    seed = np.zeros((height, width), dtype=bool)
    seed[0] = candidates[0]
    seed[-1] = candidates[-1]
    seed[:, 0] = candidates[:, 0]
    seed[:, -1] = candidates[:, -1]
    reachable = ndimage.binary_propagation(seed, mask=candidates)
    alpha = np.ones((height, width), dtype=np.float32)
    alpha[reachable] = np.clip((distance[reachable] - tolerance) / feather, 0, 1)
    # Unmatte edge colors against the estimated background; avoid color fringes.
    unmatte = (rgb - (1 - alpha[..., None]) * background) / np.maximum(alpha[..., None], 0.03)
    out_rgb = np.where((alpha > 0)[..., None], np.clip(unmatte, 0, 255), 0).astype(np.uint8)
    rgba = np.dstack((out_rgb, np.rint(alpha * 255).astype(np.uint8)))
    info = {
        "algorithm": "border-connected-color-key-v1",
        "estimated_background_rgb": [round(float(x), 2) for x in background],
        "border_deviation_p95": round(float(np.percentile(border_deviation, 95)), 3),
        "intended_background_distance": round(float(np.linalg.norm(background - BACKGROUND_RGB[intended_background])), 3),
        "tolerance": tolerance,
        "feather": feather,
    }
    return Image.fromarray(rgba), info


def technical_qa(image: Image.Image, key_info: dict[str, Any] | None = None) -> dict[str, Any]:
    rgba = np.asarray(image.convert("RGBA"))
    alpha = rgba[:, :, 3]
    foreground = alpha > 127
    coverage = float(foreground.mean())
    issues = []
    if coverage < 0.04:
        issues.append("foreground_missing_or_too_small")
    if coverage > 0.85:
        issues.append("background_not_removed_or_object_too_large")
    edge = np.concatenate((alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]))
    if np.any(edge > 32):
        issues.append("foreground_touches_canvas_edge")
    labels, _ = ndimage.label(foreground)
    areas = np.bincount(labels.ravel())[1:]
    significant = int((areas > max(16, foreground.size * 0.003)).sum())
    if significant > 1:
        issues.append("multiple_disconnected_objects")
    ys, xs = np.where(foreground)
    bbox = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if xs.size else None
    if bbox:
        width, height = image.size
        if min(bbox[0], bbox[1], width - bbox[2], height - bbox[3]) < min(width, height) * 0.015:
            issues.append("insufficient_margin_possible_crop")
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    core = ndimage.binary_erosion(foreground, iterations=2)
    sharpness = float(np.var(ndimage.laplace(gray)[core])) if core.any() else 0.0
    # Record blur metric, but do not reject intentionally flat vector-like art.
    if key_info:
        if key_info["border_deviation_p95"] > 65:
            issues.append("background_not_uniform")
        if key_info["intended_background_distance"] > 100:
            issues.append("background_color_mismatch")
    return {
        "passed": not issues,
        "issues": issues,
        "foreground_fraction": round(coverage, 5),
        "significant_components": significant,
        "source_bbox_xyxy": bbox,
        "laplacian_variance": round(sharpness, 3),
        "manual_checks_required": ["edge_halos", "silhouette", "correct_subject", "text_or_logo", "third_party_rights"],
        "scope": "Technical heuristics only; not semantic, legal, or aesthetic certification",
    }


def normalized_master(image: Image.Image, size: int = 512, padding: float = 0.10) -> Image.Image:
    image = image.convert("RGBA")
    bbox = image.getchannel("A").getbbox()
    result = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    if bbox is None:
        return result
    crop = image.crop(bbox)
    inner = max(1, round(size * (1 - 2 * padding)))
    # Resize in premultiplied-alpha space to avoid dark/white halos.
    fitted = ImageOps.contain(crop.convert("RGBa"), (inner, inner), Image.Resampling.LANCZOS).convert("RGBA")
    result.alpha_composite(fitted, ((size - fitted.width) // 2, (size - fitted.height) // 2))
    return result


def resize_alpha(image: Image.Image, size: int) -> Image.Image:
    return image.convert("RGBa").resize((size, size), Image.Resampling.LANCZOS).convert("RGBA")


def recolor(image: Image.Image, hex_color: str) -> Image.Image:
    """Tint an entire monochrome prop while retaining luminance and alpha.

    Not region-aware: do not use on multi-colored objects or UI with text.
    """
    image = image.convert("RGBA")
    arr = np.asarray(image).copy()
    rgb = arr[:, :, :3].astype(np.float32) / 255.0
    luminance = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    foreground = arr[:, :, 3] > 127
    target = np.array([int(hex_color[i:i+2], 16) for i in (1, 3, 5)], dtype=np.float32) / 255
    reference = float(np.percentile(luminance[foreground], 65)) if foreground.any() else 1.0
    shade = np.clip(luminance / max(reference, 0.02), 0, 1.5)
    tinted = np.minimum(shade, 1)[..., None] * target
    highlight = np.clip(shade - 1, 0, 0.5)[..., None]
    tinted = tinted + highlight * (1 - target)
    arr[:, :, :3] = np.clip(tinted * 255, 0, 255).astype(np.uint8)
    arr[arr[:, :, 3] == 0, :3] = 0
    return Image.fromarray(arr)


def fingerprint(image: Image.Image) -> dict[str, Any]:
    composite = Image.new("RGB", image.size, (255, 255, 255))
    composite.paste(image, mask=image.getchannel("A"))
    small = np.asarray(composite.convert("L").resize((9, 8), Image.Resampling.LANCZOS))
    bits = small[:, 1:] > small[:, :-1]
    number = 0
    for bit in bits.ravel():
        number = (number << 1) | int(bit)
    arr = np.asarray(image.convert("RGBA"))
    visible = arr[:, :, 3] > 127
    mean = arr[:, :, :3][visible].mean(axis=0) if visible.any() else np.zeros(3)
    return {"dhash": f"{number:016x}", "mean_rgb": [round(float(v), 2) for v in mean]}


def find_duplicate(value: dict[str, Any], previous: list[dict[str, Any]]) -> str | None:
    for item in previous:
        difference = (int(value["dhash"], 16) ^ int(item["dhash"], 16)).bit_count()
        color_distance = np.linalg.norm(np.array(value["mean_rgb"]) - item["mean_rgb"])
        if difference <= 3 and color_distance < 15:
            return item["job_id"]
    return None


def opaque_art_qa(image: Image.Image) -> dict[str, Any]:
    """Full-background art must not fail the transparent-prop alpha rules."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float32)
    contrast = float(np.mean(np.std(rgb, axis=(0, 1))))
    issues = []
    if contrast < 2:
        issues.append("blank_or_nearly_uniform_output")
    return {"passed": not issues, "issues": issues, "channel_std_mean": round(contrast, 3),
            "manual_checks_required": ["style_consistency", "correct_subject", "composition", "text_or_logo", "third_party_rights"],
            "scope": "Opaque illustration technical checks only; no aesthetic or rights certification"}
