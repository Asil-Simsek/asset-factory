"""Local, bounded reference-image ingestion. Never downloads user supplied URLs."""
from __future__ import annotations

import base64
import binascii
import hashlib
import io
import re
import uuid
import warnings
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, ConfigDict, Field

from .common import digest_file, inside, read_json, utc_now, write_json
from .imaging import BACKGROUND_RGB
from .model_registry import ModelError

MAX_IMAGE_BYTES = 8 * 1024 * 1024
MAX_UPLOAD_BODY = 12 * 1024 * 1024
MAX_PIXELS = 16_777_216


class ReferenceUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")
    filename: str = Field(min_length=1, max_length=255)
    image_base64: str = Field(min_length=10, max_length=((MAX_IMAGE_BYTES + 2) // 3) * 4)
    source: str = Field(min_length=3, max_length=1500)
    license: str = Field(min_length=2, max_length=500)
    rights_confirmed: bool = False


def reference_directory(settings, reference_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", reference_id):
        raise ModelError("Invalid reference id")
    return inside(settings.references_dir, reference_id)


def save_reference(settings, upload: ReferenceUpload) -> dict:
    if not upload.rights_confirmed:
        raise ModelError("Confirm rights to use the reference for generation; upload is not license clearance")
    if not upload.source.strip() or not upload.license.strip():
        raise ModelError("Reference source and license must not be blank")
    try:
        data = base64.b64decode(upload.image_base64, validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ModelError("Invalid base64 image") from exc
    if len(data) > MAX_IMAGE_BYTES:
        raise ModelError("Reference exceeds 8 MiB")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(data)) as opened:
                if opened.format not in {"PNG", "JPEG", "WEBP"}:
                    raise ModelError("Only PNG, JPEG and WebP references are supported")
                if getattr(opened, "n_frames", 1) != 1:
                    raise ModelError("Animated references are not supported")
                w, h = opened.size
                if min(w, h) < 64 or max(w, h) > 8192 or w * h > MAX_PIXELS:
                    raise ModelError("Reference must be >=64px per side, <=8192px and <=16 megapixels")
                image = ImageOps.exif_transpose(opened).convert("RGBA")
                image.thumbnail((2048, 2048), Image.Resampling.LANCZOS)
                # Rebuild pixels, dropping EXIF, embedded text and other metadata.
                image = Image.frombytes("RGBA", image.size, image.tobytes())
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError,
            Image.DecompressionBombWarning) as exc:
        raise ModelError("Invalid or unsafe reference image") from exc
    ref_id = uuid.uuid4().hex
    directory = reference_directory(settings, ref_id)
    directory.mkdir(parents=True, exist_ok=False)
    image.save(directory / "image.png", format="PNG")
    manifest = {
        "id": ref_id, "uploaded_at": utc_now(), "filename": upload.filename,
        "source": upload.source.strip(), "license": upload.license.strip(),
        "rights_confirmed_by_operator": True,
        "original_sha256": hashlib.sha256(data).hexdigest(),
        "image_sha256": digest_file(directory / "image.png"), "size": list(image.size),
        "usage": "inference conditioning only; not added to a training dataset",
        "notice": "Operator assertion, not an automated rights verification",
    }
    write_json(directory / "manifest.json", manifest)
    return manifest


def checked_reference(settings, reference_id: str) -> dict:
    directory = reference_directory(settings, reference_id)
    try:
        manifest = read_json(directory / "manifest.json")
    except (OSError, ValueError) as exc:
        raise ModelError("Reference not found or invalid") from exc
    image_path = directory / "image.png"
    if (manifest.get("id") != reference_id or not manifest.get("rights_confirmed_by_operator")
            or not image_path.is_file() or digest_file(image_path) != manifest.get("image_sha256")):
        raise ModelError("Reference file missing or changed")
    return manifest


def list_references(settings) -> list[dict]:
    if not settings.references_dir.is_dir():
        return []
    items = []
    for path in sorted(settings.references_dir.glob("*/manifest.json"), key=lambda p: p.stat().st_mtime, reverse=True)[:100]:
        try:
            item = read_json(path)
            if re.fullmatch(r"[0-9a-f]{32}", item.get("id", "")):
                items.append(item)
        except (OSError, ValueError):
            continue
    return items


def load_reference_image(settings, reference_id: str, *, resolution: int, fit: str,
                         background: str, mode: str, role: str, strength: float) -> tuple[Image.Image, dict]:
    """Load only a checked library id. Never accept arbitrary paths or URLs."""
    manifest = checked_reference(settings, reference_id)
    with Image.open(reference_directory(settings, reference_id) / "image.png") as opened:
        rgba = opened.convert("RGBA")
    background_rgb = BACKGROUND_RGB[background]
    image = Image.new("RGB", rgba.size, background_rgb)
    image.paste(rgba, mask=rgba.getchannel("A"))
    size = (resolution, resolution)
    if fit == "crop":
        image = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
    elif fit == "pad":
        image = ImageOps.pad(image, size, method=Image.Resampling.LANCZOS, color=background_rgb)
    else:
        raise ModelError("Reference fit must be pad or crop")
    return image, {**manifest, "fit": fit, "normalized_size": list(size),
                   "mode": mode, "role": role, "strength": strength}


def load_reference(settings, spec) -> tuple[Image.Image, dict]:
    """V1.1-compatible primary reference (style, or the img2img canvas)."""
    is_content = spec.reference_mode == "img2img"
    return load_reference_image(
        settings, spec.reference_id, resolution=spec.resolution, fit=spec.reference_fit,
        background=spec.background, mode=spec.reference_mode,
        role="content" if is_content else "style",
        strength=spec.denoise_strength if is_content else spec.reference_scale)


def load_content_reference(settings, spec) -> tuple[Image.Image, dict]:
    return load_reference_image(
        settings, spec.content_reference_id, resolution=spec.resolution,
        fit=spec.content_reference_fit, background=spec.background,
        mode=spec.reference_mode, role="content", strength=spec.denoise_strength)
