from __future__ import annotations

import io
import json
import re
import shutil
import uuid
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image, ImageOps
from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..common import digest_file, digest_json, inside, read_json, utc_now, write_json
from ..locking import WorkerLock
from ..schema import check_subject
from . import STYLE_ID, TRIGGER

FORMATS = {".png", ".jpg", ".jpeg", ".webp"}
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 25_000_000
MIN_SIDE = 256


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    resolution: Literal[512, 768, 1024] = 768
    rank: Literal[4, 8, 16, 32] = 16
    steps: int = Field(default=1000, ge=2, le=20000)
    accumulation_steps: int = Field(default=4, ge=1, le=16)
    learning_rate: float = Field(default=0.0001, gt=0, le=0.001)
    warmup_steps: int = Field(default=50, ge=0, le=1000)
    checkpoint_every: int = Field(default=200, ge=1, le=2000)
    snr_gamma: float = Field(default=5.0, gt=0, le=20)
    seed: int = Field(default=73129, ge=0, le=2**32-1)
    validation_seeds: list[int] = Field(default_factory=lambda: [101, 202], min_length=1, max_length=4)
    validation_prompts: list[str] = Field(default_factory=lambda: [
        "one large golden key with a round handle, isolated on white background",
        "one round red potion bottle with a cork, isolated on white background",
        "one chunky blue crystal cluster, isolated on white background",
        "one small wooden shield with a sun emblem, isolated on white background",
        "one orange mining helmet with a lamp, isolated on white background",
        "one green watering can with a short spout, isolated on white background",
    ], min_length=1, max_length=12)

    @model_validator(mode="after")
    def check(self):
        self.validation_prompts = [check_subject(p) for p in self.validation_prompts]
        if any(not 0 <= s < 2**32 for s in self.validation_seeds):
            raise ValueError("Validation seeds must be unsigned 32-bit integers")
        return self


class ItemReview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    caption: str = Field(default="", max_length=480)
    category: str = Field(default="", max_length=60)
    group_id: str = Field(default="", max_length=80)
    split: Literal["train", "validation", "exclude"] = "exclude"
    source: str = Field(default="", max_length=1500)
    license: str = Field(default="", max_length=500)
    evidence: str = Field(default="", max_length=2000)
    rights_to_train: bool = False
    rights_to_commercial: bool = False
    rights_to_distribute_lora: bool = False
    style_approved: bool = False

    @model_validator(mode="after")
    def required_for_selected(self):
        if self.split != "exclude":
            self.caption = check_subject(self.caption)
            for name in ("category", "group_id", "source", "license", "evidence"):
                value = getattr(self, name).strip()
                if not value:
                    raise ValueError(f"Selected images require {name}")
                setattr(self, name, value)
            if not (self.rights_to_train and self.rights_to_commercial
                    and self.rights_to_distribute_lora and self.style_approved):
                raise ValueError("Selected images require all three rights confirmations and style approval")
            if len(self.caption.split()) > 65:
                raise ValueError("Keep the subject caption concise; token limits are checked before training")
        return self


def workspace_for(settings) -> Path:
    return settings.data_dir.resolve().parent / "training" / STYLE_ID


def initialize(workspace: Path) -> dict:
    workspace = workspace.resolve()
    workspace.mkdir(parents=True, exist_ok=True)
    for name in ("inbox", "runs"):
        (workspace / name).mkdir(exist_ok=True)
    with WorkerLock(workspace / ".dataset.lock"):
        if not (workspace / "train_config.json").exists():
            write_json(workspace / "train_config.json", TrainConfig().model_dump())
        if not (workspace / "reviews.json").exists():
            write_json(workspace / "reviews.json", {"schema_version": 1, "items": {}})
    return {"workspace": str(workspace), "config": load_config(workspace).model_dump(), "trigger": TRIGGER}


def load_config(workspace: Path) -> TrainConfig:
    return TrainConfig.model_validate(read_json(workspace / "train_config.json"))


def decode(data: bytes) -> Image.Image:
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Image size must be between 1 byte and 8 MiB")
    with Image.open(io.BytesIO(data)) as opened:
        if opened.format not in {"PNG", "JPEG", "WEBP"} or getattr(opened, "n_frames", 1) != 1:
            raise ValueError("Only single-frame PNG, JPEG or WebP images are supported")
        if opened.width * opened.height > MAX_PIXELS or min(opened.size) < MIN_SIDE:
            raise ValueError("Image must be at least 256 px on each side and at most 25 megapixels")
        image = ImageOps.exif_transpose(opened).convert("RGBA")
        image.load()
    white = Image.new("RGBA", image.size, (255, 255, 255, 255))
    white.alpha_composite(image)
    return white.convert("RGB")


def canonical_image(path: Path, resolution: int) -> Image.Image:
    image = decode(path.read_bytes())
    fitted = ImageOps.contain(image, (resolution, resolution), Image.Resampling.LANCZOS)
    result = Image.new("RGB", (resolution, resolution), "white")
    result.paste(fitted, ((resolution-fitted.width)//2, (resolution-fitted.height)//2))
    return result


def import_image(workspace: Path, filename: str, data: bytes) -> dict:
    initialize(workspace)
    image = decode(data)
    item_id = uuid.uuid4().hex
    path = workspace / "inbox" / f"{item_id}.png"
    with WorkerLock(workspace / ".dataset.lock"):
        # Store normalized pixels only. Original byte hash/name are retained separately.
        image.save(path, format="PNG")
        import hashlib
        record_path = workspace / "imports.json"
        imported = read_json(record_path) if record_path.exists() else {}
        imported[path.name] = {"name": filename[:200], "original_sha256": hashlib.sha256(data).hexdigest()}
        write_json(record_path, imported)
    return {"file": path.name}


def scan(workspace: Path) -> dict:
    initialize(workspace)
    errors = []
    with WorkerLock(workspace / ".dataset.lock"):
        records = read_json(workspace / "reviews.json")
        old = records["items"]
        imports = read_json(workspace / "imports.json") if (workspace / "imports.json").exists() else {}
        present = {}
        for path in sorted((workspace / "inbox").iterdir()):
            if not path.is_file() or path.suffix.lower() not in FORMATS:
                continue
            if path.is_symlink() or not path.resolve().is_relative_to((workspace / "inbox").resolve()):
                errors.append(f"Skipped symlink: {path.name}")
                continue
            try:
                if path.stat().st_size > MAX_BYTES:
                    raise ValueError("File exceeds 8 MiB")
                data = path.read_bytes()
                image = decode(data)
                sha = digest_file(path)
                item_id = digest_json(path.name)[:32]
                previous = old.get(item_id, {})
                review = previous.get("review", ItemReview().model_dump()) if previous.get("sha256") == sha else ItemReview().model_dump()
                # Changed pixels invalidate every previous approval.
                present[item_id] = {
                    "id": item_id, "file": path.name, "name": imports.get(path.name, {}).get("name", path.name),
                    "sha256": sha, "size": list(image.size), "review": review,
                    "original_sha256": imports.get(path.name, {}).get("original_sha256", sha),
                }
            except (ValueError, OSError, Image.DecompressionBombError) as exc:
                errors.append(f"{path.name}: {exc}")
        write_json(workspace / "reviews.json", {"schema_version": 1, "items": present})
    return {"items": list(present.values()), "errors": errors, "trigger": TRIGGER,
            "config": load_config(workspace).model_dump(), "workspace": str(workspace)}


def update_review(workspace: Path, item_id: str, review: ItemReview) -> dict:
    if not re.fullmatch(r"[0-9a-f]{32}", item_id):
        raise ValueError("Invalid dataset image id")
    with WorkerLock(workspace / ".dataset.lock"):
        records = read_json(workspace / "reviews.json")
        item = records["items"].get(item_id)
        if not item:
            raise ValueError("Image is no longer in this workspace; scan again")
        path = inside(workspace / "inbox", item["file"])
        if digest_file(path) != item["sha256"]:
            raise ValueError("Image changed; scan and review it again")
        item["review"] = review.model_dump()
        item["reviewed_at"] = utc_now()
        write_json(workspace / "reviews.json", records)
        return item


def image_path(workspace: Path, item_id: str) -> Path:
    if not re.fullmatch(r"[0-9a-f]{32}", item_id):
        raise ValueError("Invalid image id")
    item = read_json(workspace / "reviews.json")["items"].get(item_id)
    if not item:
        raise ValueError("Image not found")
    path = inside(workspace / "inbox", item["file"])
    if digest_file(path) != item["sha256"]:
        raise ValueError("Image changed; scan again")
    return path


def check_requirements(manifest: dict, *, smoke: bool = False) -> None:
    train = [x for x in manifest["items"] if x["split"] == "train"]
    val = [x for x in manifest["items"] if x["split"] == "validation"]
    needed = (4, 1) if smoke else (24, 4)
    if len(train) < needed[0] or len(val) < needed[1]:
        raise ValueError(f"Need at least {needed[0]} reviewed training images and {needed[1]} held-out images. "
                         f"Found {len(train)} + {len(val)}. These are workflow gates, not a guarantee of learning quality.")
    if not smoke and len({x["category"].casefold() for x in train}) < 4:
        raise ValueError("Use at least four object categories for the style pilot, not only chest variants")


def prepare_dataset(workspace: Path) -> dict:
    initialize(workspace)
    with WorkerLock(workspace / ".dataset.lock"):
        config = load_config(workspace)
        records = read_json(workspace / "reviews.json")["items"]
        candidates, groups, pixels = [], {}, {}
        for item in records.values():
            review = ItemReview.model_validate(item["review"])
            if review.split == "exclude":
                continue
            path = inside(workspace / "inbox", item["file"])
            if not path.is_file() or digest_file(path) != item["sha256"]:
                raise ValueError(f"Reviewed file changed or disappeared: {item['name']}")
            group = review.group_id.casefold()
            if group in groups and groups[group] != review.split:
                raise ValueError(f"Related variants in group '{group}' cannot cross training/validation splits")
            groups[group] = review.split
            image = canonical_image(path, config.resolution)
            import hashlib
            pixel_hash = hashlib.sha256(image.tobytes()).hexdigest()
            if pixel_hash in pixels:
                raise ValueError(f"Duplicate image pixels: {item['name']} and {pixels[pixel_hash]}")
            pixels[pixel_hash] = item["name"]
            caption = review.caption
            if caption.casefold().startswith(TRIGGER + ","):
                caption = caption[len(TRIGGER)+1:].strip()
            candidates.append((item, review, image, f"{TRIGGER}, {caption}"))
        if not candidates:
            raise ValueError("No accepted training images. Import and review your licensed dataset first.")
        manifest_items = []
        staging = workspace / (".prepared-" + uuid.uuid4().hex)
        staging.mkdir()
        try:
            for item, review, image, caption in candidates:
                name = f"images/{item['id']}.png"
                out = staging / name
                out.parent.mkdir(exist_ok=True)
                image.save(out, format="PNG")
                manifest_items.append({
                    **review.model_dump(), "id": item["id"], "file": name, "caption": caption,
                    "sha256": digest_file(out), "input_sha256": item["sha256"],
                    "original_sha256": item["original_sha256"], "original_name": item["name"],
                    "original_size": item["size"],
                })
            identity = {"dataset_id": STYLE_ID, "trigger": TRIGGER, "resolution": config.resolution,
                        "preprocessing": "rgb-white-alpha-composite-aspect-pad-v1", "items": manifest_items}
            manifest = {**identity, "dataset_hash": digest_json(identity), "prepared_at": utc_now(),
                        "notice": "Operator assertions, not automatic legal clearance or automatic style classification."}
            write_json(staging / "dataset.json", manifest)
            destination = workspace / "datasets" / manifest["dataset_hash"]
            destination.parent.mkdir(exist_ok=True)
            if destination.exists():
                verify_dataset(destination)
                shutil.rmtree(staging)
            else:
                staging.rename(destination)
            write_json(workspace / "prepared.json", {"dataset_hash": manifest["dataset_hash"]})
            return {"dataset_dir": str(destination), "dataset_hash": manifest["dataset_hash"],
                    "train": sum(x["split"] == "train" for x in manifest_items),
                    "validation": sum(x["split"] == "validation" for x in manifest_items)}
        finally:
            if staging.exists():
                shutil.rmtree(staging)


def verify_dataset(directory: Path) -> dict:
    manifest = read_json(directory / "dataset.json")
    identity = {k: manifest[k] for k in ("dataset_id", "trigger", "resolution", "preprocessing", "items")}
    if digest_json(identity) != manifest.get("dataset_hash"):
        raise ValueError("Dataset manifest hash mismatch")
    if manifest["trigger"] != TRIGGER:
        raise ValueError("Unexpected training trigger")
    for item in manifest["items"]:
        if item.get("split") not in {"train", "validation"}:
            raise ValueError("Unexpected training split")
        review_data = {k: item[k] for k in ItemReview.model_fields}
        if not review_data["caption"].startswith(TRIGGER + ", "):
            raise ValueError("Missing style trigger in prepared caption")
        review_data["caption"] = review_data["caption"][len(TRIGGER)+2:]
        ItemReview.model_validate(review_data)
        if digest_file(inside(directory, item["file"])) != item["sha256"]:
            raise ValueError("Prepared dataset pixels changed")
    return manifest
