from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

from .common import digest_file, digest_json, inside, read_json, utc_now, write_json
from .locking import WorkerLock

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
MODEL_LICENSE = "CreativeML Open RAIL++-M"
MODEL_FILES = [
    "model_index.json", "LICENSE.md", "README.md",
    "scheduler/scheduler_config.json",
    "tokenizer/merges.txt", "tokenizer/vocab.json", "tokenizer/special_tokens_map.json", "tokenizer/tokenizer_config.json",
    "tokenizer_2/merges.txt", "tokenizer_2/vocab.json", "tokenizer_2/special_tokens_map.json", "tokenizer_2/tokenizer_config.json",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
]
MANIFEST_NAME = "factory-model.json"


class ModelError(RuntimeError):
    """Permanent configuration error; retrying inference cannot repair it."""


def verify_model(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        raise ModelError("Model is not prepared. Run: python -m asset_factory prepare-model --accept-model-license")
    manifest = read_json(path)
    if manifest.get("repo_id") != MODEL_ID or not manifest.get("license_accepted_at"):
        raise ModelError("Missing model identity / license acceptance")
    hashes = manifest.get("files_sha256", {})
    if set(hashes) != set(MODEL_FILES):
        raise ModelError("Model manifest does not contain the exact expected file list")
    for relative, expected in hashes.items():
        file = inside(directory, relative)
        if not file.is_file() or digest_file(file) != expected:
            raise ModelError(f"Model file missing or changed: {relative}")
    if digest_json(hashes) != manifest.get("model_hash"):
        raise ModelError("Model manifest aggregate hash mismatch")
    return manifest


def prepare_model(directory: Path, accept_license: bool, revision: str = "main") -> dict[str, Any]:
    """The ONLY online model operation; never called from generation or the UI."""
    if not accept_license:
        raise ModelError("Read the SDXL model license, then pass --accept-model-license explicitly")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with WorkerLock(directory / ".prepare.lock"):
        if (directory / MANIFEST_NAME).is_file():
            return verify_model(directory)
        try:
            from huggingface_hub import HfApi, snapshot_download
        except ImportError as exc:
            raise ModelError("Install requirements-ai.txt first") from exc
        info = HfApi().model_info(MODEL_ID, revision=revision, token=False)
        commit = info.sha
        if not commit:
            raise ModelError("Could not resolve an immutable model revision")
        available = {file.rfilename for file in info.siblings}
        missing = set(MODEL_FILES) - available
        if missing:
            raise ModelError(f"Model revision lacks required files: {sorted(missing)}")
        print(f"Downloading {MODEL_ID}@{commit} to {directory}", flush=True)
        snapshot_download(repo_id=MODEL_ID, revision=commit, local_dir=directory,
                          allow_patterns=MODEL_FILES, token=False, max_workers=2)
        hashes = {name: digest_file(directory / name) for name in MODEL_FILES}
        manifest = {
            "schema_version": 1, "repo_id": MODEL_ID, "revision": commit,
            "license": MODEL_LICENSE,
            "license_accepted_at": utc_now(),
            "license_source": f"https://huggingface.co/{MODEL_ID}/blob/{commit}/LICENSE.md",
            "files_sha256": hashes, "model_hash": digest_json(hashes),
            "variant": "fp16", "format": "safetensors",
            "notice": "Model license acceptance is not third-party IP clearance for outputs.",
        }
        write_json(directory / MANIFEST_NAME, manifest)
        return manifest


def register_lora(settings, lora_id: str, weights: Path, license_file: Path,
                  dataset_file: Path, license_label: str, rights_confirmed: bool) -> None:
    import re
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,63}", lora_id):
        raise ModelError("Invalid LoRA id")
    if not rights_confirmed:
        raise ModelError("Explicit --rights-confirmed is required")
    if weights.suffix != ".safetensors" or not weights.is_file():
        raise ModelError("LoRA must be a local .safetensors file")
    if not license_file.is_file() or not license_file.read_text(encoding="utf-8").strip():
        raise ModelError("A non-empty LoRA license file is required")
    dataset = read_json(dataset_file)
    if not dataset.get("dataset_id") or not dataset.get("items"):
        raise ModelError("Dataset manifest requires dataset_id and non-empty items")
    for item in dataset["items"]:
        if not item.get("source") or not item.get("license") or item.get("rights_to_train") is not True:
            raise ModelError("Every dataset item needs source, license and rights_to_train=true")
        if not re.fullmatch(r"[0-9a-fA-F]{64}", str(item.get("sha256", ""))):
            raise ModelError("Every dataset item needs its real SHA-256")
    base = verify_model(settings.model_dir)
    # Prevent changes while the worker holds this data directory.
    with WorkerLock(settings.data_dir / ".worker.lock"):
        registry = read_json(settings.models_registry) if settings.models_registry.is_file() else {}
        if lora_id in registry:
            raise ModelError("LoRA id already exists. Use a new versioned id.")
        destination = settings.data_dir.resolve() / "loras" / lora_id
        destination.mkdir(parents=True, exist_ok=True)
        for source, name in ((weights, "weights.safetensors"), (license_file, "LICENSE.txt"), (dataset_file, "dataset.json")):
            shutil.copy2(source, destination / name)
        registry[lora_id] = {
            "id": lora_id, "license": license_label, "registered_at": utc_now(),
            "base_model_hash": base["model_hash"],
            "weights": f"loras/{lora_id}/weights.safetensors",
            "license_file": f"loras/{lora_id}/LICENSE.txt",
            "dataset_file": f"loras/{lora_id}/dataset.json",
            "weights_sha256": digest_file(destination / "weights.safetensors"),
            "license_sha256": digest_file(destination / "LICENSE.txt"),
            "dataset_manifest_sha256": digest_file(destination / "dataset.json"),
            "rights_confirmed_by_operator": True,
            "notice": "Operator assertion, not automated legal validation. Base-model obligations still apply.",
        }
        write_json(settings.models_registry, registry)


def checked_lora(settings, lora_id: str, base_hash: str) -> dict[str, Any]:
    registry = read_json(settings.models_registry) if settings.models_registry.is_file() else {}
    item = registry.get(lora_id)
    if not item or item.get("base_model_hash") != base_hash:
        raise ModelError("LoRA not registered for this exact base model")
    for name, hash_name in (("weights", "weights_sha256"), ("license_file", "license_sha256"), ("dataset_file", "dataset_manifest_sha256")):
        path = inside(settings.data_dir, item[name])
        if not path.is_file() or digest_file(path) != item[hash_name]:
            raise ModelError(f"LoRA {name} changed since registration")
    return item
