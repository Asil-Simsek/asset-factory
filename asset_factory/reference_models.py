"""Explicit online preparation; all generation loads are local-only."""
from __future__ import annotations

import os
import shutil
from pathlib import Path
from urllib.request import urlopen

from .common import digest_file, digest_json, inside, read_json, utc_now, write_json
from .locking import WorkerLock
from .model_registry import ModelError

REPO = "h94/IP-Adapter"
ENCODER_REPO = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K"
WEIGHT_NAME = "ip-adapter-plus_sdxl_vit-h.safetensors"
MANIFEST = "factory-reference-model.json"
WEIGHT_FILES = ["README.md", "models/image_encoder/config.json", "models/image_encoder/model.safetensors",
                "sdxl_models/" + WEIGHT_NAME]
LICENSE_URLS = {
    "IP_ADAPTER_LICENSE.txt": "https://raw.githubusercontent.com/tencent-ailab/IP-Adapter/main/LICENSE",
    "OPENCLIP_LICENSE.txt": "https://raw.githubusercontent.com/mlfoundations/open_clip/main/LICENSE",
}
AUX_FILES = ["licenses/" + name for name in LICENSE_URLS] + ["licenses/ENCODER_MODEL_CARD.md"]


def verify_reference_model(directory: Path) -> dict:
    try:
        item = read_json(directory / MANIFEST)
    except (OSError, ValueError) as exc:
        raise ModelError("Style reference model missing. Run: python -m asset_factory prepare-reference-model --accept-model-license") from exc
    if item.get("repo_id") != REPO or not item.get("license_accepted_at"):
        raise ModelError("Reference model identity or acceptance missing")
    hashes = item.get("files_sha256", {})
    if set(hashes) != set(WEIGHT_FILES + AUX_FILES):
        raise ModelError("Reference model manifest has unexpected files")
    for name, expected in hashes.items():
        path = inside(directory, name)
        if not path.is_file() or digest_file(path) != expected:
            raise ModelError(f"Reference model file missing or changed: {name}")
    if digest_json(hashes) != item.get("model_hash"):
        raise ModelError("Reference model manifest hash mismatch")
    return item


def prepare_reference_model(directory: Path, accept_license: bool, revision: str = "main") -> dict:
    if not accept_license:
        raise ModelError("Read IP-Adapter / OpenCLIP licenses and model cards, then pass --accept-model-license")
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    directory = directory.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    with WorkerLock(directory / ".prepare.lock"):
        if (directory / MANIFEST).is_file():
            return verify_reference_model(directory)
        from huggingface_hub import HfApi, hf_hub_download, snapshot_download
        api = HfApi()
        info = api.model_info(REPO, revision=revision, token=False)
        encoder_info = api.model_info(ENCODER_REPO, token=False)
        if not info.sha or not encoder_info.sha:
            raise ModelError("Could not resolve immutable reference-model revisions")
        if str((info.card_data or {}).get("license", "")) != "apache-2.0":
            raise ModelError("IP-Adapter license metadata changed; review before proceeding")
        if str((encoder_info.card_data or {}).get("license", "")) != "mit":
            raise ModelError("Image encoder license metadata changed; review before proceeding")
        if set(WEIGHT_FILES) - {file.rfilename for file in info.siblings}:
            raise ModelError("Reference repository lacks required safetensors files")
        print(f"Downloading reference adapter and image encoder: {REPO}@{info.sha} (~3.4 GB)", flush=True)
        snapshot_download(REPO, revision=info.sha, local_dir=directory,
                          allow_patterns=WEIGHT_FILES, token=False, max_workers=2)
        licenses = directory / "licenses"
        licenses.mkdir(exist_ok=True)
        for name, url in LICENSE_URLS.items():
            with urlopen(url, timeout=60) as response:
                content = response.read(100_000)
            if len(content) < 500 or b"<html" in content.lower():
                raise ModelError("Could not download a valid license text")
            (licenses / name).write_bytes(content)
        card = hf_hub_download(ENCODER_REPO, filename="README.md", revision=encoder_info.sha, token=False)
        shutil.copy2(card, licenses / "ENCODER_MODEL_CARD.md")
        hashes = {name: digest_file(directory / name) for name in WEIGHT_FILES + AUX_FILES}
        item = {"schema_version": 1, "repo_id": REPO, "revision": info.sha,
                "encoder_upstream_repo": ENCODER_REPO, "encoder_upstream_revision": encoder_info.sha,
                "license": "Apache-2.0 (adapter); MIT (upstream OpenCLIP)",
                "license_accepted_at": utc_now(), "license_sources": LICENSE_URLS,
                "files_sha256": hashes, "model_hash": digest_json(hashes),
                "notice": "Model cards include deployment/testing cautions. Licenses are not an output IP warranty."}
        write_json(directory / MANIFEST, item)
        return item
