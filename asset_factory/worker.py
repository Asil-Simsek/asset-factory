from __future__ import annotations

import logging
import os
import shutil
import threading
import time
from pathlib import Path

from PIL import Image

from . import __version__
from .backends import DemoBackend, SDXLBackend
from .common import digest_file, inside, read_json, utc_now, write_json
from .imaging import find_duplicate, fingerprint, normalized_master, recolor, remove_flat_background, resize_alpha, technical_qa, opaque_art_qa
from .locking import WorkerLock
from .model_registry import ModelError
from .schema import AssetSpec, TEMPLATE_VERSION, prompt_for
from .store import Store
from .reference_models import AUX_FILES

LOG = logging.getLogger(__name__)


class StopRequested(Exception):
    pass


def save_png(image: Image.Image, path: Path) -> None:
    temporary = path.with_suffix(".tmp")
    image.save(temporary, format="PNG")
    os.replace(temporary, path)


def verified_artifact(settings, result: dict, name: str) -> Path:
    item = result["artifacts"][name]
    path = inside(settings.jobs_dir, item["path"])
    if not path.is_file() or digest_file(path) != item["sha256"]:
        raise ModelError(f"Stored artifact is missing or changed: {name}")
    return path


class Worker:
    def __init__(self, settings, store: Store, backend=None):
        self.settings = settings
        self.store = store
        self.backend = backend or (DemoBackend() if settings.backend == "demo" else SDXLBackend(settings))
        self.stop = threading.Event()
        self.state = "starting"
        self.last_error = None
        self.current_job = None

    def process(self, job: dict) -> dict:
        spec = AssetSpec.model_validate(job["spec"])
        from .production_style import require_effective_spec, load_policy
        require_effective_spec(self.settings, spec)
        start = time.perf_counter()
        relative = f"{job['id']}/attempt_{job['attempts']}"
        directory = inside(self.settings.jobs_dir, relative)
        directory.mkdir(parents=True, exist_ok=True)
        license_copies = []

        def progress(value: int) -> None:
            if self.stop.is_set():
                raise StopRequested("Worker shutdown requested")
            self.store.progress(job["id"], value)

        progress(1)
        if spec.renderer == "recolor":
            source = self.store.get(spec.source_job_id)
            if source is None or source["status"] != "approved":
                raise ModelError("Recolor source is no longer approved")
            if source["spec"].get("output_kind", "transparent_prop") != "transparent_prop":
                raise ModelError("Recolor source must be a transparent prop, not background art")
            policy = load_policy(self.settings)
            if policy and (source["spec"].get("style") != policy["style"]
                           or not source.get("review", {}).get("style_checked")):
                raise ModelError("Recolor source must pass the active style approval")
            path = verified_artifact(self.settings, source["result"], "master.png")
            with Image.open(path) as opened:
                rgba = recolor(opened, spec.target_color)
            raw = rgba.copy()
            key_info = None
            provenance = dict(source["result"]["provenance"])
            provenance["transformations"] = [*provenance.get("transformations", []), {
                "operation": "whole-prop-luminance-tint-v1", "source_job_id": source["id"],
                "source_sha256": digest_file(path), "target_color": spec.target_color,
            }]
            for name in source["result"]["artifacts"]:
                if name.startswith("licenses/"):
                    license_copies.append((verified_artifact(self.settings, source["result"], name), name))
        else:
            raw, provenance = self.backend.generate(spec, progress)
            if raw.size != (spec.resolution, spec.resolution):
                raise ModelError("Generator returned an unexpected image size")
            if spec.output_kind == "transparent_prop":
                rgba, key_info = remove_flat_background(raw, spec.key_tolerance, spec.key_feather, spec.background)
            else:
                rgba, key_info = raw.convert("RGBA"), None
            if provenance.get("reference_model"):
                for relative_license in AUX_FILES:
                    source_path = self.settings.reference_model_dir / relative_license
                    if digest_file(source_path) != provenance["reference_model"]["files_sha256"][relative_license]:
                        raise ModelError("Reference-model license/card changed after load")
                    license_copies.append((source_path, relative_license))
                card = self.settings.reference_model_dir / "README.md"
                if digest_file(card) != provenance["reference_model"]["files_sha256"]["README.md"]:
                    raise ModelError("Reference-model card changed after load")
                license_copies.append((card, "licenses/IP_ADAPTER_MODEL_CARD.md"))
            if provenance.get("base_model"):
                expected = provenance["base_model"]["files_sha256"]["LICENSE.md"]
                if digest_file(self.settings.model_dir / "LICENSE.md") != expected:
                    raise ModelError("Base model license changed after model load")
                license_copies.append((self.settings.model_dir / "LICENSE.md", "licenses/base_model_LICENSE.md"))
            if provenance.get("lora"):
                lora = provenance["lora"]
                license_copies += [
                    (inside(self.settings.data_dir, lora["license_file"]), "licenses/lora_LICENSE.txt"),
                    (inside(self.settings.data_dir, lora["dataset_file"]), "licenses/dataset_manifest.json"),
                ]
        progress(90)
        if spec.output_kind == "transparent_prop":
            qa = technical_qa(rgba, key_info)
            master = normalized_master(rgba, size=512)
        else:
            qa = opaque_art_qa(rgba)
            master = resize_alpha(rgba, 512)
        signature = fingerprint(master)
        duplicate = find_duplicate(signature, self.store.recent_fingerprints(spec.game_id, job["id"]))
        if duplicate:
            qa["issues"].append("possible_duplicate_within_this_game")
            qa["passed"] = False
            qa["duplicate_job_id"] = duplicate
        images = {"raw.png": raw, "rgba.png": rgba, "master.png": master}
        images.update({f"{size}.png": resize_alpha(master, size) for size in (64, 128, 256, 512)})
        artifacts = {}
        for name, image in images.items():
            path = directory / name
            save_png(image, path)
            # Reopen to detect truncated / malformed outputs before committing.
            with Image.open(path) as check:
                check.verify()
            artifacts[name] = {"path": f"{relative}/{name}", "sha256": digest_file(path)}
        for source, name in license_copies:
            target = directory / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            artifacts[name] = {"path": f"{relative}/{name}", "sha256": digest_file(target)}
        positive, negative = prompt_for(spec) if spec.renderer == "sdxl" else (None, None)
        result = {
            "schema_version": 3, "factory_version": __version__, "job_id": job["id"],
            "attempt": job["attempts"], "generated_at": utc_now(),
            "spec": spec.model_dump(), "prompt": positive, "negative_prompt": negative,
            "prompt_template_version": TEMPLATE_VERSION, "seed": spec.seed,
            "provenance": provenance, "keying": key_info, "qa": qa,
            "fingerprint": signature, "artifacts": artifacts,
            "engine_metadata": {"pivot_normalized": [0.5, 0.5], "sizes": [64, 128, 256, 512],
                                "master_size": [512, 512], "padding_fraction": .10 if spec.output_kind == "transparent_prop" else 0,
                                "output_kind": spec.output_kind,
                                "alpha": "straight" if spec.output_kind == "transparent_prop" else "opaque", "color_space": "sRGB"},
            "elapsed_seconds": round(time.perf_counter() - start, 3),
            "review": {"status": "not_reviewed", "authority": "SQLite review record; export attaches its snapshot"},
        }
        write_json(directory / "manifest.json", result)
        result["manifest_path"] = f"{relative}/manifest.json"
        result["manifest_sha256"] = digest_file(directory / "manifest.json")
        progress(99)
        return result

    def run_one(self) -> bool:
        job = self.store.claim()
        if job is None:
            return False
        self.current_job = job["id"]
        self.state = "running"
        try:
            result = self.process(job)
            self.store.complete(job["id"], result)
            self.last_error = None
        except StopRequested as exc:
            self.store.fail(job["id"], str(exc), self.settings.max_attempts)
        except ModelError as exc:
            self.last_error = str(exc)
            LOG.error("Job %s configuration error: %s", job["id"], exc)
            self.store.fail(job["id"], str(exc), self.settings.max_attempts, retryable=False)
            self.backend.reset()
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            LOG.exception("Job %s failed", job["id"])
            self.store.fail(job["id"], self.last_error, self.settings.max_attempts)
            self.backend.reset()
        finally:
            self.current_job = None
            self.state = "idle"
        return True

    def run(self) -> None:
        try:
            with WorkerLock(self.settings.data_dir / ".worker.lock"):
                recovered = self.store.recover(self.settings.max_attempts)
                LOG.info("Worker started; %d interrupted jobs recovered", recovered)
                self.state = "idle"
                while not self.stop.is_set():
                    if not self.run_one():
                        self.stop.wait(self.settings.poll_seconds)
                self.backend.reset()
                self.state = "stopped"
        except Exception as exc:
            self.last_error = f"{type(exc).__name__}: {exc}"
            self.state = "stopped"
            LOG.exception("Worker stopped")
