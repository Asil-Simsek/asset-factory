from __future__ import annotations

import argparse
import importlib.metadata
import json
import logging
import platform
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from .config import Settings


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Local SDXL Asset Factory V1.3")
    commands = root.add_subparsers(dest="command", required=True)
    server = commands.add_parser("serve", help="Start localhost UI and one durable queue worker")
    server.add_argument("--backend", choices=["sdxl", "demo"], default="sdxl")
    server.add_argument("--offload", choices=["model", "sequential", "none"], default="model")
    server.add_argument("--port", type=int, default=7860)
    server.add_argument("--data-dir", type=Path, default=Path("data"))
    server.add_argument("--model-dir", type=Path, default=Path("models/sdxl-base-1.0"))
    prepare = commands.add_parser("prepare-model", help="ONLINE setup: download model, license and SHA-256 manifest")
    prepare.add_argument("--model-dir", type=Path, default=Path("models/sdxl-base-1.0"))
    prepare.add_argument("--revision", default="main", help="Resolved to and recorded as an immutable commit")
    prepare.add_argument("--accept-model-license", action="store_true")
    verify = commands.add_parser("verify-model", help="Offline hash verification")
    verify.add_argument("--model-dir", type=Path, default=Path("models/sdxl-base-1.0"))
    reference = commands.add_parser("prepare-reference-model", help="ONLINE: optional IP-Adapter and image encoder (~3.4 GB)")
    reference.add_argument("--reference-model-dir", type=Path, default=Path("models/ip-adapter-sdxl"))
    reference.add_argument("--revision", default="main")
    reference.add_argument("--accept-model-license", action="store_true")
    reference_check = commands.add_parser("verify-reference-model", help="Offline reference-model hash verification")
    reference_check.add_argument("--reference-model-dir", type=Path, default=Path("models/ip-adapter-sdxl"))
    commands.add_parser("doctor", help="Show Python, dependencies and actual CUDA availability")
    submit = commands.add_parser("submit", help="Send a local JSON asset brief to the running API")
    submit.add_argument("--file", type=Path, required=True)
    submit.add_argument("--port", type=int, default=7860)
    lora = commands.add_parser("register-lora", help="Register one existing SDXL LoRA; does not train it")
    lora.add_argument("--id", required=True)
    lora.add_argument("--file", type=Path, required=True)
    lora.add_argument("--license-file", type=Path, required=True)
    lora.add_argument("--dataset-manifest", type=Path, required=True)
    lora.add_argument("--license-label", required=True)
    lora.add_argument("--rights-confirmed", action="store_true")
    lora.add_argument("--data-dir", type=Path, default=Path("data"))
    lora.add_argument("--model-dir", type=Path, default=Path("models/sdxl-base-1.0"))
    for name, help_text in (
        ("train-init", "Create an empty licensed-dataset workspace; no training data downloaded"),
        ("train-check", "Prepare/check the reviewed local dataset and CUDA environment"),
        ("train-style", "Run real local UNet LoRA training; stop the generation server first"),
        ("validate-style", "Generate paired base/LoRA images for human visual evaluation"),
        ("activate-style", "Register reviewed LoRA and lock production to its style"),
    ):
        cmd = commands.add_parser(name, help=help_text)
        cmd.add_argument("--workspace", type=Path, default=Path("training/outlined_casual_v1"))
        cmd.add_argument("--data-dir", type=Path, default=Path("data"))
        cmd.add_argument("--model-dir", type=Path, default=Path("models/sdxl-base-1.0"))
        if name in {"train-check", "train-style"}:
            cmd.add_argument("--smoke", action="store_true", help="Two optimizer steps; NEVER a production LoRA")
        if name == "train-style":
            cmd.add_argument("--resume", help="Run directory name, not a weights file")
        if name in {"validate-style", "activate-style"}:
            cmd.add_argument("--run-id", help="Default: newest completed non-smoke run")
        if name == "validate-style":
            cmd.add_argument("--checkpoint", help="Checkpoint directory name within the run")
            cmd.add_argument("--scale", type=float, default=1.0)
            cmd.add_argument("--offload", choices=["model", "sequential", "none"], default="model")
        if name == "activate-style":
            cmd.add_argument("--id", default="outlined_casual_v1")
            cmd.add_argument("--reviewer", required=True)
            cmd.add_argument("--style-reviewed", action="store_true")
            cmd.add_argument("--rights-confirmed", action="store_true")
    return root


def doctor() -> dict:
    result = {"python": platform.python_version(), "platform": platform.platform(), "packages": {}}
    for name in ("fastapi", "Pillow", "numpy", "scipy", "torch", "diffusers", "transformers", "accelerate", "peft", "huggingface-hub"):
        try:
            result["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["packages"][name] = "NOT INSTALLED"
    try:
        import torch
        result["cuda_available"] = torch.cuda.is_available()
        result["cuda_runtime"] = torch.version.cuda
        if result["cuda_available"]:
            result["gpu"] = torch.cuda.get_device_name(0)
            result["vram_gib"] = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2)
    except ImportError:
        result["cuda_available"] = False
    return result


def main() -> int:
    args = parser().parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    try:
        if args.command == "doctor":
            print(json.dumps(doctor(), indent=2))
        elif args.command == "prepare-model":
            from .model_registry import prepare_model
            manifest = prepare_model(args.model_dir, args.accept_model_license, args.revision)
            print(json.dumps({"model_hash": manifest["model_hash"], "revision": manifest["revision"], "status": "ready"}, indent=2))
        elif args.command == "verify-model":
            from .model_registry import verify_model
            print(json.dumps(verify_model(args.model_dir), indent=2))
        elif args.command == "prepare-reference-model":
            from .reference_models import prepare_reference_model
            item = prepare_reference_model(args.reference_model_dir, args.accept_model_license, args.revision)
            print(json.dumps({"status": "ready", "model_hash": item["model_hash"], "revision": item["revision"]}, indent=2))
        elif args.command == "verify-reference-model":
            from .reference_models import verify_reference_model
            print(json.dumps(verify_reference_model(args.reference_model_dir), indent=2))
        elif args.command == "serve":
            from .common import offline_environment
            offline_environment()
            import uvicorn
            from .api import create_app
            settings = Settings(data_dir=args.data_dir, model_dir=args.model_dir,
                                backend=args.backend, offload=args.offload, port=args.port)
            app = create_app(settings)
            print(f"Open http://127.0.0.1:{args.port} | backend={args.backend}", flush=True)
            uvicorn.run(app, host="127.0.0.1", port=args.port, workers=1)
        elif args.command == "register-lora":
            from .model_registry import register_lora
            settings = Settings(data_dir=args.data_dir, model_dir=args.model_dir)
            settings.prepare()
            register_lora(settings, args.id, args.file, args.license_file, args.dataset_manifest,
                          args.license_label, args.rights_confirmed)
            print(f"Registered: {args.id}")
        elif args.command in {"train-init", "train-check", "train-style", "validate-style", "activate-style"}:
            from .common import offline_environment, read_json
            from .training.dataset import initialize, scan, prepare_dataset, verify_dataset, check_requirements
            offline_environment()
            settings = Settings(data_dir=args.data_dir, model_dir=args.model_dir, offload=getattr(args, "offload", "model"))
            settings.prepare()
            workspace = args.workspace.resolve()
            if args.command == "train-init":
                result = initialize(workspace)
            elif args.command == "train-check":
                from .training.trainer import environment_check
                from .model_registry import verify_model
                from .locking import WorkerLock
                with WorkerLock(settings.data_dir / ".worker.lock"), WorkerLock(workspace / ".training.lock"):
                    scan(workspace)
                    prepared = prepare_dataset(workspace)
                    check_requirements(verify_dataset(Path(prepared["dataset_dir"])), smoke=args.smoke)
                    env = environment_check()
                    base = verify_model(settings.model_dir)
                    result = {"status": "ready_for_smoke" if args.smoke else "ready_for_training", **prepared,
                              "environment": env, "base_model_hash": base["model_hash"],
                              "notice": "VRAM fit is determined by the actual smoke run, not this precheck."}
            elif args.command == "train-style":
                from .training.trainer import train
                result = train(workspace, settings, smoke=args.smoke, resume=args.resume)
            elif args.command == "validate-style":
                from .training.evaluate import validate
                result = validate(workspace, settings, args.run_id, args.checkpoint, scale=args.scale)
            else:
                from .training.evaluate import activate
                result = activate(workspace, settings, lora_id=args.id, run_id=args.run_id, reviewer=args.reviewer,
                                  style_reviewed=args.style_reviewed, rights_confirmed=args.rights_confirmed)
            print(json.dumps(result, indent=2, ensure_ascii=False))
        elif args.command == "submit":
            from .schema import AssetSpec
            spec = AssetSpec.model_validate_json(args.file.read_text(encoding="utf-8"))
            base = f"http://127.0.0.1:{args.port}"
            with urlopen(f"{base}/api/session", timeout=10) as response:
                token = json.load(response)["token"]
            request = Request(f"{base}/api/jobs", data=spec.model_dump_json().encode(),
                              headers={"Content-Type": "application/json", "X-Factory-Token": token}, method="POST")
            with urlopen(request, timeout=30) as response:
                print(response.read().decode())
        return 0
    except HTTPError as exc:
        print(f"API error {exc.code}: {exc.read().decode()}", file=sys.stderr)
        return 1
    except (ValueError, RuntimeError, OSError, URLError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
