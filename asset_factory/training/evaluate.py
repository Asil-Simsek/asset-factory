from __future__ import annotations

import html
from pathlib import Path

from ..common import digest_file, inside, offline_environment, read_json, utc_now, write_json
from ..locking import WorkerLock
from ..model_registry import checked_lora, register_lora, verify_model
from ..schema import AssetSpec, prompt_for
from . import STYLE_ID
from .cache import release_cuda, token_ids
from .dataset import TrainConfig
from .trainer import choose_run, environment_check, verify_checkpoint


def checkpoint_for(run_dir: Path, checkpoint: str | None = None) -> Path:
    name = checkpoint or read_json(run_dir / "latest.json")["checkpoint"]
    path = inside(run_dir, name)
    if path.parent != run_dir.resolve():
        raise ValueError("Checkpoint must belong directly to the chosen run")
    verify_checkpoint(path)
    return path


def validate(workspace: Path, settings, run_id=None, checkpoint=None, *, scale=1.0) -> dict:
    if not 0.1 <= scale <= 1.5:
        raise ValueError("Validation scale must be between 0.1 and 1.5")
    offline_environment()
    with WorkerLock(settings.data_dir / ".worker.lock"), WorkerLock(workspace / ".training.lock"):
        environment_check()
        import torch
        from diffusers import StableDiffusionXLPipeline
        from ..long_prompts import prepare_prompt_inputs
        run_dir = choose_run(workspace, run_id)
        info = read_json(run_dir / "run.json")
        if info["smoke"]:
            raise ValueError("Smoke weights are a hardware test, not a candidate style model")
        cp = checkpoint_for(run_dir, checkpoint)
        config = TrainConfig.model_validate(info["config"])
        base = verify_model(settings.model_dir)
        if base["model_hash"] != info["base_model_hash"]:
            raise ValueError("Validation must use the same base model as training")
        stamp = utc_now().replace(":", "").replace(".", "_")
        output_dir = run_dir / "validations" / (cp.name + "_" + stamp)
        output_dir.mkdir(parents=True)
        weights = cp / "pytorch_lora_weights.safetensors"
        specifications = []
        for index, subject in enumerate(config.validation_prompts):
            for seed in config.validation_seeds:
                # Exactly the same compact prompt builder will be used after activation.
                spec = AssetSpec(subject=subject, style=STYLE_ID, seed=seed, resolution=config.resolution
                                 if config.resolution != 512 else 768, steps=30, guidance=6.0,
                                 prompt_encoding="auto", output_kind="transparent_prop", theme="", palette="")
                specifications.append((index, seed, spec))
        pipe = None
        receipt = {"status": "running", "run_id": run_dir.name, "checkpoint": cp.name,
                   "weights_sha256": digest_file(weights), "lora_scale": scale, "pairs": [],
                   "created_at": utc_now(), "reviewed": False}
        write_json(output_dir / "validation.json", receipt)
        try:
            pipe = StableDiffusionXLPipeline.from_pretrained(
                str(settings.model_dir.resolve()), variant="fp16", torch_dtype=torch.float16,
                use_safetensors=True, local_files_only=True, add_watermarker=False)
            pipe.enable_vae_tiling()
            if settings.offload == "sequential":
                pipe.enable_sequential_cpu_offload()
            elif settings.offload == "none":
                pipe.to("cuda")
            else:
                pipe.enable_model_cpu_offload()
            pairs = []
            for phase in ("base", "lora"):
                if phase == "lora":
                    pipe.load_lora_weights(str(cp), weight_name=weights.name, local_files_only=True,
                                           use_safetensors=True, adapter_name="asset_style")
                    pipe.set_adapters(["asset_style"], adapter_weights=[scale])
                for index, seed, spec in specifications:
                    positive, negative = prompt_for(spec)
                    # Reject overly long validation prompts rather than using a different
                    # encoding algorithm from the concise training captions by accident.
                    token_ids(pipe.tokenizer, [positive, negative])
                    token_ids(pipe.tokenizer_2, [positive, negative])
                    name = f"{index:02d}_{seed}_{phase}.png"
                    print(f"Validation {phase}: prompt {index+1}/{len(config.validation_prompts)}, seed {seed}", flush=True)
                    with torch.inference_mode():
                        image = pipe(prompt=positive, negative_prompt=negative,
                                     width=spec.resolution, height=spec.resolution,
                                     num_inference_steps=30, guidance_scale=6.0,
                                     generator=torch.Generator("cpu").manual_seed(seed)).images[0]
                    image.save(output_dir / name, format="PNG")
                    if phase == "base":
                        pairs.append({"subject": spec.subject, "seed": seed, "prompt": positive,
                                      "negative_prompt": negative, "resolution": spec.resolution,
                                      "base": name, "lora": f"{index:02d}_{seed}_lora.png"})
            receipt.update(status="complete", pairs=pairs,
                           files_sha256={p.name: digest_file(p) for p in output_dir.glob("*.png")})
            write_json(output_dir / "validation.json", receipt)
            write_json(run_dir / "last_validation.json", {"path": str(output_dir.relative_to(run_dir)),
                       "receipt_sha256": digest_file(output_dir / "validation.json")})
            lines = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Style comparison</title>",
                     "<style>body{font:16px system-ui;max-width:1100px;margin:30px auto;background:#eceff3;color:#182232}"
                     "section{background:white;padding:18px;margin:22px 0;border-radius:12px}"
                     ".pair{display:grid;grid-template-columns:1fr 1fr;gap:14px}img{width:100%}</style>",
                     "<h1>Base SDXL / Trained LoRA</h1><p>Left: base model. Right: LoRA. "
                     "Same prompt, seed and generation settings. This page does NOT approve a style automatically.</p>"]
            for pair in pairs:
                lines.append(f"<section><h2>{html.escape(pair['subject'])}</h2><p>Seed: {pair['seed']}</p>"
                             f"<div class='pair'><figure><figcaption>Base SDXL</figcaption><img src='{pair['base']}'></figure>"
                             f"<figure><figcaption>LoRA ({scale})</figcaption><img src='{pair['lora']}'></figure></div></section>")
            lines.append("</html>")
            (output_dir / "comparison.html").write_text("\n".join(lines), encoding="utf-8")
            return {"comparison": str(output_dir / "comparison.html"), "pairs": len(pairs),
                    "notice": "Inspect outlines, materials, style, subject variety and originality before activation."}
        except Exception as exc:
            receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            write_json(output_dir / "validation.json", receipt)
            raise
        finally:
            if pipe is not None:
                if hasattr(pipe, "remove_all_hooks"):
                    pipe.remove_all_hooks()
                del pipe
            release_cuda()


def reviewed_receipt(run_dir: Path) -> tuple[Path, dict]:
    record = read_json(run_dir / "last_validation.json")
    folder = inside(run_dir, record["path"])
    if digest_file(folder / "validation.json") != record["receipt_sha256"]:
        raise ValueError("Validation record changed")
    receipt = read_json(folder / "validation.json")
    if receipt["status"] != "complete" or not receipt.get("pairs"):
        raise ValueError("Complete the visual comparison run before activation")
    for pair in receipt["pairs"]:
        for key in ("base", "lora"):
            name = pair[key]
            if digest_file(inside(folder, name)) != receipt["files_sha256"].get(name):
                raise ValueError("Validation image changed or is missing")
    return folder, receipt


def activate(workspace: Path, settings, *, lora_id: str, run_id: str | None,
             reviewer: str, style_reviewed: bool, rights_confirmed: bool) -> dict:
    if not style_reviewed or not rights_confirmed or len(reviewer.strip()) < 2:
        raise ValueError("Activation requires --style-reviewed --rights-confirmed and --reviewer")
    run_dir = choose_run(workspace, run_id)
    run = read_json(run_dir / "run.json")
    if run["smoke"]:
        raise ValueError("Smoke weights cannot be promoted")
    folder, receipt = reviewed_receipt(run_dir)
    cp = checkpoint_for(run_dir, receipt["checkpoint"])
    weights = cp / "pytorch_lora_weights.safetensors"
    if digest_file(weights) != receipt["weights_sha256"]:
        raise ValueError("Weights differ from the visually evaluated checkpoint")
    from .dataset import verify_dataset
    dataset_dir = workspace / "datasets" / run["dataset_hash"]
    verify_dataset(dataset_dir)
    if read_json(run_dir / "dataset.json") != read_json(dataset_dir / "dataset.json"):
        raise ValueError("Training-run dataset audit changed")
    if verify_checkpoint(cp)["identity"] != run["identity"]:
        raise ValueError("Checkpoint does not belong to this training configuration")
    # Existing registration preserves actual base license and every dataset license.
    register_lora(settings, lora_id, weights, run_dir / "BASE_MODEL_LICENSE.md", run_dir / "dataset.json",
                  "CreativeML Open RAIL++-M derivative; dataset terms also apply", rights_confirmed=True)
    policy = {"schema_version": 1, "enabled": True, "style": STYLE_ID, "lora_id": lora_id,
              "lora_scale": receipt["lora_scale"], "model_hash": run["base_model_hash"],
              "reference_mode": "none", "reviewer": reviewer.strip(), "activated_at": utc_now(),
              "inference_settings": {"resolution": receipt["pairs"][0]["resolution"], "steps": 30,
                                     "guidance": 6.0, "prompt_encoding": "auto", "output_kind": "transparent_prop"},
              "run_id": run_dir.name, "checkpoint": cp.name,
              "validation_receipt_sha256": digest_file(folder / "validation.json"),
              "notice": "Model selection is locked. Per-asset human style approval is still mandatory."}
    with WorkerLock(settings.data_dir / ".worker.lock"):
        checked_lora(settings, lora_id, run["base_model_hash"])
        write_json(settings.data_dir / "production-style.json", policy)
    return policy
