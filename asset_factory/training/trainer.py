"""SDXL UNet-only style LoRA, frozen fp16 base and fp32 trainable adapters.

Training structure follows Hugging Face's SDXL LoRA example (Apache-2.0),
with separate local VAE/text caches and a single-process Windows-friendly loop.
No networking, Hub upload, bitsandbytes, xFormers or external tracker is used.
"""
from __future__ import annotations

import importlib.metadata
import json
import shutil
import time
import uuid
from pathlib import Path

from ..common import digest_file, digest_json, inside, offline_environment, read_json, utc_now, write_json
from ..locking import WorkerLock
from ..model_registry import verify_model
from .cache import build_cache, release_cuda
from .dataset import TrainConfig, check_requirements, initialize, load_config, prepare_dataset, verify_dataset
from .math_utils import checkpoint_name, load_training_state, min_snr_loss, save_training_state, time_ids

REQUIRED = {"diffusers": "0.36.0", "transformers": "4.57.3", "peft": "0.18.0",
            "accelerate": "1.12.0", "torch": "2.10.0"}


def environment_check() -> dict:
    import torch
    versions = {}
    for name, expected in REQUIRED.items():
        try:
            actual = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError as exc:
            raise RuntimeError(f"Missing {name}. Use the project's existing requirements-ai.txt") from exc
        if actual.split("+")[0] != expected:
            raise RuntimeError(f"This trainer targets {name}=={expected}; found {actual}. Do not upgrade packages blindly.")
        versions[name] = actual
    if not torch.cuda.is_available():
        raise RuntimeError("A working NVIDIA CUDA PyTorch installation is required; no CPU training fallback")
    free, total = torch.cuda.mem_get_info()
    return {"packages": versions, "gpu": torch.cuda.get_device_name(),
            "free_vram_gib": round(free / 1024**3, 2), "total_vram_gib": round(total / 1024**3, 2)}


def choose_run(workspace: Path, run_id: str | None = None) -> Path:
    if run_id:
        path = inside(workspace / "runs", run_id)
        if path.parent != (workspace / "runs").resolve() or not (path / "run.json").is_file():
            raise ValueError("Unknown training run id")
        return path
    candidates = []
    for path in (workspace / "runs").glob("*/run.json"):
        info = read_json(path)
        if not info.get("smoke") and info.get("status") == "completed":
            candidates.append(path.parent)
    if not candidates:
        raise ValueError("No completed non-smoke training run. Train and finish the pilot first.")
    return sorted(candidates)[-1]


def verify_checkpoint(directory: Path) -> dict:
    record = read_json(directory / "checkpoint.json")
    expected_files = {"pytorch_lora_weights.safetensors", "adapter.safetensors", "training_state.pt"}
    if set(record["files_sha256"]) != expected_files:
        raise ValueError("Unexpected checkpoint file manifest")
    for name, expected in record["files_sha256"].items():
        if digest_file(inside(directory, name)) != expected:
            raise ValueError(f"Checkpoint missing or changed: {name}")
    return record


def write_checkpoint(run_dir, unet, optimizer, lr_scheduler, scaler, step, rng_cpu, rng_cuda,
                     run_identity: dict) -> Path:
    import torch
    from peft.utils import get_peft_model_state_dict
    from safetensors.torch import save_file
    from diffusers import StableDiffusionXLPipeline
    from diffusers.utils import convert_state_dict_to_diffusers

    name = checkpoint_name(step)
    destination = run_dir / name
    if destination.exists():
        verify_checkpoint(destination)
        return destination
    staging = run_dir / (".checkpoint-" + uuid.uuid4().hex)
    staging.mkdir()
    try:
        adapter = {k: v.detach().cpu().float().contiguous() for k, v in get_peft_model_state_dict(unet).items()}
        if not adapter or not all(torch.isfinite(v).all() for v in adapter.values()):
            raise RuntimeError("Refusing to save empty or non-finite LoRA weights")
        save_file(adapter, str(staging / "adapter.safetensors"))
        StableDiffusionXLPipeline.save_lora_weights(
            save_directory=str(staging), unet_lora_layers=convert_state_dict_to_diffusers(adapter),
            safe_serialization=True)
        state = {"step": step, "optimizer": optimizer.state_dict(), "lr_scheduler": lr_scheduler.state_dict(),
                 "scaler": scaler.state_dict(), "rng_cpu": rng_cpu.get_state(), "rng_cuda": rng_cuda.get_state(),
                 "global_cpu_rng": torch.get_rng_state(), "global_cuda_rng": torch.cuda.get_rng_state_all(),
                 "identity": run_identity}
        save_training_state(staging / "training_state.pt", state)
        files = {p.name: digest_file(p) for p in staging.iterdir() if p.is_file()}
        write_json(staging / "checkpoint.json", {"step": step, "identity": run_identity,
                   "saved_at": utc_now(), "files_sha256": files})
        staging.rename(destination)
        write_json(run_dir / "latest.json", {"checkpoint": name, "step": step})
        print(f"Checkpoint saved: {name}", flush=True)
        return destination
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def make_batch_loss(unet, scheduler, tensors: dict, resolution: int, gamma: float, rng, *, device="cuda"):
    import torch
    dtype = torch.float16 if device == "cuda" else torch.float32
    mean = tensors["latent_mean"].to(device=device, dtype=torch.float32)
    std = tensors["latent_std"].to(device=device, dtype=torch.float32)
    latent = (mean + std * torch.randn(mean.shape, generator=rng, device=device)).to(dtype)
    noise = torch.randn(latent.shape, generator=rng, device=device, dtype=dtype)
    timesteps = torch.randint(0, scheduler.config.num_train_timesteps, (latent.shape[0],), device=device, generator=rng)
    noisy = scheduler.add_noise(latent, noise, timesteps)
    prediction_type = scheduler.config.prediction_type
    target = noise if prediction_type == "epsilon" else scheduler.get_velocity(latent, noise, timesteps)
    with torch.autocast(device_type=device, dtype=dtype, enabled=(device == "cuda")):
        prediction = unet(noisy, timesteps,
                          encoder_hidden_states=tensors["prompt_embeds"].to(device=device, dtype=dtype),
                          added_cond_kwargs={
                              "text_embeds": tensors["pooled_prompt_embeds"].to(device=device, dtype=dtype),
                              "time_ids": time_ids(resolution, device, dtype)}, return_dict=False)[0]
        loss = min_snr_loss(prediction, target, timesteps, scheduler.alphas_cumprod, gamma, prediction_type)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite diffusion loss. Training stopped; no bad checkpoint was promoted.")
    return loss


def heldout_loss(unet, scheduler, cache: dict, ids: list[str], config: TrainConfig) -> float:
    import torch
    unet.eval()
    rng = torch.Generator(device="cuda").manual_seed(config.seed + 900)
    try:
        with torch.no_grad():
            values = [float(make_batch_loss(unet, scheduler, cache[k], config.resolution, config.snr_gamma, rng).cpu())
                      for k in ids]
        return sum(values) / len(values)
    finally:
        unet.train()


def train(workspace: Path, settings, *, smoke=False, resume: str | None = None) -> dict:
    offline_environment()
    initialize(workspace)
    # Same data-directory lock as generation: stop the Factory server first.
    # Does NOT control unrelated CUDA programs or different data directories.
    with WorkerLock(settings.data_dir / ".worker.lock"), WorkerLock(workspace / ".training.lock"):
        env = environment_check()
        import torch
        from diffusers import DDPMScheduler, UNet2DConditionModel
        from peft import LoraConfig, set_peft_model_state_dict
        from safetensors.torch import load_file

        base = verify_model(settings.model_dir)
        config = load_config(workspace)
        if smoke:
            config = config.model_copy(update={"steps": 2, "accumulation_steps": 1, "warmup_steps": 0,
                                               "checkpoint_every": 2})
        if resume:
            run_dir = choose_run(workspace, resume)
            run_info = read_json(run_dir / "run.json")
            if run_info["smoke"] != smoke or run_info["config"] != config.model_dump():
                raise ValueError("Resume settings differ. Restore train_config.json or start a new run.")
            dataset_dir = workspace / "datasets" / run_info["dataset_hash"]
        else:
            prepared = prepare_dataset(workspace)
            dataset_dir = Path(prepared["dataset_dir"])
        dataset = verify_dataset(dataset_dir)
        if dataset["resolution"] != config.resolution:
            raise ValueError("Dataset resolution and training configuration differ")
        check_requirements(dataset, smoke=smoke)
        identity = {"dataset_hash": dataset["dataset_hash"], "model_hash": base["model_hash"],
                    "config_hash": digest_json(config.model_dump())}
        if resume:
            if run_info["identity"] != identity:
                raise ValueError("Dataset/model/config changed since this training run")
        else:
            stamp = utc_now().replace(":", "").replace("-", "").replace(".", "_")
            run_id = ("smoke_" if smoke else "train_") + stamp + "_" + uuid.uuid4().hex[:6]
            run_dir = workspace / "runs" / run_id
            run_dir.mkdir()
            run_info = {"run_id": run_id, "status": "preparing", "smoke": smoke, "started_at": utc_now(),
                        "config": config.model_dump(), "identity": identity, "environment": env,
                        "dataset_hash": dataset["dataset_hash"], "base_model_hash": base["model_hash"],
                        "style_reviewed": False, "training_algorithm": "frozen-sdxl-unet-lora-cached-v1"}
            write_json(run_dir / "run.json", run_info)
            shutil.copy2(dataset_dir / "dataset.json", run_dir / "dataset.json")
            shutil.copy2(settings.model_dir / "LICENSE.md", run_dir / "BASE_MODEL_LICENSE.md")
        print(f"Run: {run_dir.name} | {config.resolution}px | rank {config.rank} | {config.steps} optimizer steps", flush=True)
        unet = None
        step = 0
        checkpoint_ready = False
        try:
            cache_dir, cache_key = build_cache(workspace, dataset_dir, dataset, settings.model_dir.resolve(), base["model_hash"])
            cache = {x["id"]: load_file(str(cache_dir / f"{x['id']}.safetensors"), device="cpu") for x in dataset["items"]}
            train_ids = [x["id"] for x in dataset["items"] if x["split"] == "train"]
            val_ids = [x["id"] for x in dataset["items"] if x["split"] == "validation"]
            torch.manual_seed(config.seed)
            torch.cuda.manual_seed_all(config.seed)
            unet = UNet2DConditionModel.from_pretrained(
                str(settings.model_dir.resolve() / "unet"), variant="fp16", torch_dtype=torch.float16,
                local_files_only=True, use_safetensors=True)
            unet.requires_grad_(False)
            unet.add_adapter(LoraConfig(r=config.rank, lora_alpha=config.rank, init_lora_weights="gaussian",
                                        target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
            for p in unet.parameters():
                if p.requires_grad:
                    p.data = p.data.float()
            unet.enable_gradient_checkpointing()
            unet.to("cuda").train()
            parameters = [p for p in unet.parameters() if p.requires_grad]
            if not parameters or any("lora_" not in n for n, p in unet.named_parameters() if p.requires_grad):
                raise RuntimeError("Expected LoRA-only trainable parameters")
            scheduler = DDPMScheduler.from_pretrained(str(settings.model_dir / "scheduler"), local_files_only=True)
            if scheduler.config.prediction_type not in {"epsilon", "v_prediction"}:
                raise ValueError("Unsupported diffusion training target")
            optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, betas=(0.9, 0.999),
                                          weight_decay=0.01, eps=1e-8, foreach=False)
            lr_scheduler = torch.optim.lr_scheduler.LambdaLR(
                optimizer, lambda index: min(1.0, (index+1) / max(1, config.warmup_steps)))
            scaler = torch.amp.GradScaler("cuda")
            rng_cpu = torch.Generator(device="cpu").manual_seed(config.seed + 1)
            rng_cuda = torch.Generator(device="cuda").manual_seed(config.seed + 2)
            if resume:
                latest = read_json(run_dir / "latest.json")["checkpoint"]
                cp = inside(run_dir, latest)
                info = verify_checkpoint(cp)
                state = load_training_state(cp / "training_state.pt")
                if info["identity"] != identity or state["identity"] != identity:
                    raise ValueError("Checkpoint belongs to another model/dataset/configuration")
                set_peft_model_state_dict(unet, load_file(str(cp / "adapter.safetensors"), device="cpu"))
                optimizer.load_state_dict(state["optimizer"])
                lr_scheduler.load_state_dict(state["lr_scheduler"])
                scaler.load_state_dict(state["scaler"])
                rng_cpu.set_state(state["rng_cpu"])
                rng_cuda.set_state(state["rng_cuda"])
                torch.set_rng_state(state["global_cpu_rng"])
                torch.cuda.set_rng_state_all(state["global_cuda_rng"])
                step = state["step"]
            checkpoint_ready = True
            run_info.update(status="training", cache_key=cache_key, step=step,
                            trainable_parameters=sum(p.numel() for p in parameters))
            write_json(run_dir / "run.json", run_info)
            torch.cuda.reset_peak_memory_stats()
            before = heldout_loss(unet, scheduler, cache, val_ids, config)
            print(f"Held-out noise loss before this session: {before:.6f} (NOT a style score)", flush=True)
            overflow_streak = 0
            started = time.perf_counter()
            while step < config.steps:
                optimizer.zero_grad(set_to_none=True)
                summed = 0.0
                for _ in range(config.accumulation_steps):
                    chosen = int(torch.randint(len(train_ids), (1,), generator=rng_cpu))
                    loss = make_batch_loss(unet, scheduler, cache[train_ids[chosen]], config.resolution,
                                           config.snr_gamma, rng_cuda)
                    summed += float(loss.detach().cpu())
                    scaler.scale(loss / config.accumulation_steps).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(parameters, 1.0)
                old_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() < old_scale:
                    overflow_streak += 1
                    if overflow_streak > 20:
                        raise RuntimeError("Repeated mixed-precision overflows. No automatic quality-changing fallback.")
                    continue
                overflow_streak = 0
                lr_scheduler.step()
                step += 1
                metrics = {"step": step, "loss": summed / config.accumulation_steps,
                           "learning_rate": optimizer.param_groups[0]["lr"],
                           "peak_allocated_gib": torch.cuda.max_memory_allocated()/1024**3,
                           "peak_reserved_gib": torch.cuda.max_memory_reserved()/1024**3,
                           "session_seconds": time.perf_counter()-started}
                if step % config.checkpoint_every == 0 or step == config.steps:
                    optimizer.zero_grad(set_to_none=True)
                    metrics["heldout_noise_loss"] = heldout_loss(unet, scheduler, cache, val_ids, config)
                    write_checkpoint(run_dir, unet, optimizer, lr_scheduler, scaler, step,
                                     rng_cpu, rng_cuda, identity)
                with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(metrics, allow_nan=False) + "\n")
                if step % 10 == 0 or step == 1 or step == config.steps:
                    print(f"{step}/{config.steps} loss={metrics['loss']:.5f} "
                          f"peak VRAM={metrics['peak_allocated_gib']:.2f} GiB", flush=True)
                    run_info.update(step=step, last_metrics=metrics)
                    write_json(run_dir / "run.json", run_info)
            run_info.update(status="completed", step=step, finished_at=utc_now(),
                            notice="Weights trained; not automatically accepted for visual style or publication.")
            write_json(run_dir / "run.json", run_info)
            print("Training finished. Run validate-style; inspect the paired images before activate-style.", flush=True)
            return run_info
        except KeyboardInterrupt:
            if checkpoint_ready and step > 0:
                optimizer.zero_grad(set_to_none=True)
                write_checkpoint(run_dir, unet, optimizer, lr_scheduler, scaler, step, rng_cpu, rng_cuda, identity)
            run_info.update(status="interrupted", step=step)
            write_json(run_dir / "run.json", run_info)
            raise RuntimeError(f"Interrupted. Last complete checkpoint is retained. Resume with --resume {run_dir.name}")
        except Exception as exc:
            run_info.update(status="failed", step=step, error=f"{type(exc).__name__}: {exc}")
            write_json(run_dir / "run.json", run_info)
            if isinstance(exc, torch.cuda.OutOfMemoryError):
                raise RuntimeError("CUDA out of memory. Stop other GPU programs. Try resolution=512 in train_config.json "
                                   "for a NEW smoke run; this is a lower-resolution compromise, not an automatic fix.") from exc
            raise
        finally:
            if unet is not None:
                del unet
            release_cuda()
