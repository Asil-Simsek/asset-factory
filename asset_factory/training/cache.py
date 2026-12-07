"""Sequential frozen-encoder caching; never keep VAE/CLIP with the training UNet."""
from __future__ import annotations

import gc
import shutil
import uuid
from pathlib import Path

from ..common import digest_file, digest_json, inside, read_json, write_json


def release_cuda() -> None:
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def token_ids(tokenizer, captions: list[str], *, torch_module=None):
    for text in captions:
        length = len(tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])
        if length > tokenizer.model_max_length:
            raise ValueError(f"Caption exceeds CLIP's {tokenizer.model_max_length}-token window ({length} tokens): {text}")
    return tokenizer(captions, padding="max_length", max_length=tokenizer.model_max_length,
                     truncation=False, return_tensors="pt").input_ids


def verify_cache(directory: Path, expected_key: str) -> dict:
    manifest = read_json(directory / "cache.json")
    if manifest["key"] != expected_key:
        raise ValueError("Training cache key mismatch")
    for name, expected in manifest["files_sha256"].items():
        if digest_file(inside(directory, name)) != expected:
            raise ValueError(f"Training cache file changed: {name}")
    return manifest


def build_cache(workspace: Path, dataset_dir: Path, dataset: dict, model_dir: Path, base_hash: str,
                *, device: str = "cuda") -> tuple[Path, str]:
    import numpy as np
    import torch
    from PIL import Image
    from safetensors.torch import load_file, save_file
    from transformers import CLIPTokenizer, CLIPTextModel, CLIPTextModelWithProjection
    from diffusers import AutoencoderKL

    identity = {"algorithm": "frozen-sdxl-cache-v1", "dataset_hash": dataset["dataset_hash"],
                "model_hash": base_hash, "resolution": dataset["resolution"]}
    key = digest_json(identity)
    destination = workspace / "cache" / key
    if destination.exists():
        verify_cache(destination, key)
        print("Using verified local training cache", flush=True)
        return destination, key
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = destination.parent / (".building-" + uuid.uuid4().hex)
    staging.mkdir()
    items = dataset["items"]
    captions = [x["caption"] for x in items]
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = None
    try:
        # Load only one frozen text encoder at a time. No text-encoder training.
        for n, cls in ((1, CLIPTextModel), (2, CLIPTextModelWithProjection)):
            tokenizer_folder = "tokenizer" if n == 1 else "tokenizer_2"
            encoder_folder = "text_encoder" if n == 1 else "text_encoder_2"
            tokenizer = CLIPTokenizer.from_pretrained(str(model_dir / tokenizer_folder), local_files_only=True)
            ids = token_ids(tokenizer, captions)
            model = cls.from_pretrained(str(model_dir / encoder_folder), variant="fp16",
                                        torch_dtype=dtype, use_safetensors=True, local_files_only=True)
            model.requires_grad_(False).eval().to(device)
            for i, item in enumerate(items):
                with torch.no_grad():
                    output = model(ids[i:i+1].to(device), output_hidden_states=True, return_dict=True)
                    hidden = output.hidden_states[-2].detach().cpu().contiguous()
                path = staging / f"{item['id']}.safetensors"
                if n == 1:
                    save_file({"encoder_one": hidden}, str(path))
                else:
                    saved = load_file(str(path), device="cpu")
                    prompt = torch.cat((saved["encoder_one"], hidden), dim=-1).contiguous()
                    pooled = output.text_embeds.detach().cpu().contiguous()
                    save_file({"prompt_embeds": prompt, "pooled_prompt_embeds": pooled}, str(path))
                del output, hidden
                if i % 10 == 0 or i + 1 == len(items):
                    print(f"Cache CLIP {n}/2: {i+1}/{len(items)}", flush=True)
            del model, tokenizer, ids
            model = None
            release_cuda()

        # The original SDXL VAE is evaluated in float32 to avoid fp16 overflow.
        model = AutoencoderKL.from_pretrained(str(model_dir / "vae"), variant="fp16", torch_dtype=torch.float32,
                                             use_safetensors=True, local_files_only=True)
        model.requires_grad_(False).eval().to(device)
        model.enable_tiling()
        scale = float(model.config.scaling_factor)
        for i, item in enumerate(items):
            with Image.open(inside(dataset_dir, item["file"])) as image:
                array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
            pixels = torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(device)
            with torch.no_grad():
                posterior = model.encode(pixels).latent_dist
                mean = (posterior.mean * scale).detach().cpu().float().contiguous()
                std = (posterior.std * scale).detach().cpu().float().contiguous()
            if not torch.isfinite(mean).all() or not torch.isfinite(std).all():
                raise RuntimeError("VAE produced non-finite latent values. Cache was not accepted.")
            path = staging / f"{item['id']}.safetensors"
            tensors = load_file(str(path), device="cpu")
            tensors.update(latent_mean=mean, latent_std=std)
            save_file(tensors, str(path))
            del pixels, posterior, mean, std, tensors
            if i % 10 == 0 or i + 1 == len(items):
                print(f"Cache VAE: {i+1}/{len(items)}", flush=True)
        del model
        model = None
        release_cuda()
        hashes = {p.name: digest_file(p) for p in sorted(staging.glob("*.safetensors"))}
        write_json(staging / "cache.json", {**identity, "key": key, "files_sha256": hashes})
        staging.rename(destination)
        return destination, key
    finally:
        if model is not None:
            del model
        release_cuda()
        if staging.exists():
            shutil.rmtree(staging)
