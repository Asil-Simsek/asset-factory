from __future__ import annotations

import gc
import importlib.metadata
import platform
from typing import Callable

from PIL import Image, ImageDraw

from .common import inside, offline_environment
from .imaging import BACKGROUND_RGB
from .model_registry import ModelError, checked_lora, verify_model
from .schema import AssetSpec, prompt_for
from .long_prompts import prepare_prompt_inputs
from .references import load_reference, load_content_reference
from .reference_models import WEIGHT_NAME, verify_reference_model
from .style_recipes import STYLE_RECIPES


class SDXLBackend:
    def __init__(self, settings):
        self.settings = settings
        self.pipe = None
        self.manifest = None
        self.active_lora = None
        self.loaded_mode = None
        self.reference_manifest = None

    def _load(self, mode: str = "none") -> None:
        if self.pipe is not None and self.loaded_mode == mode:
            return
        if self.pipe is not None:
            # One pipeline at a time: avoids shared offload-hook state and two
            # UNets resident on a 12 GiB GPU. Mode switches reload from local disk.
            self.reset()
        offline_environment()
        self.manifest = verify_model(self.settings.model_dir)
        try:
            import torch
            if mode in {"img2img", "style_and_shape"}:
                from diffusers import StableDiffusionXLImg2ImgPipeline as Pipeline
            else:
                from diffusers import StableDiffusionXLPipeline as Pipeline
        except ImportError as exc:
            raise ModelError("Install torch with CUDA and requirements-ai.txt") from exc
        if not torch.cuda.is_available():
            raise ModelError("CUDA is unavailable. Run 'python -m asset_factory doctor'. No demo fallback is used.")
        pipe = Pipeline.from_pretrained(
            str(self.settings.model_dir.resolve()),
            torch_dtype=torch.float16,
            variant="fp16",
            use_safetensors=True,
            local_files_only=True,
            add_watermarker=False,
        )
        if mode in {"style", "style_and_shape"}:
            self.reference_manifest = verify_reference_model(self.settings.reference_model_dir)
            from transformers import CLIPVisionModelWithProjection, CLIPImageProcessor
            encoder = CLIPVisionModelWithProjection.from_pretrained(
                str(self.settings.reference_model_dir / "models/image_encoder"),
                torch_dtype=torch.float16, local_files_only=True, use_safetensors=True)
            pipe.register_modules(image_encoder=encoder, feature_extractor=CLIPImageProcessor())
            pipe.load_ip_adapter(str(self.settings.reference_model_dir), subfolder="sdxl_models",
                                 weight_name=WEIGHT_NAME, image_encoder_folder=None,
                                 local_files_only=True, use_safetensors=True)
        # PyTorch SDPA is used by default. Do not also enable attention slicing.
        pipe.enable_vae_tiling()
        if self.settings.offload == "model":
            pipe.enable_model_cpu_offload()
        elif self.settings.offload == "sequential":
            pipe.enable_sequential_cpu_offload()
        else:
            pipe.to("cuda")
        self.pipe = pipe
        self.loaded_mode = mode
        self.active_lora = None

    def generate(self, spec: AssetSpec, progress: Callable[[int], None]) -> tuple[Image.Image, dict]:
        if spec.style == "outlined_casual_v1" and not spec.lora_id:
            raise ModelError("Outlined Casual requires a trained, registered LoRA. Use /training; no untrained fallback.")
        self._load(spec.reference_mode)
        import torch
        lora = None
        if spec.lora_id:
            lora = checked_lora(self.settings, spec.lora_id, self.manifest["model_hash"])
        if self.active_lora != spec.lora_id:
            if self.active_lora is not None:
                self.pipe.unload_lora_weights()
                self.active_lora = None
            if lora:
                weights = inside(self.settings.data_dir, lora["weights"])
                self.pipe.load_lora_weights(str(weights.parent), weight_name=weights.name,
                                            adapter_name="asset_style", local_files_only=True,
                                            use_safetensors=True)
                self.active_lora = spec.lora_id
        if lora:
            self.pipe.set_adapters(["asset_style"], adapter_weights=[spec.lora_scale])
        positive, negative = prompt_for(spec)
        reference_image, reference = (load_reference(self.settings, spec)
                                      if spec.reference_id else (None, None))
        uses_ip = spec.reference_mode in {"style", "style_and_shape"}
        uses_content = spec.reference_mode in {"img2img", "style_and_shape"}
        content_image, content_reference = (load_content_reference(self.settings, spec)
                                            if spec.reference_mode == "style_and_shape"
                                            else (reference_image, reference) if uses_content else (None, None))
        if uses_ip:
            # Reset scales on EVERY job. Full routing is stronger image guidance,
            # not pure style extraction: source content may also carry over.
            scale = (spec.reference_scale if spec.reference_routing == "full" else
                     {"up": {"block_0": [0.0, spec.reference_scale, 0.0]}})
            self.pipe.set_ip_adapter_scale(scale)
        generator = torch.Generator(device="cpu").manual_seed(spec.seed)
        torch.cuda.reset_peak_memory_stats()

        effective_steps = (max(1, int(spec.steps * spec.denoise_strength))
                           if uses_content else spec.steps)
        def on_step(pipe, step_index, timestep, callback_kwargs):
            progress(min(85, 5 + int(80 * (step_index + 1) / effective_steps)))
            return callback_kwargs

        with torch.inference_mode():
            prompt_inputs, prompt_encoding = prepare_prompt_inputs(
                self.pipe, positive, negative, spec.max_prompt_chunks, spec.prompt_encoding)
            progress(4)
            kwargs = {**prompt_inputs, "num_inference_steps": spec.steps,
                      "guidance_scale": spec.guidance, "generator": generator,
                      "callback_on_step_end": on_step}
            if uses_content:
                kwargs.update(image=content_image, strength=spec.denoise_strength,
                              original_size=(spec.resolution, spec.resolution),
                              target_size=(spec.resolution, spec.resolution))
            else:
                kwargs.update(width=spec.resolution, height=spec.resolution)
            if uses_ip:
                kwargs["ip_adapter_image"] = reference_image
            image = self.pipe(**kwargs).images[0]
        versions = {}
        for name in ("torch", "diffusers", "transformers", "accelerate", "peft", "huggingface-hub", "safetensors", "Pillow", "numpy", "scipy"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = "not-installed"
        metadata = {
            "generator": "sdxl", "production_eligible": True,
            "base_model": self.manifest,
            "reference": reference, "reference_model": self.reference_manifest,
            "reference_mode": spec.reference_mode, "prompt_encoding": prompt_encoding,
            "style_control": spec.reference_routing if uses_ip else None,
            "references": {"style": reference if uses_ip else None, "content": content_reference},
            "pipeline_class": type(self.pipe).__name__,
            "effective_denoising_steps_estimate": effective_steps,
            "style_recipe": ({"id": spec.style, "version": STYLE_RECIPES[spec.style].version,
                              "trained_model": bool(lora), "lora_required": spec.style == "outlined_casual_v1"} if spec.style in STYLE_RECIPES else None),
            "lora": lora, "lora_scale": spec.lora_scale if lora else None,
            "scheduler": {"class": type(self.pipe.scheduler).__name__, "config": dict(self.pipe.scheduler.config)},
            "versions": versions, "python": platform.python_version(), "platform": platform.platform(),
            "cuda_runtime": torch.version.cuda, "gpu": torch.cuda.get_device_name(0),
            "peak_vram_allocated_bytes": torch.cuda.max_memory_allocated(),
            "offload": self.settings.offload,
            "reproducibility": "Seed and configuration recorded; byte-identical output across environments is not guaranteed.",
        }
        return image, metadata

    def reset(self) -> None:
        if self.pipe is not None and hasattr(self.pipe, "remove_all_hooks"):
            self.pipe.remove_all_hooks()
        self.pipe = None
        self.loaded_mode = None
        self.reference_manifest = None
        self.active_lora = None
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:
            pass


class DemoBackend:
    """Explicit UI/test mode. Never pretend that a generated shape is AI output."""
    def generate(self, spec: AssetSpec, progress: Callable[[int], None]) -> tuple[Image.Image, dict]:
        if spec.lora_id or spec.reference_id or spec.content_reference_id:
            raise ModelError("Demo does not support LoRA or reference conditioning; use the sdxl backend")
        size = spec.resolution
        image = Image.new("RGB", (size, size), BACKGROUND_RGB[spec.background])
        draw = ImageDraw.Draw(image)
        pad = int(size * .25)
        draw.rounded_rectangle((pad, pad, size-pad, size-pad), radius=size//10,
                               fill=(215, 65, 80), outline=(95, 22, 36), width=max(2, size//80))
        draw.ellipse((size*.35, size*.32, size*.55, size*.42), fill=(245, 135, 143))
        progress(85)
        return image, {"generator": "demo-geometric-fixture", "production_eligible": False,
                       "notice": "NOT AI inference. For testing the queue/UI only; production approval and export are blocked."}

    def reset(self) -> None:
        pass
