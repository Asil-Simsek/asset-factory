"""Server-side style lock. Does not claim to automatically assess pixel style."""
from __future__ import annotations

from .common import read_json
from .model_registry import ModelError
from .schema import AssetSpec


def load_policy(settings):
    path = settings.data_dir / "production-style.json"
    if not path.exists():
        return None
    policy = read_json(path)
    if not policy.get("enabled"):
        return None
    if policy.get("schema_version") != 1 or policy.get("style") != "outlined_casual_v1" or not policy.get("lora_id"):
        raise ModelError("Invalid production-style policy; refusing an untrained fallback")
    if not 0.1 <= policy.get("lora_scale", 0) <= 1.5:
        raise ModelError("Invalid locked LoRA scale")
    return policy


def effective_spec(settings, spec: AssetSpec) -> AssetSpec:
    policy = load_policy(settings)
    if not policy:
        return spec
    changes = {"style": policy["style"], "reference_mode": "none", "reference_id": None,
               "content_reference_id": None, "lora_id": policy["lora_id"] if spec.renderer == "sdxl" else None,
               "lora_scale": policy["lora_scale"]}
    return AssetSpec.model_validate({**spec.model_dump(), **changes, **policy.get("inference_settings", {})})


def require_effective_spec(settings, spec: AssetSpec) -> None:
    if effective_spec(settings, spec).model_dump() != spec.model_dump():
        raise ModelError("This queued job predates the active style lock. Re-submit it using the active profile.")
