from __future__ import annotations

import re
import unicodedata
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .style_recipes import MOBILE_CASUAL, OUTLINED_CASUAL, STYLE_RECIPES

SLUG = r"^[a-z0-9][a-z0-9_-]{0,63}$"
STYLES = {
    OUTLINED_CASUAL.id: OUTLINED_CASUAL.positive,
    MOBILE_CASUAL.id: MOBILE_CASUAL.positive,
    "casual_2d": "clean 2D mobile game prop, simple rounded silhouette, bold clean outline, flat colors with subtle shading",
    "comic_bold_2d": "polished 2D cartoon game illustration, thick dark ink outlines, crisp tapered internal lines, saturated jewel colors, strong value contrast, simple chunky silhouettes, two-tone cel shading, clean vector-like shapes, broad highlights, expressive playful forms",
    "soft_3d": "stylized soft 3D mobile game prop, smooth rounded form, matte material, simple readable silhouette",
}
# A deliberately small policy guard, NOT an exhaustive IP / artist detector.
# Extend this list in your product policy; human review remains mandatory.
BLOCKED_TERMS = (
    "disney", "pixar", "pokemon", "supercell", "candy crush", "angry birds",
    "clash of clans", "squad busters", "brawl stars", "nintendo", "mario", "sonic the hedgehog", "in the style of",
)
TEMPLATE_VERSION = "art-direction-1.3"

StyleName = Literal["casual_2d", "soft_3d", "comic_bold_2d", "mobile_casual_prop_v1", "outlined_casual_v1"]
OutputKind = Literal["transparent_prop", "framed_icon", "illustration"]
ReferenceMode = Literal["none", "style", "img2img", "style_and_shape"]
PromptEncoding = Literal["auto", "native", "chunked"]


def check_subject(text: str, minimum: int = 3) -> str:
    clean = " ".join(unicodedata.normalize("NFKC", text).split())
    if len(clean) < minimum:
        raise ValueError(f"text must contain at least {minimum} non-space characters")
    folded = clean.casefold()
    for term in BLOCKED_TERMS:
        if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", folded):
            raise ValueError(f"Reference not allowed by the local prompt policy: {term}")
    return clean


class AssetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    game_id: str = Field(default="candy_factory", pattern=SLUG)
    asset_id: str = Field(default="candy_01", pattern=SLUG)
    subject: str = Field(default="one red jelly candy cube", min_length=3, max_length=6000)
    style: StyleName = "casual_2d"
    theme: str = Field(default="", max_length=600)
    palette: str = Field(default="", max_length=500)
    negative_prompt: str = Field(default="", max_length=2500)
    output_kind: OutputKind = "transparent_prop"
    reference_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    reference_mode: ReferenceMode = "none"
    # In combined mode reference_id is the STYLE; content_reference_id is the
    # img2img starting canvas. They may be equal, but must be chosen explicitly.
    content_reference_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    content_reference_fit: Literal["pad", "crop"] = "pad"
    reference_routing: Literal["style_only", "full"] = "style_only"
    prompt_encoding: PromptEncoding = "auto"
    reference_scale: float = Field(default=0.65, ge=0, le=1.5)
    denoise_strength: float = Field(default=0.65, ge=0.1, le=1.0)
    reference_fit: Literal["pad", "crop"] = "pad"
    max_prompt_chunks: int = Field(default=8, ge=1, le=16)
    seed: int = Field(default=12345, ge=0, le=2**32 - 1)
    resolution: Literal[768, 1024] = 1024
    steps: int = Field(default=25, ge=10, le=50)
    guidance: float = Field(default=6.0, ge=1, le=12)
    background: Literal["white", "green", "magenta"] = "white"
    key_tolerance: float = Field(default=35, ge=5, le=90)
    key_feather: float = Field(default=25, ge=1, le=50)
    renderer: Literal["sdxl", "recolor"] = "sdxl"
    source_job_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    target_color: str | None = Field(default=None, pattern=r"^#[0-9a-fA-F]{6}$")
    lora_id: str | None = Field(default=None, pattern=SLUG)
    lora_scale: float = Field(default=0.8, ge=0, le=1.5)

    @model_validator(mode="after")
    def validate_spec(self) -> "AssetSpec":
        self.subject = check_subject(self.subject)
        for field in ("theme", "palette", "negative_prompt"):
            value = getattr(self, field).strip()
            setattr(self, field, check_subject(value, minimum=1) if value else "")
        if bool(self.reference_id) != (self.reference_mode != "none"):
            raise ValueError("reference_id and reference_mode must be set together")
        if (self.reference_mode == "style_and_shape") != bool(self.content_reference_id):
            raise ValueError("style_and_shape requires both style reference_id and content_reference_id; "
                             "content_reference_id is only valid in that mode")
        if self.renderer == "recolor":
            if not self.source_job_id or not self.target_color:
                raise ValueError("recolor requires source_job_id and target_color")
            if self.output_kind != "transparent_prop" or self.reference_id:
                raise ValueError("recolor only supports transparent props without a new reference")
            if self.lora_id:
                raise ValueError("recolor does not apply a LoRA")
        elif self.source_job_id or self.target_color:
            raise ValueError("source_job_id and target_color are only used by recolor")
        return self


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approved", "rejected"]
    reviewer: str = Field(min_length=2, max_length=80)
    style_checked: bool = False
    technical_checked: bool = False
    rights_checked: bool = False
    notes: str = Field(default="", max_length=1000)

    @model_validator(mode="after")
    def require_checklist(self) -> "Review":
        if not self.reviewer.strip():
            raise ValueError("reviewer cannot be blank")
        if self.decision == "approved" and not (self.technical_checked and self.rights_checked):
            raise ValueError("Approval requires both technical and rights checks")
        return self


class PlanRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    game_id: str = Field(default="candy_factory", pattern=SLUG)
    style: StyleName = "casual_2d"
    theme: str = Field(default="", max_length=600)
    palette: str = Field(default="", max_length=500)
    negative_prompt: str = Field(default="", max_length=2500)
    seed: int = Field(default=12345, ge=0, le=2**32 - 10)


def prompt_for(spec: AssetSpec) -> tuple[str, str]:
    background = {"white": "pure white", "green": "solid bright green", "magenta": "solid magenta"}[spec.background]
    if spec.style in STYLE_RECIPES:
        recipe = STYLE_RECIPES[spec.style]
        # Subject-first, compact wording. No wood/metal/chest details are baked
        # into the style: another subject must not become a treasure chest.
        parts = [spec.subject, recipe.positive]
        if spec.theme:
            parts.append("theme: " + spec.theme)
        if spec.palette:
            parts.append("palette: " + spec.palette)
        negative = recipe.negative
        if spec.output_kind == "transparent_prop":
            parts.append(f"single object, fully visible, centered, margins, plain {background} background")
            negative += ", cropped, duplicate subjects, scenery, cast shadow, frame"
        elif spec.output_kind == "framed_icon":
            parts.append("one square icon, large central symbol, colorful backdrop, rounded dark frame")
            negative += ", icon grid, contact sheet, tiny symbols"
        else:
            parts.append("complete illustration, coherent setting, clear focal hierarchy")
            negative += ", contact sheet"
        if spec.negative_prompt:
            negative += ", " + spec.negative_prompt
        return ", ".join(parts), negative
    # Keep the existing recipes for old jobs/profiles.
    parts = [STYLES[spec.style]]
    if spec.theme:
        parts.append("visual theme: " + spec.theme)
    if spec.palette:
        parts.append("color palette: " + spec.palette)
    if spec.output_kind == "transparent_prop":
        parts.append("single isolated game asset, full silhouette visible, centered, wide empty margins, "
                     f"uniform {background} background, no floor shadow")
    elif spec.output_kind == "framed_icon":
        parts.append("one square mobile ability icon, a single large readable central symbol, "
                     "rounded dark frame inside the canvas, vivid graphic background, controlled radial energy accents")
    else:
        parts.append("complete full-bleed 2D game illustration, coherent foreground and background, "
                     "clear focal hierarchy, dramatic readable composition")
    parts.append(spec.subject)
    negative = ("text, letters, words, numbers, logo, watermark, signature, brand, blurry, low contrast, "
                "muddy colors, broken outlines, jpeg artifacts")
    if spec.style == "comic_bold_2d":
        negative += ", photograph, photorealistic, 3D render, realistic skin, painterly brush strokes, washed out colors"
    if spec.output_kind == "transparent_prop":
        negative += (", border, frame, multiple objects, duplicate objects, cropped, cut off, "
                     "complex background, scenery, gradient background, cast shadow, transparent glass")
    elif spec.output_kind == "framed_icon":
        negative += ", icon grid, contact sheet, multiple panels, tiny cluttered symbols"
    if spec.negative_prompt:
        negative += ", " + spec.negative_prompt
    return ", ".join(parts), negative


class ArtProfile(BaseModel):
    """Explicitly saved art direction, not an automatic hidden override of jobs."""
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    style: StyleName = "comic_bold_2d"
    theme: str = Field(default="", max_length=600)
    palette: str = Field(default="", max_length=500)
    negative_prompt: str = Field(default="", max_length=2500)
    output_kind: OutputKind = "transparent_prop"
    background: Literal["white", "green", "magenta"] = "white"
    reference_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    reference_mode: ReferenceMode = "none"
    # In combined mode reference_id is the STYLE; content_reference_id is the
    # img2img starting canvas. They may be equal, but must be chosen explicitly.
    content_reference_id: str | None = Field(default=None, pattern=r"^[0-9a-f]{32}$")
    content_reference_fit: Literal["pad", "crop"] = "pad"
    reference_routing: Literal["style_only", "full"] = "style_only"
    prompt_encoding: PromptEncoding = "auto"
    reference_scale: float = Field(default=0.65, ge=0, le=1.5)
    denoise_strength: float = Field(default=0.65, ge=0.1, le=1)
    reference_fit: Literal["pad", "crop"] = "pad"
    lora_id: str | None = Field(default=None, pattern=SLUG)
    lora_scale: float = Field(default=0.8, ge=0, le=1.5)

    @model_validator(mode="after")
    def validate_profile(self) -> "ArtProfile":
        AssetSpec(**self.model_dump())
        return self


def color_sorting_plan(request: PlanRequest) -> list[AssetSpec]:
    # Generate shapes first. Color variants are requested AFTER master approval.
    subjects = [
        ("jelly_master", "one red opaque jelly candy cube"),
        ("candy_bowl", "one empty round blue candy sorting bowl"),
        ("reward_gift", "one golden gift box with a red ribbon"),
        ("locked_item", "one rounded yellow padlock"),
    ]
    return [AssetSpec(game_id=request.game_id, asset_id=name, subject=subject,
                      style=request.style, theme=request.theme, palette=request.palette,
                      negative_prompt=request.negative_prompt, seed=request.seed + i)
            for i, (name, subject) in enumerate(subjects)]
