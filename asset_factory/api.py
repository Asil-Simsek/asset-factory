from __future__ import annotations

import io
import json
import secrets
import re
import threading
import zipfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from .common import digest_file, digest_json, inside, read_json, utc_now, write_json
from .config import Settings
from . import __version__
from .style_recipes import public_recipes
from .model_registry import MANIFEST_NAME, ModelError
from .production_style import effective_spec, load_policy
from .schema import AssetSpec, ArtProfile, PlanRequest, Review, STYLES, SLUG, color_sorting_plan, prompt_for
from .store import Conflict, Store
from .worker import Worker, verified_artifact
from .references import (MAX_UPLOAD_BODY, ReferenceUpload, checked_reference,
                         list_references, reference_directory, save_reference)
from .reference_models import MANIFEST as REFERENCE_MANIFEST
from .long_prompts import preview_counts
from pydantic import ValidationError

STATIC = Path(__file__).parent / "static"


def build_export(settings: Settings, job: dict) -> io.BytesIO:
    policy = load_policy(settings)
    if policy and (job["spec"].get("style") != policy["style"] or not (job.get("review") or {}).get("style_checked")):
        raise Conflict("Export requires approval under the active production style")
    if job["status"] != "approved":
        raise Conflict("Only approved jobs can be exported")
    result = job["result"]
    if not result["qa"]["passed"] or not result["provenance"].get("production_eligible"):
        raise Conflict("This output is not production eligible")
    manifest_path = inside(settings.jobs_dir, result["manifest_path"])
    if not manifest_path.is_file() or digest_file(manifest_path) != result["manifest_sha256"]:
        raise ModelError("Generation manifest has changed")
    data = io.BytesIO()
    prefix = job["spec"]["asset_id"]
    with zipfile.ZipFile(data, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in result["artifacts"]:
            path = verified_artifact(settings, result, name)
            archive.write(path, f"{prefix}/{name}")
        archive.write(manifest_path, f"{prefix}/generation_manifest.json")
        archive.writestr(f"{prefix}/approval.json", json.dumps(job["review"], indent=2, ensure_ascii=False))
        archive.writestr(f"{prefix}/export.json", json.dumps({
            "job_id": job["id"], "status": job["status"], "exported_at": utc_now(),
            "generation_manifest_sha256": result["manifest_sha256"],
            "review": job["review"],
            "notice": "Human approval is an audit record, not a warranty of third-party rights.",
        }, indent=2, ensure_ascii=False))
    data.seek(0)
    return data


def create_app(settings: Settings, *, start_worker: bool = True) -> FastAPI:
    settings.prepare()
    store = Store(settings.db_path)
    worker = Worker(settings, store)
    session_token = secrets.token_urlsafe(32)
    profile_lock = threading.Lock()

    @asynccontextmanager
    async def lifespan(app):
        thread = None
        if start_worker:
            thread = threading.Thread(target=worker.run, name="asset-worker", daemon=True)
            thread.start()
        else:
            worker.state = "disabled-for-tests"
        yield
        worker.stop.set()
        if thread:
            thread.join(timeout=10)

    app = FastAPI(title="Local Asset Factory", version=__version__, lifespan=lifespan,
                  docs_url=None, redoc_url=None)
    app.state.store = store
    app.state.worker = worker
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"] if not start_worker else ["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def protect_local_api(request: Request, call_next):
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            origins = {f"http://127.0.0.1:{settings.port}", f"http://localhost:{settings.port}"}
            origin = request.headers.get("origin")
            if origin and origin not in origins:
                return JSONResponse({"detail": "Cross-origin writes are blocked"}, status_code=403)
            if not secrets.compare_digest(request.headers.get("x-factory-token", ""), session_token):
                return JSONResponse({"detail": "Missing or invalid X-Factory-Token"}, status_code=403)
            try:
                length = int(request.headers.get("content-length", "-1"))
            except ValueError:
                length = -1
            limit = MAX_UPLOAD_BODY if request.url.path in {"/api/references", "/api/training/images"} else 131072
            if length < 0 or length > limit:
                return JSONResponse({"detail": f"A Content-Length between 0 and {limit} is required"}, status_code=413)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; base-uri 'self'"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.exception_handler(Conflict)
    async def conflict_handler(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    @app.exception_handler(ModelError)
    async def model_error_handler(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=409)

    def require_job(job_id: str) -> dict:
        if len(job_id) != 32 or any(char not in "0123456789abcdef" for char in job_id):
            raise HTTPException(404, "Job not found")
        job = store.get(job_id)
        if job is None:
            raise HTTPException(404, "Job not found")
        return job

    def ensure_enqueueable(specs: list[AssetSpec]) -> None:
        if settings.backend == "sdxl" and any(s.renderer == "sdxl" for s in specs):
            if not (settings.model_dir / MANIFEST_NAME).is_file():
                raise ModelError("Model missing: run prepare-model --accept-model-license first")
        registry = read_json(settings.models_registry) if settings.models_registry.is_file() else {}
        for spec in specs:
            if spec.style == "outlined_casual_v1" and spec.renderer == "sdxl" and not spec.lora_id:
                raise ModelError("Train and register the style LoRA first. No untrained style fallback.")
            if spec.reference_id:
                checked_reference(settings, spec.reference_id)
                if settings.backend == "demo":
                    raise ModelError("Reference conditioning requires --backend sdxl, not demo")
                if spec.reference_mode in {"style", "style_and_shape"} and not (settings.reference_model_dir / REFERENCE_MANIFEST).is_file():
                    raise ModelError("Run: python -m asset_factory prepare-reference-model --accept-model-license")
            if spec.content_reference_id:
                checked_reference(settings, spec.content_reference_id)
            if spec.lora_id and spec.lora_id not in registry:
                raise ModelError(f"Unregistered LoRA: {spec.lora_id}")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/session")
    def session():
        return {"token": session_token}

    @app.get("/api/health")
    def health():
        return {"version": __version__, "backend": settings.backend, "worker_state": worker.state,
                "worker_error": worker.last_error, "current_job": worker.current_job,
                "model_registered": (settings.model_dir / MANIFEST_NAME).is_file(),
                "reference_model_registered": (settings.reference_model_dir / REFERENCE_MANIFEST).is_file(),
                "counts": store.counts(), "outbound_inference": False,
                "notice": "Single-user localhost only; no automatic publication or approval"}

    @app.get("/api/config")
    def config():
        registry = read_json(settings.models_registry) if settings.models_registry.is_file() else {}
        return {"production_style": load_policy(settings), "styles": STYLES, "recipes": public_recipes(), "loras": [{"id": name, "license": value["license"]} for name, value in registry.items()]}

    @app.post("/api/prompts/preview")
    def preview(spec: AssetSpec):
        spec = effective_spec(settings, spec)
        positive, negative = prompt_for(spec)
        return {"positive": positive, "negative": negative,
                "encoding": preview_counts(settings.model_dir, positive, negative, spec.max_prompt_chunks, spec.prompt_encoding),
                "output_kind": spec.output_kind,
                "notice": "Auto uses native SDXL for short prompts, explicit chunking for long ones. No silent truncation or weighting syntax."}

    @app.post("/api/references", status_code=201)
    async def upload_reference(request: Request):
        # Enforce actual streamed size, not only the untrusted Content-Length.
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_UPLOAD_BODY:
                raise HTTPException(413, "Reference upload exceeds 12 MiB JSON limit")
        try:
            upload = ReferenceUpload.model_validate_json(bytes(body))
        except ValidationError as exc:
            raise HTTPException(422, exc.errors(include_input=False, include_context=False)) from exc
        # Image decode/resize and disk writes run off the ASGI event loop.
        from starlette.concurrency import run_in_threadpool
        return await run_in_threadpool(save_reference, settings, upload)

    @app.get("/api/references")
    def references():
        return list_references(settings)

    @app.get("/api/references/{reference_id}/image")
    def reference_image(reference_id: str):
        checked_reference(settings, reference_id)
        return FileResponse(reference_directory(settings, reference_id) / "image.png", media_type="image/png")

    def profile_path(game_id: str):
        if not re.fullmatch(SLUG, game_id):
            raise HTTPException(422, "Invalid game id")
        return inside(settings.profiles_dir, f"{game_id}.json")

    @app.post("/api/profiles/{game_id}")
    def save_profile(game_id: str, profile: ArtProfile):
        path = profile_path(game_id)
        if profile.reference_id:
            checked_reference(settings, profile.reference_id)
        if profile.content_reference_id:
            checked_reference(settings, profile.content_reference_id)
        content = profile.model_dump()
        record = {"game_id": game_id, "saved_at": utc_now(), "profile": content,
                  "profile_hash": digest_json(content)}
        with profile_lock:
            write_json(path, record)
        return record

    @app.get("/api/profiles/{game_id}")
    def get_profile(game_id: str):
        path = profile_path(game_id)
        if not path.is_file():
            raise HTTPException(404, "No saved art profile for this game")
        return read_json(path)

    @app.get("/api/jobs")
    def jobs(limit: int = Query(100, ge=1, le=200), offset: int = Query(0, ge=0)):
        return store.list(limit=limit, offset=offset)

    @app.post("/api/jobs", status_code=202)
    def enqueue(spec: AssetSpec):
        spec = effective_spec(settings, spec)
        ensure_enqueueable([spec])
        return {"job_id": store.enqueue([spec], settings.max_pending)[0]}

    @app.post("/api/plans/color-sorting", status_code=202)
    def plan(request: PlanRequest):
        specs = [effective_spec(settings, s) for s in color_sorting_plan(request)]
        ensure_enqueueable(specs)
        return {"job_ids": store.enqueue(specs, settings.max_pending),
                "note": "Approve jelly_master before requesting recolor jobs"}

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = require_job(job_id)
        return {**job, "events": store.events(job_id)}

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: str):
        require_job(job_id)
        store.cancel(job_id)
        return {"status": "cancelled"}

    @app.post("/api/jobs/{job_id}/review")
    def review(job_id: str, decision: Review):
        job = require_job(job_id)
        policy = load_policy(settings)
        if decision.decision == "approved" and policy and job["spec"].get("style") != policy["style"]:
            raise HTTPException(422, "Old-style jobs cannot be approved under the active style lock")
        if decision.decision == "approved" and job["spec"].get("style") == "outlined_casual_v1" and not decision.style_checked:
            raise HTTPException(422, "Explicit per-asset style approval is required for the trained style")
        # Check the exact pixels being approved, not only the old DB result.
        if decision.decision == "approved" and job["result"]:
            for name in job["result"]["artifacts"]:
                verified_artifact(settings, job["result"], name)
        return store.review(job_id, decision)

    @app.get("/api/jobs/{job_id}/image/{variant}")
    def image(job_id: str, variant: Literal["raw", "rgba", "master", "64", "128", "256", "512"]):
        job = require_job(job_id)
        if not job["result"]:
            raise HTTPException(404, "Image is not ready")
        path = verified_artifact(settings, job["result"], f"{variant}.png")
        return FileResponse(path, media_type="image/png")

    @app.get("/api/jobs/{job_id}/manifest")
    def download_manifest(job_id: str):
        job = require_job(job_id)
        if not job["result"]:
            raise HTTPException(404, "Manifest is not ready")
        result = job["result"]
        path = inside(settings.jobs_dir, result["manifest_path"])
        if not path.is_file() or digest_file(path) != result["manifest_sha256"]:
            raise ModelError("Generation manifest has changed")
        return FileResponse(path, media_type="application/json",
                            filename=f"{job['spec']['asset_id']}_{job_id[:8]}_manifest.json")

    @app.get("/api/jobs/{job_id}/export")
    def export(job_id: str):
        job = require_job(job_id)
        data = build_export(settings, job)
        filename = f"{job['spec']['asset_id']}_{job_id[:8]}.zip"
        return StreamingResponse(data, media_type="application/zip",
                                 headers={"Content-Disposition": f'attachment; filename="{filename}"'})

    from .training.web import install_routes
    install_routes(app, settings)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app
