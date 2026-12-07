from __future__ import annotations

import base64
import binascii
import json
from pathlib import Path

from fastapi import HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from ..common import read_json
from ..references import MAX_UPLOAD_BODY
from .dataset import ItemReview, image_path, import_image, prepare_dataset, scan, update_review, workspace_for


def install_routes(app, settings) -> None:
    workspace = workspace_for(settings)
    static = Path(__file__).resolve().parents[1] / "static"

    def run(function, *args):
        try:
            return function(*args)
        except (ValueError, OSError, RuntimeError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @app.get("/training")
    def training_page():
        return FileResponse(static / "training.html")

    @app.post("/api/training/scan")
    def scan_images():
        return run(scan, workspace)

    @app.post("/api/training/prepare")
    def prepare_images():
        return run(prepare_dataset, workspace)

    @app.post("/api/training/images", status_code=201)
    async def upload(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            body.extend(chunk)
            if len(body) > MAX_UPLOAD_BODY:
                raise HTTPException(413, "Training image upload too large")
        try:
            value = json.loads(body)
            if set(value) != {"filename", "image_base64"} or not isinstance(value["filename"], str):
                raise ValueError("Expected filename and image_base64")
            image = base64.b64decode(value["image_base64"], validate=True)
        except (TypeError, ValueError, binascii.Error) as exc:
            raise HTTPException(422, "Invalid image upload") from exc
        return await run_in_threadpool(run, import_image, workspace, value["filename"], image)

    @app.get("/api/training/images/{item_id}")
    def get_image(item_id: str):
        return FileResponse(run(image_path, workspace, item_id))

    @app.post("/api/training/reviews/{item_id}")
    def review(item_id: str, item: ItemReview):
        return run(update_review, workspace, item_id, item)

    @app.get("/api/training/runs")
    def runs():
        records = []
        for file in sorted((workspace / "runs").glob("*/run.json"), reverse=True)[:20]:
            try:
                records.append(read_json(file))
            except (ValueError, OSError):
                continue
        return {"runs": records}
