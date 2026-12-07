from __future__ import annotations

import io
import json
import threading
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError

from asset_factory.api import build_export, create_app
from asset_factory.backends import DemoBackend
from asset_factory.common import digest_file, digest_json, inside, read_json, write_json
from asset_factory.config import Settings
from asset_factory.imaging import fingerprint, find_duplicate, normalized_master, recolor, remove_flat_background, technical_qa
from asset_factory.locking import WorkerLock
from asset_factory.model_registry import MANIFEST_NAME, MODEL_FILES, MODEL_ID, ModelError, checked_lora, prepare_model, register_lora, verify_model
from asset_factory.schema import AssetSpec, PlanRequest, Review, color_sorting_plan
from asset_factory.store import Conflict, Store
from asset_factory.worker import Worker


@pytest.fixture
def settings(tmp_path):
    value = Settings(data_dir=tmp_path / "data", model_dir=tmp_path / "model", backend="demo")
    value.prepare()
    return value


@pytest.fixture
def store(settings):
    return Store(settings.db_path)


def fake_model(path):
    """Tiny TEST FILES, NOT model weights. Never used for actual inference."""
    path.mkdir(parents=True, exist_ok=True)
    for relative in MODEL_FILES:
        target = path / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("test-fixture-only:" + relative)
    hashes = {name: digest_file(path / name) for name in MODEL_FILES}
    manifest = {"repo_id": MODEL_ID, "license_accepted_at": "test", "files_sha256": hashes, "model_hash": digest_json(hashes)}
    write_json(path / MANIFEST_NAME, manifest)
    return manifest


class EligibleFixture(DemoBackend):
    """Test-only backend to exercise review/export gates WITHOUT SDXL weights."""
    def generate(self, spec, progress):
        image, _ = super().generate(spec, progress)
        return image, {"generator": "TEST_FIXTURE_NOT_SDXL", "production_eligible": True}


def complete(settings, store, backend=None, spec=None):
    job_id = store.enqueue([spec or AssetSpec(resolution=768)])[0]
    worker = Worker(settings, store, backend=backend or DemoBackend())
    assert worker.run_one()
    return store.get(job_id)


def approved(settings, store):
    job = complete(settings, store, EligibleFixture())
    assert job["status"] == "ready_for_review"
    return store.review(job["id"], Review(decision="approved", reviewer="CPU test", technical_checked=True, rights_checked=True))


@pytest.mark.parametrize("field,value", [
    ("asset_id", "../../outside"), ("resolution", 4096), ("steps", 0),
    ("seed", -1), ("guidance", float("nan")), ("subject", "Disney branded candy"),
    ("subject", "   "), ("target_color", "#123456"),
])
def test_bad_specs_rejected(field, value):
    with pytest.raises(ValidationError):
        AssetSpec(**{field: value})


def test_recolor_requires_approved_source(store):
    with pytest.raises(Conflict):
        store.enqueue([AssetSpec(renderer="recolor", source_job_id="0"*32, target_color="#cc2233")])


def test_queue_persists_and_crash_recovery_counts_attempts(settings, store):
    job_id = store.enqueue([AssetSpec()])[0]
    assert store.claim()["attempts"] == 1
    fresh = Store(settings.db_path)
    assert fresh.get(job_id)["status"] == "running"
    assert fresh.recover(2) == 1
    assert fresh.get(job_id)["status"] == "queued"
    assert fresh.claim()["attempts"] == 2
    fresh.recover(2)
    assert fresh.get(job_id)["status"] == "failed"
    assert any(event["kind"] == "recovered" for event in fresh.events(job_id))


def test_claim_atomic_across_threads(store):
    ids = set(store.enqueue([AssetSpec(asset_id=f"asset_{i}") for i in range(12)]))
    with ThreadPoolExecutor(max_workers=6) as pool:
        claimed = list(pool.map(lambda _: store.claim(), range(18)))
    actual = [item["id"] for item in claimed if item]
    assert len(actual) == 12
    assert set(actual) == ids


def test_queue_limit_is_atomic(store):
    store.enqueue([AssetSpec()], max_pending=2)
    with pytest.raises(Conflict):
        store.enqueue([AssetSpec(), AssetSpec()], max_pending=2)
    assert store.counts() == {"queued": 1}


def test_batch_rolls_back_when_one_source_is_invalid(store):
    with pytest.raises(Conflict):
        store.enqueue([AssetSpec(), AssetSpec(renderer="recolor", source_job_id="f"*32, target_color="#abcdef")])
    assert store.counts() == {}


def test_cancel_only_queued(store):
    job_id = store.enqueue([AssetSpec()])[0]
    store.cancel(job_id)
    assert store.get(job_id)["status"] == "cancelled"
    with pytest.raises(Conflict):
        store.cancel(job_id)


def test_worker_os_lock_exclusive(settings):
    with WorkerLock(settings.data_dir / "test.lock"):
        with pytest.raises(RuntimeError):
            with WorkerLock(settings.data_dir / "test.lock"):
                pass
    with WorkerLock(settings.data_dir / "test.lock"):
        pass


def test_cutout_preserves_enclosed_white_detail():
    image = Image.new("RGB", (128, 128), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 30, 98, 98), fill="red")
    draw.rectangle((50, 50, 75, 75), fill="white")
    rgba, info = remove_flat_background(image, 35, 25, "white")
    arr = np.asarray(rgba)
    assert arr[0, 0, 3] == 0
    assert arr[60, 60, 3] == 255
    assert arr[40, 40, 3] == 255
    assert technical_qa(rgba, info)["passed"]


def test_cutout_rejects_blank_image():
    rgba, info = remove_flat_background(Image.new("RGB", (128,128), "white"),35,25,"white")
    qa = technical_qa(rgba, info)
    assert not qa["passed"]
    assert "foreground_missing_or_too_small" in qa["issues"]


def test_cutout_rejects_crop():
    image = Image.new("RGBA", (128,128), (0,0,0,0))
    ImageDraw.Draw(image).rectangle((0,20,80,110),fill="red")
    qa=technical_qa(image)
    assert "foreground_touches_canvas_edge" in qa["issues"]


def test_resize_and_recolor_preserve_alpha():
    image=Image.new("RGBA",(128,64),(0,0,0,0))
    ImageDraw.Draw(image).ellipse((20,10,110,55),fill=(200,30,50,255))
    master=normalized_master(image)
    tinted=recolor(master,"#3366ff")
    assert master.size == (512,512)
    assert np.array_equal(np.asarray(master)[:,:,3],np.asarray(tinted)[:,:,3])
    assert not np.array_equal(np.asarray(master)[:,:,:3],np.asarray(tinted)[:,:,:3])
    assert master.getpixel((0,0))[3] == 0


def test_duplicate_color_variants_not_always_rejected():
    one={"dhash":"0000000000000000","mean_rgb":[230,30,40]}
    same={"job_id":"test","dhash":"0000000000000001","mean_rgb":[232,30,40]}
    other={"job_id":"test2","dhash":"0000000000000000","mean_rgb":[30,50,230]}
    assert find_duplicate(one,[same]) == "test"
    assert find_duplicate(one,[other]) is None


def test_demo_produces_pngs_but_cannot_be_approved(settings,store):
    job=complete(settings,store)
    assert job["status"] == "ready_for_review"
    for size in (64,128,256,512):
        path=inside(settings.jobs_dir,job["result"]["artifacts"][f"{size}.png"]["path"])
        with Image.open(path) as image:
            assert image.size == (size,size)
            assert image.mode == "RGBA"
    with pytest.raises(Conflict,match="Demo"):
        store.review(job["id"],Review(decision="approved",reviewer="Test",technical_checked=True,rights_checked=True))


def test_successful_review_export_and_recolor_using_fixture(settings,store):
    source=approved(settings,store)
    package=build_export(settings,source)
    with zipfile.ZipFile(package) as archive:
        assert f"{source['spec']['asset_id']}/256.png" in archive.namelist()
        review=json.loads(archive.read(f"{source['spec']['asset_id']}/approval.json"))
        assert review["rights_checked"] is True
    spec=AssetSpec(asset_id="blue_variant",renderer="recolor",source_job_id=source["id"],target_color="#2652cc",resolution=768)
    variant=complete(settings,store,EligibleFixture(),spec)
    assert variant["status"] == "ready_for_review"
    assert variant["result"]["provenance"]["transformations"][0]["source_job_id"] == source["id"]
    assert variant["result"]["prompt"] is None


def test_export_blocks_unreviewed_and_modified_output(settings,store):
    job=complete(settings,store,EligibleFixture())
    with pytest.raises(Conflict):
        build_export(settings,job)
    job=store.review(job["id"],Review(decision="approved",reviewer="Test",technical_checked=True,rights_checked=True))
    item=job["result"]["artifacts"]["256.png"]
    inside(settings.jobs_dir,item["path"]).write_bytes(b"tampered")
    with pytest.raises(ModelError,match="changed"):
        build_export(settings,job)


def test_duplicate_job_goes_to_qa_failed(settings,store):
    complete(settings,store,EligibleFixture())
    duplicate=complete(settings,store,EligibleFixture())
    assert duplicate["status"] == "qa_failed"
    assert "possible_duplicate_within_this_game" in duplicate["result"]["qa"]["issues"]
    with pytest.raises(Conflict):
        store.review(duplicate["id"],Review(decision="approved",reviewer="Test",technical_checked=True,rights_checked=True))


def test_worker_retries_are_bounded(settings,store):
    class Broken(DemoBackend):
        def generate(self,*args):
            raise RuntimeError("simulated transient failure")
    job_id=store.enqueue([AssetSpec()])[0]
    worker=Worker(settings,store,backend=Broken())
    assert worker.run_one()
    assert store.get(job_id)["status"] == "queued"
    assert worker.run_one()
    assert store.get(job_id)["status"] == "failed"
    assert not worker.run_one()


def test_permanent_config_error_is_not_retried(settings,store):
    class Broken(DemoBackend):
        def generate(self,*args):
            raise ModelError("missing GPU")
    job_id=store.enqueue([AssetSpec()])[0]
    Worker(settings,store,backend=Broken()).run_one()
    assert store.get(job_id)["status"] == "failed"
    assert store.get(job_id)["attempts"] == 1


def test_review_requires_both_checkboxes():
    with pytest.raises(ValidationError):
        Review(decision="approved",reviewer="Test",technical_checked=True,rights_checked=False)


def test_model_verification_detects_tampering(settings):
    fake_model(settings.model_dir)
    assert verify_model(settings.model_dir)["repo_id"] == MODEL_ID
    (settings.model_dir / "unet/config.json").write_text("modified")
    with pytest.raises(ModelError,match="changed"):
        verify_model(settings.model_dir)


def test_prepare_model_requires_explicit_license_acceptance(settings):
    with pytest.raises(ModelError,match="license"):
        prepare_model(settings.model_dir,False)


def test_lora_registration_and_hashes(settings,tmp_path):
    base=fake_model(settings.model_dir)
    weights=tmp_path / "test.safetensors"
    weights.write_bytes(b"TEST ONLY NOT REAL LORA")
    license_file=tmp_path / "license.txt"
    license_file.write_text("TEST LICENSE")
    dataset=tmp_path / "dataset.json"
    write_json(dataset,{"dataset_id":"test","items":[{"source":"own art test","license":"test","rights_to_train":True,"sha256":"0"*64}]})
    register_lora(settings,"style_v1",weights,license_file,dataset,"test",True)
    item=checked_lora(settings,"style_v1",base["model_hash"])
    assert item["rights_confirmed_by_operator"] is True
    inside(settings.data_dir,item["weights"]).write_bytes(b"modified")
    with pytest.raises(ModelError):
        checked_lora(settings,"style_v1",base["model_hash"])


def test_api_security_and_schema(settings):
    app=create_app(settings,start_worker=False)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        assert client.get("/static/app.js").status_code == 200
        token=client.get("/api/session").json()["token"]
        assert client.post("/api/jobs",json={}).status_code == 403
        headers={"X-Factory-Token":token}
        assert client.post("/api/jobs",headers={**headers,"Origin":"https://evil.invalid"},json={}).status_code == 403
        assert client.post("/api/jobs",headers=headers,json={"asset_id":"../x"}).status_code == 422
        response=client.post("/api/jobs",headers=headers,json=AssetSpec().model_dump())
        assert response.status_code == 202
        job_id=response.json()["job_id"]
        assert client.get(f"/api/jobs/{job_id}").json()["status"] == "queued"
        assert client.get(f"/api/jobs/{job_id}/export").status_code == 409
        assert client.get("/api/jobs/not-a-job").status_code == 404
        assert client.get("/api/health",headers={"Host":"attacker.invalid"}).status_code == 400
        assert client.post(f"/api/jobs/{job_id}/cancel",headers=headers,json={}).status_code == 200


def test_api_planner_and_model_missing(settings):
    with TestClient(create_app(settings,start_worker=False)) as client:
        token=client.get("/api/session").json()["token"]
        response=client.post("/api/plans/color-sorting",json=PlanRequest().model_dump(),headers={"X-Factory-Token":token})
        assert response.status_code == 202
        assert len(response.json()["job_ids"]) == 4
    settings2=Settings(data_dir=settings.data_dir,model_dir=settings.model_dir,backend="sdxl")
    with TestClient(create_app(settings2,start_worker=False)) as client:
        token=client.get("/api/session").json()["token"]
        response=client.post("/api/jobs",json={},headers={"X-Factory-Token":token})
        assert response.status_code == 409
        assert "Model missing" in response.json()["detail"]


def test_path_escape_and_settings_validation(settings,tmp_path):
    with pytest.raises(ValueError):
        inside(settings.data_dir,"../../outside")
    with pytest.raises(ValueError):
        Settings(data_dir=tmp_path / "bad",host="0.0.0.0").prepare()


def test_atomic_json_and_deterministic_planner(tmp_path):
    path=tmp_path / "manifest.json"
    write_json(path,{"a":1})
    write_json(path,{"a":2})
    assert read_json(path) == {"a":2}
    assert not path.with_suffix(".json.tmp").exists()
    request=PlanRequest(seed=10)
    assert [s.seed for s in color_sorting_plan(request)] == [10,11,12,13]


def test_sdxl_call_contract_with_mock_pipeline_not_real_inference(settings,monkeypatch):
    import sys
    import types
    from contextlib import nullcontext
    from asset_factory.backends import SDXLBackend
    fake_model(settings.model_dir)
    captures={}
    class Generator:
        def __init__(self,device):
            captures['generator_device']=device
        def manual_seed(self,seed):
            captures['seed']=seed
            return self
    fake_torch=types.SimpleNamespace(
        float16='test-fp16', Generator=Generator, inference_mode=nullcontext,
        version=types.SimpleNamespace(cuda='MOCK'),
        cuda=types.SimpleNamespace(is_available=lambda:True,reset_peak_memory_stats=lambda:None,
                                  get_device_name=lambda i:'MOCK GPU',max_memory_allocated=lambda:123),
    )
    class Pipeline:
        scheduler=types.SimpleNamespace(config={'test':True})
        @classmethod
        def from_pretrained(cls,path,**kwargs):
            captures['load']=kwargs
            return cls()
        def enable_vae_tiling(self):
            captures['tiling']=True
        def enable_model_cpu_offload(self):
            captures['offload']=True
        def __call__(self,**kwargs):
            captures['inference']=kwargs
            assert kwargs['callback_on_step_end'](self,0,None,{}) == {}
            return types.SimpleNamespace(images=[Image.new('RGB',(768,768),'white')])
    monkeypatch.setitem(sys.modules,'torch',fake_torch)
    monkeypatch.setitem(sys.modules,'diffusers',types.SimpleNamespace(StableDiffusionXLPipeline=Pipeline))
    for name in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','HF_HUB_DISABLE_TELEMETRY','DO_NOT_TRACK','TOKENIZERS_PARALLELISM'):
        monkeypatch.setenv(name,'test-original')
    # The backend integration contract now passes embeddings, not truncatable strings.
    monkeypatch.setattr("asset_factory.backends.prepare_prompt_inputs", lambda *args: (
        {"prompt_embeds": "POS", "negative_prompt_embeds": "NEG",
         "pooled_prompt_embeds": "POOL", "negative_pooled_prompt_embeds": "NEGPOOL"},
        {"chunks": 2, "truncated": False}))
    image,metadata=SDXLBackend(settings).generate(AssetSpec(resolution=768,seed=456),lambda x:None)
    assert captures['load']['local_files_only'] is True
    assert captures['load']['use_safetensors'] is True
    assert captures['load']['variant'] == 'fp16'
    assert captures['offload'] is True and captures['tiling'] is True
    assert captures['generator_device'] == 'cpu' and captures['seed'] == 456
    assert image.size == (768,768)
    assert metadata['gpu'] == 'MOCK GPU'

    assert captures['inference']['prompt_embeds'] == 'POS'
    assert 'prompt' not in captures['inference']
    assert metadata['prompt_encoding']['truncated'] is False
