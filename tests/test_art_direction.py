"""CPU tests and mocked pipeline contracts. NOT real SDXL visual-quality tests."""
from __future__ import annotations

import base64
import io
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw
from pydantic import ValidationError

from asset_factory.api import create_app
from asset_factory.common import digest_file, digest_json, write_json
from asset_factory.config import Settings
from asset_factory.long_prompts import counts_from_tokens, encode_long_prompts, padded_ids, tokenize_all
from asset_factory.model_registry import ModelError
from asset_factory.reference_models import (AUX_FILES, MANIFEST, REPO, WEIGHT_FILES,
                                          prepare_reference_model, verify_reference_model)
from asset_factory.references import (MAX_IMAGE_BYTES, ReferenceUpload, checked_reference,
                                      load_reference, save_reference)
from asset_factory.schema import ArtProfile, AssetSpec, PlanRequest, color_sorting_plan, prompt_for
from asset_factory.store import Store
from asset_factory.worker import Worker


@pytest.fixture
def settings(tmp_path):
    value = Settings(data_dir=tmp_path / 'data', model_dir=tmp_path / 'model', backend='demo')
    value.prepare()
    return value


def fixture_upload(**extra):
    image=Image.new('RGBA',(180,120),(0,0,0,0))
    ImageDraw.Draw(image).rectangle((35,25,135,95),fill=(10,200,90,255))
    buf=io.BytesIO(); image.save(buf,format='PNG')
    return ReferenceUpload(filename='own_fixture.png',image_base64=base64.b64encode(buf.getvalue()).decode(),
                           source='Own geometric test fixture',license='Test fixture only',
                           rights_confirmed=extra.pop('rights_confirmed',True),**extra)


def test_long_text_and_art_direction():
    text='original lantern with a broad handle and clear edges. '*50
    spec=AssetSpec(subject=text,style='comic_bold_2d',theme='clockwork forest',palette='gold and turquoise')
    positive,negative=prompt_for(spec)
    assert spec.subject in positive
    assert 'thick dark ink outlines' in positive and 'clockwork forest' in positive
    assert '3D render' in negative
    assert len(spec.subject)>240
    with pytest.raises(ValidationError): AssetSpec(subject='x'*6001)


@pytest.mark.parametrize('kind',['framed_icon','illustration'])
def test_opaque_prompts_do_not_request_white_keying(kind):
    positive,negative=prompt_for(AssetSpec(output_kind=kind))
    assert 'uniform pure white background' not in positive
    assert 'complex background' not in negative
    assert 'frame,' not in negative


@pytest.mark.parametrize('kwargs',[
    {'reference_mode':'style'}, {'reference_id':'a'*32},
    {'reference_id':'../test','reference_mode':'style'},
    {'max_prompt_chunks':17}, {'denoise_strength':0}, {'reference_scale':2},
    {'renderer':'recolor','source_job_id':'a'*32,'target_color':'#123456','output_kind':'illustration'},
])
def test_invalid_specs(kwargs):
    with pytest.raises(ValidationError): AssetSpec(**kwargs)


def test_short_negative_text_allowed():
    assert AssetSpec(negative_prompt='3D').negative_prompt=='3D'


def test_old_specs_keep_prop_defaults():
    spec=AssetSpec.model_validate({'subject':'one blue pebble','style':'casual_2d'})
    assert spec.output_kind=='transparent_prop' and spec.reference_mode=='none'
    assert 'uniform pure white background' in prompt_for(spec)[0]


def test_plan_preserves_theme_palette():
    jobs=color_sorting_plan(PlanRequest(style='comic_bold_2d',theme='clockwork forest',palette='gold'))
    assert all(s.theme=='clockwork forest' and s.palette=='gold' for s in jobs)


def test_reference_roundtrip_and_tamper_detection(settings):
    item=save_reference(settings,fixture_upload())
    assert checked_reference(settings,item['id'])==item
    spec=AssetSpec(reference_mode='img2img',reference_id=item['id'],resolution=768)
    image,metadata=load_reference(settings,spec)
    assert image.size==(768,768) and image.mode=='RGB'
    assert image.getpixel((0,0))==(255,255,255)
    assert metadata['mode']=='img2img'
    (settings.references_dir / item['id'] / 'image.png').write_bytes(b'tamper')
    with pytest.raises(ModelError,match='changed'): checked_reference(settings,item['id'])


def test_upload_requires_rights(settings):
    with pytest.raises(ModelError,match='Confirm rights'):
        save_reference(settings,fixture_upload(rights_confirmed=False))


def test_reject_invalid_image_and_id(settings):
    upload=fixture_upload(); upload.image_base64=base64.b64encode(b'not an image').decode()
    with pytest.raises(ModelError): save_reference(settings,upload)
    with pytest.raises(ModelError): checked_reference(settings,'../../x')


def test_profile_api_and_reference_persist(settings):
    app=create_app(settings,start_worker=False)
    with TestClient(app) as client:
        headers={'X-Factory-Token':client.get('/api/session').json()['token']}
        response=client.post('/api/references',headers=headers,json=fixture_upload().model_dump())
        assert response.status_code==201, response.text
        item=response.json()
        assert client.get(f"/api/references/{item['id']}/image").status_code==200
        assert client.get('/api/references').json()[0]['id']==item['id']
        profile=ArtProfile(theme='clockwork forest',reference_mode='style',reference_id=item['id'])
        response=client.post('/api/profiles/my_game',headers=headers,json=profile.model_dump())
        assert response.status_code==200,response.text
        assert client.get('/api/profiles/my_game').json()['profile']['theme']=='clockwork forest'
        # Demo must never claim to have conditioned on an actual reference.
        spec=AssetSpec(reference_mode='img2img',reference_id=item['id'])
        assert client.post('/api/jobs',headers=headers,json=spec.model_dump()).status_code==409
        assert client.post('/api/references',headers=headers,json={'unexpected':True}).status_code==422
        assert client.post('/api/references',json=fixture_upload().model_dump()).status_code==403
        assert client.get('/api/profiles/missing').status_code==404
    with TestClient(create_app(settings,start_worker=False)) as client:
        assert client.get('/api/profiles/my_game').json()['profile']['reference_id']==item['id']


def test_prompt_preview_without_model_no_gpu(settings):
    with TestClient(create_app(settings,start_worker=False)) as client:
        headers={'X-Factory-Token':client.get('/api/session').json()['token']}
        response=client.post('/api/prompts/preview',headers=headers,json=AssetSpec(output_kind='framed_icon').model_dump())
        assert response.status_code==200
        assert 'single large readable central symbol' in response.json()['positive']
        assert response.json()['encoding']['available'] is False


def test_opaque_worker_keeps_background_and_has_no_prop_padding(settings):
    store=Store(settings.db_path)
    job_id=store.enqueue([AssetSpec(output_kind='framed_icon',resolution=768)])[0]
    assert Worker(settings,store).run_one()
    job=store.get(job_id)
    assert job['status']=='ready_for_review'
    result=job['result']
    assert result['keying'] is None and result['engine_metadata']['alpha']=='opaque'
    assert result['engine_metadata']['padding_fraction']==0
    path=settings.jobs_dir / result['artifacts']['512.png']['path']
    with Image.open(path) as image:
        assert image.getchannel('A').getextrema()==(255,255)
        assert image.getpixel((0,0))==(255,255,255,255)


class FakeTokenizer:
    """One integer token per whitespace word, deliberately NOT a real tokenizer."""
    model_max_length=77
    bos_token_id=1000
    eos_token_id=1001
    pad_token_id=0
    def __call__(self,text,**kwargs):
        assert kwargs['truncation'] is False
        return types.SimpleNamespace(input_ids=list(range(1,len(text.split())+1)))


def test_chunk_boundaries_no_token_loss():
    tok=FakeTokenizer(); original=list(range(1,202))
    rows,weights=padded_ids(original,tok,3)
    assert len(rows)==3 and all(len(row)==77 for row in rows)
    assert weights==[75,75,51]
    assert [v for row,weight in zip(rows,weights) for v in row[1:weight+1]]==original
    tokens=tokenize_all([tok,tok],'a '*201,'bad')
    assert counts_from_tokens(tokens,3)['chunks']==3
    with pytest.raises(ModelError,match='Nothing was truncated'): counts_from_tokens(tokens,2)


def test_chunked_tensors_with_real_cpu_torch_not_sdxl():
    import torch
    class Encoder:
        dtype=torch.float32
        def __init__(self,width,pooled=False): self.width=width;self.pooled=pooled;self.calls=[]
        def __call__(self,ids,**kwargs):
            self.calls.append(ids.clone())
            hidden=ids.float()[...,None].repeat(1,1,self.width)
            return types.SimpleNamespace(hidden_states=[hidden*0,hidden,hidden*2],text_embeds=ids.float().mean(1)[:,None].repeat(1,7))
    one,two=Encoder(3),Encoder(5,True)
    pipe=types.SimpleNamespace(tokenizer=FakeTokenizer(),tokenizer_2=FakeTokenizer(),
                              text_encoder=one,text_encoder_2=two,_execution_device='cpu')
    embeds,meta=encode_long_prompts(pipe,'a '*201,'bad',4)
    assert embeds['prompt_embeds'].shape==(1,231,8)
    assert embeds['negative_prompt_embeds'].shape==(1,231,8)
    assert embeds['pooled_prompt_embeds'].shape==(1,7)
    assert embeds['negative_pooled_prompt_embeds'].shape==(1,7)
    assert meta['chunks']==3 and meta['truncated'] is False
    assert len(one.calls)==3 and all(x.shape==(2,77) for x in one.calls)
    # Last positive token survived the native 77-position window.
    assert embeds['prompt_embeds'][0,154+51,0].item()==201
    assert torch.isfinite(embeds['pooled_prompt_embeds']).all()
    # For an empty negative prompt only the first empty chunk contributes to pooling.
    empty,meta=encode_long_prompts(pipe,'a '*90,'',4)
    assert torch.isfinite(empty['negative_pooled_prompt_embeds']).all()


def test_reference_manifest_and_acceptance(settings):
    with pytest.raises(ModelError,match='licenses'): prepare_reference_model(settings.reference_model_dir,False)
    directory=settings.reference_model_dir; directory.mkdir(parents=True)
    for name in WEIGHT_FILES+AUX_FILES:
        path=directory/name; path.parent.mkdir(parents=True,exist_ok=True);path.write_text('TEST FIXTURE ONLY')
    hashes={name:digest_file(directory/name) for name in WEIGHT_FILES+AUX_FILES}
    write_json(directory/MANIFEST,{'repo_id':REPO,'license_accepted_at':'test','files_sha256':hashes,'model_hash':digest_json(hashes)})
    assert verify_reference_model(directory)['repo_id']==REPO
    (directory/WEIGHT_FILES[1]).write_text('changed')
    with pytest.raises(ModelError,match='changed'): verify_reference_model(directory)


@pytest.mark.parametrize('mode',['style','img2img'])
def test_reference_backend_call_contract(settings,monkeypatch,mode):
    """All SDXL/vision forward calls are mocked; this is NOT a GPU test."""
    from asset_factory.backends import SDXLBackend
    capture={}
    class Generator:
        def __init__(self,**kwargs): pass
        def manual_seed(self,seed): return self
    fake_torch=types.SimpleNamespace(Generator=Generator,inference_mode=nullcontext,version=types.SimpleNamespace(cuda='MOCK'),
        cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda:None,get_device_name=lambda n:'MOCK',max_memory_allocated=lambda:0))
    monkeypatch.setitem(sys.modules,'torch',fake_torch)
    class Pipeline:
        scheduler=types.SimpleNamespace(config={})
        def set_ip_adapter_scale(self,scale):capture['scale']=scale
        def __call__(self,**kwargs):
            capture.update(kwargs)
            kwargs['callback_on_step_end'](self,0,None,{})
            return types.SimpleNamespace(images=[Image.new('RGB',(768,768))])
    backend=SDXLBackend(settings);backend.pipe=Pipeline();backend.manifest={}
    monkeypatch.setattr(backend,'_load',lambda mode:None)
    monkeypatch.setattr('asset_factory.backends.prepare_prompt_inputs',lambda *a:({'prompt_embeds':'POS','negative_prompt_embeds':'NEG','pooled_prompt_embeds':'P','negative_pooled_prompt_embeds':'NP'},{'chunks':3,'truncated':False}))
    item=save_reference(settings,fixture_upload())
    spec=AssetSpec(reference_id=item['id'],reference_mode=mode,resolution=768)
    image,meta=backend.generate(spec,lambda n:None)
    assert image.size==(768,768)
    assert meta['reference']['image_sha256']==item['image_sha256']
    assert 'prompt' not in capture and capture['prompt_embeds']=='POS'
    if mode=='style':
        assert capture['scale']=={'up':{'block_0':[0.0,0.65,0.0]}}
        assert capture['ip_adapter_image'].size==(768,768)
        assert 'image' not in capture
    else:
        assert capture['image'].size==(768,768) and capture['strength']==0.65
        assert 'ip_adapter_image' not in capture and 'width' not in capture


def test_style_loader_uses_local_safe_weights_before_offload(settings,monkeypatch):
    from asset_factory.backends import SDXLBackend
    events=[]
    class Pipe:
        @classmethod
        def from_pretrained(cls,path,**kwargs):
            assert kwargs['local_files_only'] and kwargs['use_safetensors']
            events.append('base');return cls()
        def register_modules(self,**kwargs):events.append('register-vision')
        def load_ip_adapter(self,path,**kwargs):
            assert kwargs['weight_name'].endswith('.safetensors')
            assert kwargs['local_files_only'] is True and kwargs['image_encoder_folder'] is None
            events.append('adapter')
        def enable_vae_tiling(self):pass
        def enable_model_cpu_offload(self):events.append('offload')
        def remove_all_hooks(self):events.append('remove-hooks')
    class Vision:
        @classmethod
        def from_pretrained(cls,path,**kwargs):
            assert kwargs['local_files_only'] and kwargs['use_safetensors']
            assert str(path).endswith('models/image_encoder')
            events.append('vision');return cls()
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(float16='FP16',cuda=types.SimpleNamespace(is_available=lambda:True,empty_cache=lambda:None)))
    monkeypatch.setitem(sys.modules,'diffusers',types.SimpleNamespace(StableDiffusionXLPipeline=Pipe))
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(CLIPVisionModelWithProjection=Vision,CLIPImageProcessor=lambda:object()))
    monkeypatch.setattr('asset_factory.backends.verify_model',lambda p:{'model_hash':'test'})
    monkeypatch.setattr('asset_factory.backends.verify_reference_model',lambda p:{'model_hash':'ref-test'})
    backend=SDXLBackend(settings)
    backend._load('style')
    assert events==['base','vision','register-vision','adapter','offload']
    backend._load('style');assert events.count('base')==1
    backend._load('none')
    assert events[-3:]==['remove-hooks','base','offload']
    assert backend.reference_manifest is None


def test_upload_body_limit_and_cross_origin(settings):
    with TestClient(create_app(settings,start_worker=False)) as client:
        headers={'X-Factory-Token':client.get('/api/session').json()['token']}
        response=client.post('/api/references',headers={**headers,'Content-Length':str(13*1024*1024)},content=b'{}')
        assert response.status_code==413
        response=client.post('/api/references',headers={**headers,'Origin':'https://foreign.invalid'},content=b'{}')
        assert response.status_code==403
