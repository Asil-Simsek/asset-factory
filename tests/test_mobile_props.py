"""V1.2 regression tests. Diffusion/vision inference is mocked, not quality tested."""
from __future__ import annotations

import base64
import io
import sys
import types
from contextlib import nullcontext

import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pydantic import ValidationError

from asset_factory.api import create_app
from asset_factory.backends import SDXLBackend
from asset_factory.common import write_json
from asset_factory.config import Settings
from asset_factory.long_prompts import encoding_plan, prepare_prompt_inputs
from asset_factory.model_registry import MANIFEST_NAME, ModelError
from asset_factory.reference_models import MANIFEST as REFERENCE_MANIFEST
from asset_factory.references import ReferenceUpload, save_reference
from asset_factory.schema import ArtProfile, AssetSpec, prompt_for
from asset_factory.store import Store
from asset_factory.worker import Worker


@pytest.fixture
def settings(tmp_path):
    s=Settings(data_dir=tmp_path/'data',model_dir=tmp_path/'models'/'base',backend='sdxl')
    s.prepare()
    return s


def ref(settings, color):
    buf=io.BytesIO();Image.new('RGB',(160,100),color).save(buf,format='PNG')
    return save_reference(settings,ReferenceUpload(filename='owned_fixture.png',source='Own test fixture',
        license='Test fixture only',rights_confirmed=True,image_base64=base64.b64encode(buf.getvalue()).decode()))['id']


@pytest.mark.parametrize('kwargs',[
    {'reference_mode':'style_and_shape','reference_id':'a'*32},
    {'reference_mode':'style_and_shape','content_reference_id':'b'*32},
    {'reference_mode':'style','reference_id':'a'*32,'content_reference_id':'b'*32},
    {'reference_mode':'none','content_reference_id':'b'*32},
    {'reference_mode':'style_and_shape','reference_id':'a'*32,'content_reference_id':'../evil'},
    {'reference_routing':'invalid'}, {'prompt_encoding':'silent-truncation'},
    {'reference_image_path':'C:/secret.png'}, {'subject':'one chest','width':1024},
])
def test_invalid_new_inputs(kwargs):
    with pytest.raises(ValidationError): AssetSpec(**kwargs)


def test_dual_and_legacy_schema_roundtrips():
    s=AssetSpec(style='mobile_casual_prop_v1',reference_mode='style_and_shape',reference_id='a'*32,
                content_reference_id='b'*32,reference_routing='full',denoise_strength=.3,prompt_encoding='native')
    assert AssetSpec.model_validate_json(s.model_dump_json())==s
    assert AssetSpec(reference_mode='img2img',reference_id='a'*32).content_reference_id is None
    same=s.model_copy(update={'content_reference_id':'a'*32})
    assert AssetSpec.model_validate(same.model_dump()).content_reference_id=='a'*32


@pytest.mark.parametrize('subject',['one golden key','one blue potion bottle','one treasure chest'])
def test_recipe_is_subject_first_not_chest_materials(subject):
    positive,negative=prompt_for(AssetSpec(style='mobile_casual_prop_v1',subject=subject))
    assert positive.startswith(subject)
    assert 'smooth painted shading' in positive and 'bold clean dark outline' in positive
    assert 'polished wood' not in positive and 'turquoise metal bands' not in positive
    assert '3D render' not in negative
    assert 'uniform' not in negative


@pytest.mark.parametrize('kind',['framed_icon','illustration'])
def test_mobile_opaque_keeps_background(kind):
    positive,negative=prompt_for(AssetSpec(style='mobile_casual_prop_v1',output_kind=kind))
    assert 'plain pure white background' not in positive
    assert 'cast shadow' not in negative and 'scenery' not in negative


class Tokenizer:
    model_max_length=77
    def __call__(self,text,**kwargs):
        assert kwargs['truncation'] is False
        return types.SimpleNamespace(input_ids=list(range(len(text.split()))))


def test_short_prompt_uses_native_without_custom_encoder_calls():
    pipe=types.SimpleNamespace(tokenizer=Tokenizer(),tokenizer_2=Tokenizer())
    args,metadata=prepare_prompt_inputs(pipe,'one chunky key','blur',8,'auto')
    assert args=={'prompt':'one chunky key','negative_prompt':'blur'}
    assert metadata['method']=='sdxl-native' and metadata['warning'] is None
    assert not metadata['truncated']


@pytest.mark.parametrize('mode',['auto','native'])
def test_75_token_native_boundary(mode):
    tokens=[[[1]*75,[1]*10],[[1]*75,[1]]]
    assert encoding_plan(tokens,8,mode)['method']=='sdxl-native'


def test_76_token_native_errors_auto_chunks():
    tokens=[[[1]*76,[1]],[[1]*76,[1]]]
    with pytest.raises(ModelError,match='Nothing was truncated'): encoding_plan(tokens,8,'native')
    result=encoding_plan(tokens,8,'auto')
    assert result['chunks']==2 and result['warning']
    assert encoding_plan([[[1],[1]],[[1],[1]]],8,'chunked')['method']!='sdxl-native'
    with pytest.raises(ModelError): encoding_plan(tokens,1,'auto')


def test_negative_prompt_can_exceed_native_limit():
    with pytest.raises(ModelError,match='76'):
        encoding_plan([[[1],[1]*76],[[1],[1]*2]],8,'native')


@pytest.mark.parametrize('mode',['none','style','img2img','style_and_shape'])
@pytest.mark.parametrize('routing',['style_only','full'])
def test_backend_reference_routing_and_distinct_inputs(settings,monkeypatch,mode,routing):
    primary=ref(settings,(210,20,30)) if mode!='none' else None
    content=ref(settings,(20,30,210)) if mode=='style_and_shape' else None
    calls={}; scales=[]
    class Generator:
        def __init__(self,**kw): assert kw['device']=='cpu'
        def manual_seed(self,seed): return self
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(Generator=Generator,inference_mode=nullcontext,
        version=types.SimpleNamespace(cuda='MOCK'),cuda=types.SimpleNamespace(reset_peak_memory_stats=lambda:None,
        get_device_name=lambda i:'MOCK',max_memory_allocated=lambda:0)))
    class Pipe:
        scheduler=types.SimpleNamespace(config={})
        def set_ip_adapter_scale(self,value):scales.append(value)
        def __call__(self,**kwargs):
            calls.update(kwargs);kwargs['callback_on_step_end'](self,0,None,{})
            return types.SimpleNamespace(images=[Image.new('RGB',(768,768))])
    backend=SDXLBackend(settings);backend.pipe=Pipe();backend.manifest={}
    monkeypatch.setattr(backend,'_load',lambda mode:None)
    monkeypatch.setattr('asset_factory.backends.prepare_prompt_inputs',lambda *a:({'prompt':'one key','negative_prompt':'blur'},{'method':'sdxl-native','truncated':False}))
    spec=AssetSpec(reference_mode=mode,reference_id=primary,content_reference_id=content,
                   reference_routing=routing,denoise_strength=.3,steps=32,resolution=768)
    image,meta=backend.generate(spec,lambda n:None)
    assert calls['prompt']=='one key' and image.size==(768,768)
    if mode in {'style','style_and_shape'}:
        assert calls['ip_adapter_image'].getpixel((384,384))==(210,20,30)
        assert scales[-1]==(.65 if routing=='full' else {'up':{'block_0':[0.,.65,0.]}})
        assert meta['references']['style']['id']==primary
    else:
        assert 'ip_adapter_image' not in calls and not scales
    if mode in {'img2img','style_and_shape'}:
        assert calls['strength']==.3 and 'width' not in calls
        assert calls['image'].getpixel((384,384))==((20,30,210) if content else (210,20,30))
        assert meta['references']['content']['id']==(content or primary)
        assert meta['effective_denoising_steps_estimate']==9
    else:
        assert 'image' not in calls and calls['width']==768
    if mode=='style_and_shape':
        assert calls['image'] is not calls['ip_adapter_image']


def test_combined_load_is_single_img2img_pipeline_and_switch_cleans_hooks(settings,monkeypatch):
    events=[]
    class Pipe:
        @classmethod
        def from_pretrained(cls,path,**kwargs):
            assert kwargs['local_files_only'] and kwargs['use_safetensors']
            events.append(cls.__name__);return cls()
        def register_modules(self,**kwargs):events.append('vision-register')
        def load_ip_adapter(self,path,**kwargs):
            assert kwargs['local_files_only'];events.append('ip-load')
        def enable_vae_tiling(self):pass
        def enable_model_cpu_offload(self):events.append('offload')
        def remove_all_hooks(self):events.append('hooks-removed')
    class TextPipe(Pipe): pass
    class ImagePipe(Pipe): pass
    class Vision:
        @classmethod
        def from_pretrained(cls,*a,**kw):
            assert kw['local_files_only'];events.append('vision-load');return cls()
    monkeypatch.setitem(sys.modules,'torch',types.SimpleNamespace(float16='F16',cuda=types.SimpleNamespace(is_available=lambda:True,empty_cache=lambda:None)))
    monkeypatch.setitem(sys.modules,'diffusers',types.SimpleNamespace(StableDiffusionXLPipeline=TextPipe,StableDiffusionXLImg2ImgPipeline=ImagePipe))
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(CLIPVisionModelWithProjection=Vision,CLIPImageProcessor=lambda:object()))
    monkeypatch.setattr('asset_factory.backends.verify_model',lambda p:{'model_hash':'test'})
    monkeypatch.setattr('asset_factory.backends.verify_reference_model',lambda p:{'model_hash':'reference-test'})
    backend=SDXLBackend(settings);backend._load('style_and_shape');first=backend.pipe
    assert isinstance(first,ImagePipe) and events.count('ImagePipe')==1 and 'TextPipe' not in events
    assert events.index('ip-load') < events.index('offload')
    backend._load('style_and_shape');assert backend.pipe is first
    backend._load('none');assert isinstance(backend.pipe,TextPipe)
    assert events.index('hooks-removed') < events.index('TextPipe')
    assert backend.reference_manifest is None


def test_api_dual_profile_and_missing_reference_model_fail_closed(settings):
    primary=ref(settings,(30,50,80));content=ref(settings,(80,40,20))
    write_json(settings.model_dir/MANIFEST_NAME,{'fixture':True})
    spec=AssetSpec(reference_mode='style_and_shape',reference_id=primary,content_reference_id=content,
                   style='mobile_casual_prop_v1',reference_routing='full')
    with TestClient(create_app(settings,start_worker=False)) as client:
        h={'X-Factory-Token':client.get('/api/session').json()['token']}
        response=client.post('/api/jobs',headers=h,json=spec.model_dump())
        assert response.status_code==409 and 'prepare-reference-model' in response.text
        write_json(settings.reference_model_dir/REFERENCE_MANIFEST,{'fixture':True})
        response=client.post('/api/jobs',headers=h,json=spec.model_dump());assert response.status_code==202,response.text
        profile=ArtProfile(style=spec.style,reference_id=primary,content_reference_id=content,reference_mode=spec.reference_mode,reference_routing='full')
        assert client.post('/api/profiles/loot_world',headers=h,json=profile.model_dump()).status_code==200
        saved=client.get('/api/profiles/loot_world').json()['profile']
        assert saved['content_reference_id']==content and saved['reference_id']==primary
        assert saved['reference_routing']=='full'
        invalid=spec.model_dump();invalid['content_reference_id']='f'*32
        assert client.post('/api/jobs',headers=h,json=invalid).status_code==409
        config=client.get('/api/config').json()
        assert 'mobile_casual_prop_v1' in config['recipes']
        assert client.get('/api/health').json()['version']=='0.4.0'


def test_manifest_download_and_changed_file_rejected(tmp_path):
    settings=Settings(data_dir=tmp_path/'data',backend='demo');settings.prepare()
    store=Store(settings.db_path);job_id=store.enqueue([AssetSpec(style='mobile_casual_prop_v1',resolution=768)])[0]
    with TestClient(create_app(settings,start_worker=False)) as client:
        assert client.get(f'/api/jobs/{job_id}/manifest').status_code==404
        assert Worker(settings,store).run_one()
        response=client.get(f'/api/jobs/{job_id}/manifest')
        assert response.status_code==200 and response.json()['factory_version']=='0.4.0'
        assert 'attachment' in response.headers['content-disposition']
        job=store.get(job_id);(settings.jobs_dir/job['result']['manifest_path']).write_text('{}')
        assert client.get(f'/api/jobs/{job_id}/manifest').status_code==409
