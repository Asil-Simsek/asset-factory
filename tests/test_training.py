from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from asset_factory.api import create_app
from asset_factory.backends import SDXLBackend
from asset_factory.common import digest_file, digest_json, read_json, write_json
from asset_factory.config import Settings
from asset_factory.locking import WorkerLock
from asset_factory.model_registry import ModelError
from asset_factory.production_style import effective_spec, require_effective_spec
from asset_factory.schema import AssetSpec, prompt_for
from asset_factory.training.dataset import (ItemReview, TrainConfig, canonical_image, check_requirements,
    decode, image_path, import_image, initialize, prepare_dataset, scan, update_review, verify_dataset)
from asset_factory.training.math_utils import (checkpoint_name, load_training_state, min_snr_loss,
                                               save_training_state, time_ids)
from asset_factory.training.trainer import choose_run, make_batch_loss, train, verify_checkpoint


def picture(index=0, size=(400, 300)):
    image=Image.new('RGB',size,'white')
    ImageDraw.Draw(image).rectangle((40+index,50,180+index,220), fill=(30+index*5,100,180))
    b=io.BytesIO();image.save(b,format='PNG');return b.getvalue()


def accepted(**overrides):
    value=dict(caption='one large golden key, isolated on white background',category='key',group_id='key01',
               split='train',source='Original synthetic fixture for software tests',license='TEST FIXTURE ONLY',
               evidence='Created inside this unit test; not art-quality validation',rights_to_train=True,
               rights_to_commercial=True,rights_to_distribute_lora=True,style_approved=True)
    return ItemReview(**{**value,**overrides})


def add(workspace,index=0,**review):
    import_image(workspace,f'fixture_{index}.png',picture(index))
    info=scan(workspace)
    item=next(x for x in info['items'] if x['name']==f'fixture_{index}.png')
    update_review(workspace,item['id'],accepted(group_id=f'group{index}',**review))
    return item


def test_initialize_preserves_edits(tmp_path):
    initialize(tmp_path);config=TrainConfig(resolution=512,steps=30).model_dump()
    write_json(tmp_path/'train_config.json',config);initialize(tmp_path)
    assert read_json(tmp_path/'train_config.json')==config
    assert not list((tmp_path/'inbox').iterdir())


@pytest.mark.parametrize('field',['source','license','evidence','category','group_id'])
def test_selected_item_requires_provenance(tmp_path,field):
    with pytest.raises(ValueError):accepted(**{field:''})


@pytest.mark.parametrize('field',['rights_to_train','rights_to_commercial','rights_to_distribute_lora','style_approved'])
def test_no_automatic_rights_or_style_approval(field):
    with pytest.raises(ValueError):accepted(**{field:False})


def test_empty_dataset_never_trains(tmp_path):
    initialize(tmp_path)
    with pytest.raises(ValueError,match='No accepted'):prepare_dataset(tmp_path)


def test_uploaded_image_starts_excluded(tmp_path):
    import_image(tmp_path,'not-a-license.png',picture())
    item=scan(tmp_path)['items'][0]
    assert item['review']['split']=='exclude'
    assert not item['review']['rights_to_train']


def test_scan_keeps_review_until_pixels_change(tmp_path):
    item=add(tmp_path)
    assert scan(tmp_path)['items'][0]['review']['style_approved']
    (tmp_path/'inbox'/item['file']).write_bytes(picture(3))
    result=scan(tmp_path)['items'][0]
    assert result['review']['split']=='exclude'
    assert not result['review']['rights_to_train']


def test_aspect_padding_and_manifest_integrity(tmp_path):
    item=add(tmp_path);out=prepare_dataset(tmp_path)
    folder=Path(out['dataset_dir']);manifest=verify_dataset(folder)
    assert manifest['items'][0]['caption'].startswith('afoutlinedv1, ')
    assert manifest['items'][0]['original_name']=='fixture_0.png'
    with Image.open(folder/manifest['items'][0]['file']) as image:
        assert image.size==(768,768)
        assert image.getpixel((384,0))==(255,255,255)
    again=prepare_dataset(tmp_path);assert again['dataset_hash']==out['dataset_hash']
    (folder/manifest['items'][0]['file']).write_bytes(b'changed')
    with pytest.raises(ValueError):verify_dataset(folder)


def test_duplicate_pixels_rejected(tmp_path):
    add(tmp_path)
    import_image(tmp_path,'same_pixels_other_name.png',picture())
    item=next(x for x in scan(tmp_path)['items'] if x['name']=='same_pixels_other_name.png')
    update_review(tmp_path,item['id'],accepted(group_id='other'))
    with pytest.raises(ValueError,match='Duplicate'):prepare_dataset(tmp_path)


def test_group_leakage_rejected(tmp_path):
    first=add(tmp_path,0)
    add(tmp_path,1,split='validation')
    update_review(tmp_path,first['id'],accepted(group_id='group1'))
    with pytest.raises(ValueError,match='cannot cross'):prepare_dataset(tmp_path)


def test_review_cannot_apply_after_file_change(tmp_path):
    item=add(tmp_path)
    (tmp_path/'inbox'/item['file']).write_bytes(picture(4))
    with pytest.raises(ValueError,match='changed'):update_review(tmp_path,item['id'],accepted())


@pytest.mark.parametrize('data',[b'<svg>no</svg>',b'',b'0'*(8*1024*1024+1)])
def test_invalid_upload(data):
    with pytest.raises((ValueError,OSError)):decode(data)


def test_small_image_rejected():
    with pytest.raises(ValueError):decode(picture(size=(100,100)))


def test_training_gates_are_distinct():
    items=[{'split':'train','category':'key'} for _ in range(4)]+[{'split':'validation','category':'key'}]
    check_requirements({'items':items},smoke=True)
    with pytest.raises(ValueError):check_requirements({'items':items})
    bigger=[{'split':'train','category':str(i%4)} for i in range(24)]+[{'split':'validation','category':'misc'}]*4
    check_requirements({'items':bigger})


def test_symlink_outside_inbox_skipped(tmp_path):
    initialize(tmp_path);(tmp_path/'external.png').write_bytes(picture())
    (tmp_path/'inbox'/'escape.png').symlink_to(tmp_path/'external.png')
    result=scan(tmp_path);assert not result['items'];assert result['errors']


def test_hash_path_not_user_path(tmp_path):
    add(tmp_path)
    with pytest.raises(ValueError):image_path(tmp_path,'../../outside')


@pytest.mark.parametrize('prediction_type',['epsilon','v_prediction'])
def test_min_snr_matches_reference_and_has_gradients(prediction_type):
    import torch
    prediction=torch.tensor([[[[2.0]]],[[[3.0]]]],requires_grad=True)
    target=torch.zeros_like(prediction);alphas=torch.tensor([.5,.9])
    loss=min_snr_loss(prediction,target,torch.tensor([0,1]),alphas,5.0,prediction_type)
    snr=alphas/(1-alphas);den=snr if prediction_type=='epsilon' else snr+1
    expected=(torch.tensor([4.,9.])*torch.minimum(snr,torch.tensor(5.))/den).mean()
    assert torch.allclose(loss,expected);loss.backward();assert prediction.grad.abs().sum()>0


def test_time_ids_square_canonical():
    import torch
    assert time_ids(768,'cpu',torch.float32).tolist()==[[768,768,0,0,768,768]]


def test_optimizer_tensor_state_roundtrip(tmp_path):
    import torch
    linear=torch.nn.Linear(2,2);optimizer=torch.optim.AdamW(linear.parameters(),lr=.01)
    linear(torch.ones(1,2)).sum().backward();optimizer.step()
    state={'step':1,'optimizer':optimizer.state_dict(),'rng_cpu':torch.get_rng_state(),'identity':{'a':'b'}}
    path=tmp_path/'state.pt';save_training_state(path,state);loaded=load_training_state(path)
    assert loaded['step']==1;assert torch.equal(loaded['rng_cpu'],state['rng_cpu'])


def test_batch_loss_cpu_updates_only_toy_adapter():
    # Toy stand-in tests trainer math/gradients, NOT SDXL/PEFT compatibility or visual quality.
    import torch
    class ToyUNet(torch.nn.Module):
        def __init__(self):
            super().__init__();self.base=torch.nn.Conv2d(4,4,1);self.base.requires_grad_(False)
            self.lora_a=torch.nn.Conv2d(4,2,1,bias=False);self.lora_b=torch.nn.Conv2d(2,4,1,bias=False)
            torch.nn.init.zeros_(self.lora_b.weight)
        def forward(self,x,t,**kwargs):return (self.base(x)+self.lora_b(self.lora_a(x)),)
    class Scheduler:
        config=SimpleNamespace(num_train_timesteps=10,prediction_type='epsilon')
        alphas_cumprod=torch.linspace(.99,.1,10)
        def add_noise(self,x,noise,t):return x+noise*.5
    model=ToyUNet();initial=model.base.weight.clone();before=model.lora_b.weight.clone()
    cache={'latent_mean':torch.zeros(1,4,8,8),'latent_std':torch.ones(1,4,8,8)*.1,
           'prompt_embeds':torch.zeros(1,77,16),'pooled_prompt_embeds':torch.zeros(1,8)}
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.01)
    loss=make_batch_loss(model,Scheduler(),cache,512,5.0,torch.Generator().manual_seed(3),device='cpu')
    loss.backward();optimizer.step()
    assert torch.equal(model.base.weight,initial)
    assert not torch.equal(model.lora_b.weight,before)


def test_train_refuses_while_generation_lock_held(tmp_path):
    settings=Settings(data_dir=tmp_path/'data');settings.prepare()
    with WorkerLock(settings.data_dir/'.worker.lock'):
        with pytest.raises(RuntimeError,match='Another worker'):
            train(tmp_path/'workspace',settings,smoke=True)


def test_latest_run_ignores_smoke_and_failed(tmp_path):
    for name,status,smoke in [('001','completed',False),('002','completed',True),('003','failed',False)]:
        write_json(tmp_path/'runs'/name/'run.json',{'status':status,'smoke':smoke})
    assert choose_run(tmp_path).name=='001'
    with pytest.raises(ValueError):choose_run(tmp_path,'../outside')


def test_checkpoint_tamper_detection(tmp_path):
    files={}
    for name in ['pytorch_lora_weights.safetensors','adapter.safetensors','training_state.pt']:
        (tmp_path/name).write_bytes(b'fixture');files[name]=digest_file(tmp_path/name)
    write_json(tmp_path/'checkpoint.json',{'files_sha256':files,'step':1})
    assert verify_checkpoint(tmp_path)['step']==1
    (tmp_path/'adapter.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError):verify_checkpoint(tmp_path)


def test_training_api_upload_review_prepare_and_csrf(tmp_path):
    settings=Settings(data_dir=tmp_path/'data',backend='demo')
    with TestClient(create_app(settings,start_worker=False)) as client:
        assert client.get('/training').status_code==200
        assert 'train-style --smoke' in client.get('/training').text
        upload={'filename':'fixture.png','image_base64':base64.b64encode(picture()).decode()}
        assert client.post('/api/training/images',json=upload).status_code==403
        headers={'X-Factory-Token':client.get('/api/session').json()['token']}
        assert client.post('/api/training/images',headers=headers,json=upload).status_code==201
        result=client.post('/api/training/scan',headers=headers,json={}).json()
        item=result['items'][0];assert item['review']['split']=='exclude'
        result=client.post('/api/training/reviews/'+item['id'],headers=headers,json=accepted().model_dump())
        assert result.status_code==200
        prepared=client.post('/api/training/prepare',headers=headers,json={})
        assert prepared.status_code==200 and prepared.json()['train']==1
        assert client.get('/api/training/images/'+item['id']).status_code==200
        assert client.get('/api/training/runs').json()=={'runs':[]}


def policy(settings):
    settings.prepare();write_json(settings.data_dir/'production-style.json',{
        'schema_version':1,'enabled':True,'style':'outlined_casual_v1','lora_id':'trained_style_v1','lora_scale':1.0})


def test_server_style_policy_overrides_recipe_and_reference(tmp_path):
    settings=Settings(data_dir=tmp_path);policy(settings)
    original=AssetSpec(style='soft_3d',reference_mode='style',reference_id='a'*32)
    effective=effective_spec(settings,original)
    assert effective.style=='outlined_casual_v1' and effective.lora_id=='trained_style_v1'
    assert effective.reference_mode=='none' and not effective.reference_id
    with pytest.raises(ModelError,match='predates'):require_effective_spec(settings,original)
    require_effective_spec(settings,effective)


def test_trained_style_never_silently_uses_base_model(tmp_path):
    backend=SDXLBackend(Settings(data_dir=tmp_path))
    with pytest.raises(ModelError,match='trained, registered'):
        backend.generate(AssetSpec(style='outlined_casual_v1'),lambda value:None)


def test_locked_job_persisted_with_effective_lora(tmp_path):
    settings=Settings(data_dir=tmp_path/'data',backend='demo');policy(settings)
    write_json(settings.models_registry,{'trained_style_v1':{'license':'fixture'}})
    app=create_app(settings,start_worker=False)
    with TestClient(app) as client:
        headers={'X-Factory-Token':client.get('/api/session').json()['token']}
        result=client.post('/api/jobs',headers=headers,json={'style':'soft_3d','subject':'one key'})
        assert result.status_code==202
        job=app.state.store.get(result.json()['job_id'])
        assert job['spec']['lora_id']=='trained_style_v1'
        assert job['spec']['style']=='outlined_casual_v1'


def test_short_recipe_is_distinct_not_chest_specific():
    positive,_=prompt_for(AssetSpec(style='outlined_casual_v1',subject='one golden key'))
    assert 'afoutlinedv1' in positive and 'chest' not in positive


def test_policy_locks_visually_evaluated_inference_settings(tmp_path):
    settings=Settings(data_dir=tmp_path);policy(settings)
    record=read_json(tmp_path/'production-style.json')
    record['inference_settings']={'resolution':768,'steps':30,'guidance':6.0,'prompt_encoding':'auto','output_kind':'transparent_prop'}
    write_json(tmp_path/'production-style.json',record)
    spec=effective_spec(settings,AssetSpec(resolution=1024,steps=10,guidance=12,output_kind='illustration'))
    assert (spec.resolution,spec.steps,spec.guidance,spec.output_kind)==(768,30,6.0,'transparent_prop')
