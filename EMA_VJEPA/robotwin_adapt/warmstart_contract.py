"""Explicit model-only45k lineage and a fresh15000-update LR phase."""
import copy
import hashlib
import json
from pathlib import Path

BASE_STEP = 45000
END_STEP = 60000
NEW_UPDATES = END_STEP-BASE_STEP
MODEL_SHA256 = '6de2c48a71757d053aa9f98f8b5fafe2c84e0e7c597099e73aadb262ad3d8198'
FORMAT = 'h50_pilot_full_state_v1'
LOADED_LR = 2e-6
NEW_LR = 2e-5


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024**2),b''):result.update(chunk)
    return result.hexdigest()


def validate_settings(settings):
    required=dict(max_steps=END_STEP,stage_optimizer_limit=END_STEP,stage_name='warmstart60000',
        warmstart_base_step=BASE_STEP,warmstart_new_updates=NEW_UPDATES,
        warmstart_model_sha256=MODEL_SHA256,initialization='strict_h50_warmstart',
        automatic_extension_allowed=False,schedule_total_steps=NEW_UPDATES,schedule_step_offset=0,
        warmup_steps=1000,adapter_warmup_steps=50,save_every=1000,keep_full_checkpoints=1,
        milestone_steps=[],learning_rate_loaded=LOADED_LR,learning_rate_new=NEW_LR,
        action_horizon=50,execute_steps=32,
        tail_padding='repeat_last',trainable_parameter_dtype='float32',expected_world_size=8,
        expected_effective_batch=80,batch_size=10,gradient_accumulation_steps=1)
    for key,value in required.items():
        if json.dumps(settings.get(key),sort_keys=True)!=json.dumps(value,sort_keys=True):
            raise ValueError('Wrong explicitly authorized warmstart setting: '+key)
    return required


def inspect_source(path, *, expected_model_sha=MODEL_SHA256, verify_all=True):
    """Read/verify the full source, but never restore its Adam/RNG/sampler."""
    path=Path(path).resolve()
    complete=json.loads((path/'COMPLETE.json').read_text(encoding='utf-8'))
    state=json.loads((path/'global.json').read_text(encoding='utf-8'))
    scheduler=json.loads((path/'scheduler.json').read_text(encoding='utf-8'))
    if any(value.get('format')!=FORMAT or value.get('global_step')!=BASE_STEP or
           value.get('world_size')!=8 for value in (complete,state)):
        raise ValueError('Warmstart source is not the complete eight-rank step45000 checkpoint')
    names={'model.pt','optimizer.pt','global.json','scheduler.json'}|{f'rank-{i}.pt' for i in range(8)}
    files=complete.get('files',[])
    if complete.get('integrity')!='sha256' or len(files)!=len(names) or {x.get('path') for x in files}!=names:
        raise ValueError('Source COMPLETE does not cover the exact full-state files')
    for item in files:
        file=path/item['path']
        if file.is_symlink() or not file.is_file() or file.stat().st_size!=item.get('bytes'):
            raise ValueError('Invalid warmstart source file: '+str(file))
        if verify_all and digest(file)!=item.get('sha256'):
            raise ValueError('Warmstart source file SHA differs: '+str(file))
    model=next(x for x in files if x['path']=='model.pt')
    if model.get('sha256')!=expected_model_sha:
        raise ValueError('Source is not the fixed H50/K32 step45000 model')
    #The45k source is itself an offset stage. Its old26k ancestor is provenance
    #only: this function reads files exclusively from the supplied45k folder.
    if (scheduler.get('kind')!='model_only_warmstart_offset_lr_v1'
            or scheduler.get('completed_steps')!=BASE_STEP
            or scheduler.get('base_step')!=26000
            or scheduler.get('new_update_limit')!=19000
            or scheduler.get('local_completed_steps')!=19000):
        raise ValueError('Source45k scheduler/global/local step differs')
    inner=scheduler.get('inner',{})
    if (inner.get('kind')!='explicit_original_warmup_cosine_v1'
            or inner.get('completed_steps')!=19000
            or inner.get('recipe')!=dict(warmup_steps=1000,adapter_warmup_steps=50,
                schedule_total_steps=19000,schedule_offset=0)):
        raise ValueError('Source45k scheduler phase differs')
    groups=inner.get('groups')
    if groups!=[dict(base_lr=1e-5,loaded=True),dict(base_lr=1e-4,loaded=False)]:
        raise ValueError('Source loaded/new learning-rate groups changed')
    config=state.get('bindings',{}).get('config',{})
    for key,value in dict(action_horizon=50,execute_steps=32,tail_padding='repeat_last',
                          trainable_parameter_dtype='float32',expected_world_size=8).items():
        if config.get(key)!=value:raise ValueError('Warmstart model recipe differs: '+key)
    metadata=state.get('metadata',{})
    if (metadata.get('stage')!='warmstart45000' or metadata.get('local_update')!=19000
            or metadata.get('global_step_offset')!=26000):
        raise ValueError('Source45k warmstart metadata differs')
    return dict(path=str(path),global_state=state,complete=complete,source_scheduler=scheduler,
        source_lr_groups=copy.deepcopy(groups),
        lineage=dict(kind='model_only_warmstart_not_old_run_exact_resume',source_checkpoint=str(path),
        source_global_step=BASE_STEP,source_model_sha256=expected_model_sha,
        source_complete_sha256=digest(path/'COMPLETE.json'),global_step_offset=BASE_STEP,
        new_update_limit=NEW_UPDATES,global_stop=END_STEP,
        source_warmstart_lineage=copy.deepcopy(state.get('bindings',{}).get('warmstart_lineage')),
        optimizer_reset=True,scheduler_reset=True,sampler_reset=True,rng_reset=True))


def validate_parent_bindings(parent, current):
    if set(current)!=set(parent)|{'warmstart_lineage'}:
        raise ValueError('Unexpected top-level warmstart binding additions/removals')
    for key in set(parent)-{'config','code','warmstart_lineage'}:
        if parent.get(key)!=current.get(key):raise ValueError('Warmstart model/data recipe changed: '+key)
    changes={'max_steps','stage_optimizer_limit','stage_name','schedule_total_steps','initialization',
             'keep_full_checkpoints','milestone_steps','output',
             'learning_rate_loaded','learning_rate_new',
             'warmstart_base_step','warmstart_new_updates','warmstart_model_sha256'}
    additions={'warmstart_base_step','warmstart_new_updates','warmstart_model_sha256'}
    old,new=parent['config'],current['config']
    if set(new)!=set(old)|additions:raise ValueError('Unexpected warmstart config keys')
    for key in set(old)-changes:
        if old[key]!=new[key]:raise ValueError('Warmstart changed a frozen training setting: '+key)
    added_code={'robotwin_adapt/warmstart_train.py','robotwin_adapt/warmstart_contract.py',
                'robotwin_adapt/warmstart_retention.py'}
    if set(current['code'])!=set(parent['code'])|added_code:
        raise ValueError('Only the three explicit warmstart modules may be added')
    for name,sha in parent['code'].items():
        if name in added_code:continue
        if current['code'].get(name)!=sha:raise ValueError('Existing model/data/checkpoint code changed: '+name)


def parameter_groups(source, model, settings):
    names=source['global_state'].get('optimizer_parameter_names')
    if type(names) is not list or len(names)!=2 or any(type(group) is not list for group in names):
        raise ValueError('Missing original ordered optimizer parameter groups')
    flat=[name for group in names for name in group]
    params={name:p for name,p in model.named_parameters() if p.requires_grad}
    if len(flat)!=len(set(flat)) or set(flat)!=set(params):
        raise ValueError('Original parameter groups do not cover each trainable parameter exactly once')
    groups=[]
    for index,group_names in enumerate(names):
        loaded=index==0
        base=float(settings.learning_rate_loaded if loaded else settings.learning_rate_new)
        if source['source_lr_groups']!=[dict(base_lr=1e-5,loaded=True),dict(base_lr=1e-4,loaded=False)]:
            raise ValueError('Source ordered learning-rate groups differ')
        if base!=(LOADED_LR if loaded else NEW_LR):
            raise ValueError('Fresh LR bases differ from the explicit lower-rate60k stage')
        groups.append(dict(params=[params[name] for name in group_names],loaded=loaded,base_lr=base,lr=base))
    return groups,set(names[0])


def strict_model_load(model, path):
    import torch
    state=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
    expected=model.state_dict()
    if set(state)!=set(expected):raise ValueError('Warmstart must load every model key without exclusions')
    trainable={name for name,p in model.named_parameters() if p.requires_grad}
    for name,tensor in state.items():
        if not torch.is_tensor(tensor) or tensor.shape!=expected[name].shape:
            raise ValueError('Warmstart tensor type/shape mismatch: '+name)
        if name in trainable and tensor.is_floating_point() and tensor.dtype!=torch.float32:
            raise ValueError('Warmstart trainable tensor is not FP32: '+name)
        if tensor.dtype!=expected[name].dtype:
            raise ValueError('Warmstart saved/constructed tensor dtype differs: '+name)
    model.load_state_dict(state,strict=True)
    return dict(kind='all_model_keys_strictly_loaded',loaded_keys=len(state),
                skipped_keys=[],source_sha256=digest(path),optimizer_loaded=False)


class OffsetLRSchedule:
    """Fresh phase LR with truthful cumulative steps for the unchanged saver."""
    def __init__(self, optimizer, warmup_steps=1000, adapter_warmup_steps=50,
                 schedule_total_steps=NEW_UPDATES, *, inner_factory=None):
        if schedule_total_steps!=NEW_UPDATES:raise ValueError('Exactly15000 new updates are authorized')
        if inner_factory is None:
            from .full_state import ExplicitLRSchedule
            inner_factory=ExplicitLRSchedule
        self.optimizer=optimizer
        self.inner=inner_factory(optimizer,warmup_steps,adapter_warmup_steps,schedule_total_steps,0)
        self.last_prepared_lrs=None
        self._prepared_for=None

    @property
    def completed_steps(self):return BASE_STEP+self.inner.completed_steps

    def prepare_update(self):
        if not 0<=self.inner.completed_steps<NEW_UPDATES:raise ValueError('No authorized optimizer update remains')
        self.last_prepared_lrs=self.inner.prepare_update()
        self._prepared_for=self.inner.completed_steps
        return self.last_prepared_lrs

    def step(self):
        if self._prepared_for!=self.inner.completed_steps:raise ValueError('LR phase must prepare exactly this update')
        self.inner.step();self._prepared_for=None

    def state_dict(self):
        return copy.deepcopy(dict(kind='model_only_warmstart_offset_lr_v1',base_step=BASE_STEP,
            new_update_limit=NEW_UPDATES,completed_steps=self.completed_steps,
            local_completed_steps=self.inner.completed_steps,inner=self.inner.state_dict(),
            last_prepared_lrs=self.last_prepared_lrs))

    def load_state_dict(self,state):
        local=state.get('local_completed_steps')
        if (state.get('kind')!='model_only_warmstart_offset_lr_v1' or state.get('base_step')!=BASE_STEP or
            state.get('new_update_limit')!=NEW_UPDATES or type(local) is not int or not 0<=local<=NEW_UPDATES or
            state.get('completed_steps')!=BASE_STEP+local or state.get('inner',{}).get('completed_steps')!=local):
            raise ValueError('Saved global/local/offset LR progress is inconsistent')
        self.inner.load_state_dict(state['inner'])
        lrs=state.get('last_prepared_lrs')
        if local and (type(lrs) is not list or lrs!=[float(group['lr']) for group in self.optimizer.param_groups]):
            raise ValueError('Saved LR differs from restored optimizer groups')
        self.last_prepared_lrs=lrs;self._prepared_for=None
