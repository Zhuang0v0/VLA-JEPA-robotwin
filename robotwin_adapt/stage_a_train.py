"""User-authorized full H50/K32 continuation to global optimizer step 30000.

Keeps the verified update computation, FP32/BF16 recipe and data sampling.
The first segment migrates complete state from the frozen pilot's step400;
subsequent restarts require exact new full-run bindings. Original pilot files
are read-only. New checkpoints follow a bounded rolling/milestone policy.
Ancestor optimized trainer SHA256:
eb0f9c20c8e152405879bf059289f1edb963cdc76583da7de8f7bbeab6198c49
"""
import argparse,copy,hashlib,json,os,socket,time
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator,DistributedDataParallelKwargs
from accelerate.utils import set_seed
from omegaconf import OmegaConf
from .checkpoint import load_transfer,sha256_file
from .data import EpisodeDataset,read_preflight
from .runtime import build_model,make_model_config,select_cuda_device
from .precision import prepare_training_precision,assert_optimizer_precision
from .training_options import validate_execution_recipe,learning_rate_groups
from .full_state import (StatefulDistributedBatchSampler,ExplicitLRSchedule,save_full_checkpoint,
                         load_full_checkpoint,capture_rng,assert_fp32_training)
from .stage_metrics import install_flow_audit,aggregate_updates,make_probe_selection,offline_action_probe

from .full_continuation import validate_parent_transition,validate_resume_proof
from .full_retention import initialize_retention,require_checkpoint_capacity,retain_after_save

FAILURE_CONTEXT={}


def write(path,value):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 temporary=path.with_name(path.name+'.tmp-'+str(os.getpid()))
 temporary.write_text(json.dumps(value,indent=2,allow_nan=False));os.replace(temporary,path)


def append(path,value):
 with Path(path).open('a') as f:f.write(json.dumps(value,allow_nan=False)+'\n')


def gather(value,world):
 rows=[None]*world;dist.all_gather_object(rows,value);return rows


def state_checksums(model,optimizer,loaded):
 """Full tensor bytes, streamed through CPU in <=8MiB chunks; no sampled hash."""
 def checksum(items):
  digest=hashlib.sha256();tensors=elements=0
  for name,tensor in items:
   if not torch.is_tensor(tensor):continue
   digest.update(json.dumps([name,list(tensor.shape),str(tensor.dtype)]).encode())
   flat=tensor.detach().contiguous().reshape(-1).view(torch.uint8)
   for start in range(0,flat.numel(),8*1024*1024):digest.update(flat[start:start+8*1024*1024].cpu().numpy().tobytes())
   tensors+=1;elements+=tensor.numel()
  return dict(sha256=digest.hexdigest(),tensor_count=tensors,elements=elements,scope='all bytes of every tensor')
 names={id(p):n for n,p in model.named_parameters()}
 opt=((names[id(p)]+'/'+key,value) for group in optimizer.param_groups for p in group['params'] for key,value in sorted(optimizer.state.get(p,{}).items()))
 rng=capture_rng([torch.cuda.current_device()])
 return dict(loaded_parameters=checksum((n,p) for n,p in model.named_parameters() if p.requires_grad and n in loaded),
             new_parameters=checksum((n,p) for n,p in model.named_parameters() if p.requires_grad and n not in loaded),
             model=checksum(model.state_dict().items()),optimizer=checksum(opt),
             rng_sha256=rng_fingerprint(rng))


def rng_fingerprint(rng):
 rng_digest=hashlib.sha256(repr(rng['python']).encode())
 rng_digest.update(str(rng['numpy'][0]).encode());rng_digest.update(rng['numpy'][1].tobytes())
 rng_digest.update(repr(rng['numpy'][2:]).encode());rng_digest.update(rng['torch_cpu'].numpy().tobytes())
 for key,value in sorted(rng['cuda'].items()):rng_digest.update(key.encode());rng_digest.update(value.cpu().numpy().tobytes())
 return rng_digest.hexdigest()


def compare_reference(model,optimizer,reference):
 """Compare the live resumed endpoint with full uninterrupted saved tensors."""
 reference=Path(reference)
 weights=torch.load(reference/'model.pt',map_location='cpu',mmap=True,weights_only=True)
 original_opt=torch.load(reference/'optimizer.pt',map_location='cpu',mmap=True,weights_only=True)
 summaries={}
 def compare(items):
  total=changed=0;maximum=0.;square=0.;ref_square=0.;nonfinite=0
  for name,current,saved in items:
   if not torch.is_tensor(current):
    if current!=saved:raise AssertionError('Non-tensor optimizer value differs: '+name)
    continue
   if current.shape!=saved.shape or current.dtype!=saved.dtype:raise AssertionError('Reference tensor metadata mismatch '+name)
   a=current.detach().reshape(-1);b=saved.reshape(-1)
   for start in range(0,a.numel(),1024*1024):
    x=a[start:start+1024*1024].cpu();y=b[start:start+1024*1024]
    changed+=int(torch.count_nonzero(x!=y));total+=x.numel()
    delta=x.double()-y.double();nonfinite+=int((~torch.isfinite(delta)).sum())
    maximum=max(maximum,float(delta.abs().max()) if delta.numel() else 0.)
    square+=float(delta.square().sum());ref_square+=float(y.double().square().sum())
  return dict(elements=total,changed_elements=changed,bitwise_equal=changed==0,max_abs_difference=maximum,
              l2_difference=square**.5,relative_l2_difference=(square/max(ref_square,1e-300))**.5,nonfinite=nonfinite)
 summaries['model']=compare((n,p,weights[n]) for n,p in model.state_dict().items());del weights
 current=optimizer.state_dict();pairs=[]
 if len(current['param_groups'])!=len(original_opt['param_groups']):raise AssertionError('Optimizer group count changed')
 for gi,(a,b) in enumerate(zip(current['param_groups'],original_opt['param_groups'])):
  if {k:v for k,v in a.items() if k!='params'}!={k:v for k,v in b.items() if k!='params'}:raise AssertionError('Optimizer group metadata changed')
  for aid,bid in zip(a['params'],b['params']):
   aa=current['state'].get(aid,{});bb=original_opt['state'].get(bid,{})
   if set(aa)!=set(bb):raise AssertionError('Optimizer state keys changed')
   pairs.extend((f'{gi}/{aid}/{k}',v,bb[k]) for k,v in aa.items())
 summaries['optimizer']=compare(pairs);del original_opt
 return summaries


def main():
 parser=argparse.ArgumentParser(description=__doc__)
 parser.add_argument('--config',required=True);parser.add_argument('--preflight-report',required=True)
 parser.add_argument('--output',required=True);parser.add_argument('--stop-after',type=int,required=True)
 parser.add_argument('--resume');parser.add_argument('--diagnostic',action='store_true')
 parser.add_argument('--continue-from',help='One-time complete-state transition from the frozen pilot step400')
 parser.add_argument('--compare-reference');parser.add_argument('--save-final',action='store_true')
 a=parser.parse_args();settings=OmegaConf.load(a.config)
 prefetch_workers=settings.get('prefetch_workers',0)
 deferred_audit=settings.get('deferred_audit',False)
 prefetch_batches=settings.get('prefetch_batches',4)
 if type(prefetch_workers) is not int or prefetch_workers not in (0,2):parser.error('prefetch_workers must be 0 or 2')
 if type(deferred_audit) is not bool:parser.error('deferred_audit must be boolean')
 if type(prefetch_batches) is not int or not 1<=prefetch_batches<=8:parser.error('prefetch_batches must be an integer in 1..8')
 if (settings.max_steps!=30000 or settings.stage_optimizer_limit!=30000 or settings.automatic_extension_allowed
     or a.stop_after!=30000):parser.error('Explicitly authorized full run ends at global optimizer step30000')
 if a.diagnostic or a.compare_reference:parser.error('Full continuation is not a diagnostic branch')
 if bool(a.resume)==bool(a.continue_from):parser.error('Require exactly one of exact --resume or validated --continue-from')
 recipe=validate_execution_recipe(settings)
 if (settings.action_horizon,settings.execute_steps,settings.tail_padding,settings.trainable_parameter_dtype)!=(50,32,'repeat_last','float32'):
  raise ValueError('Require verified FP32 H50/K32 terminal-hold recipe')
 accelerator=Accelerator(gradient_accumulation_steps=settings.gradient_accumulation_steps,mixed_precision='bf16',
  kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)])
 rank=accelerator.process_index;world=accelerator.num_processes;output=Path(a.output)
 segment=('resume-' if a.resume else 'continue-')+str(int(time.time()))
 FAILURE_CONTEXT.update(output=str(output),rank=rank,segment=segment,step=0,phase='initializing',requested_stop=a.stop_after)
 if world!=int(settings.expected_world_size) or world!=8:raise RuntimeError('Require the frozen eight-rank topology')
 if world*settings.batch_size*settings.gradient_accumulation_steps!=80:raise RuntimeError('Require effective batch 80')
 select_cuda_device(accelerator.device)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
 torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.use_deterministic_algorithms(True)
 set_seed(settings.seed)
 cached,lengths=read_preflight(a.preflight_report,settings.manifest,8,50,43,tail_padding='repeat_last')
 stats=cached['statistics'];configuration=OmegaConf.to_container(settings,resolve=True)
 code_root=Path(__file__).resolve().parents[1]
 source_hashes={str(p.relative_to(code_root)):sha256_file(p) for p in code_root.rglob('*.py') if '__pycache__' not in str(p)}
 semantic={k:v for k,v in configuration.items() if k not in ('output',)}
 cfg=make_model_config(settings)
 resolved_model_config=OmegaConf.to_container(cfg,resolve=True)
 asset_configs={str(path):sha256_file(path) for path in
   (Path(settings.qwen_path)/'config.json',Path(settings.vjepa_path)/'config.json') if path.is_file()}
 bindings=dict(config=semantic,code=source_hashes,manifest_sha256=sha256_file(settings.manifest),
  preflight_sha256=sha256_file(a.preflight_report),stats_sha256=hashlib.sha256(json.dumps(stats,sort_keys=True).encode()).hexdigest(),
  resolved_model_config=resolved_model_config,normalization_statistics=stats,asset_config_sha256=asset_configs,
  torch_version=torch.__version__,world_size=world,recipe=recipe,diagnostic=a.diagnostic,
  sampling='explicit committed rank batches; ordered CPU prefetch' if prefetch_workers else 'explicit committed rank batches, workers0',
  prefetch_workers=prefetch_workers,prefetch_batches=prefetch_batches,deferred_audit=deferred_audit,
  ema_used=False,amp='BF16 no GradScaler',
  determinism=dict(torch_deterministic=True,flash_attention=os.environ.get('FLASH_ATTENTION_DETERMINISTIC'),
    cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'),nccl_algo=os.environ.get('NCCL_ALGO'),nccl_proto=os.environ.get('NCCL_PROTO')))
 if rank==0:
  output.mkdir(parents=True,exist_ok=bool(a.resume))
  if a.resume:
   if json.loads((output/'bindings.json').read_text())!=bindings:raise ValueError('Existing output recipe changed')
  else:
   write(output/'bindings.json',bindings);write(output/'statistics.json',stats)
   OmegaConf.save(settings,output/'settings.yaml')
  initialize_retention(output)
 accelerator.wait_for_everyone()
 dataset=EpisodeDataset(settings.manifest,stats,8,50,43,episode_lengths=lengths,tail_padding='repeat_last')
 sampler=StatefulDistributedBatchSampler(len(dataset),settings.batch_size,rank,world,settings.seed,
   dataset_fingerprint=bindings['manifest_sha256'])
 print(json.dumps(dict(phase='loading_model',rank=rank,diagnostic=a.diagnostic,output=str(output))),flush=True)
 model=build_model(cfg);model.vj_encoder.requires_grad_(False);prepare_training_precision(model,'float32')
 # Transfer establishes exactly the original loaded/new parameter membership on every process.
 report=load_transfer(model,settings.pretrained_checkpoint,output/f'initialization-{segment}-rank{rank}.json',settings.initialization)
 loaded,overrides=learning_rate_groups(report,[n for n,p in model.named_parameters() if p.requires_grad],settings.get('learning_rate_new_prefixes',[]))
 model.vj_encoder.requires_grad_(False)
 if settings.gradient_checkpointing:model.qwen_vl_interface.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
 model.qwen_vl_interface.model.config.use_cache=False
 groups=[dict(params=[p for n,p in model.named_parameters() if p.requires_grad and (n in loaded)==flag],loaded=flag,
              base_lr=float(settings.learning_rate_loaded if flag else settings.learning_rate_new)) for flag in (True,False)]
 optimizer=torch.optim.AdamW(groups,lr=settings.learning_rate_new,betas=(.9,.95),weight_decay=settings.weight_decay)
 scheduler=ExplicitLRSchedule(optimizer,settings.warmup_steps,settings.adapter_warmup_steps,settings.schedule_total_steps)
 if deferred_audit:
  from .perf_metrics import install_deferred_flow_audit
  audit=install_deferred_flow_audit(model.action_model)
 else:audit=install_flow_audit(model.action_model)
 if rank==0 and not a.resume:write(output/'model_config.json',OmegaConf.to_container(cfg,resolve=True))
 model,prepared_optimizer=accelerator.prepare(model,optimizer)
 unwrapped=accelerator.unwrap_model(model);optimizer=prepared_optimizer.optimizer
 prepared_optimizer.zero_grad(set_to_none=True)
 set_seed(settings.seed+rank)
 runtime=dict(rank=rank,host=socket.gethostname(),pid=os.getpid(),uuid=str(torch.cuda.get_device_properties(torch.cuda.current_device()).uuid),
  world_size=world,authorized_optimizer_limit=30000,requested_stop=a.stop_after,seed=settings.seed+rank,
  parameter_elements=sum(p.numel() for p in unwrapped.parameters() if p.requires_grad),
  scaler_present=accelerator.scaler is not None,ema_used=False,source_hashes=source_hashes)
 write(output/f'runtime-{segment}-rank{rank}.json',runtime)
 step=0
 checkpoint_source=Path(a.resume or a.continue_from)
 source_complete=json.loads((checkpoint_source/'COMPLETE.json').read_text())
 checkpoint_estimate_bytes=sum(row['bytes'] for row in source_complete['files'])+64*1024**2
 loading_bindings=bindings
 if a.continue_from:
  parent_global=json.loads((checkpoint_source/'global.json').read_text())
  if parent_global['global_step']!=400 or source_complete['global_step']!=400:
   raise ValueError('One-time continuation requires the complete pilot step400')
  loading_bindings=parent_global['bindings']
  deployment=json.loads((code_root.parent/'code_sha.json').read_text())
  expected_new_code={name:digest for name,digest in deployment.items() if name.endswith('.py')}
  transition=validate_parent_transition(loading_bindings,bindings,expected_new_code=expected_new_code)
  write(output/f'transition-{segment}-rank{rank}.json',dict(parent_checkpoint=str(checkpoint_source),**transition))
 restored=load_full_checkpoint(checkpoint_source,unwrapped,optimizer,scheduler,sampler,loading_bindings,
  scaler=accelerator.scaler,rank=rank,world_size=world,barrier=accelerator.wait_for_everyone,cuda_devices=[torch.cuda.current_device()])
 actual_rng_sha256=rng_fingerprint(capture_rng([torch.cuda.current_device()]))
 step=restored['global_step'];write(output/f'restored-{segment}-rank{rank}.json',restored)
 if a.continue_from:
  saved_rank=torch.load(checkpoint_source/f'rank-{rank}.pt',map_location='cpu',mmap=True,weights_only=False)
  saved_scheduler=json.loads((checkpoint_source/'scheduler.json').read_text())
  if sampler.state_dict()!=restored['sampler'] or scheduler.state_dict()!=restored['scheduler']:
   raise RuntimeError('Live data/scheduler progress differs from restoration result')
  proof=validate_resume_proof(restored,saved_rank,saved_scheduler,actual_sampler=sampler.state_dict(),
    actual_scheduler=scheduler.state_dict(),actual_rng_sha256=actual_rng_sha256,
    saved_rng_sha256=rng_fingerprint(saved_rank['rng']))
  write(output/f'continuation-proof-rank{rank}.json',proof)
  del saved_rank
 accelerator.wait_for_everyone()
 FAILURE_CONTEXT.update(step=step,phase='restored_or_initialized')
 if step>=a.stop_after:raise ValueError('No additional authorized update remains in this segment')
 valdataset=selection=None
 if not a.diagnostic and rank==0:
  vstats=copy.deepcopy(stats);vstats.pop('padding_counts',None)
  valdataset=EpisodeDataset(settings.validation_manifest,vstats,8,50,43,tail_padding='repeat_last')
  selection=make_probe_selection(valdataset)
  if len(selection)!=129:raise ValueError('Require the frozen 43-trajectory/129-anchor validation probe')
  if not a.resume:write(output/'validation_selection.json',selection)
 def validate():
  FAILURE_CONTEXT.update(step=step,phase='offline_validation')
  accelerator.wait_for_everyone()
  if rank==0:
   print(json.dumps(dict(phase='offline_prediction_probe',step=step,windows=len(selection))),flush=True)
   rng_before=rng_fingerprint(capture_rng([torch.cuda.current_device()]));sampler_before=sampler.state_dict()
   measured=offline_action_probe(unwrapped,valdataset,selection,stats,seed=7362,batch_size=4)
   rng_after=rng_fingerprint(capture_rng([torch.cuda.current_device()]))
   if rng_before!=rng_after or sampler.state_dict()!=sampler_before:raise RuntimeError('Offline probe changed actual training RNG or sampler')
   measured.update(step=step,actual_gpu_rng_fingerprint_before=rng_before,actual_gpu_rng_fingerprint_after=rng_after,
     actual_training_rng_unchanged=True,actual_training_sampler_unchanged=True)
   write(output/'validation'/f'step-{step}.json',measured)
  accelerator.wait_for_everyone()
 if not a.diagnostic and step==0:validate()
 model.train();torch.cuda.reset_peak_memory_stats();training_start=time.monotonic();last=time.monotonic()
 loader=None
 segment_consumed=False
 # Restore and initial validation complete before dispatching any future data.
 if prefetch_workers:
  FAILURE_CONTEXT.update(step=step,phase='prefetch_setup')
  from .perf_prefetch import PrefetchBatches
  loader=PrefetchBatches(dataset,sampler,workers=prefetch_workers,depth=prefetch_batches,
    max_batches=(a.stop_after-step)*settings.gradient_accumulation_steps,deterministic_dataset=True)
 try:
  while step<a.stop_after:
   FAILURE_CONTEXT.update(step=step,phase='optimizer_update',attempted_checkpoint=None)
   lrs=scheduler.prepare_update();sums=torch.zeros(3,device=accelerator.device,dtype=torch.float64)
   consumed=[];wm_coverage={'eligible':0,'skipped':0,'by_task':{}}
   for micro in range(settings.gradient_accumulation_steps):
    if loader is None:
     indices=sampler.peek_batch();examples=[dataset[i] for i in indices]
    else:indices,examples=loader.next_batch()
    consumed.extend(indices)
    tasks=[dataset.index[i][0]['task'] for i in indices]
    for task,example in zip(tasks,examples):
     label='skipped' if np.asarray(example['video_padding_mask']).any() else 'eligible'
     wm_coverage[label]+=1;wm_coverage['by_task'].setdefault(task,{'eligible':0,'skipped':0})[label]+=1
    audit.set_context(tasks,np.stack([x['action_padding_mask'] for x in examples]),indices,dict(step=step+1,micro=micro,rank=rank))
    with accelerator.accumulate(model):
     losses=model(examples=examples);loss=losses['action_loss']+losses['wm_loss']
     if not torch.isfinite(loss):raise FloatingPointError('Nonfinite total loss')
     sums+=torch.stack([loss.detach(),losses['action_loss'].detach(),losses['wm_loss'].detach()]).double()
     accelerator.backward(loss);sampler.commit_batch(indices)
     if accelerator.sync_gradients:
      gradient_norm=accelerator.clip_grad_norm_(model.parameters(),settings.max_grad_norm)
      if not torch.isfinite(gradient_norm):raise FloatingPointError('Nonfinite gradient norm')
      assert_optimizer_precision(optimizer,'float32')
     prepared_optimizer.step();prepared_optimizer.zero_grad(set_to_none=True)
    if accelerator.sync_gradients!=(micro==settings.gradient_accumulation_steps-1):raise RuntimeError('Accumulation boundary drift')
   if accelerator.optimizer_step_was_skipped:raise RuntimeError('A real optimizer step was unexpectedly skipped')
   scheduler.step();step+=1
   FAILURE_CONTEXT.update(step=step,phase='metrics')
   local_flow=audit.consume_update();append(output/f'flow-rank{rank}.jsonl',dict(step=step,**local_flow))
   wm_all=gather(wm_coverage,world);wm_pooled={'eligible':sum(x['eligible'] for x in wm_all),'skipped':sum(x['skipped'] for x in wm_all),'by_task':{}}
   for item in wm_all:
    for task,counts in item['by_task'].items():
     row=wm_pooled['by_task'].setdefault(task,{'eligible':0,'skipped':0})
     for label in row:row[label]+=counts[label]
   pooled=aggregate_updates(gather(local_flow,world));pooled['wm_sample_coverage']=wm_pooled;loss_values=(accelerator.reduce(sums,reduction='mean')/settings.gradient_accumulation_steps).tolist()
   if pooled['source_window_exposures']!=80:raise RuntimeError('Wrong global update sample count')
   if abs(pooled['flow_residual']['total']['mse']-loss_values[1])>max(1e-5,abs(loss_values[1])*1e-5):raise RuntimeError('FLOW telemetry does not match optimized objective')
   torch.cuda.synchronize();now=time.monotonic()
   row=dict(step=step,total_loss=loss_values[0],flow_bc_loss=loss_values[1],wm_loss=loss_values[2],
    gradient_norm=float(gradient_norm),lr_loaded=lrs[0],lr_new=lrs[1],update_seconds=now-last,
    elapsed_seconds=now-training_start,global_windows=80,samples_per_second=80/(now-last),
    peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,peak_reserved_gib=torch.cuda.max_memory_reserved()/1024**3,
    padded_element_fraction=pooled['padded_element_fraction'],padded_flow_loss_fraction=pooled['padded_flow_loss_fraction'],
    wm_eligible_samples=wm_pooled['eligible'],wm_skipped_samples=wm_pooled['skipped'],
    rank_sample_ids=consumed,sampler=sampler.state_dict(),segment=segment)
   append(output/f'metrics-rank{rank}.jsonl',row)
   if rank==0:
    append(output/'metrics.jsonl',row);append(output/'flow_aggregated.jsonl',dict(step=step,**pooled))
    write(output/'progress.json',dict(state='RUNNING',**row));print(json.dumps(row),flush=True)
   last=now
   save_due=(step%settings.save_every==0 or (a.save_final and step==a.stop_after))
   if save_due:
    checkpoint=output/'checkpoints'/f'step-{step}'
    if rank==0:append(output/'quota-checks.jsonl',dict(step=step,**require_checkpoint_capacity(checkpoint_estimate_bytes)))
    accelerator.wait_for_everyone()
    FAILURE_CONTEXT.update(step=step,phase='checkpoint_write',attempted_checkpoint=str(checkpoint))
    result=save_full_checkpoint(checkpoint,unwrapped,optimizer,scheduler,sampler,step,bindings,
     metadata=dict(stage='full30000',hard_limit=30000,ema_used=False,
      amp='bf16_no_scaler',config_path=a.config,telemetry_preserves_rng=True),scaler=accelerator.scaler,
     rank=rank,world_size=world,barrier=accelerator.wait_for_everyone,cuda_devices=[torch.cuda.current_device()])
    if rank==0:
     append(output/'checkpoints.jsonl',result);print(json.dumps(dict(phase='full_checkpoint_saved',**result)),flush=True)
     retention=retain_after_save(output,checkpoint,keep_recent=settings.keep_full_checkpoints,milestones=tuple(settings.milestone_steps))
     append(output/'retention-events.jsonl',dict(step=step,**retention))
    accelerator.wait_for_everyone()
   if not a.diagnostic and step%settings.validation_every==0:validate()
   last=time.monotonic()
   # Explicit global step30000 is the only authorized completion boundary.
  segment_consumed=True
 finally:
  if segment_consumed:FAILURE_CONTEXT.update(step=step,phase='prefetch_cleanup')
  if loader is not None:
   try:loader.close(require_committed=segment_consumed)
   except BaseException as cleanup_error:
    if segment_consumed:raise
    print(json.dumps(dict(phase='PREFETCH_CLEANUP_FAILED',error=type(cleanup_error).__name__+': '+str(cleanup_error))),flush=True)
 FAILURE_CONTEXT.update(step=step,phase='endpoint_metadata')
 if a.diagnostic:
  signatures=state_checksums(unwrapped,optimizer,loaded);signatures.update(step=step,rank=rank,sampler=sampler.state_dict(),scheduler=scheduler.state_dict())
  if a.compare_reference:signatures['reference_comparison']=compare_reference(unwrapped,optimizer,a.compare_reference)
  write(output/f'endpoint-step{step}-rank{rank}.json',signatures)
 accelerator.wait_for_everyone()
 if rank==0:
  completed_record=dict(step=step,state='COMPLETE',requested_stop=a.stop_after,authorized_segment_completed=True,
    full_training_completed=step==30000,full_training_started=True,automatic_extension=False)
  write(output/f'segment_complete-{segment}.json',completed_record)
  write(output/'progress.json',completed_record)
 print(json.dumps(dict(phase='full_training_complete',rank=rank,step=step,full_training_completed=step==30000)),flush=True)


if __name__=='__main__':
 try:main()
 except BaseException as error:
  failure=dict(phase='FAILED',state='FAILED',error=type(error).__name__+': '+str(error),
    host=socket.gethostname(),pid=os.getpid(),rank=FAILURE_CONTEXT.get('rank',os.environ.get('RANK')),
    step=FAILURE_CONTEXT.get('step'),failure_stage=FAILURE_CONTEXT.get('phase'),
    requested_stop=FAILURE_CONTEXT.get('requested_stop'),
    attempted_checkpoint=FAILURE_CONTEXT.get('attempted_checkpoint'),full_training_authorized=True,
    full_training_started=(FAILURE_CONTEXT.get('step') or 0)>400,automatic_extension=False)
  print(json.dumps(failure),flush=True)
  # Best effort only: preserve the original exception even if quota/I/O prevents
  # the small sidecar. Never publish or repair a checkpoint completion marker.
  try:
   output=Path(FAILURE_CONTEXT['output']);segment=FAILURE_CONTEXT['segment'];rank=FAILURE_CONTEXT['rank']
   if output.is_dir():
    write(output/f'failure-{segment}-rank{rank}.json',failure)
    if rank==0:write(output/'progress.json',failure)
  except BaseException as sidecar_error:
   print(json.dumps(dict(phase='FAILURE_SIDECAR_UNAVAILABLE',error=type(sidecar_error).__name__+': '+str(sidecar_error))),flush=True)
  raise
