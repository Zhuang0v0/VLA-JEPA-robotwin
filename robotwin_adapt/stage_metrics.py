"""Transparent FLOW-loss monitoring and RNG-neutral physical action probes.

No controller, published data, model loss, or model RNG behavior is changed.
FLOW velocity residuals and sampled physical action prediction errors are separate.
"""
import ast
import hashlib
import inspect
import random
import textwrap
import types
from collections import defaultdict

import numpy as np
import torch

DIMENSIONS=['left_dx','left_dy','left_dz','left_qx','left_qy','left_qz','left_qw','left_gripper',
            'right_dx','right_dy','right_dz','right_qx','right_qy','right_qz','right_qw','right_gripper']


def _partition(array,padding):
    array=np.asarray(array,dtype=np.float64)
    padding=np.broadcast_to(np.asarray(padding,dtype=bool)[...,None],array.shape)
    finite=np.isfinite(array)
    result={}
    for name,mask in (('total',finite),('padded',padding & finite),('real',~padding & finite)):
        values=np.where(mask,array,0.)
        result[name]=dict(sse=float(values.sum()),count=int(mask.sum()),
            by_horizon_sse=values.sum(axis=(0,2)).tolist(),by_horizon_count=mask.sum(axis=(0,2)).tolist(),
            by_dimension_sse=values.sum(axis=(0,1)).tolist(),by_dimension_count=mask.sum(axis=(0,1)).tolist())
    return result


def _add_partitions(parts):
    if not parts:return {}
    out={}
    for key in ('total','padded','real'):
        out[key]={field:(sum(p[key][field] for p in parts) if field in ('sse','count') else
                  np.sum([p[key][field] for p in parts],axis=0).tolist()) for field in parts[0][key] if field not in ('mse',)}
        out[key]['mse']=out[key]['sse']/out[key]['count'] if out[key]['count'] else None
    return out


def aggregate_updates(records):
    """Pool rank/microbatch SSE and counts, never averages of local percentages."""
    records=[r for r in records if r and r.get('forwards',0)]
    if not records:return dict(forwards=0)
    total=_add_partitions([r['flow_residual'] for r in records])
    tasks=sorted(set().union(*(r['by_task'] for r in records)))
    return dict(forwards=sum(r['forwards'] for r in records),
        source_window_exposures=sum(r['source_window_exposures'] for r in records),
        repeated_noise_window_exposures=sum(r['repeated_noise_window_exposures'] for r in records),
        flow_residual=total,
        padded_element_fraction=total['padded']['count']/total['total']['count'],
        padded_flow_loss_fraction=total['padded']['sse']/total['total']['sse'] if total['total']['sse'] else None,
        by_task={task:_add_partitions([r['by_task'][task] for r in records if task in r['by_task']]) for task in tasks},
        sample_ids=[x for r in records for x in r.get('sample_ids',[])],
        dimension_names=DIMENSIONS,
        interpretation='Actual normalized FLOW velocity MSE; all accumulation microbatches and supplied ranks pooled by SSE/count. Physical action metrics are reported by offline_action_probe separately.')


class FlowAudit:
    def __init__(self):
        self.context=None;self.records=[];self.source_binding=None

    def set_context(self,tasks,action_padding_masks,sample_ids=None,metadata=None):
        padding=np.asarray(action_padding_masks)
        if padding.dtype!=bool or padding.ndim!=2 or len(tasks)!=len(padding):
            raise ValueError('Require task labels and bool action padding mask [B,H]')
        if sample_ids is not None and len(sample_ids)!=len(tasks):raise ValueError('Sample IDs must cover the batch')
        self.context=dict(tasks=list(tasks),padding=padding.copy(),sample_ids=list(sample_ids) if sample_ids is not None else [],metadata=dict(metadata or {}))

    def record(self,element_loss):
        if self.context is None:raise RuntimeError('set_context is required before every model forward')
        # The exact residual is detached; no RNG is drawn and autograd is unchanged.
        error=element_loss.detach().to(device='cpu',dtype=torch.float64).numpy()
        ctx=self.context;self.context=None
        original,horizon=ctx['padding'].shape
        if error.ndim!=3 or error.shape[1:]!=(horizon,16) or error.shape[0]%original:
            raise RuntimeError('Actual action-head shape does not match audit context')
        repeat=error.shape[0]//original;tasks=ctx['tasks'];by_task={}
        grouped=error.reshape(repeat,original,horizon,16)
        for task in sorted(set(tasks)):
            indices=[i for i,x in enumerate(tasks) if x==task]
            selected=grouped[:,indices].reshape(-1,horizon,16)
            by_task[task]=_partition(selected,np.tile(ctx['padding'][indices],(repeat,1)))
        self.records.append(dict(forwards=1,source_window_exposures=original,
            repeated_noise_window_exposures=error.shape[0],sample_ids=ctx['sample_ids'],
            flow_residual=_partition(error,np.tile(ctx['padding'],(repeat,1))),by_task=by_task,
            metadata=ctx['metadata']))

    def consume_update(self):
        result=aggregate_updates(self.records);self.records=[];return result


def install_flow_audit(head):
    """Materialize the identical owning loss residual, audit detached, same mean."""
    if hasattr(head,'_stage_flow_audit'):raise RuntimeError('Already installed')
    original=head.forward.__func__;source=textwrap.dedent(inspect.getsource(original));tree=ast.parse(source)
    function=next(n for n in tree.body if isinstance(n,ast.FunctionDef));function.decorator_list=[]
    assignments=[(i,n) for i,n in enumerate(function.body) if isinstance(n,ast.Assign) and
                 any(isinstance(t,ast.Name) and t.id=='loss' for t in n.targets)]
    if len(assignments)!=1:raise RuntimeError('Expected exactly one owning loss assignment')
    i,node=assignments[0];expected=ast.parse('((pred_actions - velocity) ** 2).mean()',mode='eval').body
    if ast.dump(node.value,include_attributes=False)!=ast.dump(expected,include_attributes=False):
        raise RuntimeError('Owning FLOW loss changed')
    function.body[i:i+1]=ast.parse('_stage_element_loss = (pred_actions - velocity) ** 2\nself._stage_flow_audit.record(_stage_element_loss)\nloss = _stage_element_loss.mean()').body
    namespace=dict(original.__globals__);exec(compile(ast.fix_missing_locations(tree),inspect.getsourcefile(original),'exec'),namespace)
    audit=FlowAudit();audit.source_binding=dict(source_file=inspect.getsourcefile(original),forward_sha256=hashlib.sha256(source.encode()).hexdigest(),process_only=True)
    head._stage_flow_audit=audit;head.forward=types.MethodType(namespace[function.name],head);return audit


def make_probe_selection(dataset):
    """Every trajectory in the separately constructed val dataset, three anchors."""
    groups=defaultdict(dict)
    for index,(episode,start) in enumerate(dataset.index):groups[(episode['task'],episode['episode_id'])][int(start)]=index
    selected=[]
    for (task,episode_id),mapping in sorted(groups.items()):
        last=max(mapping)
        for phase,start in (('start',0),('middle',last//2),('terminal',last)):
            if start not in mapping:raise RuntimeError('Expected repeat-last val data to retain every anchor')
            selected.append(dict(dataset_index=mapping[start],task=task,episode_id=episode_id,start=start,phase=phase))
    return selected


def _physical_summaries(rows):
    """Per-horizon/per-arm means include separately labeled artificial holds."""
    if not rows:return {}
    summary={}
    for category in ('total','real','padded'):
        include=np.stack([np.ones(len(r['padding']),dtype=bool) if category=='total' else
                 ~np.asarray(r['padding'],dtype=bool) if category=='real' else np.asarray(r['padding'],dtype=bool) for r in rows])
        invalid=np.asarray([r.get('invalid_target_mask',[False]*len(r['padding'])) for r in rows],dtype=bool)
        result=dict(target_vectors=int(include.sum()),invalid_target_vectors=int((include & invalid).sum()),by_arm={})
        for arm in ('left','right'):
            output={}
            for key in ('position_l2_m','rotation_geodesic_rad','gripper_abs'):
                values=np.asarray([r['physical_error'][arm][key] for r in rows],dtype=float)
                valid=include & np.isfinite(values);count=int(valid.sum())
                output[key]=dict(mean=float(values[valid].mean()) if count else None,
                    p95=float(np.percentile(values[valid],95)) if count else None,max=float(values[valid].max()) if count else None,
                    valid_count=count,by_horizon_sum=np.where(valid,values,0.).sum(axis=0).tolist(),
                    by_horizon_count=valid.sum(axis=0).tolist())
            result['by_arm'][arm]=output
        normalized=np.stack([r['normalized_component_squared_error'] for r in rows])
        physical=np.stack([r['decoded_component_squared_error'] for r in rows])
        result['normalized_component_error']=_partition(normalized,~include)['real']
        result['decoded_component_error']=_partition(physical,~include)['real']
        summary[category]=result
    return summary


def action_prediction_metrics(normalized_pred,examples,statistics,selection=None):
    """Physical errors from actual sampled model actions, not FLOW velocity error."""
    from robotwin_adapt.actions import denormalize,decode_relative
    predicted=np.asarray(normalized_pred,dtype=np.float64)
    labels=np.stack([x['action'] for x in examples]);padding=np.stack([x['action_padding_mask'] for x in examples])
    if predicted.shape!=labels.shape or predicted.shape[2]!=16:
        raise ValueError('Model predictions must be [B,H,16] and match labels')
    rows=[]
    for i,(pred,target,example) in enumerate(zip(predicted,labels,examples)):
        anchor=denormalize(np.asarray(example['state'])[0],statistics['state'])
        relative_pred=denormalize(pred,statistics['action']);relative_target=denormalize(target,statistics['action'])
        valid=np.isfinite(relative_pred).all(axis=-1)
        for offset in (0,8):valid &= np.linalg.norm(relative_pred[:,offset+3:offset+7],axis=-1)>=1e-8
        absolute_pred=np.full(relative_pred.shape,np.nan,dtype=float)
        if valid.any():absolute_pred[valid]=decode_relative(relative_pred[valid],anchor)
        absolute_target=decode_relative(relative_target,anchor)
        physical={}
        for arm,offset in (('left',0),('right',8)):
            pq=absolute_pred[:,offset+3:offset+7].astype(float);tq=absolute_target[:,offset+3:offset+7].astype(float)
            pq/=np.linalg.norm(pq,axis=-1,keepdims=True);tq/=np.linalg.norm(tq,axis=-1,keepdims=True)
            angle=2*np.arccos(np.clip(np.abs((pq*tq).sum(axis=-1)),0,1))
            physical[arm]=dict(position_l2_m=np.linalg.norm(absolute_pred[:,offset:offset+3]-absolute_target[:,offset:offset+3],axis=-1).tolist(),
                rotation_geodesic_rad=angle.tolist(),gripper_abs=np.abs(absolute_pred[:,offset+7]-absolute_target[:,offset+7]).tolist())
        # Sign-align each predicted quaternion before reporting raw component MSE.
        aligned=absolute_pred.astype(float).copy()
        for offset in (0,8):
            q=aligned[:,offset+3:offset+7];reference=absolute_target[:,offset+3:offset+7]
            q*=np.where((q*reference).sum(axis=-1,keepdims=True)<0,-1,1)
        def finite_list(array):
            array=np.asarray(array,dtype=float);return np.where(np.isfinite(array),array,None).tolist()
        physical={arm:{key:finite_list(value) for key,value in error.items()} for arm,error in physical.items()}
        rows.append(dict(selection=selection[i] if selection is not None else {'batch_index':i,'task':'unspecified'},padding=padding[i].tolist(),
            invalid_target_mask=(~valid).tolist(),invalid_target_indices=np.flatnonzero(~valid).tolist(),
            invalid_reason='Nonfinite component or relative quaternion norm<1e-8; invalid physical metrics omitted, counts explicit.',
            physical_error=physical,normalized_component_squared_error=finite_list(np.square(pred-target)),
            decoded_component_squared_error=finite_list(np.square(aligned-absolute_target)),
            predicted_absolute_xyzw=finite_list(absolute_pred),target_absolute_xyzw=absolute_target.tolist(),
            raw_relative_quaternion_norms={arm:finite_list(np.linalg.norm(relative_pred[:,o+3:o+7],axis=-1)) for arm,o in (('left',0),('right',8))}))
    return dict(summary=_physical_summaries(rows),by_task={task:_physical_summaries([r for r in rows if r['selection'].get('task')==task])
        for task in sorted(set(r['selection'].get('task','unspecified') for r in rows))},rows=rows,
        units=dict(position='meter',rotation='radian geodesic, quaternion sign invariant',gripper='normalized command absolute error',
                   component='decoded xyz meters; sign-aligned unit quaternion components; normalized gripper command'),
        scope='Sampled action predictions on fixed held-out trajectories. Artificial holds separately reported. This is distinct from online execution tracking.')


def offline_action_probe(model,dataset,selection,statistics,seed=7362,batch_size=1):
    """No training-RNG or module-mode changes survive the fixed offline probe."""
    python_state=random.getstate();numpy_state=np.random.get_state();cpu_state=torch.get_rng_state()
    cuda_states=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    modes=[(module,module.training) for module in model.modules()]
    rows=[]
    try:
        random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
        if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
        model.eval()
        with torch.inference_mode():
            for start in range(0,len(selection),batch_size):
                selected=selection[start:start+batch_size];examples=[dataset[x['dataset_index']] for x in selected]
                human_inputs={}
                mode=getattr(model,'config',{}).get('framework',{}).get('human_condition',{}).get('mode','none')
                if mode=='native_video':
                    demos=[example.get('human_demo') for example in examples]
                    if any(demo is None for demo in demos):
                        raise ValueError('Native-video action probe needs human_demo in every dataset sample')
                    human_inputs['human_demos']=demos
                result=model.predict_action(batch_images=[x['image'] for x in examples],instructions=[x['lang'] for x in examples],
                    state=np.stack([x['state'] for x in examples]),**human_inputs)
                measured=action_prediction_metrics(result['normalized_actions'],examples,statistics,selected)
                rows.extend(measured['rows'])
    finally:
        for module,training in modes:module.training=training
        random.setstate(python_state);np.random.set_state(numpy_state);torch.set_rng_state(cpu_state)
        if cuda_states is not None:torch.cuda.set_rng_state_all(cuda_states)
    return dict(seed=seed,windows=len(rows),summary=_physical_summaries(rows),
        by_task={task:_physical_summaries([r for r in rows if r['selection']['task']==task]) for task in sorted(set(r['selection']['task'] for r in rows))},
        rows=rows,training_rng_restored=True,model_modes_restored=True,
        scope='Fixed trajectory-heldout action prediction probe, not online rollout. Actual sampling via model.predict_action; same independent probe RNG at each checkpoint.')
