"""Bounded retention for NEW H50/K32 weights-only45k to60k output only.

All existing experiment checkpoints are outside this module's authority. A
path-bound policy marker, immutable new-run bindings, and completed-checkpoint
manifests are required before deleting any explicitly enumerated regular file.
No recursive delete, torch import, or mutation of an incomplete save is used.
"""
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import subprocess

FORMAT = 'h50_pilot_full_state_v1'
POLICY = 'h50_warmstart60000_retention_v1'
MARKER = '.warmstart60000-retention.json'
MILESTONES = ()
CHECKPOINT_BYTES = 30630250836
GIB = 1024 ** 3
_STEP = re.compile(r'step-([1-9][0-9]*)\Z')
_SHA = re.compile(r'[0-9a-f]{64}\Z')


def _uid():
    return os.getuid() if hasattr(os, 'getuid') else 0


def _checked(path, directory=False):
    path = Path(os.path.abspath(path))
    for ancestor in (path, *path.parents):
        if ancestor.is_symlink() or getattr(ancestor, 'is_junction', lambda: False)():
            raise ValueError('Symlink/junction is outside retention authority: ' + str(ancestor))
    info = path.lstat()
    expected = stat.S_ISDIR if directory else stat.S_ISREG
    if not expected(info.st_mode) or info.st_uid != _uid():
        raise ValueError('Expected an owned regular ' + ('directory: ' if directory else 'file: ') + str(path))
    return path, info


def _digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(16 * 1024 ** 2), b''):
            h.update(chunk)
    return h.hexdigest()


def _read(path):
    path, _ = _checked(path)
    return json.loads(path.read_text(encoding='utf-8'))


def _json_create(path, value):
    with Path(path).open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, sort_keys=True, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())


def _audit(root, value):
    target = root / 'retention.jsonl'
    if target.exists() or target.is_symlink():
        _checked(target)
    with target.open('a', encoding='utf-8') as f:
        f.write(json.dumps(dict(at_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), **value),
                           sort_keys=True, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())


def _bindings(root):
    bindings = _read(root / 'bindings.json')
    cfg = bindings.get('config', {})
    for key, expected in dict(max_steps=60000, warmstart_base_step=45000, warmstart_new_updates=15000,
                              warmstart_model_sha256='6de2c48a71757d053aa9f98f8b5fafe2c84e0e7c597099e73aadb262ad3d8198',
                              learning_rate_loaded=2e-6,learning_rate_new=2e-5,milestone_steps=[],
                              keep_full_checkpoints=1,save_every=1000,expected_world_size=8, action_horizon=50,
                              execute_steps=32, trainable_parameter_dtype='float32', tail_padding='repeat_last').items():
        if cfg.get(key) != expected:
            raise ValueError('Only the new authorized new warmstart60k recipe may be pruned: ' + key)
    if bindings.get('world_size') != 8 or bindings.get('diagnostic') is not False:
        raise ValueError('Retention is restricted to the eight-rank non-diagnostic full run')
    return bindings


def initialize_retention(output_root):
    """Rank0, after bindings.json and before any new-run checkpoint is written.

    Calling again is safe only for exactly the same path and frozen bindings.
    Existing checkpoints forbid FIRST policy creation, preventing retroactive
    adoption of an old run (including the four preserved stage-A checkpoints).
    """
    root, _ = _checked(output_root, directory=True)
    _bindings(root)
    expected = dict(policy=POLICY, output_root=str(root), bindings_sha256=_digest(root/'bindings.json'),
                    keep_recent=1, milestones=list(MILESTONES), checkpoint_every=1000,
                    original_experiments_outside_scope=True)
    marker = root / MARKER
    if marker.exists() or marker.is_symlink():
        if _read(marker) != expected:
            raise ValueError('Retention policy/path/bindings changed')
    else:
        if (root/'checkpoints').exists() or (root/'checkpoints').is_symlink():
            raise ValueError('Cannot retroactively adopt an existing checkpoint tree')
        for name in ('milestones', 'checkpoint_metadata'):
            if (root/name).exists() or (root/name).is_symlink():
                raise ValueError('Cannot retroactively adopt an existing retention tree')
        _json_create(marker, expected)
    return expected


def _policy(root):
    root, _ = _checked(root, directory=True)
    policy = _read(root/MARKER)
    if (policy.get('policy') != POLICY or policy.get('output_root') != str(root)
            or policy.get('bindings_sha256') != _digest(root/'bindings.json')
            or policy.get('keep_recent') != 1 or policy.get('milestones') != list(MILESTONES)
            or policy.get('checkpoint_every') != 1000):
        raise ValueError('Retention is not bound to this new output and configuration')
    return root, _bindings(root)


def _checkpoint(root, path, bindings):
    path, _ = _checked(path, directory=True)
    match = _STEP.fullmatch(path.name)
    if path.parent != root/'checkpoints' or not match:
        raise ValueError('Checkpoint is outside the exact new-run checkpoint root')
    step = int(match.group(1))
    if not 45000 < step <= 60000 or step % 1000:
        raise ValueError('Only new full-run 1,000-step checkpoint directories are eligible')
    marker = _read(path/'COMPLETE.json')
    state = _read(path/'global.json')
    schedule = _read(path/'scheduler.json')
    if any(x.get('format') != FORMAT for x in (marker, state)):
        raise ValueError('Unknown complete checkpoint format')
    if any(x.get('global_step') != step or x.get('world_size') != 8 for x in (marker, state)):
        raise ValueError('Checkpoint global step/world identity mismatch')
    if (state.get('bindings') != bindings or state.get('accumulation_microstep') != 0
            or state.get('scaler_present') is not False or state.get('ema_present') is not False
            or schedule.get('completed_steps') != step
            or schedule.get('base_step') != 45000
            or schedule.get('local_completed_steps') != step-45000
            or schedule.get('kind') != 'model_only_warmstart_offset_lr_v1'
            or schedule.get('new_update_limit') != 15000
            or schedule.get('inner', {}).get('completed_steps') != step-45000
            or schedule.get('inner', {}).get('recipe') != dict(warmup_steps=1000,
                adapter_warmup_steps=50,schedule_total_steps=15000,schedule_offset=0)):
        raise ValueError('Checkpoint is not the new run optimizer boundary')
    names = {'model.pt','optimizer.pt','global.json','scheduler.json'} | {f'rank-{i}.pt' for i in range(8)}
    entries = marker.get('files', [])
    if (marker.get('integrity') != 'sha256' or len(entries) != len(names)
            or {x.get('path') for x in entries} != names):
        raise ValueError('Complete SHA256 manifest does not cover the exact eight-rank files')
    if {x.name for x in path.iterdir()} != names | {'COMPLETE.json'}:
        raise ValueError('Unexpected directory contents: no unlisted file may be removed')
    signatures = {}
    for entry in entries:
        f, st = _checked(path/entry['path'])
        if (type(entry.get('bytes')) is not int or entry['bytes'] != st.st_size
                or not isinstance(entry.get('sha256'), str) or not _SHA.fullmatch(entry['sha256'])):
            raise ValueError('Checkpoint manifest file metadata mismatch: ' + f.name)
        # Rehash every file before the newly complete save can authorize pruning.
        # A COMPLETE marker alone is not proof of durable, intact model/Adam bytes.
        if _digest(f) != entry['sha256']:
            raise ValueError('Small checkpoint file SHA256 mismatch: ' + f.name)
        signatures[f.name] = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_nlink)
    return dict(path=path, step=step, manifest=marker, signatures=signatures,
                marker_signature=(_checked(path/'COMPLETE.json')[1].st_ino, _digest(path/'COMPLETE.json')))


def _subdirectory(root, name):
    target = root/name
    if not target.exists() and not target.is_symlink():
        target.mkdir()
    return _checked(target, directory=True)[0]


def _copy_once(source, target):
    _checked(source)
    if target.exists() or target.is_symlink():
        _checked(target)
        if target.stat().st_size != source.stat().st_size or _digest(target) != _digest(source):
            raise ValueError('Existing metadata archive differs: ' + str(target))
        return
    with source.open('rb') as src, target.open('xb') as dst:
        for chunk in iter(lambda: src.read(1024**2), b''):
            dst.write(chunk)
        dst.flush()
        os.fsync(dst.fileno())
    if _digest(source) != _digest(target):
        raise ValueError('Metadata archive copy verification failed')


def _archive(root, checked):
    folder = _subdirectory(_subdirectory(root, 'checkpoint_metadata'), 'step-'+str(checked['step']))
    for name in ('global.json','scheduler.json',*(f'rank-{i}.pt' for i in range(8))):
        _copy_once(checked['path']/name, folder/name)
    _copy_once(checked['path']/'COMPLETE.json', folder/'COMPLETE.source.json')
    note = dict(state='METADATA_ARCHIVE_NOT_A_FULL_RESUMABLE_CHECKPOINT', global_step=checked['step'],
                source_checkpoint=str(checked['path']), source_complete_sha256=checked['marker_signature'][1])
    if (folder/'ARCHIVED.json').exists():
        if _read(folder/'ARCHIVED.json') != note:
            raise ValueError('Existing metadata archive provenance changed')
    else:
        _json_create(folder/'ARCHIVED.json', note)
    return folder


def _sync_directory(path):
    """Linux durability barrier; failures propagate before any predecessor prune."""
    flags = os.O_RDONLY | getattr(os, 'O_DIRECTORY', 0)
    descriptor = os.open(str(path), flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _sync_file(path):
    descriptor=os.open(str(path),os.O_RDONLY)
    try:os.fsync(descriptor)
    finally:os.close(descriptor)


def _pin_model(root, checked):
    source, original = _checked(checked['path']/'model.pt')
    entry = next(x for x in checked['manifest']['files'] if x['path']=='model.pt')
    if _digest(source) != entry['sha256']:
        raise ValueError('Milestone model SHA256 differs from COMPLETE manifest')
    milestones = _subdirectory(root, 'milestones')
    target_root = _subdirectory(milestones, 'step-'+str(checked['step']))
    target = target_root/'model.pt'
    if target.exists() or target.is_symlink():
        _, st = _checked(target)
        if (st.st_dev, st.st_ino) != (original.st_dev, original.st_ino):
            raise ValueError('Existing milestone model is not the same hard-linked weight')
    else:
        os.link(source, target)
    for name in ('model_config.json','statistics.json','settings.yaml','bindings.json'):
        _copy_once(root/name, target_root/name)
    provenance = dict(kind='weights_only_not_exact_resume', global_step=checked['step'],
        local_update=checked['step']-45000, global_step_offset=45000,
        source_checkpoint=str(checked['path']), source_complete_sha256=checked['marker_signature'][1],
        source_global_sha256=_digest(checked['path']/'global.json'),
        model_sha256=entry['sha256'], predicted_horizon=50, execute_steps=32,
        optimizer_present=False, sampler_present=False, rng_present=False, full_resume=False)
    note=target_root/'SOURCE.json'
    if note.exists():
        if _read(note)!=provenance:raise ValueError('Milestone source provenance changed')
    else:_json_create(note,provenance)
    names=['model.pt','model_config.json','statistics.json','settings.yaml','bindings.json','SOURCE.json']
    files=[dict(path=name,bytes=_checked(target_root/name)[1].st_size,sha256=_digest(target_root/name)) for name in names]
    marker=dict(format='h50_warmstart_weights_only_v1',global_step=checked['step'],
        local_update=checked['step']-45000,global_step_offset=45000,full_resume=False,
        kind='inference_weights_only',integrity='sha256',files=files)
    if (target_root/'COMPLETE.json').exists():
        if _read(target_root/'COMPLETE.json')!=marker:raise ValueError('Milestone COMPLETE changed')
    else:_json_create(target_root/'COMPLETE.json',marker)
    # The link, inference metadata and honest marker must all survive a crash
    # before their source full checkpoint is allowed to be demoted.
    _sync_directory(target_root);_sync_directory(milestones);_sync_directory(root)
    return str(target)


def _publish_latest(root, checked):
    # save_full_checkpoint fsyncs files, but its atomic renames also need these
    # directory barriers before an earlier complete checkpoint can be deleted.
    _sync_directory(checked['path']);_sync_directory(checked['path'].parent)
    # Exact resume also needs the root recipe and model/statistics bindings.
    # Some are written by OmegaConf, so explicitly flush them here as well.
    for name in ('bindings.json','settings.yaml','statistics.json','model_config.json'):
        file,_=_checked(root/name)
        _sync_file(file)
    _sync_directory(root);_sync_directory(root.parent)
    record=dict(format='h50_warmstart_latest_full_v1',global_step=checked['step'],
        local_update=checked['step']-45000,global_step_offset=45000,full_resume=True,
        checkpoint=checked['path'].relative_to(root).as_posix(),
        complete_sha256=_digest(checked['path']/'COMPLETE.json'))
    latest=root/'latest.json'
    if latest.exists() or latest.is_symlink():_checked(latest)
    temporary=root/('.latest.json.tmp-'+str(os.getpid()))
    _json_create(temporary,record)
    os.replace(temporary,latest)
    _sync_directory(root)
    return record


def retain_after_save(output_root, completed_checkpoint, keep_recent=1, milestones=MILESTONES):
    """Rank0 only, after the collective full save and before the next update.

    The trainer must barrier before/after this call. Incomplete checkpoint
    directories are preserved. Only older complete checkpoints of THIS new
    full run can be demoted, metadata-archived, and explicitly unlinked.
    """
    if keep_recent != 1 or tuple(milestones) != MILESTONES:
        raise ValueError('The authorized new-run retention policy is immutable')
    root, bindings = _policy(output_root)
    directory, _ = _checked(root/'checkpoints', directory=True)
    current = _checkpoint(root, completed_checkpoint, bindings)
    complete = []
    for candidate in directory.iterdir():
        if not _STEP.fullmatch(candidate.name):
            continue
        _checked(candidate, directory=True)
        if (candidate/'COMPLETE.json').is_symlink():
            raise ValueError('Complete marker cannot be a symlink')
        if not (candidate/'COMPLETE.json').exists():
            continue
        complete.append(_checkpoint(root, candidate, bindings))
    complete.sort(key=lambda x:x['step'])
    if not complete or complete[-1]['path'] != current['path']:
        raise ValueError('Retention must follow the latest complete save')
    pinned = []
    for item in complete:
        if item['step'] in milestones:
            pinned.append(_pin_model(root, item))
            # Pinning intentionally increments model.pt's hard-link count.
            # Bind the deletion plan to that new, now-verified identity.
            refreshed = _checkpoint(root, item['path'], bindings)
            item.update(refreshed)
    latest = _publish_latest(root, current)
    kept = complete[-keep_recent:]
    deleted = []
    released = 0
    for item in complete[:-keep_recent]:
        archive = _archive(root, item)
        # Recheck all exact file identities before demotion, so no changed or
        # newly added path can be swept into a deletion operation.
        verified = _checkpoint(root, item['path'], bindings)
        if verified['signatures'] != item['signatures'] or verified['marker_signature'] != item['marker_signature']:
            raise ValueError('Checkpoint changed after retention planning')
        _audit(root, dict(event='PRUNE_COMMITTED', global_step=item['step'], checkpoint=str(item['path']), archive=str(archive)))
        source_marker = item['path']/'COMPLETE.json'
        deleting_marker = item['path']/'RETENTION_DELETING.json'
        if deleting_marker.exists() or deleting_marker.is_symlink():
            raise ValueError('Unexpected deletion marker')
        source_marker.rename(deleting_marker)
        # A crash now leaves an unambiguous non-complete directory; no load
        # can confuse a partially pruned historical save with a resumable one.
        for name, signature in item['signatures'].items():
            f, st = _checked(item['path']/name)
            if (st.st_ino,st.st_size,st.st_mtime_ns,st.st_nlink) != signature:
                raise ValueError('File identity changed during explicit deletion: '+str(f))
            if st.st_nlink == 1:
                released += getattr(st, 'st_blocks', (st.st_size+511)//512)*512
            f.unlink()
        _checked(deleting_marker)
        deleting_marker.unlink()
        item['path'].rmdir()
        deleted.append(item['step'])
        _audit(root, dict(event='PRUNE_FINISHED', global_step=item['step'], checkpoint=str(item['path']), archive=str(archive)))
    result = dict(saved_step=current['step'], latest=latest, kept_full_steps=[x['step'] for x in kept],
                  deleted_full_steps=deleted, pinned_models=pinned,
                  estimated_allocated_bytes_released=released,
                  scope='Only completed checkpoints within the path-bound NEW warmstart60000 output')
    _audit(root, dict(event='RETENTION_COMPLETE', **result))
    return result


def require_checkpoint_capacity(predicted_checkpoint_bytes=CHECKPOINT_BYTES, reserve_bytes=8*GIB,
                                *, quota_text=None):
    """Fail before a save if measured user-home quota lacks write headroom."""
    if (type(predicted_checkpoint_bytes) is not int or predicted_checkpoint_bytes <= 0
            or type(reserve_bytes) is not int or reserve_bytes < 0):
        raise ValueError('Checkpoint and reserve sizes must be valid byte counts')
    if quota_text is None:
        quota_text = subprocess.check_output(
            ['/usr/lpp/mmfs/bin/mmlsquota','-u','zhuangxy','--block-size','M','gpfs'], text=True, timeout=30)
    rows = [line.split() for line in quota_text.splitlines() if line.split()[:3] == ['gpfs','home','USR']]
    if len(rows) != 1 or len(rows[0]) < 7:
        raise RuntimeError('Cannot establish the measured personal home quota')
    try:
        used, limit, doubtful = (int(rows[0][i]) for i in (3,5,6))
    except ValueError as error:
        raise RuntimeError('Non-numeric GPFS MiB quota counters') from error
    if min(used,doubtful) < 0 or limit <= 0:
        raise RuntimeError('Invalid/unbounded quota counters; do not infer capacity')
    available = (limit-used-doubtful)*1024**2
    result = dict(used_mib=used, hard_limit_mib=limit, in_doubt_mib=doubtful,
                  available_bytes_after_reservation=available,
                  required_bytes=predicted_checkpoint_bytes+reserve_bytes,
                  predicted_checkpoint_bytes=predicted_checkpoint_bytes, reserve_bytes=reserve_bytes,
                  status='PASS' if available >= predicted_checkpoint_bytes+reserve_bytes else 'INSUFFICIENT')
    if result['status'] != 'PASS':
        raise RuntimeError('Insufficient measured persistent quota before checkpoint write: '+json.dumps(result, sort_keys=True))
    return result
