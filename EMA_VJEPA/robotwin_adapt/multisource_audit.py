"""Read-only structural audit of extracted public HumanGen robot datasets.

This report describes evidence and unresolved semantics. It does not convert
actions, resample videos, authorize training, or claim physical control validity.
Video decoding is bounded by default; a checked prefix is not a full-file audit.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml


SOURCES = ('agibot', 'robocoin', 'robomind', 'interna1', 'oxe')


def fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_jsonl(path):
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


def parse_specs(transform, kind):
    specs = {}
    for entry in transform.get(kind, []):
        if not isinstance(entry, dict) or len(entry) != 1:
            raise ValueError(f'Invalid {kind} metadata entry')
        name, spec = next(iter(entry.items()))
        if not isinstance(spec, dict) or 'origin_keys' not in spec:
            raise ValueError(f'Missing origin_keys for {name}')
        specs[name] = spec
    return specs


def origin_columns(spec):
    origin = spec['origin_keys']
    if isinstance(origin, str):
        return [origin]
    return [next(iter(item)) for item in origin]


def origin_values(columns, spec):
    origin = spec['origin_keys']
    if isinstance(origin, str):
        values = np.asarray(columns[origin], dtype=np.float64)
        return values.reshape(len(values), -1)
    values = []
    for item in origin:
        key, selection = next(iter(item.items()))
        array = np.asarray(columns[key], dtype=np.float64).reshape(len(columns[key]), -1)
        values.append(array[:, int(selection['start']):int(selection['end'])])
    return np.concatenate(values, axis=1)


def matching_semantics(state, action):
    """Require explicit compatible representations before comparing values.

    A numerical equality without units/frame/representation evidence does not
    establish a next-state action contract. Missing fields remain unresolved.
    """
    required = ('format', 'unit', 'coordinate_frame')
    missing = [key for key in required if key not in state or key not in action]
    if missing:
        return False, 'Missing explicit ' + ', '.join(missing)
    if any(state[key] != action[key] for key in required):
        return False, 'State/action representation, units, or coordinate frame differs'
    if action.get('absolute_value') is not True:
        return False, 'Action is not explicitly declared absolute'
    if int(state.get('shift', 0)) != 0 or int(action.get('shift', 0)) != 0:
        return False, 'Metadata shifts require a separately verified temporal adapter'
    return True, None


def audit_timestamps(values, fps):
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    result = {'rows': len(values), 'finite': bool(np.isfinite(values).all())}
    if len(values) < 2 or not result['finite']:
        return dict(result, status='unresolved', reason='Need at least two finite timestamps')
    delta = np.diff(values)
    result.update(start=float(values[0]), end=float(values[-1]),
                  strictly_increasing=bool(np.all(delta > 0)),
                  delta_min=float(delta.min()), delta_max=float(delta.max()),
                  delta_median=float(np.median(delta)))
    if not result['strictly_increasing']:
        return dict(result, status='failed', reason='Non-increasing timestamps within episode')
    if not isinstance(fps, (int, float)) or not np.isfinite(fps) or fps <= 0:
        return dict(result, status='unresolved', reason='No valid declared fps')
    result['matches_declared_fps'] = bool(np.allclose(delta, 1 / fps, atol=1e-4, rtol=1e-3))
    return dict(result, status='passed' if result['matches_declared_fps'] else 'failed')


def audit_next_state(columns, states, actions):
    findings = []
    for action_name, action in actions.items():
        state_name = 'observation.state.' + action_name.removeprefix('action.')
        state = states.get(state_name)
        row = {'action': action_name, 'state': state_name}
        if state is None:
            findings.append(dict(row, status='unresolved', reason='No matching declared state component'))
            continue
        compatible, reason = matching_semantics(state, action)
        if not compatible:
            findings.append(dict(row, status='unresolved', reason=reason))
            continue
        left, right = origin_values(columns, action), origin_values(columns, state)
        if left.shape != right.shape or len(left) < 2:
            findings.append(dict(row, status='unresolved', reason='Incompatible shapes or too few rows'))
            continue
        if not np.isfinite(left).all() or not np.isfinite(right).all():
            findings.append(dict(row, status='failed', reason='Nonfinite state/action values'))
            continue
        findings.append(dict(row, status='measured',
            current_state_max_abs_error=float(np.max(np.abs(left - right))),
            next_state_max_abs_error=float(np.max(np.abs(left[:-1] - right[1:]))),
            interpretation='Numeric diagnostic only; not proof of actuator command or physical replay validity'))
    return findings


def audit_video(path, mode='headers', max_frames=256):
    result = {'path': str(path), 'mode': mode}
    if mode == 'none':
        return dict(result, status='not_checked')
    try:
        import av
    except ImportError:
        return dict(result, status='unresolved', reason='PyAV is not installed')
    try:
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            result.update(width=stream.width, height=stream.height,
                declared_frames=int(stream.frames),
                average_rate=float(stream.average_rate) if stream.average_rate else None,
                duration_seconds=float(stream.duration * stream.time_base) if stream.duration is not None else None)
            if mode == 'headers':
                return dict(result, status='headers_only', full_decode_checked=False)
            times = []
            complete = True
            for index, frame in enumerate(container.decode(stream)):
                if max_frames and index >= max_frames:
                    complete = False
                    break
                times.append(float(frame.pts * frame.time_base) if frame.pts is not None else None)
            valid = bool(times) and all(value is not None and np.isfinite(value) for value in times)
            monotonic = valid and all(b > a for a, b in zip(times, times[1:]))
            return dict(result, status='passed' if monotonic else 'failed',
                full_decode_checked=complete, decoded_frames=len(times), pts_seconds=times,
                pts_strictly_increasing=bool(monotonic))
    except Exception as error:
        return dict(result, status='failed', reason=type(error).__name__ + ': ' + str(error), full_decode_checked=False)


def align_video_pts(videos, timestamps, fps):
    """Compare only decoded prefixes and retain the exact audited coverage."""
    timestamps = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    tolerance = .5 / fps + 1e-5 if isinstance(fps, (int, float)) and fps > 0 else None
    valid = {key: row for key, row in videos.items()
             if row.get('status') == 'passed' and row.get('pts_seconds')}
    result = {'tolerance_seconds': tolerance, 'per_camera': {}, 'cross_camera': [],
              'scope': 'Only decoded prefixes; no implicit timestamp-origin correction'}
    for key, row in videos.items():
        if key not in valid or tolerance is None or not len(timestamps):
            result['per_camera'][key] = {'status': 'unresolved', 'reason': 'Need decoded PTS, parquet timestamps, and fps'}
            continue
        pts = np.asarray(row['pts_seconds'])
        count = min(len(pts), len(timestamps))
        error = float(np.max(np.abs(pts[:count] - timestamps[:count])))
        full = row['full_decode_checked'] and len(pts) == len(timestamps)
        result['per_camera'][key] = dict(status='passed' if error <= tolerance else 'failed',
            compared_frames=count, max_abs_error_seconds=error, full_episode_coverage=bool(full),
            decoded_video_frames=len(pts), parquet_rows=len(timestamps))
    keys = sorted(valid)
    for index, first in enumerate(keys):
        for second in keys[index + 1:]:
            left, right = valid[first]['pts_seconds'], valid[second]['pts_seconds']
            count = min(len(left), len(right))
            error = float(np.max(np.abs(np.asarray(left[:count]) - np.asarray(right[:count]))))
            result['cross_camera'].append(dict(cameras=[first, second], compared_frames=count,
                max_abs_error_seconds=error, status='passed' if tolerance is not None and error <= tolerance else 'failed',
                full_episode_coverage=bool(valid[first]['full_decode_checked'] and valid[second]['full_decode_checked'] and len(left) == len(right))))
    return result


def _format_path(root, pattern, episode, camera=None, chunks_size=1000):
    values = dict(episode_index=int(episode), episode_chunk=int(episode) // chunks_size,
                  video_key=camera)
    return root / pattern.format(**values)


def task_inventory(task_root):
    """Summarize every discovered task without reading parquet bodies or video.

    Counts describe the files currently extracted. They are not a declaration
    that a download is complete or that one parquet file equals one episode.
    """
    task_root = Path(task_root)
    info_path = task_root / 'meta/info.json'
    info = json.loads(info_path.read_text(encoding='utf-8'))
    candidates = (task_root / 'meta/action_transform.yaml',
                  task_root.parent / 'meta/action_transform.yaml')
    transform_path = next((path for path in candidates if path.is_file()), None)
    transform = (yaml.safe_load(transform_path.read_text(encoding='utf-8')) or {}) if transform_path else {}
    images = parse_specs(transform, 'images')
    state_action_columns = sorted({key for kind in ('states', 'actions')
                                   for spec in parse_specs(transform, kind).values()
                                   for key in origin_columns(spec)})
    state_action_features = {}
    for column in state_action_columns:
        feature = info.get('features', {}).get(column)
        state_action_features[column] = dict(
            metadata_present=isinstance(feature, dict),
            **{key: feature.get(key) if isinstance(feature, dict) else None
               for key in ('dtype', 'shape', 'names', 'unit', 'coordinate_frame')})
    # These are explicit metadata declarations, never inferred from source or
    # directory names. Unknown embodiment information stays an empty mapping.
    embodiment_fields = ('robot_type', 'robot_name', 'embodiment', 'embodiment_id')
    embodiment = {location: {key: metadata[key] for key in embodiment_fields if key in metadata}
                  for location, metadata in (('info', info), ('action_transform', transform))}
    embodiment = {location: values for location, values in embodiment.items() if values}
    declared_cameras = sorted(key for key, spec in info.get('features', {}).items()
                              if spec.get('dtype') in ('video', 'image'))
    selected_cameras = sorted({key for spec in images.values() for key in origin_columns(spec)}) or declared_cameras
    parquets = list((task_root / 'data').rglob('*.parquet'))
    videos = list((task_root / 'videos').rglob('*.mp4'))
    camera_candidates = set(selected_cameras) | set(declared_cameras)
    actual_cameras = sorted(key for key in camera_candidates
                            if any(key in path.relative_to(task_root).parts for path in videos))
    episodes_path = task_root / 'meta/episodes.jsonl'
    episode_count = None
    if episodes_path.is_file():
        episode_count = 0
        with episodes_path.open(encoding='utf-8') as source:
            for line in source:
                if line.strip():
                    json.loads(line)
                    episode_count += 1
    return dict(path=str(task_root), info_sha256=fingerprint(info_path),
        fps=info.get('fps'), declared_total_episodes=info.get('total_episodes'),
        metadata_episodes_path=str(episodes_path) if episodes_path.is_file() else None,
        metadata_episode_records=episode_count, data_parquet_files=len(parquets),
        video_files=len(videos), selected_camera_keys=selected_cameras,
        state_action_feature_signature=state_action_features,
        explicit_embodiment=embodiment,
        declared_camera_keys=declared_cameras, actual_camera_keys=actual_cameras,
        actual_video_camera_directories=sorted({path.parent.name for path in videos}),
        selected_camera_keys_without_files=sorted(set(selected_cameras) - set(actual_cameras)),
        action_transform_path=str(transform_path) if transform_path else None,
        action_transform_sha256=fingerprint(transform_path) if transform_path else None,
        action_transform_missing=transform_path is None)


def inventory_groups(inventory):
    """Group declared schemas and give a deterministic representative per group."""
    groups = {}
    for task in inventory:
        if task.get('error'):
            continue
        signature = dict(action_transform_sha256=task['action_transform_sha256'],
                         camera_keys=task['selected_camera_keys'], fps=task['fps'],
                         state_action_feature_signature=task['state_action_feature_signature'],
                         explicit_embodiment=task['explicit_embodiment'])
        key = json.dumps(signature, sort_keys=True)
        if key not in groups:
            groups[key] = dict(signature,
                schema_id=hashlib.sha256(key.encode()).hexdigest(),
                task_count=0, task_paths=[], representative_task_path=task['path'],
                declared_total_episodes_known=0, metadata_episode_records_known=0,
                metadata_episode_records_missing_tasks=0, data_parquet_files=0,
                action_transform_missing=task['action_transform_missing'])
        group = groups[key]
        group['task_count'] += 1
        group['task_paths'].append(task['path'])
        if isinstance(task['declared_total_episodes'], int):
            group['declared_total_episodes_known'] += task['declared_total_episodes']
        if task['metadata_episode_records'] is None:
            group['metadata_episode_records_missing_tasks'] += 1
        else:
            group['metadata_episode_records_known'] += task['metadata_episode_records']
        group['data_parquet_files'] += task['data_parquet_files']
    return sorted(groups.values(), key=lambda group: group['representative_task_path'])


def audit_task(task_root, episodes_per_task=2, video_mode='headers', max_video_frames=256):
    task_root = Path(task_root)
    info_path = task_root / 'meta/info.json'
    info = json.loads(info_path.read_text(encoding='utf-8'))
    transforms = (task_root / 'meta/action_transform.yaml', task_root.parent / 'meta/action_transform.yaml')
    transform_path = next((path for path in transforms if path.is_file()), None)
    transform = yaml.safe_load(transform_path.read_text(encoding='utf-8')) or {} if transform_path else {}
    states, actions, images = (parse_specs(transform, kind) for kind in ('states', 'actions', 'images'))
    features = info.get('features', {})
    declared_cameras = sorted(key for key, spec in features.items() if spec.get('dtype') in ('video', 'image'))
    selected_cameras = sorted({key for spec in images.values() for key in origin_columns(spec)}) or declared_cameras
    parquets = sorted((task_root / 'data').rglob('*.parquet'))
    videos = sorted((task_root / 'videos').rglob('*.mp4'))
    metadata_episodes = read_jsonl(task_root / 'meta/episodes.jsonl')
    report = dict(path=str(task_root), info_sha256=fingerprint(info_path),
        declared_total_episodes=info.get('total_episodes'), metadata_episode_records=len(metadata_episodes),
        data_parquet_files=len(parquets), video_files=len(videos), fps=info.get('fps'),
        features=features, declared_cameras=declared_cameras, selected_cameras=selected_cameras,
        actual_video_camera_directories=sorted({path.parent.name for path in videos}),
        action_transform_path=str(transform_path) if transform_path else None,
        action_transform_sha256=fingerprint(transform_path) if transform_path else None,
        action_transform=transform, sampled_episodes=[], unresolved=[])
    report['declared_component_summary'] = {
        kind: {name: {key: spec.get(key) for key in
                     ('origin_keys', 'format', 'absolute_value', 'use_absolute',
                      'shift', 'unit', 'coordinate_frame')}
               for name, spec in specs.items()}
        for kind, specs in (('states', states), ('actions', actions))}
    if not transform_path:
        report['unresolved'].append('Missing action_transform.yaml; raw feature names do not establish action semantics')
    if not metadata_episodes:
        report['unresolved'].append('No meta/episodes.jsonl; counts and selection use available parquet evidence')
    if not parquets:
        report['unresolved'].append('No extracted data parquet files')
        return report
    try:
        import pyarrow.parquet as pq
    except ImportError:
        report['unresolved'].append('PyArrow is not installed; parquet evidence not inspected')
        return report
    chunk_size = int(info.get('chunks_size', 1000))
    episode_rows = metadata_episodes[:episodes_per_task]
    selected = []
    if episode_rows:
        for row in episode_rows:
            episode_id = int(row['episode_index'])
            try:
                path = _format_path(task_root, info.get('data_path', 'data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet'), episode_id, chunks_size=chunk_size)
            except (KeyError, ValueError):
                matches = [p for p in parquets if p.stem == f'episode_{episode_id:06d}']
                path = matches[0] if len(matches) == 1 else None
            selected.append((episode_id, path, row))
    else:
        selected = [(None, path, {}) for path in parquets[:episodes_per_task]]
    for requested_id, path, metadata in selected:
        episode = dict(requested_episode_index=requested_id, parquet_path=str(path) if path else None,
                       metadata=metadata, videos={})
        report['sampled_episodes'].append(episode)
        if path is None or not path.is_file():
            episode['error'] = 'Missing or unresolved episode parquet path'
            continue
        try:
            table = pq.read_table(path)
            if requested_id is not None and 'episode_index' in table.column_names:
                import pyarrow.compute as pc
                table = table.filter(pc.equal(table['episode_index'], requested_id))
            episode['rows'] = len(table)
            episode['parquet_schema'] = str(table.schema)
            ids = sorted(set(table['episode_index'].to_pylist())) if 'episode_index' in table.column_names else []
            episode['actual_episode_indices'] = ids
            if len(ids) != 1:
                episode['error'] = 'Need a single unambiguous episode per sampled time series'
                continue
            episode_id = ids[0]
            wanted = {key for spec in (*states.values(), *actions.values()) for key in origin_columns(spec)}
            missing = sorted(wanted - set(table.column_names))
            episode['missing_action_state_columns'] = missing
            columns = {key: table[key].to_pylist() for key in wanted if key in table.column_names}
            episode['observed_column_shapes'] = {key: list(np.asarray(values).shape) for key, values in columns.items()}
            episode['next_state_diagnostics'] = audit_next_state(columns, states, actions) if not missing else []
            timestamps = table['timestamp'].to_pylist() if 'timestamp' in table.column_names else []
            episode['timestamps'] = audit_timestamps(timestamps, info.get('fps'))
            for camera in selected_cameras:
                matches = [candidate for candidate in videos if candidate.parent.name == camera and candidate.stem == f'episode_{episode_id:06d}']
                if len(matches) != 1:
                    episode['videos'][camera] = dict(status='unresolved', reason='Missing or ambiguous per-episode video', matches=[str(value) for value in matches])
                    continue
                episode['videos'][camera] = audit_video(matches[0], video_mode, max_video_frames)
            episode['video_alignment'] = align_video_pts(episode['videos'], timestamps, info.get('fps'))
        except Exception as error:
            episode['error'] = type(error).__name__ + ': ' + str(error)
    return report


def audit_sources(root, sources=SOURCES, max_tasks_per_source=2, episodes_per_task=2,
                  video_mode='headers', max_video_frames=256):
    root = Path(root).resolve()
    report = dict(kind='read_only_public_robot_data_audit',
        created_at=datetime.now(timezone.utc).isoformat(), root=str(root),
        training_authorized=False, physical_control_verified=False,
        limits=dict(max_tasks_per_source=max_tasks_per_source, episodes_per_task=episodes_per_task,
                    video_mode=video_mode, max_video_frames=max_video_frames), sources={})
    for source in sources:
        if source not in SOURCES:
            raise ValueError(f'Unknown public source: {source}')
        directory = root / (source + '_data')
        infos = sorted(directory.rglob('meta/info.json')) if directory.is_dir() else []
        inventory = []
        for info_path in infos:
            try:
                inventory.append(task_inventory(info_path.parent.parent))
            except Exception as error:
                inventory.append(dict(path=str(info_path.parent.parent),
                    error=type(error).__name__ + ': ' + str(error)))
        known = [task for task in inventory if not task.get('error')]
        groups = inventory_groups(inventory)
        tasks = []
        selected_infos = infos[:max_tasks_per_source] if max_tasks_per_source else infos
        for info_path in selected_infos:
            try:
                task = audit_task(info_path.parent.parent, episodes_per_task, video_mode, max_video_frames)
            except Exception as error:
                task = dict(path=str(info_path.parent.parent), error=type(error).__name__ + ': ' + str(error))
            tasks.append(task)
        report['sources'][source] = dict(path=str(directory), exists=directory.is_dir(),
            discovered_tasks=len(infos), audited_tasks=len(tasks), tasks=tasks,
            inventory=inventory, schema_groups=groups,
            inventory_summary=dict(scope='All discovered info.json files; metadata and file counts only',
                tasks=len(inventory), metadata_errors=len(inventory) - len(known),
                schema_groups=len(groups),
                declared_total_episodes_known=sum(task['declared_total_episodes'] for task in known
                                                 if isinstance(task['declared_total_episodes'], int)),
                declared_total_episodes_missing_tasks=sum(not isinstance(task['declared_total_episodes'], int)
                                                         for task in known),
                metadata_episode_records_known=sum(task['metadata_episode_records'] for task in known
                                                   if task['metadata_episode_records'] is not None),
                metadata_episode_records_missing_tasks=sum(task['metadata_episode_records'] is None for task in known),
                data_parquet_files=sum(task['data_parquet_files'] for task in known),
                video_files=sum(task['video_files'] for task in known),
                action_transform_missing_tasks=sum(task['action_transform_missing'] for task in known)),
            sampled_episode_series=sum(len(task.get('sampled_episodes', [])) for task in tasks),
            status='available_for_audit' if infos else 'unresolved_no_extracted_task_metadata')
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', required=True, help='Extracted HumanGen root containing *_data directories')
    parser.add_argument('--output', required=True)
    parser.add_argument('--sources', default=','.join(SOURCES))
    parser.add_argument('--max-tasks-per-source', type=int, default=2, help='0 audits all discovered tasks')
    parser.add_argument('--episodes-per-task', type=int, default=2)
    parser.add_argument('--video-mode', choices=('none', 'headers', 'pts'), default='headers')
    parser.add_argument('--max-video-frames', type=int, default=256, help='0 decodes complete videos in pts mode')
    args = parser.parse_args()
    if args.max_tasks_per_source < 0 or args.episodes_per_task < 1 or args.max_video_frames < 0:
        parser.error('Limits must be nonnegative, with at least one episode per task')
    report = audit_sources(args.root, tuple(args.sources.split(',')), args.max_tasks_per_source,
                           args.episodes_per_task, args.video_mode, args.max_video_frames)
    output = Path(args.output).resolve()
    # Never overwrite the dataset's metadata or an arbitrary existing artifact.
    if output.exists():
        raise FileExistsError(f'Audit output already exists: {output}')
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x', encoding='utf-8') as destination:
        json.dump(report, destination, indent=2, ensure_ascii=False)
    print(json.dumps(dict(output=str(output), sources={name:dict(discovered_tasks=row['discovered_tasks'],
        audited_tasks=row['audited_tasks'], status=row['status']) for name, row in report['sources'].items()},
        training_authorized=False)))


if __name__ == '__main__':
    main()
