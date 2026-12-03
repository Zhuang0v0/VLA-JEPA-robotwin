"""Convert explicitly mapped Parquet + RGB videos to the audited NPZ contract.

This does not infer unknown action semantics. Source metadata must have been
checked by expert-action replay before alignment_verified can be set true.
"""
import argparse
import json
from pathlib import Path
import numpy as np
from .data import CAMERAS, load_episode, read_manifest

def sample_video(path, timestamps, offset, tolerance):
    import av
    frames, times = [], []
    with av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count = 2
        for frame in container.decode(video=0):
            if frame.time is None:
                raise ValueError('Video has no presentation timestamps')
            times.append(float(frame.time) + offset)
            frames.append(frame.to_ndarray(format='rgb24'))
    times = np.array(times)
    if not len(times) or np.any(np.diff(times) <= 0):
        raise ValueError('Invalid video timestamps')
    right = np.searchsorted(times, timestamps).clip(0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    indices = np.where(np.abs(times[left] - timestamps) < np.abs(times[right] - timestamps), left, right)
    if np.max(np.abs(times[indices] - timestamps)) > tolerance:
        raise ValueError('Camera/control timestamp mismatch; specify correct offset or resample explicitly')
    if len(np.unique(indices)) != len(indices):
        raise ValueError('Repeated camera frames: source/control rates differ; define an explicit resampling contract')
    return np.stack([frames[index] for index in indices])

def columns_to_eef(rows, columns):
    return np.stack([np.concatenate([np.asarray(row[column], dtype=np.float32).reshape(-1) for column in columns]) for row in rows])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True, help='Explicit source episode mappings; see docs/DATA_CONTRACT.md')
    parser.add_argument('--output', required=True, help='New output directory')
    args = parser.parse_args()
    source_path = Path(args.source).resolve()
    document = read_manifest(source_path)
    source = json.loads(source_path.read_text())
    if source.get('quaternion_order') not in ('xyzw', 'wxyz'):
        raise ValueError('Declare quaternion_order explicitly')
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    episodes = []
    import pyarrow.parquet as pq
    for episode in source['episodes']:
        base = source_path.parent
        table = pq.read_table(base / episode['path']).to_pylist()
        state = columns_to_eef(table, source['state_columns'])
        action = columns_to_eef(table, source['action_columns'])
        if source['quaternion_order'] == 'wxyz':
            for array in (state, action):
                for start in (3, 11):
                    array[:, start:start+4] = array[:, [start+1, start+2, start+3, start]]
        timestamp = np.array([row[source['timestamp_column']] for row in table], dtype=np.float64)
        arrays = {'state': state, 'action': action, 'timestamp': timestamp}
        for camera in CAMERAS:
            arrays[camera] = sample_video(base / episode['videos'][camera], timestamp,
                episode.get('video_time_offsets', {}).get(camera, 0), 0.5 / document['contract']['fps'] + 1e-5)
        # Keep paths independent of user-supplied episode identifiers.
        name = f'episode-{len(episodes):06d}.npz'
        np.savez_compressed(output / name, **arrays)
        load_episode(output / name)
        episodes.append({'task': episode['task'], 'episode_id': episode['episode_id'],
                         'instruction': episode['instruction'], 'path': name})
    manifest = {'contract': document['contract'], 'episodes': episodes}
    (output / 'train_manifest.json').write_text(json.dumps(manifest, indent=2))
    print(json.dumps({'episodes': len(episodes), 'output': str(output)}))

if __name__ == '__main__':
    main()
