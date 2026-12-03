"""Stage released RoboTwin data with an audit trail; never auto-authorize training."""
import argparse
import json
import time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import av
from PIL import Image
from .actions import encode_relative, decode_relative, reorder_quaternions
from .data import CAMERAS, HELD_OUT, load_episode
from .prepare_data import sample_video
from .video_integrity import confirm_invalid_video

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--limit', type=int, default=0, help='Benchmark subset only; never a full training manifest')
    parser.add_argument('--task', help='Convert one training task shard')
    parser.add_argument('--reject-invalid-video', action='store_true', help='Record and filter codec-invalid trajectories; without a reviewed allowlist stop above one per task')
    parser.add_argument('--rejection-allowlist', help='Reviewed video_integrity report; authorizes only the listed official source hashes')
    args = parser.parse_args()
    approved=set()
    if args.rejection_allowlist:
        report=json.loads(Path(args.rejection_allowlist).read_text())
        if report.get('complete') is not True:
            raise ValueError('Incomplete integrity audit cannot authorize filtering')
        approved={(row['task'],row['episode'],row['sha256']) for row in report['findings']}
    source, output = Path(args.source).resolve(), Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    episodes, audits, tasks, rates, rejected = [], [], set(), set(), []
    started = time.monotonic()
    for directory in sorted(source.iterdir()):
        if not (directory/'meta/info.json').exists():
            continue
        task = directory.name.split('-')[0]
        if args.task and task != args.task:
            continue
        if task in HELD_OUT:
            continue
        tasks.add(task)
        info = json.loads((directory/'meta/info.json').read_text())
        rates.add(info['fps'])
        descriptions = {row['task_index']: row['task'] for row in map(json.loads, (directory/'meta/tasks.jsonl').read_text().splitlines())}
        for parquet in sorted((directory/'data').rglob('*.parquet')):
            if args.limit and len(episodes) >= args.limit:
                break
            table = pq.read_table(parquet)
            state_native = np.stack(table['observation.state'].to_pylist())
            action_native = np.stack(table['action'].to_pylist())
            state = reorder_quaternions(state_native, 'wxyz', 'xyzw')
            action = reorder_quaternions(action_native, 'wxyz', 'xyzw')
            timestamps = np.asarray(table['timestamp'].to_pylist(), dtype=np.float64).reshape(-1)
            if len(state) < 8 or not np.allclose(np.diff(timestamps), 1/info['fps'], atol=1e-4):
                raise ValueError(f'Invalid time series: {parquet}')
            shift_error = float(np.max(np.abs(action_native[:-1] - state_native[1:])))
            if shift_error > 1e-5:
                raise ValueError(f'Unexpected next-state action convention: {parquet}, error={shift_error}')
            for start in range(len(state)-7):
                restored = decode_relative(encode_relative(action[start:start+7], state[start]), state[start])
                # Rotation equivalence is sign-invariant; compare reconstructed matrices.
                from scipy.spatial.transform import Rotation
                for offset in (0, 8):
                    np.testing.assert_allclose(restored[:,offset:offset+3], action[start:start+7,offset:offset+3], atol=1e-6)
                    np.testing.assert_allclose(Rotation.from_quat(restored[:,offset+3:offset+7]).as_matrix(), Rotation.from_quat(action[start:start+7,offset+3:offset+7]).as_matrix(), atol=1e-5)
            episode_id = int(table['episode_index'][0].as_py())
            target = output / task / f'episode-{episode_id:06d}'
            target.mkdir(parents=True, exist_ok=True)
            marker = target/'CONVERTED.json'
            invalid_video=False
            if not marker.exists():
                for key, array in {'state':state,'action':action,'timestamp':timestamps}.items():
                    np.save(target/(key+'.npy'), array, allow_pickle=False)
                for camera in CAMERAS:
                    videos = list((directory/'videos').glob(f'*/observation.images.{camera}/episode_{episode_id:06d}.mp4'))
                    if len(videos) != 1:
                        raise ValueError(f'Missing or ambiguous video {parquet}/{camera}')
                    try:
                        frames = sample_video(videos[0], timestamps, 0, .5/info['fps']+1e-5)
                    except av.error.InvalidDataError as error:
                        if not args.reject_invalid_video:
                            raise RuntimeError(f'Codec-invalid source video: {videos[0]}') from error
                        record=confirm_invalid_video(videos[0],source,error)
                        record.update(task=task,episode=episode_id)
                        if args.rejection_allowlist and (task,episode_id,record['sha256']) not in approved:
                            raise RuntimeError('Source corruption is not in the reviewed rejection allowlist')
                        rejected.append(record)
                        (target/'REJECTED.json').write_text(json.dumps(record,indent=2))
                        print(json.dumps({'rejected_trajectory':record}),flush=True)
                        if not args.rejection_allowlist and sum(row['task']==task for row in rejected)>1:
                            raise RuntimeError('More than one invalid trajectory in a task; manual investigation required')
                        invalid_video=True
                        break
                    resized = np.stack([np.asarray(Image.fromarray(frame).resize((256,256))) for frame in frames])
                    np.save(target/(camera+'.npy'), resized, allow_pickle=False)
                if invalid_video:
                    continue
                load_episode(target)
                marker.write_text(json.dumps({'source_parquet':str(parquet),'next_state_error':shift_error}))
            task_index = int(table['task_index'][0].as_py())
            episodes.append({'task':task,'episode_id':episode_id,'instruction':descriptions[task_index], 'path':str(target.relative_to(output)), 'source_variant':directory.name})
            audits.append({'task':task,'episode':episode_id,'next_state_error':shift_error,'rows':len(table)})
            print(json.dumps({'converted':len(episodes),'task':task,'elapsed_seconds':time.monotonic()-started}),flush=True)
        if args.limit and len(episodes) >= args.limit:
            break
    if not args.limit and len(tasks) != (1 if args.task else 43):
        raise ValueError(f'Unexpected training task count: {len(tasks)}')
    if len(rates) != 1:
        raise ValueError(f'Mixed control frequencies require explicit resampling: {rates}')
    contract = {'state':'eef_absolute_xyzw_16','action':'eef_absolute_xyzw_16','alignment':'obs_t_before_action_t',
        'alignment_verified':False,'control_replay_verified':False,'fps':next(iter(rates)),'color':'RGB'}
    (output/'staged_manifest.json').write_text(json.dumps({'contract':contract,'episodes':episodes},indent=2))
    (output/'offline_audit.json').write_text(json.dumps({'kind':'offline_structural_and_algebraic_checks',
        'episodes':audits,'rejected_episodes':rejected,'elapsed_seconds':time.monotonic()-started,'control_replay_verified':False},indent=2))
    print(json.dumps({'complete':True,'episodes':len(episodes),'tasks':len(tasks),'training_authorized_by_this_script':False}),flush=True)

if __name__ == '__main__':
    main()
