"""Build the first Legacy training split from pinned public HumanGen files."""
import argparse
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from PIL import Image

from .actions import reorder_quaternions
from .data import CAMERAS, HELD_OUT, load_episode, read_manifest

DATA_REV = '971d12e942bf101c0d47716f928b1c044d02ac71'
MANIFEST_SHA = '2f6d174d02da57ebdf43ea1e74d432f02acfa630e4889a8bf0b92f6849b34292'
SPLIT = Path(__file__).resolve().parents[1] / 'configs/humangen_split.json'
TARGET = 'robotwin_validation/h50_k32_stage_a_20261125_8gpu/split'
MODELS = (
    ('ginwind/VLA-JEPA', 'db32b4a4457c39921869f667ac76cf8a8fc39da8',
     'Pretrain/checkpoints/VLA-JEPA-pretrain.pt',
     'fd929c79d9bbd0bda56c0b952c7acb470d93c6241a519013fe5248c3f3ea5fab'),
    ('Qwen/Qwen3-VL-2B-Instruct', '89644892e4d85e24eaac8bacfd4f463576704203',
     'model.safetensors',
     '7de1838c87a5349b016c26a1c3f7d2bc400a3d485f95ef39a7059ffd734977a0'),
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def models(root):
    from huggingface_hub import snapshot_download
    for repo, rev, weight, expected in MODELS:
        folder = root / 'models' / repo.split('/')[1]
        snapshot_download(repo, revision=rev, local_dir=folder,
                          allow_patterns=None if repo.startswith('Qwen/') else [weight])
        if sha256(folder / weight) != expected:
            raise ValueError(f'Wrong weights: {folder / weight}')
        print('Verified', repo, rev, flush=True)


def paths(variant, index):
    base = f'{variant}/'
    stem = f'episode_{index:06d}'
    return [base + f'data/chunk-000/{stem}.parquet'] + [
        base + f'videos/chunk-000/observation.images.{cam}/{stem}.mp4' for cam in CAMERAS]


def selection():
    split = json.loads(SPLIT.read_bytes())
    items = [(variant, i) for variant, ids in split.items() for i in ids]
    tasks = {variant.split('-')[0] for variant in split}
    if len(tasks) != 43 or tasks & HELD_OUT or len(items) != 2100 or len(set(items)) != 2100:
        raise ValueError('Invalid HumanGen split')
    return items


def download(folder, items, workers):
    from huggingface_hub import hf_hub_download
    names = sorted({f'{variant}/meta/{file}' for variant, _ in items
                    for file in ('tasks.jsonl', 'info.json')})
    names += [name for pair in items for name in paths(*pair)]

    def fetch(name):
        hf_hub_download('Robbyant-Research/HumanGen', 'robotwin_data/' + name,
                        repo_type='dataset', revision=DATA_REV, local_dir=folder)

    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(fetch, names), 1):
            if n % 100 == 0 or n == len(names):
                print(f'Downloaded {n}/{len(names)}', flush=True)


def camera_frames(path, stamps):
    import av
    times, images = [], []
    with av.open(str(path)) as container:
        container.streams.video[0].codec_context.thread_count = 2
        for frame in container.decode(video=0):
            times.append(float(frame.time))
            image = Image.fromarray(frame.to_ndarray(format='rgb24')).resize((256, 256))
            images.append(np.asarray(image))
    times = np.asarray(times)
    if not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError(f'Invalid video timestamps: {path}')
    right = np.searchsorted(times, stamps).clip(0, len(times) - 1)
    left = np.maximum(right - 1, 0)
    ids = np.where(abs(times[left] - stamps) < abs(times[right] - stamps), left, right)
    if np.max(abs(times[ids] - stamps)) > .5 / 50 + 1e-5 or len(np.unique(ids)) != len(ids):
        raise ValueError(f'Video/control alignment error: {path}')
    return np.stack([images[i] for i in ids])


def convert(job):
    import pyarrow.parquet as pq
    source, dest, variant, index = job
    task = variant.split('-')[0]
    meta = source / variant / 'meta'
    if json.loads((meta / 'info.json').read_bytes())['fps'] != 50:
        raise ValueError(f'{variant}: expected 50 Hz')
    texts = {row['task_index']: row['task'] for row in
             map(json.loads, (meta / 'tasks.jsonl').read_text('utf-8').splitlines())}
    parquet, *videos = paths(variant, index)
    table = pq.read_table(source / parquet)
    labels = set(table['task_index'].to_pylist())
    if set(table['episode_index'].to_pylist()) != {index} or len(labels) != 1:
        raise ValueError(f'Invalid episode or task IDs: {parquet}')
    stamps = np.asarray(table['timestamp'].to_pylist(), dtype=np.float64).reshape(-1)
    if len(stamps) < 8 or not np.allclose(np.diff(stamps), 1/50, atol=1e-4):
        raise ValueError(f'Invalid control timestamps: {parquet}')
    state, action = [np.stack(table[k].to_pylist()) for k in ('observation.state', 'action')]
    if np.max(abs(action[:-1] - state[1:])) > 1e-5:
        raise ValueError(f'Unexpected action alignment: {parquet}')
    rel = f'episodes/{task}/episode-{index:06d}'
    target = dest / rel
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as staging:
            temp = Path(staging) / 'episode'
            temp.mkdir()
            for key, arr in [('state', state), ('action', action)]:
                np.save(temp / (key + '.npy'), reorder_quaternions(arr, 'wxyz', 'xyzw'))
            np.save(temp / 'timestamp.npy', stamps)
            for cam, name in zip(CAMERAS, videos):
                np.save(temp / (cam + '.npy'), camera_frames(source / name, stamps))
            load_episode(temp)
            (temp / 'revision').write_text(DATA_REV)
            temp.rename(target)
    if (target / 'revision').read_text() != DATA_REV:
        raise ValueError(f'Stale episode: {target}')
    data = load_episode(target)
    if (not np.array_equal(data['timestamp'], stamps)
            or any(data[c].shape[1:] != (256, 256, 3) for c in CAMERAS)
            or any(not np.array_equal(data[k], reorder_quaternions(a, 'wxyz', 'xyzw'))
                   for k, a in [('state', state), ('action', action)])):
        raise ValueError(f'Inconsistent converted files: {target}')
    return dict(task=task, episode_id=index, instruction=texts[labels.pop()],
                path=rel, source_variant=variant), len(stamps)


def manifest_bytes(episodes):
    # Carry over the historical control audit for this exact split. No new replay.
    contract = dict(state='eef_absolute_xyzw_16', action='eef_absolute_xyzw_16',
                    alignment='obs_t_before_action_t', alignment_verified=True,
                    control_replay_verified=True, fps=50, color='RGB',
                    control_validation_scope='fresh_expert_native_vs_relative_roundtrip',
                    published_scene_reconstruction=False)
    payload = json.dumps(dict(contract=contract, episodes=episodes), indent=2).encode()
    if hashlib.sha256(payload).hexdigest() != MANIFEST_SHA:
        raise ValueError('Unexpected split, order, paths or language instructions')
    return payload


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['models', 'download', 'convert', 'all'])
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error('workers must be positive')
    root = Path(os.environ.get('VLA_ROOT', '~/vlajepa_context_scaling')).expanduser().resolve()
    source, dest = root / 'data/HumanGen', root / TARGET
    items = selection()
    if args.stage in ('models', 'all'):
        models(root)
    if args.stage in ('download', 'all'):
        download(source, items, args.workers)
    if args.stage in ('convert', 'all'):
        manifest = dest / 'train_manifest.json'
        if manifest.exists() and sha256(manifest) != MANIFEST_SHA:
            raise FileExistsError(f'Different existing training split: {manifest}')
        jobs = [(source / 'robotwin_data', dest, v, i) for v, i in items]
        episodes, windows = [], 0
        with ProcessPoolExecutor(args.workers) as pool:
            for record, count in pool.map(convert, jobs):
                episodes.append(record)
                windows += count
                if len(episodes) % 25 == 0:
                    print(f'Converted {len(episodes)}/{len(items)}', flush=True)
        if windows != 448611:
            raise ValueError(f'Unexpected window count: {windows}')
        payload = manifest_bytes(episodes)
        if not manifest.exists():
            with tempfile.NamedTemporaryFile(dir=dest, delete=False) as tmp:
                tmp.write(payload)
            Path(tmp.name).replace(manifest)
        read_manifest(manifest)
        print('READY', len(episodes), windows, manifest, MANIFEST_SHA)


if __name__ == '__main__':
    main()
