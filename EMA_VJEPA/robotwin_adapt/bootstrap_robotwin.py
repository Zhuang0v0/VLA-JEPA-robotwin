"""User-space simulator bootstrap and official asset installation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

def assets(root):
    from huggingface_hub import HfApi, snapshot_download
    destination = root / 'assets'
    info = HfApi().repo_info('TianxingChen/RoboTwin2.0', repo_type='dataset')
    snapshot_download('TianxingChen/RoboTwin2.0', repo_type='dataset', revision=info.sha,
        allow_patterns=['background_texture.zip', 'embodiments.zip', 'objects.zip'],
        local_dir=str(destination), max_workers=3)
    receipt = {'repository': 'TianxingChen/RoboTwin2.0', 'revision': info.sha, 'archives': {}}
    for name in ('background_texture.zip', 'embodiments.zip', 'objects.zip'):
        path = destination / name
        digest = hashlib.sha256()
        with path.open('rb') as handle:
            for block in iter(lambda: handle.read(8*1024*1024), b''):
                digest.update(block)
        receipt['archives'][name] = {'sha256': digest.hexdigest(), 'bytes': path.stat().st_size}
        marker = destination / (name + '.extracted.json')
        if marker.exists() and json.loads(marker.read_text()).get('sha256') == digest.hexdigest():
            continue
        with zipfile.ZipFile(path) as archive:
            for member in archive.infolist():
                target = (destination / member.filename).resolve()
                if not target.is_relative_to(destination.resolve()):
                    raise ValueError('Archive path escapes assets directory')
            archive.extractall(destination)
        marker.write_text(json.dumps(receipt['archives'][name]))
        print(json.dumps({'asset_extracted': name}), flush=True)
    subprocess.run([sys.executable, 'script/update_embodiment_config_path.py'], cwd=root, check=True)
    (destination / 'installation_receipt.json').write_text(json.dumps(receipt, indent=2))

def patch_dependencies():
    import mplib
    import sapien
    planner = Path(mplib.__file__).parent / 'planner.py'
    text = planner.read_text()
    text = text.replace('or collide or not within_joint_limit:', 'or not within_joint_limit:')
    planner.write_text(text)
    loader = Path(sapien.__file__).parent / 'wrapper/urdf_loader.py'
    if loader.exists():
        text = loader.read_text().replace('urdf_file[:-4] + "srdf"', 'urdf_file[:-4] + ".srdf"')
        text = text.replace('open(urdf_file, "r")', 'open(urdf_file, "r", encoding="utf-8")')
        loader.write_text(text)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['assets', 'patch-dependencies'])
    parser.add_argument('--robotwin-root')
    args = parser.parse_args()
    if args.mode == 'assets':
        assets(Path(args.robotwin_root).resolve())
    else:
        patch_dependencies()

if __name__ == '__main__':
    main()
