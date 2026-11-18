"""Promote staged data only after offline checks AND real control replay."""
import argparse
import hashlib
import json
from pathlib import Path
from .data import read_manifest

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    parser.add_argument('--control-receipt',required=True)
    args=parser.parse_args()
    root=Path(args.root).resolve()
    control_path=Path(args.control_receipt)
    control=json.loads(control_path.read_text())
    if control.get('success') is not True or control.get('scope')!='fresh_expert_native_vs_relative_roundtrip':
        raise ValueError('Successful real expert control replay required')
    results=control.get('results',[])
    if (len(results)!=2 or {row.get('task') for row in results}!={'click_bell','press_stapler'}
        or any(set(row.get('replays',{}))!={'native','relative_roundtrip'}
               or any(replay.get('success') is not True for replay in row['replays'].values())
               for row in results)):
        raise ValueError('Incomplete control replay evidence')
    staged=root/'staged_manifest.json'
    document=json.loads(staged.read_text())
    reports=sorted((root/'shards').glob('*/offline_audit.json'))
    if len(reports)!=43:
        raise ValueError('Missing full offline data audit')
    checked=[]
    for report in reports:
        rows=json.loads(report.read_text())['episodes']
        if any(row['next_state_error']>1e-5 for row in rows):
            raise ValueError('Temporal consistency check failed')
        checked.extend((row['task'],row['episode']) for row in rows)
    expected={(row['task'],row['episode_id']) for row in document['episodes']}
    if len(checked)!=len(set(checked)) or set(checked)!=expected:
        raise ValueError('Offline checks do not cover the training set exactly')
    document['contract'].update(alignment_verified=True,control_replay_verified=True,
        control_validation_scope=control['scope'],published_scene_reconstruction=False)
    document['validation']={'control_receipt_sha256':hashlib.sha256(control_path.read_bytes()).hexdigest(),
        'staged_manifest_sha256':hashlib.sha256(staged.read_bytes()).hexdigest(),
        'note':'Published traces checked offline; fresh pinned-simulator experts replayed in native and adapted EEF control.'}
    target=root/'train_manifest.json'
    if target.exists():
        raise FileExistsError('Do not overwrite an already accepted training manifest')
    target.write_text(json.dumps(document,indent=2))
    try:
        read_manifest(target)
    except Exception:
        target.rename(root/'rejected_manifest.json')
        raise
    print(json.dumps({'accepted_tasks':43,'accepted_episodes':len(expected),'manifest':str(target)}))

if __name__=='__main__': main()
