"""Merge completed conversion shards without promoting unverified data."""
import argparse
import json
from pathlib import Path
from .data import HELD_OUT

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',required=True)
    args=parser.parse_args()
    root=Path(args.root).resolve()
    documents=sorted((root/'shards').glob('*/staged_manifest.json'))
    if len(documents)!=43:
        raise ValueError(f'Expected 43 completed shards, got {len(documents)}')
    episodes, tasks = [], set()
    rejections=[]
    contract=None
    for path in documents:
        data=json.loads(path.read_text())
        audit=json.loads((path.parent/'offline_audit.json').read_text())
        rejections.extend(audit.get('rejected_episodes',[]))
        if contract is not None and contract!=data['contract']:
            raise ValueError('Mixed conversion contracts')
        contract=data['contract']
        for row in data['episodes']:
            if row['task'] in HELD_OUT:
                raise ValueError('Held-out task entered conversion')
            tasks.add(row['task'])
            row['path']=str((path.parent/row['path']).relative_to(root))
            episodes.append(row)
    if len(tasks)!=43 or len({(row['task'],row['episode_id']) for row in episodes})!=len(episodes):
        raise ValueError('Task split or duplicate episode error')
    if len(rejections)>10:
        raise ValueError('Too many rejected trajectories; manual dataset review required')
    (root/'rejected_episodes.json').write_text(json.dumps(rejections,indent=2))
    (root/'staged_manifest.json').write_text(json.dumps({'contract':contract,'episodes':episodes},indent=2))
    print(json.dumps({'training_tasks':len(tasks),'episodes':len(episodes),'control_replay_verified':False}))

if __name__=='__main__': main()
