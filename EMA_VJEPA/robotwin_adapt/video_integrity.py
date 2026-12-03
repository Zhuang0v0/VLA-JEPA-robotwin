"""Audit codec-invalid public videos against the official digest and FFmpeg."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import av
from .data import HELD_OUT


def confirm_invalid_video(video, source, error):
    metadata=source.parent/'.cache/huggingface/download'/video.relative_to(source.parent)
    revision,etag,*_=metadata.with_name(metadata.name+'.metadata').read_text().splitlines()
    digest=hashlib.sha256(video.read_bytes()).hexdigest()
    if etag!=digest:
        raise RuntimeError('Video integrity mismatch; redownload instead of filtering')
    ffmpeg=os.environ.get('ROBOTWIN_FFMPEG')
    if not ffmpeg:
        raise RuntimeError('Strict secondary decoder required before filtering')
    secondary=subprocess.run([ffmpeg,'-nostdin','-v','error','-xerror','-err_detect','explode',
        '-threads','2','-i',str(video),'-map','0:v:0','-fps_mode','passthrough','-f','null','-'],
        capture_output=True,text=True,timeout=60)
    if secondary.returncode==0 or 'Invalid data' not in secondary.stderr:
        raise RuntimeError('Secondary decoder did not confirm source corruption')
    return {'video':str(video),'sha256':digest,'source_revision':revision,'official_etag':etag,
            'reason':'codec_invalid_data','error':str(error),'secondary_decoder_error':secondary.stderr}


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',required=True)
    parser.add_argument('--tasks',nargs='+',required=True)
    parser.add_argument('--output',required=True)
    args=parser.parse_args()
    source=Path(args.source).resolve()
    output=Path(args.output)
    checked,findings,seen=0,[],set()
    for directory in sorted(source.iterdir()):
        task=directory.name.split('-')[0]
        if task not in args.tasks:
            continue
        if task in HELD_OUT:
            raise ValueError('Training integrity audit must not select held-out tasks')
        seen.add(task)
        for video in sorted((directory/'videos').rglob('*.mp4')):
            try:
                with av.open(str(video)) as container:
                    # FFmpeg otherwise sizes its AV1 thread pool from all host
                    # CPUs rather than the Slurm allocation.
                    container.streams.video[0].codec_context.thread_count=2
                    for frame in container.decode(video=0):
                        pass
            except av.error.InvalidDataError as error:
                record=confirm_invalid_video(video,source,error)
                record.update(task=task,episode=int(video.stem.split('_')[-1]))
                findings.append(record)
                print(json.dumps({'finding':record}),flush=True)
            finally:
                frame=None
            checked+=1
            if checked%16==0:
                gc.collect()
        output.write_text(json.dumps({'complete':False,'checked_videos':checked,'findings':findings},indent=2))
        print(json.dumps({'audited_task':task,'checked_videos':checked,'invalid_videos':len(findings)}),flush=True)
    if seen!=set(args.tasks):
        raise ValueError('Not all requested task directories were found')
    output.write_text(json.dumps({'complete':True,'checked_videos':checked,'findings':findings},indent=2))


if __name__=='__main__': main()
