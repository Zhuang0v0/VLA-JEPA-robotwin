"""Recount an existing NCCL JSON without torch/CUDA or a new GPU run.

    python -m robotwin_adapt.recount_nccl_profile /path/to/nccl-rank0-update3.json

The exact original bytes are saved once as ``NAME.unfiltered.json``. Repeated
runs always recompute from that backup and never replace it. Only this report
is changed; parent/aggregate result JSON files are not silently rewritten.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

from .profile_human_training import nccl_summary


def recount(path):
    path = Path(path)
    backup = path.with_name(path.stem + '.unfiltered' + path.suffix)
    if not backup.exists():
        with backup.open('xb') as handle:
            handle.write(path.read_bytes())
    report = json.loads(backup.read_text(encoding='utf-8'))
    original_rows = report['gpu_kernels']
    # Old reports mixed annotations into gpu_kernels. New reports retain the
    # excluded rows separately; support either format without losing evidence.
    original_rows += report.get('gpu_annotations', [])
    events = [SimpleNamespace(name=row['name'], device_type='DeviceType.CUDA',
                             device_time_total=row['duration_us']) for row in original_rows]
    filtered = nccl_summary(events)
    filtered['cpu_enqueue_operators'] = report.get('cpu_enqueue_operators', [])
    report.update(filtered)
    report['recount'] = dict(original_backup=str(backup.resolve()), gpu_run_repeated=False,
        rule='Exclude GPU nccl:* annotation ranges from actual kernel totals; retain their ranges separately.')
    temporary = path.with_name(path.name + '.recount-tmp')
    with temporary.open('x', encoding='utf-8') as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
    temporary.replace(path)
    return dict(path=str(path.resolve()), backup=str(backup.resolve()),
                gpu_kernel_count=report['gpu_kernel_count'],
                gpu_kernel_duration_sum_ms=report['gpu_kernel_duration_sum_ms'],
                gpu_annotation_count=report['gpu_annotation_count'],
                gpu_annotation_duration_sum_ms=report['gpu_annotation_duration_sum_ms'])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('path')
    args = parser.parse_args(argv)
    print(json.dumps(recount(args.path), allow_nan=False))


if __name__ == '__main__':
    main()
