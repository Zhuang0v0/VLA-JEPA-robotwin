"""Unknown action semantics and partial video checks must remain explicit."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from robotwin_adapt.multisource_audit import (
    align_video_pts, audit_next_state, audit_sources, audit_task,
    audit_timestamps, matching_semantics,
)


class MultisourceAuditTests(unittest.TestCase):
    def semantics(self, origin):
        return dict(origin_keys=origin, format='joint', unit='rad',
                    coordinate_frame='robot_joint_order_v1', absolute_value=True)

    def fixture(self, root, source='agibot', name='task', parent_transform=False):
        task = root / (source + '_data') / name
        (task / 'meta').mkdir(parents=True)
        (task / 'data/chunk-000').mkdir(parents=True)
        info = dict(fps=10, total_episodes=1, chunks_size=1000,
                    data_path='data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet',
                    features={'raw.s': dict(dtype='float32', shape=[2]),
                              'raw.a': dict(dtype='float32', shape=[2]),
                              'images.rgb.head': dict(dtype='video', shape=[8, 8, 3])})
        (task / 'meta/info.json').write_text(json.dumps(info))
        (task / 'meta/episodes.jsonl').write_text(json.dumps(dict(episode_index=0, length=3)) + '\n')
        transform = dict(states=[{'observation.state.arm.position': self.semantics('raw.s')}],
                         actions=[{'action.arm.position': self.semantics('raw.a')}],
                         images=[{'observation.images.camera_top': dict(origin_keys='images.rgb.head')}])
        metadata = task.parent / 'meta' if parent_transform else task / 'meta'
        metadata.mkdir(exist_ok=True)
        (metadata / 'action_transform.yaml').write_text(yaml.safe_dump(transform))
        table = pa.table({'episode_index': [0, 0, 0], 'timestamp': [0., .1, .2],
                          'raw.s': [[0., 1.], [1., 2.], [2., 3.]],
                          'raw.a': [[1., 2.], [2., 3.], [3., 4.]]})
        pq.write_table(table, task / 'data/chunk-000/episode_000000.parquet')
        video = task / 'videos/chunk-000/images.rgb.head/episode_000000.mp4'
        video.parent.mkdir(parents=True)
        video.write_bytes(b'not_decoded_in_none_mode')
        return task

    def test_explicit_same_semantics_allows_numeric_shift_diagnostic(self):
        state, action = self.semantics('s'), self.semantics('a')
        result = audit_next_state({'s': [[0., 1.], [1., 2.], [2., 3.]],
                                   'a': [[1., 2.], [2., 3.], [3., 4.]]},
                                  {'observation.state.arm.position': state},
                                  {'action.arm.position': action})
        self.assertEqual(result[0]['status'], 'measured')
        self.assertEqual(result[0]['next_state_max_abs_error'], 0)
        self.assertEqual(result[0]['current_state_max_abs_error'], 1)

    def test_equal_numbers_cannot_establish_missing_or_different_semantics(self):
        state, action = self.semantics('s'), self.semantics('a')
        for change in ({'unit': 'degrees'}, {'format': 'xyzq'}, {'shift': 1},
                       {'absolute_value': False}):
            with self.subTest(change=change):
                self.assertFalse(matching_semantics(state, dict(action, **change))[0])
        del state['coordinate_frame']
        result = audit_next_state({'s': [[0.], [0.]], 'a': [[0.], [0.]]},
                                  {'observation.state.arm.position': state},
                                  {'action.arm.position': action})
        self.assertEqual(result[0]['status'], 'unresolved')

    def test_timestamp_duplicates_and_wrong_frequency_fail(self):
        self.assertEqual(audit_timestamps([0, .1, .1], 10)['status'], 'failed')
        self.assertEqual(audit_timestamps([0, .2, .4], 10)['status'], 'failed')
        self.assertEqual(audit_timestamps([0, .1, .2], 10)['status'], 'passed')
        self.assertEqual(audit_timestamps([0, .1, .2], None)['status'], 'unresolved')

    def test_prefix_pts_checks_do_not_claim_complete_episode(self):
        video = dict(status='passed', pts_seconds=[0., .1], full_decode_checked=False)
        result = align_video_pts({'head': video}, [0., .1, .2, .3], 10)
        self.assertEqual(result['per_camera']['head']['status'], 'passed')
        self.assertFalse(result['per_camera']['head']['full_episode_coverage'])
        self.assertEqual(result['per_camera']['head']['compared_frames'], 2)

    def test_camera_offset_is_not_silently_removed(self):
        first = dict(status='passed', pts_seconds=[0., .1], full_decode_checked=True)
        second = dict(status='passed', pts_seconds=[1., 1.1], full_decode_checked=True)
        result = align_video_pts({'head': first, 'wrist': second}, [0., .1], 10)
        self.assertEqual(result['per_camera']['wrist']['status'], 'failed')
        self.assertEqual(result['cross_camera'][0]['status'], 'failed')

    def test_inherited_transform_and_actual_camera_names_are_reported(self):
        with tempfile.TemporaryDirectory() as temporary:
            task = self.fixture(Path(temporary), parent_transform=True)
            before = {p.relative_to(task): p.read_bytes() for p in task.rglob('*') if p.is_file()}
            report = audit_task(task, video_mode='none')
            self.assertEqual(report['selected_cameras'], ['images.rgb.head'])
            self.assertEqual(report['actual_video_camera_directories'], ['images.rgb.head'])
            self.assertEqual(report['metadata_episode_records'], 1)
            self.assertEqual(report['sampled_episodes'][0]['rows'], 3)
            self.assertEqual(report['sampled_episodes'][0]['next_state_diagnostics'][0]['next_state_max_abs_error'], 0)
            self.assertEqual(before, {p.relative_to(task): p.read_bytes() for p in task.rglob('*') if p.is_file()})

    def test_packed_parquet_selection_is_filtered_to_requested_episode(self):
        with tempfile.TemporaryDirectory() as temporary:
            task = self.fixture(Path(temporary))
            path = task / 'data/chunk-000/episode_000000.parquet'
            original = pq.read_table(path)
            extra = pa.table({'episode_index': [1, 1], 'timestamp': [0., .1],
                              'raw.s': [[90., 91.], [91., 92.]], 'raw.a': [[91., 92.], [92., 93.]]})
            pq.write_table(pa.concat_tables([original, extra]), path)
            episode = audit_task(task, video_mode='none')['sampled_episodes'][0]
            self.assertEqual(episode['actual_episode_indices'], [0])
            self.assertEqual(episode['rows'], 3)
            self.assertEqual(episode['timestamps']['status'], 'passed')

    def test_source_inventory_and_limits_do_not_authorize_training(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, name='first')
            self.fixture(root, name='second')
            report = audit_sources(root, sources=('agibot', 'oxe'), max_tasks_per_source=1, video_mode='none')
            self.assertEqual(report['sources']['agibot']['discovered_tasks'], 2)
            self.assertEqual(report['sources']['agibot']['audited_tasks'], 1)
            self.assertEqual(report['sources']['agibot']['inventory_summary']['metadata_episode_records_known'], 2)
            self.assertEqual(report['sources']['agibot']['schema_groups'][0]['task_count'], 2)
            self.assertEqual(report['sources']['oxe']['status'], 'unresolved_no_extracted_task_metadata')
            self.assertFalse(report['training_authorized'])
            self.assertFalse(report['physical_control_verified'])

    def test_inventory_covers_unsampled_schemas_and_actual_episode_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first = self.fixture(root, name='first')
            second = self.fixture(root, name='second')
            info_path = second / 'meta/info.json'
            info = json.loads(info_path.read_text())
            info.update(fps=20, total_episodes=3)
            info_path.write_text(json.dumps(info))
            with (second / 'meta/episodes.jsonl').open('a') as destination:
                destination.write(json.dumps(dict(episode_index=1, length=3)) + '\n')
            report = audit_sources(root, sources=('agibot',), max_tasks_per_source=1, video_mode='none')
            source = report['sources']['agibot']
            self.assertEqual(source['audited_tasks'], 1)
            self.assertEqual(source['sampled_episode_series'], 1)
            self.assertEqual(len(source['inventory']), 2)
            self.assertEqual(len(source['schema_groups']), 2)
            self.assertEqual(source['inventory_summary']['declared_total_episodes_known'], 4)
            self.assertEqual(source['inventory_summary']['metadata_episode_records_known'], 3)
            self.assertEqual(source['inventory_summary']['data_parquet_files'], 2)
            self.assertEqual({group['representative_task_path'] for group in source['schema_groups']},
                             {str(first), str(second)})
            self.assertEqual(source['inventory'][1]['actual_camera_keys'], ['images.rgb.head'])

    def test_inventory_does_not_replace_missing_metadata_with_declared_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, name='first')
            second = self.fixture(root, name='second')
            (second / 'meta/episodes.jsonl').unlink()
            (second / 'meta/action_transform.yaml').unlink()
            next((second / 'videos').rglob('*.mp4')).unlink()
            source = audit_sources(root, sources=('agibot',), max_tasks_per_source=1, video_mode='none')['sources']['agibot']
            row = source['inventory'][1]
            self.assertIsNone(row['metadata_episode_records'])
            self.assertTrue(row['action_transform_missing'])
            self.assertEqual(row['selected_camera_keys_without_files'], ['images.rgb.head'])
            self.assertEqual(source['inventory_summary']['metadata_episode_records_missing_tasks'], 1)
            self.assertEqual(source['inventory_summary']['action_transform_missing_tasks'], 1)

    def test_inventory_separates_raw_action_shape_under_identical_transform(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.fixture(root, name='first')
            second = self.fixture(root, name='second')
            info_path = second / 'meta/info.json'
            info = json.loads(info_path.read_text())
            info['features']['raw.a']['shape'] = [7]
            info['robot_type'] = 'explicit_robot_metadata'
            info_path.write_text(json.dumps(info))
            source = audit_sources(root, sources=('agibot',), max_tasks_per_source=1, video_mode='none')['sources']['agibot']
            first_row, second_row = source['inventory']
            self.assertEqual(first_row['action_transform_sha256'], second_row['action_transform_sha256'])
            self.assertEqual(first_row['selected_camera_keys'], second_row['selected_camera_keys'])
            self.assertEqual(first_row['fps'], second_row['fps'])
            self.assertEqual(len(source['schema_groups']), 2)
            self.assertEqual(second_row['state_action_feature_signature']['raw.a']['shape'], [7])
            self.assertEqual(second_row['explicit_embodiment'], {'info': {'robot_type': 'explicit_robot_metadata'}})
            # Shape differences alone must separate schemas, even when no
            # embodiment identifier has been supplied by either task.
            del info['robot_type']
            info_path.write_text(json.dumps(info))
            source = audit_sources(root, sources=('agibot',), max_tasks_per_source=1, video_mode='none')['sources']['agibot']
            self.assertEqual(len(source['schema_groups']), 2)

    def test_missing_video_and_action_metadata_remain_unresolved(self):
        with tempfile.TemporaryDirectory() as temporary:
            task = self.fixture(Path(temporary))
            (task / 'meta/action_transform.yaml').unlink()
            next((task / 'videos').rglob('*.mp4')).unlink()
            report = audit_task(task, video_mode='none')
            self.assertTrue(any('Missing action_transform' in value for value in report['unresolved']))
            episode = report['sampled_episodes'][0]
            self.assertEqual(episode['videos']['images.rgb.head']['status'], 'unresolved')
            self.assertEqual(episode['next_state_diagnostics'], [])


if __name__ == '__main__':
    unittest.main()
