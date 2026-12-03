"""Condition joins and the actual PTS/frame-index contract used by the VLM."""
import importlib
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import json
from fractions import Fraction
from types import SimpleNamespace
import numpy as np
from robotwin_adapt import human_demo
from robotwin_adapt.human_demo import HumanDemoStore, SAMPLING_VERSION, read_video

def pair(episode=1, *, task='adjust_bottle', path='human_data/robotwin/demo.mp4', human_id='human-1'):
    return {'task': task, 'robot': {'episode_id': episode}, 'human_video_path': path, 'human_source_id': human_id, 'split': 'train'}

def official_pair(episode=1, task='adjust_bottle'):
    return {'run': 'run_robotwin_1', 'sample_id': 17, 'status_info': {'dataset': 'robotwin', 'interval_enable': False, 'use_interval_clip': False, 'interval': None, 'video_rel_path': f'{task}-demo/videos/chunk-000/observation.images.cam_high/episode_{episode:06d}.mp4'}, 'human_video_path': 'icl_raw_data/human_data/robotwin/demo.mp4'}

def write_manifest(tmp_path, rows, *, jsonl=False, payload_key='pairs'):
    path = tmp_path / ('pairs.jsonl' if jsonl else 'pairs.json')
    path.write_text('\n'.join((json.dumps(row) for row in rows)) if jsonl else json.dumps({payload_key: rows}), encoding='utf-8')
    return path

class FakeFrame:

    def __init__(self, index, pts, time_base=Fraction(1, 48), *, width=3, height=2):
        self.index, self.pts, self.time_base = (index, pts, time_base)
        self.width, self.height, self.is_corrupt = (width, height, False)

    def to_ndarray(self, format):
        assert format == 'rgb24'
        return np.full((self.height, self.width, 3), self.index % 256, np.uint8)

class FakeContainer:

    def __init__(self, frames, *, source_fps=24, declared_count=0):
        self.frames = frames
        self.streams = SimpleNamespace(video=[SimpleNamespace(average_rate=source_fps, frames=declared_count,
            codec_context=SimpleNamespace(thread_count=0))])
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.closed = True

    def decode(self, stream):
        assert stream is self.streams.video[0]
        assert stream.codec_context.thread_count == 1
        yield from self.frames

def mock_video(testcase, count=60, *, pts=None, origin=1000, source_fps=24, declared_count=0):
    values = [origin + index * 2 for index in range(count)] if pts is None else pts
    frames = [FakeFrame(index, timestamp) for index, timestamp in enumerate(values)]
    container = FakeContainer(frames, source_fps=source_fps, declared_count=declared_count)
    testcase.patch_attr(human_demo, '_open_video', lambda path: container)
    return container

class HumanDemoTests(unittest.TestCase):

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.root = self.directory / 'HumanGen'
        video = self.root / 'human_data/robotwin/demo.mp4'
        video.parent.mkdir(parents=True)
        video.touch()

    def patch_attr(self, target, name, value):
        patch = mock.patch.object(target, name, value)
        patch.start()
        self.addCleanup(patch.stop)

    def require_module(self, name):
        try:
            return importlib.import_module(name)
        except ImportError:
            self.skipTest(f'{name} is not installed in this test environment')

    def test_manifest_forms_exact_join_and_same_human_reuse_0(self):
        tmp_path = self.directory
        root = self.root
        jsonl = False
        payload_key = 'pairs'
        store = HumanDemoStore(write_manifest(tmp_path, [pair(3), pair(19)], jsonl=jsonl, payload_key=payload_key), root)
        coverage = store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 3}, {'task': 'adjust_bottle', 'episode_id': 19}])
        self.assertTrue(coverage['episodes'] == coverage['pairs'] == 2)
        self.assertTrue(coverage['unique_human_videos'] == 1)
        self.assertTrue(coverage['sampling_version'] == SAMPLING_VERSION)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('adjust_bottle', 4)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('shake_bottle', 3)

    def test_manifest_forms_exact_join_and_same_human_reuse_1(self):
        tmp_path = self.directory
        root = self.root
        jsonl = False
        payload_key = 'samples'
        store = HumanDemoStore(write_manifest(tmp_path, [pair(3), pair(19)], jsonl=jsonl, payload_key=payload_key), root)
        coverage = store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 3}, {'task': 'adjust_bottle', 'episode_id': 19}])
        self.assertTrue(coverage['episodes'] == coverage['pairs'] == 2)
        self.assertTrue(coverage['unique_human_videos'] == 1)
        self.assertTrue(coverage['sampling_version'] == SAMPLING_VERSION)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('adjust_bottle', 4)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('shake_bottle', 3)

    def test_manifest_forms_exact_join_and_same_human_reuse_2(self):
        tmp_path = self.directory
        root = self.root
        jsonl = False
        payload_key = 'episodes'
        store = HumanDemoStore(write_manifest(tmp_path, [pair(3), pair(19)], jsonl=jsonl, payload_key=payload_key), root)
        coverage = store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 3}, {'task': 'adjust_bottle', 'episode_id': 19}])
        self.assertTrue(coverage['episodes'] == coverage['pairs'] == 2)
        self.assertTrue(coverage['unique_human_videos'] == 1)
        self.assertTrue(coverage['sampling_version'] == SAMPLING_VERSION)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('adjust_bottle', 4)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('shake_bottle', 3)

    def test_manifest_forms_exact_join_and_same_human_reuse_3(self):
        tmp_path = self.directory
        root = self.root
        jsonl = True
        payload_key = None
        store = HumanDemoStore(write_manifest(tmp_path, [pair(3), pair(19)], jsonl=jsonl, payload_key=payload_key), root)
        coverage = store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 3}, {'task': 'adjust_bottle', 'episode_id': 19}])
        self.assertTrue(coverage['episodes'] == coverage['pairs'] == 2)
        self.assertTrue(coverage['unique_human_videos'] == 1)
        self.assertTrue(coverage['sampling_version'] == SAMPLING_VERSION)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('adjust_bottle', 4)
        with self.assertRaisesRegex(ValueError, 'Missing exact human pair'):
            store.get('shake_bottle', 3)

    def test_official_manifest_prefix_and_heldout_skip(self):
        tmp_path = self.directory
        root = self.root
        store = HumanDemoStore(write_manifest(tmp_path, [official_pair(3), official_pair(4, 'open_microwave')], payload_key='samples'), root)
        coverage = store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 3, 'source_variant': 'adjust_bottle-demo'}])
        self.assertTrue(coverage['unique_human_videos'] == 1)
        self.assertTrue(store.excluded_held_out_pairs == 1)
        for method in (lambda: store.get('open_microwave', 4), lambda: store.validate_coverage([{'task': 'open_microwave', 'episode_id': 4}])):
            with self.assertRaisesRegex(ValueError, 'Held-out'):
                method()

    def test_duplicate_even_identical_pair_is_ambiguous(self):
        tmp_path = self.directory
        root = self.root
        with self.assertRaisesRegex(ValueError, 'Ambiguous duplicate'):
            HumanDemoStore(write_manifest(tmp_path, [pair(1), pair(1)]), root)

    def test_duplicate_requested_episode_is_rejected(self):
        tmp_path = self.directory
        root = self.root
        store = HumanDemoStore(write_manifest(tmp_path, [pair(1)]), root)
        with self.assertRaisesRegex(ValueError, 'Duplicate requested'):
            store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 1}] * 2)

    def test_missing_file_fails_coverage_without_decoding(self):
        tmp_path = self.directory
        root = self.root
        store = HumanDemoStore(write_manifest(tmp_path, [pair(1, path='missing.mp4')]), root)
        self.patch_attr(human_demo, '_open_video', lambda path: self.fail('preflight must not decode'))
        with self.assertRaisesRegex(FileNotFoundError, 'Missing human RGB'):
            store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 1}])

    def test_coverage_does_not_decode_and_checks_source_variant(self):
        tmp_path = self.directory
        root = self.root
        store = HumanDemoStore(write_manifest(tmp_path, [official_pair(1)], payload_key='samples'), root)
        self.patch_attr(human_demo, '_open_video', lambda path: self.fail('preflight must not decode'))
        self.assertTrue(store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 1}])['episodes'] == 1)
        with self.assertRaisesRegex(ValueError, 'source_variant differs'):
            store.validate_coverage([{'task': 'adjust_bottle', 'episode_id': 1, 'source_variant': 'adjust_bottle-other'}])

    def test_conflicting_or_interval_manifest_fails_0(self):
        tmp_path = self.directory
        root = self.root
        change = 'wrong_task'
        rows = [official_pair(1)]
        if change == 'wrong_task':
            rows[0]['task'] = 'shake_bottle'
        elif change == 'interval':
            rows[0]['status_info']['interval_enable'] = True
            rows[0]['status_info']['interval'] = [0, 10]
        elif change == 'contradictory_id':
            rows[0].update(task='adjust_bottle', episode_id=2)
        else:
            rows = [pair(1), pair(2, path='other.mp4')]
        with self.assertRaises(ValueError):
            HumanDemoStore(write_manifest(tmp_path, rows), root)

    def test_conflicting_or_interval_manifest_fails_1(self):
        tmp_path = self.directory
        root = self.root
        change = 'interval'
        rows = [official_pair(1)]
        if change == 'wrong_task':
            rows[0]['task'] = 'shake_bottle'
        elif change == 'interval':
            rows[0]['status_info']['interval_enable'] = True
            rows[0]['status_info']['interval'] = [0, 10]
        elif change == 'contradictory_id':
            rows[0].update(task='adjust_bottle', episode_id=2)
        else:
            rows = [pair(1), pair(2, path='other.mp4')]
        with self.assertRaises(ValueError):
            HumanDemoStore(write_manifest(tmp_path, rows), root)

    def test_conflicting_or_interval_manifest_fails_2(self):
        tmp_path = self.directory
        root = self.root
        change = 'contradictory_id'
        rows = [official_pair(1)]
        if change == 'wrong_task':
            rows[0]['task'] = 'shake_bottle'
        elif change == 'interval':
            rows[0]['status_info']['interval_enable'] = True
            rows[0]['status_info']['interval'] = [0, 10]
        elif change == 'contradictory_id':
            rows[0].update(task='adjust_bottle', episode_id=2)
        else:
            rows = [pair(1), pair(2, path='other.mp4')]
        with self.assertRaises(ValueError):
            HumanDemoStore(write_manifest(tmp_path, rows), root)

    def test_conflicting_or_interval_manifest_fails_3(self):
        tmp_path = self.directory
        root = self.root
        change = 'human_identity'
        rows = [official_pair(1)]
        if change == 'wrong_task':
            rows[0]['task'] = 'shake_bottle'
        elif change == 'interval':
            rows[0]['status_info']['interval_enable'] = True
            rows[0]['status_info']['interval'] = [0, 10]
        elif change == 'contradictory_id':
            rows[0].update(task='adjust_bottle', episode_id=2)
        else:
            rows = [pair(1), pair(2, path='other.mp4')]
        with self.assertRaises(ValueError):
            HumanDemoStore(write_manifest(tmp_path, rows), root)

    def test_no_path_escape_or_heuristic_fallback_0(self):
        tmp_path = self.directory
        root = self.root
        path = '../outside.mp4'
        with self.assertRaises(ValueError):
            HumanDemoStore(write_manifest(tmp_path, [pair(path=path)]), root)

    def test_no_path_escape_or_heuristic_fallback_1(self):
        tmp_path = self.directory
        root = self.root
        path = 'human_data/../outside.mp4'
        with self.assertRaises(ValueError):
            HumanDemoStore(write_manifest(tmp_path, [pair(path=path)]), root)

    def test_no_path_escape_or_heuristic_fallback_2(self):
        tmp_path = self.directory
        root = self.root
        path = 'human_data//demo.mp4'
        with self.assertRaises(ValueError):
            HumanDemoStore(write_manifest(tmp_path, [pair(path=path)]), root)

    def test_pts_sampling_preserves_origin_indices_and_final_frame(self):
        root = self.root
        container = mock_video(self, 60, declared_count=60)
        result = read_video(root / 'human_data/robotwin/demo.mp4', human_id='H', fps=12)
        expected = np.r_[np.arange(0, 60, 2), 59]
        np.testing.assert_array_equal(result['frame_indices'], expected)
        np.testing.assert_array_equal(result['source_pts'], 1000 + expected * 2)
        np.testing.assert_allclose(result['timestamps'], expected / 24, atol=1e-12)
        np.testing.assert_array_equal(result['frames'][:, 0, 0, 0], expected)
        self.assertTrue(result['frames'].dtype == np.uint8)
        self.assertTrue(result['frames'].shape == (31, 2, 3, 3))
        self.assertAlmostEqual(result['source_start_time'], 1000 / 48)
        self.assertTrue(result['source_time_base_num'] == 1)
        self.assertTrue(result['source_time_base_den'] == 48)
        self.assertTrue(result['source_fps'] == 24)
        self.assertTrue(result['sampling_fps'] == 12)
        self.assertTrue(result['source_frame_count'] == 60)
        self.assertTrue(result['source_is_cfr'] is True)
        self.assertTrue(result['human_id'] == 'H')
        self.assertTrue(container.closed)

    def test_long_video_is_never_prefix_truncated(self):
        root = self.root
        mock_video(self, 601)
        result = read_video(root / 'human_data/robotwin/demo.mp4')
        self.assertTrue(len(result['frames']) == 301)
        self.assertTrue(result['frame_indices'][-1] == 600)
        self.assertAlmostEqual(result['timestamps'][-1], 25)
        self.assertTrue(result['source_frame_count'] == 601)

    def test_vfr_is_reported_with_real_times_instead_of_fabricated_fps(self):
        root = self.root
        mock_video(self, pts=[0, 2, 5, 8, 11])
        result = read_video(root / 'human_data/robotwin/demo.mp4')
        self.assertTrue(result['source_is_cfr'] is False)
        np.testing.assert_allclose(result['timestamps'], result['source_pts'] / 48)
        self.assertAlmostEqual(result['timestamps'][-1], 11 / 48)

    def test_empty_short_or_invalid_pts_fail_explicitly_0(self):
        root = self.root
        pts = []
        mock_video(self, pts=pts)
        with self.assertRaises(ValueError):
            read_video(root / 'human_data/robotwin/demo.mp4')

    def test_empty_short_or_invalid_pts_fail_explicitly_1(self):
        root = self.root
        pts = [0]
        mock_video(self, pts=pts)
        with self.assertRaises(ValueError):
            read_video(root / 'human_data/robotwin/demo.mp4')

    def test_empty_short_or_invalid_pts_fail_explicitly_2(self):
        root = self.root
        pts = [0, 0]
        mock_video(self, pts=pts)
        with self.assertRaises(ValueError):
            read_video(root / 'human_data/robotwin/demo.mp4')

    def test_empty_short_or_invalid_pts_fail_explicitly_3(self):
        root = self.root
        pts = [3, 2]
        mock_video(self, pts=pts)
        with self.assertRaises(ValueError):
            read_video(root / 'human_data/robotwin/demo.mp4')

    def test_empty_short_or_invalid_pts_fail_explicitly_4(self):
        root = self.root
        pts = [0, None]
        mock_video(self, pts=pts)
        with self.assertRaises(ValueError):
            read_video(root / 'human_data/robotwin/demo.mp4')

    def test_truncated_decode_and_corrupt_frames_fail(self):
        root = self.root
        mock_video(self, 10, declared_count=20)
        with self.assertRaisesRegex(ValueError, 'frame count'):
            read_video(root / 'human_data/robotwin/demo.mp4')
        container = mock_video(self)
        container.frames[-1].is_corrupt = True
        with self.assertRaisesRegex(ValueError, 'Corrupt'):
            read_video(root / 'human_data/robotwin/demo.mp4')

    def test_decoder_error_after_prefix_is_not_returned_as_success(self):
        root = self.root
        container = mock_video(self)

        def broken_decode(stream):
            yield container.frames[0]
            yield container.frames[1]
            raise OSError('broken packet at the end')
        container.decode = broken_decode
        with self.assertRaisesRegex(ValueError, 'complete human RGB'):
            read_video(root / 'human_data/robotwin/demo.mp4')
        self.assertTrue(container.closed)

    def test_cache_reuses_same_human_and_both_limits_are_bounded(self):
        tmp_path = self.directory
        root = self.root
        (root / 'second.mp4').touch()
        store = HumanDemoStore(write_manifest(tmp_path, [pair(1), pair(2), pair(3, path='second.mp4', human_id='human-2')]), root, cache_size=1)
        calls = []

        def decode(path, **kwargs):
            calls.append(path)
            return {'frames': np.zeros((2, 3, 3, 3), np.uint8), 'human_id': kwargs['human_id']}
        self.patch_attr(human_demo, 'read_video', decode)
        store.get('adjust_bottle', 1)['human_id'] = 'changed by caller'
        self.assertTrue(store.get('adjust_bottle', 2)['human_id'] == 'human-1')
        self.assertTrue(len(calls) == 1)
        store.get('adjust_bottle', 3)
        self.assertTrue(len(store._cache) == 1)
        store.get('adjust_bottle', 1)
        self.assertTrue(len(calls) == 3)
        store.max_cache_bytes = 1
        store._cache.clear()
        store._cache_bytes = 0
        store.get('adjust_bottle', 1)
        self.assertTrue(not store._cache)
        uncached = HumanDemoStore(store.pair_manifest, root, cache_size=0)
        uncached.get('adjust_bottle', 1)
        self.assertTrue(not uncached._cache)

    def test_real_pyav_video_round_trip_and_invalid_codec(self):
        tmp_path = self.directory
        av = self.require_module('av')
        path = tmp_path / 'generated.mp4'
        with av.open(str(path), mode='w') as output:
            stream = output.add_stream('mpeg4', rate=24)
            stream.width = stream.height = 16
            stream.pix_fmt = 'yuv420p'
            for index in range(60):
                frame = av.VideoFrame.from_ndarray(np.full((16, 16, 3), index * 3, np.uint8), format='rgb24')
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        decoded = read_video(path, human_id='generated')
        self.assertTrue(decoded['source_frame_count'] == 60)
        self.assertTrue(decoded['frame_indices'][-1] == 59)
        np.testing.assert_allclose(decoded['timestamps'], decoded['frame_indices'] / 24, atol=1e-10)
        invalid = tmp_path / 'invalid.mp4'
        invalid.write_bytes(b'not a valid video')
        with self.assertRaisesRegex(ValueError, 'Failed to decode'):
            read_video(invalid)
if __name__ == '__main__':
    unittest.main()
