"""Decoder thread budget, eager cleanup and unchanged full-video sampling."""
from contextlib import contextmanager
from fractions import Fraction
import gc
import importlib.util
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import numpy as np
from robotwin_adapt import human_demo


class Frame:
    width = height = 8
    time_base = Fraction(1, 24)
    is_corrupt = False
    def __init__(self, index): self.pts = index
    def to_ndarray(self, format):
        assert format == 'rgb24'
        return np.full((8, 8, 3), self.pts, dtype=np.uint8)


class Codec:
    def __init__(self, events, *, close_error=False):
        self.events, self.close_error = events, close_error
        self.thread_count, self.thread_type, self.is_open = 0, 'SLICE', False
    def close(self, *, strict):
        self.events.append(('codec_close', strict))
        self.is_open = False
        if self.close_error: raise OSError('codec close failure')


class Decoded:
    def __init__(self, events, frames, close_error):
        self.events, self.frames, self.close_error = events, iter(frames), close_error
    def __iter__(self): return self
    def __next__(self): return next(self.frames)
    def close(self):
        self.events.append('generator_close')
        if self.close_error: raise OSError('generator close failure')


class Container:
    def __init__(self, *, codec_close_error=False, generator_close_error=False, pts_error=False):
        self.events = []
        self.codec = Codec(self.events, close_error=codec_close_error)
        self.streams = SimpleNamespace(video=[SimpleNamespace(
            average_rate=24, frames=24, codec_context=self.codec)])
        self.frames = [Frame(index) for index in range(24)]
        if pts_error: self.frames[2].pts = None
        self.generator_close_error = generator_close_error
        self.closed = False
    def __enter__(self): return self
    def __exit__(self, *args):
        self.events.append('container_close')
        self.closed = True
    def decode(self, stream):
        assert stream is self.streams.video[0]
        assert stream.codec_context.thread_count == 1
        assert stream.codec_context.thread_type == 'SLICE'
        self.events.append('decode_start')
        self.codec.is_open = True
        return Decoded(self.events, self.frames, self.generator_close_error)


class DecoderResourceTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)/'video.mp4'
        self.path.touch()

    def decode(self, container):
        with mock.patch.object(human_demo, '_open_video', return_value=container):
            return human_demo.read_video(self.path)

    def test_thread_limit_precedes_open_and_cleanup_is_generator_codec_container(self):
        container = Container()
        demo = self.decode(container)
        self.assertEqual(container.events, ['decode_start', 'generator_close', ('codec_close', False), 'container_close'])
        self.assertFalse(container.codec.is_open)
        self.assertTrue(container.closed)
        self.assertEqual(demo['source_frame_count'], 24)
        self.assertEqual(demo['frame_indices'].tolist(), list(range(0, 23, 2)) + [23])
        np.testing.assert_array_equal(demo['timestamps'], demo['frame_indices']/24)
        np.testing.assert_array_equal(demo['frames'][:,0,0,0], demo['frame_indices'])

    def test_corrupt_pts_error_still_closes_all_resources_and_is_not_masked(self):
        container = Container(codec_close_error=True, generator_close_error=True, pts_error=True)
        with self.assertRaisesRegex(ValueError, 'PTS/time_base'):
            self.decode(container)
        self.assertEqual(container.events[-3:], ['generator_close', ('codec_close', False), 'container_close'])
        self.assertTrue(container.closed)

    def test_cleanup_failure_on_success_surfaces_and_attempts_remaining_closes(self):
        for kwargs, expected in (({'codec_close_error':True}, 'codec close failure'),
                                 ({'generator_close_error':True}, 'generator close failure')):
            with self.subTest(kwargs=kwargs):
                container = Container(**kwargs)
                with self.assertRaisesRegex(ValueError, expected):
                    self.decode(container)
                self.assertEqual(container.events[-3:], ['generator_close', ('codec_close', False), 'container_close'])
                self.assertTrue(container.closed)

    def test_newer_codec_without_close_uses_generator_and_container_cleanup(self):
        container = Container()
        container.codec = SimpleNamespace(thread_count=0, thread_type='SLICE', is_open=False)
        container.streams.video[0].codec_context = container.codec
        self.decode(container)
        self.assertEqual(container.events, ['decode_start', 'generator_close', 'container_close'])
        self.assertTrue(container.closed)

    def test_invalid_stream_count_still_closes_container(self):
        container = Container()
        container.streams.video = []
        with self.assertRaisesRegex(ValueError, 'exactly one'):
            self.decode(container)
        self.assertEqual(container.events, ['container_close'])


@unittest.skipUnless(importlib.util.find_spec('av'), 'Real PyAV is required for codec and thread regression')
class NativeDecoderResourcesTests(unittest.TestCase):
    def setUp(self):
        import av
        self.av = av
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        actual = os.environ.get('VLAJEPA_DECODER_TEST_VIDEO')
        self.path = Path(actual) if actual else Path(folder.name)/'generated.mp4'
        if actual:
            self.assertTrue(self.path.is_file())
        else:
            with av.open(str(self.path), mode='w') as container:
                stream = container.add_stream('mpeg4', rate=24)
                stream.width = stream.height = 64
                stream.pix_fmt = 'yuv420p'
                stream.codec_context.thread_count = 1
                try:
                    for index in range(96):
                        pixels = np.indices((64,64)).sum(axis=0).astype(np.uint8)
                        frame = av.VideoFrame.from_ndarray(np.stack(
                            [pixels, np.full_like(pixels, index*2), 255-pixels], axis=-1), format='rgb24')
                        for packet in stream.encode(frame): container.mux(packet)
                    for packet in stream.encode(): container.mux(packet)
                finally:
                    close = getattr(stream.codec_context, 'close', None)
                    if callable(close): close(strict=False)

    def test_single_thread_matches_auto_decode_rgb_pts_and_frame_selection(self):
        original_open = human_demo._open_video
        @contextmanager
        def automatic(path):
            with original_open(path) as container:
                stream = container.streams.video[0]
                codec = stream.codec_context
                decoder = container.decode(stream)
                try:
                    yield stream, decoder
                finally:
                    human_demo._close_decode_resources(decoder, codec)
        with mock.patch.object(human_demo, '_single_thread_video', automatic):
            reference = human_demo.read_video(self.path)
        actual = human_demo.read_video(self.path)
        self.assertEqual(set(reference), set(actual))
        for key, value in reference.items():
            with self.subTest(field=key):
                if isinstance(value, np.ndarray): np.testing.assert_array_equal(value, actual[key])
                else: self.assertEqual(value, actual[key])

    def test_repeated_decode_releases_codec_without_waiting_for_gc(self):
        retained_codecs = []
        original_open = human_demo._open_video
        def observe(path):
            container = original_open(path)
            retained_codecs.append(container.streams.video[0].codec_context)
            return container
        gc.collect()
        was_enabled = gc.isenabled()
        gc.disable()
        proc = Path('/proc/self/task')
        before = len(list(proc.iterdir())) if proc.is_dir() else None
        try:
            with mock.patch.object(human_demo, '_open_video', observe):
                for index in range(8):
                    demo = human_demo.read_video(self.path)
                    self.assertEqual(retained_codecs[-1].thread_count, 1)
                    if callable(getattr(retained_codecs[-1], 'close', None)):
                        self.assertFalse(retained_codecs[-1].is_open)
                    if before is not None:
                        self.assertLessEqual(len(list(proc.iterdir())), before + 1,
                            'Repeated decode retained native worker threads without GC')
                    del demo
        finally:
            if was_enabled: gc.enable()
            # Deliberately retain codec references until after the assertions:
            # correct cleanup must release native resources, not depend on del.
            retained_codecs.clear()
            gc.collect()


if __name__=='__main__': unittest.main()
