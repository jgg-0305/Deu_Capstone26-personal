from fractions import Fraction
from itertools import product
from threading import Event
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import av
import numpy as np

from backend.event_clips import LiveEventClips
from backend.rtsp_protocol import planar_payload_size
from backend.rtsp_shared import AnalysisCadence, Encoded, Frame, Source, Sources, clip_packets
from backend.worker import decode_planar_frame


def packet(position, *, keyframe=False):
    return Encoded(b"video", position, position, 40, Fraction(1, 1000), keyframe, position)


class SharedRtspTests(unittest.TestCase):
    def test_raw_frame_exposes_readonly_packed_bgr_pixels(self):
        pixels = np.arange(5 * 65 * 3, dtype=np.uint8).reshape(5, 65, 3)
        image = av.VideoFrame.from_ndarray(pixels, format="bgr24")
        frame = Frame(1, 1, 0, 0, image)
        raw = frame.raw()
        self.assertTrue(raw.readonly)
        self.assertEqual(raw, pixels.tobytes())
        self.assertIs(frame.raw(), raw)
        self.assertIs(frame.analysis_payload(), raw)

    def test_planar_transport_recreates_the_original_bgr_pixels(self):
        # 패딩이 생기는 너비와 FHD 너비를 모두 사용해, 두 YUV 전송 경로의 BGR 복원 결과를 비교한다.
        height = 12
        for width, (colorspace, color_range) in product((66, 1920), ((1, 1), (5, 2))):
            with self.subTest(width=width, colorspace=colorspace, color_range=color_range):
                yuv = np.random.default_rng(1).integers(0, 256, (height * 3 // 2, width), dtype=np.uint8)
                image = av.VideoFrame.from_ndarray(yuv, format="yuv420p")
                image.colorspace, image.color_range = colorspace, color_range
                frame = Frame(1, 1, 0., 0., image)
                parts = frame.analysis_parts()
                self.assertTrue(all(part.readonly for part in parts[1:]))
                contiguous = all(plane.line_size == plane.width for plane in image.planes)
                self.assertEqual(len(parts), 4 if contiguous else 2)
                data = b"".join(parts)
                self.assertEqual(len(data), planar_payload_size(width, height))
                self.assertEqual(decode_planar_frame(data, width, height).tobytes(), frame.raw())

    def test_analysis_cadence_selects_every_fifth_frame_of_a_15_fps_source(self):
        cadence = AnalysisCadence()
        accepted = [index for index in range(31)
                    if cadence.take(round(117.2 + index * 1000 / 15, 2))]
        self.assertEqual(accepted, [0, 5, 10, 15, 20, 25, 30])

    def test_analysis_cadence_skips_missing_slots_without_bursts(self):
        cadence = AnalysisCadence()
        self.assertTrue(cadence.take(13))
        self.assertTrue(cadence.take(1090))
        self.assertFalse(cadence.take(1130))
        self.assertTrue(cadence.take(1350))
        self.assertFalse(cadence.take(1350))

    def test_rtsp_preview_keeps_the_latest_image_without_replacing_the_analysis_sample(self):
        # 15 FPS의 일곱 번째 프레임이 도착하면 미리보기는 최신 장을, 3 FPS 분석은 직전 선택 장을 읽는다.
        images = [av.VideoFrame(64, 48, "yuv420p") for _ in range(7)]
        for index, image in enumerate(images):
            image.pts, image.time_base = index, Fraction(1, 15)
        stream = SimpleNamespace(codec_context=SimpleNamespace(), average_rate=15)
        packet = SimpleNamespace(pts=0, time_base=Fraction(1, 15), dts=None, decode=lambda: images)
        container = SimpleNamespace(streams=SimpleNamespace(video=[stream]), demux=lambda _: iter((packet,)))
        with patch("backend.rtsp_shared.monotonic", return_value=1.):
            source = Source("rtsp://127.0.0.1/live", lambda _: None)
            source.receive(container)
            self.assertIs(source.next_frame(0).image, images[6])
            self.assertIs(source.next_analysis_frame(0).image, images[5])

    def test_rtsp_recorder_saves_source_clip_without_buffering_analysis_frames(self):
        writes = []
        recorder = LiveEventClips(lambda *row: writes.append(row),
                                  copy_clip=lambda timestamp: (b"native", 15_000))
        recorder.push(None, 0)
        recorder.start(1000, ["event"])
        recorder.push(None, 6000)
        recorder.close()
        self.assertEqual(writes, [("event", b"native", 15_000)])

    def test_preview_and_analysis_share_one_receiver(self):
        registry = Sources()
        begun = Event()

        def receive(item):
            begun.set()
            item.stopped.wait(3)
            item.done(item)

        with patch.object(Source, "run", receive):
            preview = registry.acquire("rtsp://127.0.0.1/live")
            try:
                self.assertTrue(begun.wait(1))
                analysis = registry.acquire("rtsp://127.0.0.1/live")
                self.assertIs(analysis, preview)
                registry.release(preview)
                self.assertEqual(analysis.viewers, 1)
                self.assertFalse(analysis.stopped.is_set())
                registry.release(analysis)
            finally:
                registry.close()

    def test_recording_starts_at_keyframe_and_stays_contiguous(self):
        packets = [packet(4000, keyframe=True), packet(5900), packet(6000, keyframe=True),
                   packet(7000), packet(20000), packet(21000), packet(20300)]
        result = clip_packets(packets, event_ms=15500, end_ms=20500)
        self.assertEqual([p.position for p in result], [6000, 7000, 20000])

    def test_recording_rejects_keyframe_after_event(self):
        self.assertEqual(clip_packets([packet(17000, keyframe=True)], 15000, 20000), [])
