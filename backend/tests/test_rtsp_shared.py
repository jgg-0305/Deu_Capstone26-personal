from fractions import Fraction
from threading import Event
import unittest
from unittest.mock import patch

from backend.rtsp_shared import Encoded, Source, Sources, clip_packets


def packet(position, *, keyframe=False):
    return Encoded(b"video", position, position, 40, Fraction(1, 1000), keyframe, position)


class SharedRtspTests(unittest.TestCase):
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
