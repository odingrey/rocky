"""Headless audio & PipeWire channel-clamping tests (ears.py). No real sound devices required."""

import sys
import types
import unittest
from unittest import mock

from brain import config, ears


def _make_bare_ears() -> ears.Ears:
    e = object.__new__(ears.Ears)
    e.device = None
    e.device_name = ""
    e.device_missing = None
    e.mac_error = None
    e._stream = None
    e._blocks = mock.Mock()
    e._run = lambda: None
    e._on_audio = lambda *a, **kw: None
    return e


class HeadlessEarsTests(unittest.TestCase):
    def setUp(self):
        self._saved_source = config.MIC_SOURCE

    def tearDown(self):
        config.MIC_SOURCE = self._saved_source

    def test_start_skips_host_mic_when_source_is_robot(self):
        config.MIC_SOURCE = "robot"
        e = _make_bare_ears()
        with mock.patch.object(e, "_open_wanted", side_effect=AssertionError("must not open host mic")):
            name = e.start()
        e._worker.join(timeout=1)
        self.assertEqual(name, "no Mac mic")
        self.assertIsNone(e.device_missing)
        self.assertFalse(e.has_mac_mic)

    def test_open_clamps_pipewire_128_channels_to_2(self):
        opened_channels = []

        class FakeStream:
            def __init__(self, **kwargs):
                opened_channels.append(kwargs["channels"])
                self.device = 0

            def start(self):
                pass

        fake_sd = types.SimpleNamespace(
            query_devices=lambda dev, kind=None: {"name": "pipewire", "max_input_channels": 128},
            InputStream=FakeStream,
        )
        e = _make_bare_ears()
        with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
            ok = e._open(None)
        self.assertTrue(ok)
        self.assertEqual(opened_channels, [2])

    def test_open_preserves_mono_1_channel(self):
        opened_channels = []

        class FakeStream:
            def __init__(self, **kwargs):
                opened_channels.append(kwargs["channels"])
                self.device = 0

            def start(self):
                pass

        fake_sd = types.SimpleNamespace(
            query_devices=lambda dev, kind=None: {"name": "usb-mono", "max_input_channels": 1},
            InputStream=FakeStream,
        )
        e = _make_bare_ears()
        with mock.patch.dict(sys.modules, {"sounddevice": fake_sd}):
            ok = e._open(None)
        self.assertTrue(ok)
        self.assertEqual(opened_channels, [1])


if __name__ == "__main__":
    unittest.main()
