"""OpenAI-compatible local TTS (mouth.py): 24 kHz -> 16 kHz resampling (including streaming 0xFFFFFFFF WAV
headers like Kokoro-FastAPI), backend priority, Fish Audio compatibility, and espeak/builtin fallback."""

import io
import json
import struct
import unittest
import urllib.error
import wave
from unittest import mock

import numpy as np

from brain import config, mouth


def _make_wav(rate: int, duration_s: float = 0.25, freq_hz: float = 440.0, streaming_hdr: bool = False) -> bytes:
    n = int(rate * duration_s)
    t = np.arange(n, dtype=np.float32) / rate
    pcm = (np.sin(2 * np.pi * freq_hz * t) * 16000).astype(np.int16).tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm)
    raw = bytearray(buf.getvalue())
    if streaming_hdr:
        raw[4:8] = struct.pack("<I", 0xFFFFFFFF)
        pos = raw.find(b"data")
        raw[pos + 4:pos + 8] = struct.pack("<I", 0xFFFFFFFF)
    return bytes(raw)


class _FakeResp:
    def __init__(self, data: bytes):
        self._buf = io.BytesIO(data)

    def read(self, n: int = -1) -> bytes:
        return self._buf.read(n)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class OpenAITTSTests(unittest.TestCase):
    def setUp(self):
        self._saved = (
            config.TTS_BASE_URL,
            config.TTS_API_KEY,
            config.TTS_OPENAI_MODEL,
            config.TTS_OPENAI_VOICE,
            config.TTS_SPEED,
            config.TTS_ACTING,
            config.TTS_VOICE_ID,
            config.DEBUG_SAVE_TTS,
        )
        config.DEBUG_SAVE_TTS = False

    def tearDown(self):
        (
            config.TTS_BASE_URL,
            config.TTS_API_KEY,
            config.TTS_OPENAI_MODEL,
            config.TTS_OPENAI_VOICE,
            config.TTS_SPEED,
            config.TTS_ACTING,
            config.TTS_VOICE_ID,
            config.DEBUG_SAVE_TTS,
        ) = self._saved

    def test_resample_24k_wav_and_streaming_header_to_16k_mono_s16le(self):
        for streaming in (False, True):
            wav24 = _make_wav(24_000, duration_s=0.3, streaming_hdr=streaming)
            pcm16 = mouth._wav_to_pcm16k(wav24)
            self.assertEqual(len(pcm16) % 2, 0, "s16le must be 2-byte aligned")
            expected_samples = int(int(24_000 * 0.3) * 16_000 / 24_000)
            self.assertEqual(len(pcm16) // 2, expected_samples)

    def test_openai_tts_stream_payload_and_priority_over_fish(self):
        config.TTS_BASE_URL = "http://tts.example.com:8880/v1/"
        config.TTS_API_KEY = ""
        config.TTS_OPENAI_MODEL = "kokoro"
        config.TTS_OPENAI_VOICE = "am_michael"
        config.TTS_SPEED = 1.05
        config.TTS_ACTING = True  # cues must still be stripped for OpenAI-compatible TTS
        wav24 = _make_wav(24_000, duration_s=0.25, streaming_hdr=True)
        captured = {}

        def fake_urlopen(req, timeout=None, context=None):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            captured["body"] = json.loads(req.data.decode())
            return _FakeResp(wav24)

        with mock.patch.dict("os.environ", {"FISH_AUDIO_API_KEY": "unused-when-openai-set"}), \
             mock.patch.object(mouth.urllib.request, "urlopen", side_effect=fake_urlopen), \
             mock.patch.object(mouth, "_fish_stream", side_effect=AssertionError("fish must not be called")), \
             mock.patch.object(mouth, "_synthesize_builtin", side_effect=AssertionError("builtin must not be called")):
            out = b"".join(mouth.stream("[sighs] Hello friend"))

        self.assertEqual(captured["url"], "http://tts.example.com:8880/v1/audio/speech")
        self.assertEqual(captured["auth"], "Bearer not-needed")
        self.assertEqual(captured["body"]["model"], "kokoro")
        self.assertEqual(captured["body"]["voice"], "am_michael")
        self.assertEqual(captured["body"]["response_format"], "wav")
        self.assertEqual(captured["body"]["speed"], 1.05)
        self.assertEqual(captured["body"]["input"], "Hello friend.")
        self.assertEqual(len(out) % 2, 0)
        self.assertEqual(len(out) // 2, int(24_000 * 0.25 * 16_000 / 24_000))

    def test_openai_tts_error_falls_back_to_builtin(self):
        config.TTS_BASE_URL = "http://tts.example.com:8880/v1"
        fallback_pcm = b"\x00\x01" * 800
        with mock.patch.object(mouth.urllib.request, "urlopen", side_effect=urllib.error.URLError("down")), \
             mock.patch.object(mouth, "_synthesize_builtin", return_value=fallback_pcm) as builtin:
            out = b"".join(mouth.stream("All systems nominal."))
        builtin.assert_called_once_with("All systems nominal.")
        self.assertEqual(len(out), len(fallback_pcm))

    def test_fish_path_intact_when_openai_unset(self):
        config.TTS_BASE_URL = ""
        config.TTS_VOICE_ID = "abc123"
        fish_pcm = b"\x01\x00" * 600
        with mock.patch.dict("os.environ", {"FISH_AUDIO_API_KEY": "test-key"}), \
             mock.patch.object(mouth, "_fish_stream", return_value=iter([fish_pcm])) as fish, \
             mock.patch.object(mouth, "_synthesize_builtin", side_effect=AssertionError("builtin must not run")):
            out = b"".join(mouth.stream("Hi there."))
        fish.assert_called_once()
        self.assertEqual(len(out), len(fish_pcm))


if __name__ == "__main__":
    unittest.main()
