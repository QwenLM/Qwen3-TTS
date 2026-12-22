import base64
import io
import unittest
import wave
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from qwen_tts import Qwen3TTSModel, Qwen3TTSTokenizer
from qwen_tts.inference._audio import is_probably_base64


def sample_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(16000)
        writer.writeframes(
            np.array([-1, 0, 32767, -32768] * 100, dtype="<i2").tobytes()
        )
    return buffer.getvalue()


class TestAudioInput(unittest.TestCase):
    def check_audio(self, audio):
        expected = np.array([-1, 0, 32767, -32768] * 100, dtype=np.float32) / 32768
        with self.subTest(loader="model"):
            waveform, rate = object.__new__(Qwen3TTSModel)._load_audio_to_np(audio)
            self.assertEqual(rate, 16000)
            np.testing.assert_array_equal(waveform, expected)
        with self.subTest(loader="tokenizer"):
            waveform = object.__new__(Qwen3TTSTokenizer).load_audio(audio, 16000)
            np.testing.assert_array_equal(waveform, expected)

    def test_raw_base64_with_slashes(self):
        raw = base64.b64encode(sample_wav()).decode("ascii")
        self.assertIn("/", raw)
        self.check_audio(raw)

    def test_audio_data_uri(self):
        self.check_audio(
            "data:audio/wav;base64," + base64.b64encode(sample_wav()).decode("ascii")
        )

    def test_local_wav(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "sample.wav"
            path.write_bytes(sample_wav())
            self.check_audio(path.as_posix())

    def test_existing_path_made_of_base64_characters(self):
        with patch("os.path.isfile", return_value=True):
            self.assertFalse(is_probably_base64("abc/" * 65 + "file"))
