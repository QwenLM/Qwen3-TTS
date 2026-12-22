import unittest
from unittest.mock import Mock

import numpy as np

from qwen_tts import Qwen3TTSModel


class TestPromptCodes(unittest.TestCase):
    def setUp(self):
        self.model = Mock(tts_model_type="base", speaker_encoder_sample_rate=24000)
        self.tts = Qwen3TTSModel(self.model, processor=None)

    def test_missing_icl_transcript_fails_before_audio_processing(self):
        self.tts._load_audio_to_np = Mock(return_value=(np.zeros(12000), 24000))
        self.model.speech_tokenizer.encode.return_value.audio_codes = [None, None]

        with self.assertRaisesRegex(ValueError, "Bad index=1"):
            self.tts.create_voice_clone_prompt(
                ["a.wav", "b.wav"],
                ref_text=[None, ""],
                x_vector_only_mode=[True, False],
            )

        self.tts._load_audio_to_np.assert_not_called()
        self.model.speech_tokenizer.encode.assert_not_called()
        self.model.extract_speaker_embedding.assert_not_called()
