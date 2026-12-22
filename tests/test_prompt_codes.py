import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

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

    def test_embedding_only_skips_tokenizer(self):
        wav = np.zeros(12000, dtype=np.float32)
        self.model.speech_tokenizer.encode.return_value.audio_codes = [torch.tensor([1])]
        prompts = self.tts.create_voice_clone_prompt((wav, 24000), x_vector_only_mode=True)

        self.model.speech_tokenizer.encode.assert_not_called()
        self.model.extract_speaker_embedding.assert_called_once()
        self.assertIsNone(prompts[0].ref_code)
        self.assertFalse(prompts[0].icl_mode)

    def test_mixed_batch_preserves_code_positions(self):
        def encode(wavs, sr):
            if not isinstance(wavs, list):
                wavs = [wavs]
            return SimpleNamespace(audio_codes=[torch.tensor([wav.size]) for wav in wavs])

        self.model.speech_tokenizer.encode.side_effect = encode
        for rate in (24000, 16000):
            with self.subTest(rate=rate):
                self.model.reset_mock()
                prompts = self.tts.create_voice_clone_prompt(
                    [(np.zeros(1200), 24000), (np.zeros(4800), 24000), (np.zeros(3600), rate)],
                    ref_text=["first", None, "last"],
                    x_vector_only_mode=[False, True, False],
                )
                calls = self.model.speech_tokenizer.encode.call_args_list
                if rate == 24000:
                    self.assertEqual(len(calls), 1)
                    self.assertEqual([wav.size for wav in calls[0].args[0]], [1200, 4800, 3600])
                else:
                    self.assertEqual([c.kwargs["sr"] for c in calls], [24000, 16000])
                self.assertEqual(self.model.extract_speaker_embedding.call_count, 3)
                self.assertEqual(prompts[0].ref_code.item(), 1200)
                self.assertIsNone(prompts[1].ref_code)
                self.assertEqual(prompts[2].ref_code.item(), 3600)
