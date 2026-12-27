import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from qwen_tts.core import Qwen3TTSTokenizerV1Model, Qwen3TTSTokenizerV2Model


class EncodePaddingTest(unittest.TestCase):
    def test_12hz_without_mask_uses_full_input_length(self):
        model = SimpleNamespace(encoder=Mock(), encoder_valid_num_quantizers=2, encode_downsample_rate=4)
        codes = torch.arange(24).reshape(2, 3, 4)
        model.encoder.encode.return_value = SimpleNamespace(audio_codes=codes)
        samples = torch.zeros(2, 9)

        result = Qwen3TTSTokenizerV2Model.encode(model, samples, return_dict=True)
        for i, row in enumerate(result.audio_codes):
            torch.testing.assert_close(row, codes[i, :2, :3].T)
        mask = torch.tensor([[1] * 9, [1] * 4 + [0] * 5])
        (trimmed,) = Qwen3TTSTokenizerV2Model.encode(model, samples, mask, return_dict=False)
        self.assertEqual([len(row) for row in trimmed], [3, 1])

    def test_25hz_without_mask_keeps_each_waveform(self):
        model = SimpleNamespace(encoder=Mock(), encoder_xvector_extractor=Mock())
        model.encoder.quantize_speech.return_value = (torch.zeros(2, 3), [3, 2])
        model.encoder_xvector_extractor.extract_code.return_value = (np.zeros(2), np.zeros((3, 2)))
        samples = torch.arange(18, dtype=torch.float32).reshape(2, 9)

        for mask, lengths in [(None, [9, 9]), (torch.tensor([[1] * 9, [1] * 4 + [0] * 5]), [9, 4])]:
            codes, _, _ = Qwen3TTSTokenizerV1Model.encode(model, samples, mask, return_dict=False)
            self.assertEqual([len(code) for code in codes], [3, 2])
            (wavs,) = model.encoder.quantize_speech.call_args.args
            self.assertEqual([len(wav) for wav in wavs], lengths)
            for i, wav in enumerate(wavs):
                torch.testing.assert_close(wav, samples[i, :lengths[i]])
