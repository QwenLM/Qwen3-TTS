import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch

from qwen_tts import Qwen3TTSTokenizer


class TestDecodeShapes(unittest.TestCase):
    def setUp(self):
        self.tokenizer = Qwen3TTSTokenizer()
        self.tokenizer.device = "cpu"
        self.model = self.tokenizer.model = Mock(dtype=torch.float32)
        self.model.get_output_sample_rate.return_value = 24000
        self.model.decode.return_value = SimpleNamespace(audio_values=[])

    def test_12hz_numpy_dict_is_one_sample(self):
        self.model.get_model_type.return_value = "qwen3_tts_tokenizer_12hz"
        codes = np.arange(12, dtype=np.int32).reshape(3, 4)
        self.tokenizer.decode({"audio_codes": codes})
        (actual,) = self.model.decode.call_args.args
        torch.testing.assert_close(actual, torch.arange(12).reshape(1, 3, 4))

    def test_25hz_numpy_dict_adds_one_batch_axis_to_each_input(self):
        self.model.get_model_type.return_value = "qwen3_tts_tokenizer_25hz"
        self.tokenizer.decode({
            "audio_codes": np.arange(5),
            "xvectors": np.arange(3, dtype=np.float32),
            "ref_mels": np.ones((7, 4), dtype=np.float32),
        })
        codes, vectors, mels = self.model.decode.call_args.args
        self.assertEqual(codes.shape, (1, 5))
        self.assertEqual(vectors.shape, (1, 3))
        self.assertEqual(mels.shape, (1, 7, 4))

    def test_25hz_padded_tensor_keeps_its_batch_axis(self):
        self.model.get_model_type.return_value = "qwen3_tts_tokenizer_25hz"
        codes = torch.tensor([[1, 2, 3], [4, 5, -1]])
        self.tokenizer.decode({
            "audio_codes": codes,
            "xvectors": torch.ones(2, 4),
            "ref_mels": torch.ones(2, 5, 6),
        })
        torch.testing.assert_close(self.model.decode.call_args.args[0], codes)

    def test_12hz_list_still_pads_variable_lengths(self):
        self.model.get_model_type.return_value = "qwen3_tts_tokenizer_12hz"
        self.tokenizer.decode([
            {"audio_codes": np.array([[1, 2], [3, 4]])},
            {"audio_codes": torch.tensor([[5, 6]])},
        ])
        (actual,) = self.model.decode.call_args.args
        torch.testing.assert_close(actual, torch.tensor([[[1, 2], [3, 4]], [[5, 6], [-1, -1]]]))
