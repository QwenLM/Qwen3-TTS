import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from finetuning import prepare_data


class PrepareDataTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "input.jsonl"
        self.output = Path(tmp.name) / "output.jsonl"
        self.rows = [{"audio": str(i), "text": "语音"} for i in range(33)]
        self.source.write_text("".join(json.dumps(r) + "\n" for r in self.rows), encoding="utf-8")

    def prepare(self, encode):
        args = ["prepare_data", "--input_jsonl", str(self.source), "--output_jsonl", str(self.output)]
        with patch.object(sys, "argv", args), patch.object(
            prepare_data.Qwen3TTSTokenizer, "from_pretrained"
        ) as load:
            load.return_value.encode.side_effect = encode
            prepare_data.main()

    def test_full_and_partial_batches_preserve_order(self):
        sizes = []

        def encode(audio):
            sizes.append(len(audio))
            return SimpleNamespace(audio_codes=[torch.tensor([int(a)]) for a in audio])

        self.prepare(encode)
        self.assertEqual(sizes, [32, 1])
        rows = [json.loads(line) for line in self.output.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(rows, [dict(row, audio_codes=[i]) for i, row in enumerate(self.rows)])

    def test_incomplete_tokenizer_result_keeps_previous_output(self):
        self.output.write_text("previous\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "audio codes"):
            self.prepare(lambda audio: SimpleNamespace(audio_codes=[torch.tensor([0])] * 32 if len(audio) == 32 else []))
        self.assertEqual(self.output.read_text(encoding="utf-8"), "previous\n")
