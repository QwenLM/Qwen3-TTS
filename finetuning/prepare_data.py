# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
import json
import tempfile
from itertools import islice
from pathlib import Path

from qwen_tts import Qwen3TTSTokenizer

BATCH_INFER_NUM = 32

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--tokenizer_model_path", type=str, default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    args = parser.parse_args()

    tokenizer_12hz = Qwen3TTSTokenizer.from_pretrained(
        args.tokenizer_model_path,
        device_map=args.device,
    )

    output = Path(args.output_jsonl)
    # Stage one batch at a time. Publish after the last batch succeeds.
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "encoded.jsonl"
        with open(args.input_jsonl, encoding="utf-8") as source, staged.open("w", encoding="utf-8") as dest:
            rows = (json.loads(line) for line in source)
            while batch := list(islice(rows, BATCH_INFER_NUM)):
                encoded = tokenizer_12hz.encode([row["audio"] for row in batch])
                if len(encoded.audio_codes) != len(batch):
                    raise ValueError("Expected one sequence of audio codes per input row")
                for row, code in zip(batch, encoded.audio_codes):
                    row["audio_codes"] = code.cpu().tolist()
                    dest.write(json.dumps(row, ensure_ascii=False) + "\n")
        staged.replace(output)

if __name__ == "__main__":
    main()
