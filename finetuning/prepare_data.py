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

from qwen_tts import Qwen3TTSTokenizer

BATCH_INFER_NUM = 32

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--tokenizer_model_path", type=str, default="Qwen/Qwen3-TTS-Tokenizer-12Hz")
    parser.add_argument("--input_jsonl", type=str, required=True)
    parser.add_argument("--output_jsonl", type=str, required=True)
    parser.add_argument(
        "--encode_ref_audio",
        action="store_true",
        help="Also encode 'ref_audio' into 'ref_audio_codes' (automatically enabled for rows containing 'ref_text').",
    )
    args = parser.parse_args()

    tokenizer_12hz = Qwen3TTSTokenizer.from_pretrained(
        args.tokenizer_model_path,
        device_map=args.device,
    )

    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        total_lines = [json.loads(line.strip()) for line in f if line.strip()]

    final_lines = []
    batch_lines = []
    batch_audios = []
    for line in total_lines:

        batch_lines.append(line)
        batch_audios.append(line['audio'])

        if len(batch_lines) >= BATCH_INFER_NUM:
            enc_res = tokenizer_12hz.encode(batch_audios)
            for code, line in zip(enc_res.audio_codes, batch_lines):
                line['audio_codes'] = code.cpu().tolist()
                final_lines.append(line)
            batch_lines.clear()
            batch_audios.clear()

    if len(batch_audios) > 0:
        enc_res = tokenizer_12hz.encode(batch_audios)
        for code, line in zip(enc_res.audio_codes, batch_lines):
            line['audio_codes'] = code.cpu().tolist()
            final_lines.append(line)
        batch_lines.clear()
        batch_audios.clear()

    ref_code_cache = {}
    for line in final_lines:
        needs_ref_codes = args.encode_ref_audio or bool(line.get("ref_text"))
        if needs_ref_codes and line.get("ref_audio") is not None and line.get("ref_audio_codes") is None:
            ref_audio = line["ref_audio"]
            cache_key = ref_audio if isinstance(ref_audio, str) else None
            if cache_key is not None and cache_key in ref_code_cache:
                line["ref_audio_codes"] = ref_code_cache[cache_key]
            else:
                ref_enc = tokenizer_12hz.encode(ref_audio)
                ref_codes = ref_enc.audio_codes[0].cpu().tolist()
                if cache_key is not None:
                    ref_code_cache[cache_key] = ref_codes
                line["ref_audio_codes"] = ref_codes

    final_lines = [json.dumps(line, ensure_ascii=False) for line in final_lines]

    with open(args.output_jsonl, 'w', encoding="utf-8") as f:
        for line in final_lines:
            f.writelines(line + '\n')

if __name__ == "__main__":
    main()
