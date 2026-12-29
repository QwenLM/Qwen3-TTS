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
"""End-to-end streaming audio test (requires a GPU and real 12Hz weights).

Usage:
    python examples/test_streaming_12hz.py [model_path]

Default model_path is Qwen/Qwen3-TTS-12Hz-1.7B-Base. The script picks the task
from the loaded model's `tts_model_type` (base -> voice clone, custom_voice,
voice_design).
"""
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

from qwen_tts import Qwen3TTSModel


def _greedy_kwargs():
    return dict(
        max_new_tokens=512,
        do_sample=False,
        subtalker_dosample=False,
    )


def _run_stream(tts: Qwen3TTSModel, call_fn, out_path: str, label: str):
    torch.cuda.synchronize()
    t0 = time.time()
    chunks = []
    ttfb = None
    for c in call_fn():
        if ttfb is None:
            ttfb = time.time() - t0
        chunks.append(c)
        if c.is_final:
            break
    torch.cuda.synchronize()
    t1 = time.time()

    audio = np.concatenate([c.audio for c in chunks]) if chunks else np.zeros((0,), dtype=np.float32)
    sr = chunks[0].sample_rate if chunks else 24000
    duration = len(audio) / max(sr, 1)
    rtf = (t1 - t0) / max(duration, 1e-6)
    print(
        f"[{label}] chunks={len(chunks)} sr={sr} ttfb={ttfb:.3f}s "
        f"total={t1 - t0:.3f}s audio={duration:.2f}s rtf={rtf:.3f}"
    )
    assert chunks and chunks[-1].is_final
    assert [c.index for c in chunks] == list(range(len(chunks)))
    sf.write(out_path, audio, sr)
    return audio, sr


def main():
    model_path = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen3-TTS-12Hz-1.7B-Base/"
    out_dir = "qwen3_tts_test_streaming_output_wav"
    os.makedirs(out_dir, exist_ok=True)

    tts = Qwen3TTSModel.from_pretrained(
        model_path,
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
    )
    task = tts.model.tts_model_type
    print(f"loaded model_type={tts.model.tokenizer_type} tts_model_type={task}")

    if task == "base":
        ref_audio = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen3-TTS-Repo/clone_2.wav"
        ref_text = "Okay. Yeah. I resent you. I love you. I respect you. But you know what? You blew it! And thanks to you."
        text = "Good one. Okay, fine, I'm just gonna leave this sock monkey here. Goodbye."

        for xvec_only in (False, True):
            tag = "xvec_only" if xvec_only else "icl"
            stream_audio, sr = _run_stream(
                tts,
                lambda: tts.stream_generate_voice_clone(
                    text=text,
                    language="Auto",
                    ref_audio=ref_audio,
                    ref_text=ref_text,
                    x_vector_only_mode=xvec_only,
                    chunk_frames=25,
                    first_chunk_frames=12,
                    **_greedy_kwargs(),
                ),
                os.path.join(out_dir, f"stream_clone_{tag}.wav"),
                f"voice_clone/{tag}",
            )

            sync_wavs, sync_sr = tts.generate_voice_clone(
                text=text,
                language="Auto",
                ref_audio=ref_audio,
                ref_text=ref_text,
                x_vector_only_mode=xvec_only,
                **_greedy_kwargs(),
            )
            sync_audio = sync_wavs[0]
            n = min(len(stream_audio), len(sync_audio))
            assert sr == sync_sr
            if n > 0:
                max_diff = float(np.max(np.abs(stream_audio[:n] - sync_audio[:n])))
                print(f"[voice_clone/{tag}] max_abs_diff(stream vs sync)={max_diff:.6f}")
                assert max_diff <= 1e-3, f"stream/sync mismatch: {max_diff}"

        # Cancellation: close after the first chunk, then reuse the instance.
        stream = tts.stream_generate_voice_clone(
            text=text,
            language="Auto",
            ref_audio=ref_audio,
            ref_text=ref_text,
            chunk_frames=25,
            **_greedy_kwargs(),
        )
        first = next(stream)
        streams_left = 0
        for _ in stream:
            streams_left += 1
            if streams_left >= 2:
                break
        stream.close()
        print("[cancel] closed streaming generator after 3 chunks")
        _run_stream(
            tts,
            lambda: tts.stream_generate_voice_clone(
                text=text,
                language="Auto",
                ref_audio=ref_audio,
                ref_text=ref_text,
                chunk_frames=25,
                **_greedy_kwargs(),
            ),
            os.path.join(out_dir, "stream_clone_after_cancel.wav"),
            "voice_clone/after-cancel",
        )

    elif task == "custom_voice":
        text = "其实我真的有发现，我是一个特别善于观察别人情绪的人。"
        stream_audio, sr = _run_stream(
            tts,
            lambda: tts.stream_generate_custom_voice(
                text=text, language="Chinese", speaker="Vivian", instruct="",
                chunk_frames=25, first_chunk_frames=12, **_greedy_kwargs(),
            ),
            os.path.join(out_dir, "stream_custom_voice.wav"),
            "custom_voice",
        )
        sync_wavs, sync_sr = tts.generate_custom_voice(
            text=text, language="Chinese", speaker="Vivian", instruct="", **_greedy_kwargs()
        )
        n = min(len(stream_audio), len(sync_wavs[0]))
        assert sr == sync_sr
        if n > 0:
            max_diff = float(np.max(np.abs(stream_audio[:n] - sync_wavs[0][:n])))
            print(f"[custom_voice] max_abs_diff={max_diff:.6f}")
            assert max_diff <= 1e-3

    elif task == "voice_design":
        text = "She said she would be here by noon."
        instruct = "A clear, calm female voice."
        stream_audio, sr = _run_stream(
            tts,
            lambda: tts.stream_generate_voice_design(
                text=text, instruct=instruct, language="English",
                chunk_frames=25, first_chunk_frames=12, **_greedy_kwargs(),
            ),
            os.path.join(out_dir, "stream_voice_design.wav"),
            "voice_design",
        )
        sync_wavs, sync_sr = tts.generate_voice_design(
            text=text, instruct=instruct, language="English", **_greedy_kwargs()
        )
        n = min(len(stream_audio), len(sync_wavs[0]))
        assert sr == sync_sr
        if n > 0:
            max_diff = float(np.max(np.abs(stream_audio[:n] - sync_wavs[0][:n])))
            print(f"[voice_design] max_abs_diff={max_diff:.6f}")
            assert max_diff <= 1e-3

    else:
        raise ValueError(f"Unsupported tts_model_type: {task}")


if __name__ == "__main__":
    main()
