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
from dataclasses import dataclass
from typing import Iterator, List, Optional

import numpy as np
import torch


@dataclass
class AudioChunk:
    """
    One streaming audio chunk produced by the `stream_generate_*` APIs.

    Fields:
        audio: float32, 1-D, mono waveform on CPU (sample_rate values per second).
        sample_rate: Output sampling rate in Hz (24000 for 12Hz models).
        index: Chunk index, starting at 0 and strictly increasing by 1.
        is_final: Terminal marker; the final chunk may carry an empty array.
    """

    audio: np.ndarray
    sample_rate: int
    index: int
    is_final: bool


class StreamingCodecDecoder:
    """Incremental 12Hz codec decoder with a bounded left context (25 frames)."""

    LEFT_CONTEXT_FRAMES = 25

    def __init__(
        self,
        tokenizer_model,
        chunk_frames: int = 25,
        first_chunk_frames: Optional[int] = None,
        prefix_codes: Optional[torch.Tensor] = None,
    ):
        if chunk_frames < 1:
            raise ValueError(f"chunk_frames must be >= 1, got {chunk_frames}.")
        if first_chunk_frames is not None and first_chunk_frames < 1:
            raise ValueError(f"first_chunk_frames must be >= 1 or None, got {first_chunk_frames}.")

        self._decoder = tokenizer_model.decoder
        self._total_upsample = int(self._decoder.total_upsample)
        self._chunk_frames = int(chunk_frames)
        self._first_chunk_frames = (
            int(first_chunk_frames) if first_chunk_frames is not None else self._chunk_frames
        )
        self._device = next(self._decoder.parameters()).device

        self._history: Optional[torch.Tensor] = None
        if prefix_codes is not None:
            prefix = prefix_codes.detach().to(device=self._device, dtype=torch.long)
            if prefix.dim() != 2:
                raise ValueError(
                    f"prefix_codes must be a 2-D tensor of shape (T_ref, Q), got shape {tuple(prefix.shape)}."
                )
            tail = prefix[-self.LEFT_CONTEXT_FRAMES :]
            if tail.shape[0] > 0:
                self._history = tail.clone()

        self._pending: List[torch.Tensor] = []
        self._blocks_decoded = 0

    def push(self, codes: torch.Tensor) -> Optional[np.ndarray]:
        """
        Feed one frame of codes with shape (Q,).

        Returns the decoded audio for the current block once it is full, otherwise None.
        """
        if codes.dim() != 1:
            raise ValueError(f"push expects a single frame of shape (Q,), got shape {tuple(codes.shape)}.")
        self._pending.append(codes.detach().to(device=self._device, dtype=torch.long))

        target_frames = self._first_chunk_frames if self._blocks_decoded == 0 else self._chunk_frames
        if len(self._pending) < target_frames:
            return None

        new_frames = torch.stack(self._pending, dim=0)
        self._pending.clear()
        self._blocks_decoded += 1
        return self._decode_block(new_frames)

    def finalize(self) -> np.ndarray:
        """Decode any remaining frames after EOS; returns an empty array if none are pending."""
        if not self._pending:
            return np.zeros((0,), dtype=np.float32)
        new_frames = torch.stack(self._pending, dim=0)
        self._pending.clear()
        self._blocks_decoded += 1
        return self._decode_block(new_frames)

    def _decode_block(self, new_frames: torch.Tensor) -> np.ndarray:
        if self._history is not None:
            window = torch.cat([self._history, new_frames], dim=0)
            context_frames = self._history.shape[0]
        else:
            window = new_frames
            context_frames = 0
        new_frames_count = new_frames.shape[0]

        decoder_codes = window.clamp(min=0).transpose(0, 1).unsqueeze(0)
        with torch.no_grad():
            wav = self._decoder(decoder_codes)

        self._history = window[-self.LEFT_CONTEXT_FRAMES :].clone()

        start = context_frames * self._total_upsample
        end = start + new_frames_count * self._total_upsample
        return wav[0, 0, start:end].to(torch.float32).detach().cpu().numpy()


def _stream_audio(
    codes_iter: Iterator[torch.Tensor],
    decoder: StreamingCodecDecoder,
    sample_rate: int,
) -> Iterator[AudioChunk]:
    """Turn a frames iterator from `generate_stream` into indexed AudioChunks."""
    index = 0
    for codes in codes_iter:
        audio = decoder.push(codes)
        if audio is not None:
            yield AudioChunk(audio=audio, sample_rate=sample_rate, index=index, is_final=False)
            index += 1
    yield AudioChunk(audio=decoder.finalize(), sample_rate=sample_rate, index=index, is_final=True)
