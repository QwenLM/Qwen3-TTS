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
from typing import Any, List, Optional, Tuple, Union

import librosa
import numpy as np
import torch
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig
from qwen_tts.core.models.modeling_qwen3_tts import mel_spectrogram
from torch.utils.data import Dataset

AudioLike = Union[
    str,                     # wav path, URL, base64
    np.ndarray,              # waveform (requires sr)
    Tuple[np.ndarray, int],  # (waveform, sr)
]

MaybeList = Union[Any, List[Any]]


class TTSDataset(Dataset):
    def __init__(
        self,
        data_list,
        processor,
        config: Qwen3TTSConfig,
        lag_num: int = -1,
        language: Optional[str] = None,
        icl_mode: bool = False,
    ):
        self.data_list = data_list
        self.processor = processor
        self.lag_num = lag_num
        self.config = config
        self.language = language
        self.icl_mode = icl_mode

        raw_lang_map = getattr(self.config.talker_config, "codec_language_id", None) or {}
        self._codec_language_id = {str(k).lower(): v for k, v in raw_lang_map.items()}

    def __len__(self):
        return len(self.data_list)

    def _load_audio_to_np(self, x: str) -> Tuple[np.ndarray, int]:
        audio, sr = librosa.load(x, sr=None, mono=True)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=-1)

        return audio.astype(np.float32), int(sr)

    def _normalize_audio_inputs(self, audios: Union[AudioLike, List[AudioLike]]) -> List[Tuple[np.ndarray, int]]:
        """
        Normalize audio inputs into a list of (waveform, sr).

        Supported forms:
          - str: wav path / URL / base64 audio string
          - np.ndarray: waveform (NOT allowed alone here because sr is unknown)
          - (np.ndarray, sr): waveform + sampling rate
          - list of the above

        Args:
            audios:
                Audio input(s).

        Returns:
            List[Tuple[np.ndarray, int]]:
                List of (float32 waveform, original sr).

        Raises:
            ValueError: If a numpy waveform is provided without sr.
        """
        if isinstance(audios, list):
            items = audios
        else:
            items = [audios]

        out: List[Tuple[np.ndarray, int]] = []
        for a in items:
            if isinstance(a, str):
                out.append(self._load_audio_to_np(a))
            elif isinstance(a, tuple) and len(a) == 2 and isinstance(a[0], np.ndarray):
                out.append((a[0].astype(np.float32), int(a[1])))
            elif isinstance(a, np.ndarray):
                raise ValueError("For numpy waveform input, pass a tuple (audio, sr).")
            else:
                raise TypeError(f"Unsupported audio input type: {type(a)}")
        return out

    def _build_assistant_text(self, text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"

    def _build_ref_text(self, text: str) -> str:
        return f"<|im_start|>assistant\n{text}<|im_end|>\n"

    def _ensure_list(self, x: MaybeList) -> List[Any]:
        return x if isinstance(x, list) else [x]

    def _tokenize_texts(self, text) -> torch.Tensor:
        input = self.processor(text=text, return_tensors="pt", padding=True)
        input_id = input["input_ids"]
        input_id = input_id.unsqueeze(0) if input_id.dim() == 1 else input_id
        return input_id

    def _resolve_language_id(self, language: Optional[str]) -> Optional[int]:
        if language is None:
            return None
        lang_key = str(language).strip().lower()
        if lang_key in ("", "auto"):
            return None
        if lang_key not in self._codec_language_id:
            supported = sorted(["auto"] + [k for k in self._codec_language_id if "dialect" not in k])
            raise ValueError(
                f"Unsupported language {language!r}. Supported languages: {supported}"
            )
        return self._codec_language_id[lang_key]

    @torch.inference_mode()
    def extract_mels(self, audio, sr):
        assert sr == 24000, "Only support 24kHz audio"
        mels = mel_spectrogram(
            torch.from_numpy(audio).unsqueeze(0),
            n_fft=1024,
            num_mels=128,
            sampling_rate=24000,
            hop_size=256,
            win_size=1024,
            fmin=0,
            fmax=12000,
        ).transpose(1, 2)
        return mels

    def __getitem__(self, idx):
        item = self.data_list[idx]

        text = item["text"]
        audio_codes = torch.as_tensor(item["audio_codes"], dtype=torch.long)
        expected_code_groups = self.config.talker_config.num_code_groups
        if (
            audio_codes.ndim != 2
            or audio_codes.shape[0] == 0
            or audio_codes.shape[1] != expected_code_groups
        ):
            raise ValueError(
                f"Sample {idx}: 'audio_codes' must be a non-empty 2D (T, {expected_code_groups}) sequence, "
                f"got {tuple(audio_codes.shape)}."
            )

        effective_language = self.language if self.language is not None else item.get("language", "Auto")
        language_id = self._resolve_language_id(effective_language)
        ref_audio_path = item["ref_audio"]

        text = self._build_assistant_text(text)
        text_ids = self._tokenize_texts(text)

        ref_audio_list = self._ensure_list(ref_audio_path)
        normalized = self._normalize_audio_inputs(ref_audio_list)
        wav, sr = normalized[0]

        ref_mel = self.extract_mels(audio=wav, sr=sr)

        sample = {
            "text_ids": text_ids[:, :-5],  # (1, t)
            "audio_codes": audio_codes,    # (T, Q)
            "ref_mel": ref_mel,            # (1, T_mel, 128)
            "language_id": language_id,
        }

        if self.icl_mode:
            ref_text = item.get("ref_text")
            if ref_text is None or str(ref_text) == "":
                raise ValueError(f"Sample {idx}: 'ref_text' is required when icl_mode=True.")
            ref_audio_codes_raw = item.get("ref_audio_codes")
            if ref_audio_codes_raw is None:
                raise ValueError(f"Sample {idx}: 'ref_audio_codes' is required when icl_mode=True.")
            ref_audio_codes = torch.as_tensor(ref_audio_codes_raw, dtype=torch.long)
            if (
                ref_audio_codes.ndim != 2
                or ref_audio_codes.shape[0] == 0
                or ref_audio_codes.shape[1] != audio_codes.shape[1]
            ):
                raise ValueError(
                    f"Sample {idx}: 'ref_audio_codes' must have shape (T_ref, {audio_codes.shape[1]}), "
                    f"got {tuple(ref_audio_codes.shape)}."
                )
            ref_tok = self._tokenize_texts(self._build_ref_text(ref_text))
            sample["ref_text_ids"] = ref_tok[:, 3:-2]
            sample["ref_audio_codes"] = ref_audio_codes

        return sample

    def collate_fn(self, batch):
        assert self.lag_num == -1

        b = len(batch)
        num_code_groups = batch[0]["audio_codes"].shape[1]

        resolved_items = []
        seq_lengths = []
        for data in batch:
            language_id = data.get("language_id", None)
            if language_id is None and "language" in data:
                language_id = self._resolve_language_id(data["language"])
            elif language_id is None and self.language is not None:
                language_id = self._resolve_language_id(self.language)

            text_ids = data["text_ids"]
            audio_codecs = data["audio_codes"]
            ref_text_ids = data.get("ref_text_ids")
            ref_audio_codes = data.get("ref_audio_codes")
            use_icl = self.icl_mode or (ref_text_ids is not None and ref_audio_codes is not None)

            header_len = 5 if language_id is None else 6
            h_end = 3 + header_len  # 8 for Auto (nothink), 9 for explicit language (think + language_id)

            if use_icl:
                if ref_text_ids is None or ref_audio_codes is None:
                    raise ValueError("ICL batch items must include both 'ref_text_ids' and 'ref_audio_codes'.")
                body_text_ids = torch.cat([ref_text_ids[0], text_ids[0, 3:]], dim=0)
                ref_codec_len = ref_audio_codes.shape[0]
            else:
                body_text_ids = text_ids[0, 3:]
                ref_codec_len = 0

            body_text_len = body_text_ids.shape[0]
            codec_ids_len = audio_codecs.shape[0]
            # Layout: role(3) + header(5 or 6) + body_text + tts_eos(1) + codec_bos(1) + [ref_codes] + target_codes + codec_eos(1)
            seq_len = h_end + body_text_len + ref_codec_len + codec_ids_len + 3
            seq_lengths.append(seq_len)
            resolved_items.append(
                (data, language_id, h_end, body_text_ids, ref_audio_codes, ref_codec_len, seq_len)
            )

        max_length = max(seq_lengths)
        t = max_length

        input_ids = torch.zeros((b, t, 2), dtype=torch.long)
        codec_ids = torch.zeros((b, t, num_code_groups), dtype=torch.long)
        text_embedding_mask = torch.zeros((b, t), dtype=torch.bool)
        codec_embedding_mask = torch.zeros((b, t), dtype=torch.bool)
        codec_mask = torch.zeros((b, t), dtype=torch.bool)
        codec_input_mask = torch.zeros((b, t), dtype=torch.bool)
        attention_mask = torch.zeros((b, t), dtype=torch.long)
        codec_0_labels = torch.full((b, t), -100, dtype=torch.long)
        speaker_positions = torch.zeros((b,), dtype=torch.long)

        for i, (data, language_id, h_end, body_text_ids, ref_audio_codes, ref_codec_len, seq_len) in enumerate(
            resolved_items
        ):
            text_ids = data["text_ids"]
            audio_codecs = data["audio_codes"]
            audio_codec_0 = audio_codecs[:, 0]

            body_text_len = body_text_ids.shape[0]
            codec_ids_len = audio_codec_0.shape[0]
            spk_pos = h_end - 2  # 6 for Auto (5-slot header), 7 for explicit language (6-slot header)
            speaker_positions[i] = spk_pos

            tts_eos_pos = h_end + body_text_len
            codec_bos_pos = tts_eos_pos + 1
            ref_start = codec_bos_pos + 1
            ref_end = ref_start + ref_codec_len
            tgt_start = ref_end
            tgt_end = tgt_start + codec_ids_len
            codec_eos_pos = tgt_end

            # text channel
            input_ids[i, :3, 0] = text_ids[0, :3]
            input_ids[i, 3 : h_end - 1, 0] = self.config.tts_pad_token_id
            input_ids[i, h_end - 1, 0] = self.config.tts_bos_token_id
            input_ids[i, h_end:tts_eos_pos, 0] = body_text_ids
            input_ids[i, tts_eos_pos, 0] = self.config.tts_eos_token_id
            input_ids[i, codec_bos_pos:seq_len, 0] = self.config.tts_pad_token_id
            text_embedding_mask[i, :seq_len] = True

            # codec channel
            if language_id is None:
                codec_header = [
                    self.config.talker_config.codec_nothink_id,
                    self.config.talker_config.codec_think_bos_id,
                    self.config.talker_config.codec_think_eos_id,
                    0,  # placeholder for speaker embedding
                    self.config.talker_config.codec_pad_id,
                ]
            else:
                codec_header = [
                    self.config.talker_config.codec_think_id,
                    self.config.talker_config.codec_think_bos_id,
                    language_id,
                    self.config.talker_config.codec_think_eos_id,
                    0,  # placeholder for speaker embedding
                    self.config.talker_config.codec_pad_id,
                ]
            input_ids[i, 3:h_end, 1] = torch.tensor(codec_header, dtype=torch.long)
            input_ids[i, h_end:codec_bos_pos, 1] = self.config.talker_config.codec_pad_id
            input_ids[i, codec_bos_pos, 1] = self.config.talker_config.codec_bos_id

            if ref_codec_len > 0:
                input_ids[i, ref_start:ref_end, 1] = ref_audio_codes[:, 0]
                codec_ids[i, ref_start:ref_end, :] = ref_audio_codes
                codec_input_mask[i, ref_start:ref_end] = True

            input_ids[i, tgt_start:tgt_end, 1] = audio_codec_0
            input_ids[i, codec_eos_pos, 1] = self.config.talker_config.codec_eos_token_id

            codec_0_labels[i, tgt_start:tgt_end] = audio_codec_0
            codec_0_labels[i, codec_eos_pos] = self.config.talker_config.codec_eos_token_id

            codec_ids[i, tgt_start:tgt_end, :] = audio_codecs
            codec_input_mask[i, tgt_start:tgt_end] = True

            codec_embedding_mask[i, 3:seq_len] = True
            codec_embedding_mask[i, spk_pos] = False  # speaker embedding slot

            codec_mask[i, tgt_start:tgt_end] = True
            attention_mask[i, :seq_len] = 1

        ref_mels = [data["ref_mel"] for data in batch]
        if len({m.shape[1] for m in ref_mels}) == 1:
            ref_mels = torch.cat(ref_mels, dim=0)

        return {
            "input_ids": input_ids,
            "ref_mels": ref_mels,
            "attention_mask": attention_mask,
            "text_embedding_mask": text_embedding_mask.unsqueeze(-1),
            "codec_embedding_mask": codec_embedding_mask.unsqueeze(-1),
            "codec_0_labels": codec_0_labels,
            "codec_ids": codec_ids,
            "codec_mask": codec_mask,
            "codec_input_mask": codec_input_mask,
            "speaker_positions": speaker_positions,
        }
