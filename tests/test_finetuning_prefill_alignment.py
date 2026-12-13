# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
"""CPU unit, mathematical alignment, and end-to-end functional regression tests for 12Hz SFT.

Run with:
    python -m unittest discover -s tests -v

Requires zero pretrained weight downloads, zero network access, and zero GPU hardware.
"""
import json
import os
import shutil
import socket
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from safetensors.torch import load_file, save_file
from transformers import Qwen2Tokenizer

REPO_ROOT = Path(__file__).resolve().parents[1]
FINETUNING_DIR = REPO_ROOT / "finetuning"
for p in (str(REPO_ROOT), str(FINETUNING_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import prepare_data  # noqa: E402
import sft_12hz  # noqa: E402
from dataset import TTSDataset  # noqa: E402
from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSConfig  # noqa: E402
from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSForConditionalGeneration  # noqa: E402
from qwen_tts.core.models.processing_qwen3_tts import Qwen3TTSProcessor  # noqa: E402
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel  # noqa: E402


IM_START_ID = 20
IM_END_ID = 21
TTS_PAD_ID = 22
TTS_BOS_ID = 23
TTS_EOS_ID = 24
TEXT_VOCAB_SIZE = 64


def _build_tiny_processor(save_dir: Path) -> Qwen3TTSProcessor:
    """Create and save a minimal local Qwen2Tokenizer + Qwen3TTSProcessor with zero network calls."""
    vocab = {
        "<unk>": 0,
        "Ċ": 1,
        "Ġ": 2,
        "assistant": 3,
        "user": 4,
        "hello": 5,
        "Ġworld": 6,
        "ola": 7,
        "Ġmundo": 8,
        "nihao": 9,
        "ref": 10,
        "Ġsample": 11,
        "sample": 25,
        "Ġone": 12,
        "one": 26,
        "Ġtwo": 13,
        "two": 27,
        "Ġthree": 14,
        "three": 28,
        "warm": 15,
        "Ġvoice": 16,
        "a": 17,
        "b": 18,
        "c": 19,
        "<|im_start|>": IM_START_ID,
        "<|im_end|>": IM_END_ID,
        "<|tts_pad|>": TTS_PAD_ID,
        "<|tts_bos|>": TTS_BOS_ID,
        "<|tts_eos|>": TTS_EOS_ID,
    }
    for idx in range(len(vocab), TEXT_VOCAB_SIZE):
        vocab[f"tok_{idx}"] = idx

    tok_dir = save_dir / "_tok_init"
    tok_dir.mkdir(parents=True, exist_ok=True)
    vocab_file = tok_dir / "vocab.json"
    merges_file = tok_dir / "merges.txt"
    vocab_file.write_text(json.dumps(vocab), encoding="utf-8")
    merges_file.write_text("#version: 0.2\n", encoding="utf-8")

    tokenizer = Qwen2Tokenizer(
        vocab_file=str(vocab_file),
        merges_file=str(merges_file),
        unk_token="<unk>",
        pad_token="<|tts_pad|>",
        additional_special_tokens=[
            "<|im_start|>",
            "<|im_end|>",
            "<|tts_pad|>",
            "<|tts_bos|>",
            "<|tts_eos|>",
        ],
    )
    processor = Qwen3TTSProcessor(tokenizer=tokenizer)
    processor.save_pretrained(save_dir)
    return processor


def _make_tiny_config(
    text_hidden_size: int = 48,
    hidden_size: int = 32,
    tts_model_type: str = "base",
    spk_id: dict = None,
    spk_is_dialect: dict = None,
) -> Qwen3TTSConfig:
    cfg = Qwen3TTSConfig(
        tts_model_type=tts_model_type,
        tts_model_size="0b6" if text_hidden_size != hidden_size else "1b7",
        tokenizer_type="qwen3_tts_tokenizer_12hz",
        im_start_token_id=IM_START_ID,
        im_end_token_id=IM_END_ID,
        tts_pad_token_id=TTS_PAD_ID,
        tts_bos_token_id=TTS_BOS_ID,
        tts_eos_token_id=TTS_EOS_ID,
        talker_config={
            "pad_token_id": None,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": hidden_size // 4,
            "text_hidden_size": text_hidden_size,
            "text_vocab_size": TEXT_VOCAB_SIZE,
            "vocab_size": 3100,
            "num_code_groups": 16,
            "codec_eos_token_id": 2150,
            "codec_think_id": 2154,
            "codec_nothink_id": 2155,
            "codec_think_bos_id": 2156,
            "codec_think_eos_id": 2157,
            "codec_pad_id": 2148,
            "codec_bos_id": 2149,
            "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2], "interleaved": False},
            "spk_id": spk_id if spk_id is not None else {},
            "spk_is_dialect": spk_is_dialect if spk_is_dialect is not None else {},
            "codec_language_id": {
                "english": 2050,
                "chinese": 2055,
                "german": 2053,
                "portuguese": 2071,
                "sichuan_dialect": 2062,
            },
            "code_predictor_config": {
                "pad_token_id": None,
                "vocab_size": 128,
                "hidden_size": hidden_size,
                "intermediate_size": hidden_size * 2,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": hidden_size // 4,
                "num_code_groups": 16,
            },
        },
        speaker_encoder_config={
            "mel_dim": 128,
            "enc_dim": hidden_size,
            "enc_channels": [16, 16, 16, 16, 48],
            "enc_kernel_sizes": [5, 3, 3, 3, 1],
            "enc_dilations": [1, 2, 3, 4, 1],
            "enc_attention_channels": 8,
            "enc_res2net_scale": 4,
            "enc_se_channels": 8,
            "sample_rate": 24000,
        },
    )
    cfg._attn_implementation = "eager"
    cfg.talker_config._attn_implementation = "eager"
    cfg.talker_config.code_predictor_config._attn_implementation = "eager"
    return cfg


class FakeSpeechTokenizer:
    """Deterministic lightweight speech tokenizer for CPU E2E tests."""

    def __init__(self):
        self.device = torch.device("cpu")

    def encode(self, audios, sr=None, return_dict=True):
        items = audios if isinstance(audios, list) else [audios]
        codes = []
        for idx, item in enumerate(items):
            if isinstance(item, str) and os.path.exists(item):
                wav, _ = sf.read(item, dtype="float32")
                n_frames = max(3, min(8, len(wav) // 4800))
            elif isinstance(item, np.ndarray):
                n_frames = max(3, min(8, len(item) // 4800))
            else:
                n_frames = 4 + (idx % 3)
            c = torch.arange(n_frames * 16, dtype=torch.long).reshape(n_frames, 16) % 64 + 1
            codes.append(c)
        return SimpleNamespace(audio_codes=codes)

    def decode(self, encoded):
        items = encoded if isinstance(encoded, list) else [encoded]
        wavs = []
        for item in items:
            c = torch.as_tensor(item["audio_codes"])
            n_samples = max(1920, int(c.shape[0]) * 1920)
            wavs.append(np.linspace(-0.1, 0.1, n_samples, dtype=np.float32))
        return wavs, 24000


def _write_local_model_fixture(
    model_dir: Path,
    text_hidden_size: int = 48,
    hidden_size: int = 32,
    tts_model_type: str = "base",
    spk_id: dict = None,
    spk_is_dialect: dict = None,
):
    model_dir.mkdir(parents=True, exist_ok=True)
    processor = _build_tiny_processor(model_dir)
    cfg = _make_tiny_config(
        text_hidden_size=text_hidden_size,
        hidden_size=hidden_size,
        tts_model_type=tts_model_type,
        spk_id=spk_id,
        spk_is_dialect=spk_is_dialect,
    )
    torch.manual_seed(123)
    model = Qwen3TTSForConditionalGeneration(cfg).eval()
    cfg.save_pretrained(model_dir)
    cfg_json_path = model_dir / "config.json"
    cfg_dict = json.loads(cfg_json_path.read_text(encoding="utf-8"))
    if isinstance(cfg_dict.get("speaker_encoder_config"), dict):
        cfg_dict["speaker_encoder_config"].pop("model_type", None)
    cfg_json_path.write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")

    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    save_file(state_dict, str(model_dir / "model.safetensors"))

    gen_cfg = {
        "do_sample": False,
        "top_k": 10,
        "top_p": 1.0,
        "temperature": 1.0,
        "repetition_penalty": 1.0,
        "subtalker_dosample": False,
        "subtalker_top_k": 10,
        "subtalker_top_p": 1.0,
        "subtalker_temperature": 1.0,
        "max_new_tokens": 6,
    }
    (model_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2), encoding="utf-8")

    st_dir = model_dir / "speech_tokenizer"
    st_dir.mkdir(parents=True, exist_ok=True)
    (st_dir / "config.json").write_text(json.dumps({"model_type": "qwen3_tts_tokenizer_12hz"}), encoding="utf-8")
    return model, processor, cfg


def _capture_generate_prefill(
    model: Qwen3TTSForConditionalGeneration,
    processor: Qwen3TTSProcessor,
    text: str,
    language: str,
    spk_emb: torch.Tensor,
    icl_mode: bool = False,
    ref_text: str = None,
    ref_code: torch.Tensor = None,
    speaker: str = None,
) -> torch.Tensor:
    captured = {}
    orig_talker_gen = model.talker.generate

    def _spy(**kwargs):
        captured["inputs_embeds"] = kwargs["inputs_embeds"].detach().clone()
        captured["attention_mask"] = kwargs["attention_mask"].detach().clone()
        raise RuntimeError("_PREFILL_CAPTURED_")

    model.talker.generate = _spy
    try:
        assistant_text = f"<|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n"
        full_ids = processor(text=assistant_text, return_tensors="pt", padding=True)["input_ids"]
        if full_ids.dim() == 1:
            full_ids = full_ids.unsqueeze(0)

        ref_ids = None
        vcp = None
        speakers = None
        if speaker is not None:
            speakers = [speaker]
        else:
            vcp = {
                "ref_code": [ref_code if icl_mode else None],
                "ref_spk_embedding": [spk_emb],
                "x_vector_only_mode": [not icl_mode],
                "icl_mode": [icl_mode],
            }
            if icl_mode:
                ref_formatted = f"<|im_start|>assistant\n{ref_text}<|im_end|>\n"
                r_ids = processor(text=ref_formatted, return_tensors="pt", padding=True)["input_ids"]
                if r_ids.dim() == 1:
                    r_ids = r_ids.unsqueeze(0)
                ref_ids = [r_ids]

        try:
            model.generate(
                input_ids=[full_ids],
                ref_ids=ref_ids,
                voice_clone_prompt=vcp,
                languages=[language],
                speakers=speakers,
                non_streaming_mode=True,
            )
        except RuntimeError as exc:
            if "_PREFILL_CAPTURED_" not in str(exc):
                raise
    finally:
        model.talker.generate = orig_talker_gen

    return captured["inputs_embeds"]


def _build_sft_input_embeddings(model: Qwen3TTSForConditionalGeneration, batch: dict):
    device = next(model.talker.parameters()).device
    dtype = next(model.talker.parameters()).dtype
    spk_emb = sft_12hz.extract_speaker_embeddings(model.speaker_encoder, batch["ref_mels"], device, dtype)

    input_text_ids = batch["input_ids"][:, :, 0].to(device)
    input_codec_ids = batch["input_ids"][:, :, 1].to(device)
    text_mask = batch["text_embedding_mask"].to(device)
    codec_mask_emb = batch["codec_embedding_mask"].to(device)
    codec_input_mask = batch.get("codec_input_mask", batch["codec_mask"]).to(device)
    spk_pos = batch["speaker_positions"].to(device)

    in_text = model.talker.text_projection(model.talker.model.text_embedding(input_text_ids)) * text_mask
    in_codec = model.talker.model.codec_embedding(input_codec_ids) * codec_mask_emb
    b_idx = torch.arange(in_codec.size(0), device=device)
    in_codec[b_idx, spk_pos, :] = spk_emb.to(in_codec.dtype)
    embeds = in_text + in_codec

    for i in range(1, model.talker.config.num_code_groups):
        c_i = model.talker.code_predictor.get_input_embeddings()[i - 1](batch["codec_ids"][:, :, i].to(device))
        embeds = embeds + c_i * codec_input_mask.unsqueeze(-1)
    return embeds, spk_emb


def _ddp_worker_entry(rank: int, world_size: int, port: int, proc_dir: str, out_file: str):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    dist.init_process_group(backend="gloo", rank=rank, world_size=world_size)
    try:
        # Use 1.7B-style unequal talker vs code_predictor widths (48 vs 32) to exercise small_to_mtp_projection too.
        cfg = _make_tiny_config(text_hidden_size=48, hidden_size=48)
        cfg.talker_config.head_dim = 12
        cfg.talker_config.rope_scaling = {"rope_type": "default", "mrope_section": [2, 2, 2], "interleaved": False}
        cfg.talker_config.code_predictor_config.hidden_size = 32
        cfg.talker_config.code_predictor_config.intermediate_size = 64
        cfg.talker_config.code_predictor_config.head_dim = 8

        torch.manual_seed(99)
        base_model = Qwen3TTSForConditionalGeneration(cfg)
        base_model.speaker_encoder.requires_grad_(False)
        base_model.speaker_encoder.eval()
        init_head = base_model.talker.codec_head.weight.detach().clone()

        wrapper = sft_12hz._SFTForwardWrapper(base_model)
        ddp_model = DDP(wrapper, find_unused_parameters=False)
        optimizer = torch.optim.AdamW([p for p in ddp_model.parameters() if p.requires_grad], lr=1e-2)

        processor = Qwen3TTSProcessor.from_pretrained(proc_dir)
        wav = (0.2 * np.sin(np.linspace(0, 40 * (rank + 1), 24000, dtype=np.float32)), 24000)
        codes = ((torch.arange(5 * 16, dtype=torch.long).reshape(5, 16) + rank * 13) % 64 + 1).tolist()
        text = "hello world" if rank == 0 else "ola mundo two"
        ds = TTSDataset(
            [{"audio": wav, "text": text, "audio_codes": codes, "ref_audio": wav}],
            processor,
            cfg,
            language="English",
        )
        batch = ds.collate_fn([ds[0]])

        ddp_model.train()
        ddp_model.module.tts_model.speaker_encoder.eval()
        loss, _, _, _ = ddp_model(batch)
        loss.backward()
        optimizer.step()

        local_sd = {k: v.detach().cpu() for k, v in ddp_model.module.tts_model.state_dict().items()}
        gathered = [None for _ in range(world_size)]
        dist.all_gather_object(gathered, local_sd)
        if rank == 0:
            step_delta = float((local_sd["talker.codec_head.weight"] - init_head).abs().max().item())
            torch.save({"rank0": gathered[0], "rank1": gathered[1], "step_delta": step_delta}, out_file)
    finally:
        dist.destroy_process_group()


class FinetuningPrefillAndLossAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)
        self.processor = _build_tiny_processor(self.root / "proc")
        t1 = np.linspace(0, 1.4, int(24000 * 1.4), dtype=np.float32)
        t2 = np.linspace(0, 2.3, int(24000 * 2.3), dtype=np.float32)
        self.wav_short = (0.2 * np.sin(2 * np.pi * 220 * t1).astype(np.float32), 24000)
        self.wav_long = (0.2 * np.cos(2 * np.pi * 180 * t2).astype(np.float32), 24000)
        self.target_codes_a = (torch.arange(5 * 16, dtype=torch.long).reshape(5, 16) % 64 + 1).tolist()
        self.target_codes_b = (torch.arange(7 * 16, dtype=torch.long).reshape(7, 16) % 64 + 3).tolist()
        self.ref_codes_a = (torch.arange(4 * 16, dtype=torch.long).reshape(4, 16) % 64 + 5).tolist()
        self.ref_codes_b = (torch.arange(6 * 16, dtype=torch.long).reshape(6, 16) % 64 + 9).tolist()

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_prefill_exact_parity_auto_and_explicit_languages_06b_and_17b(self):
        for text_dim, hidden_dim in [(48, 32), (32, 32)]:  # 0.6B unequal width & 1.7B equal width
            cfg = _make_tiny_config(text_hidden_size=text_dim, hidden_size=hidden_dim)
            torch.manual_seed(7)
            model = Qwen3TTSForConditionalGeneration(cfg).eval()

            for lang in ["Auto", "English", "Portuguese", "German", "Chinese"]:
                ds = TTSDataset(
                    [
                        {
                            "audio": self.wav_short,
                            "text": "ola mundo",
                            "audio_codes": self.target_codes_a,
                            "language": lang,
                            "ref_audio": self.wav_short,
                        }
                    ],
                    self.processor,
                    cfg,
                )
                batch = ds.collate_fn([ds[0]])
                embeds, spk_emb = _build_sft_input_embeddings(model, batch)
                first_target_frame = int(batch["codec_mask"][0].nonzero()[0].item())
                sft_prefill = embeds[:, :first_target_frame, :]

                gen_prefill = _capture_generate_prefill(
                    model=model,
                    processor=self.processor,
                    text="ola mundo",
                    language=lang,
                    spk_emb=spk_emb[0],
                    icl_mode=False,
                )
                self.assertEqual(sft_prefill.shape, gen_prefill.shape)
                max_diff = float((sft_prefill - gen_prefill).abs().max().item())
                self.assertLessEqual(max_diff, 1e-6, f"Prefill mismatch for ({text_dim}->{hidden_dim}, lang={lang})")
                bf16_diff = float((sft_prefill.bfloat16() - gen_prefill.bfloat16()).abs().max().item())
                self.assertEqual(bf16_diff, 0.0)

    def test_prefill_exact_parity_dialect_custom_voice_routing(self):
        cfg = _make_tiny_config(
            text_hidden_size=48,
            hidden_size=32,
            spk_id={"dialect_spk": 3000},
            spk_is_dialect={"dialect_spk": "sichuan_dialect"},
        )
        torch.manual_seed(11)
        model = Qwen3TTSForConditionalGeneration(cfg).eval()
        ds = TTSDataset(
            [
                {
                    "audio": self.wav_short,
                    "text": "nihao world",
                    "audio_codes": self.target_codes_a,
                    "ref_audio": self.wav_short,
                }
            ],
            self.processor,
            cfg,
            language="sichuan_dialect",
        )
        batch = ds.collate_fn([ds[0]])
        embeds, spk_emb = _build_sft_input_embeddings(model, batch)
        with torch.no_grad():
            model.talker.model.codec_embedding.weight[3000].copy_(spk_emb[0])

        first_target_frame = int(batch["codec_mask"][0].nonzero()[0].item())
        sft_prefill = embeds[:, :first_target_frame, :]
        gen_prefill = _capture_generate_prefill(
            model=model,
            processor=self.processor,
            text="nihao world",
            language="Chinese",
            spk_emb=spk_emb[0],
            speaker="dialect_spk",
        )
        self.assertEqual(sft_prefill.shape, gen_prefill.shape)
        self.assertLessEqual(float((sft_prefill - gen_prefill).abs().max().item()), 1e-6)
        self.assertEqual(float((sft_prefill.bfloat16() - gen_prefill.bfloat16()).abs().max().item()), 0.0)

    def test_prefill_exact_parity_icl_mode_06b_and_17b(self):
        for text_dim, hidden_dim in [(48, 32), (32, 32)]:
            cfg = _make_tiny_config(text_hidden_size=text_dim, hidden_size=hidden_dim)
            torch.manual_seed(19)
            model = Qwen3TTSForConditionalGeneration(cfg).eval()

            for lang in ["Auto", "Portuguese", "English"]:
                ds = TTSDataset(
                    [
                        {
                            "audio": self.wav_short,
                            "text": "hello world",
                            "audio_codes": self.target_codes_a,
                            "ref_audio": self.wav_short,
                            "ref_text": "ref sample one",
                            "ref_audio_codes": self.ref_codes_a,
                        }
                    ],
                    self.processor,
                    cfg,
                    language=lang,
                    icl_mode=True,
                )
                batch = ds.collate_fn([ds[0]])
                embeds, spk_emb = _build_sft_input_embeddings(model, batch)

                first_target_frame = int(batch["codec_mask"][0].nonzero()[0].item())
                sft_prefill = embeds[:, :first_target_frame, :]
                gen_prefill = _capture_generate_prefill(
                    model=model,
                    processor=self.processor,
                    text="hello world",
                    language=lang,
                    spk_emb=spk_emb[0],
                    icl_mode=True,
                    ref_text="ref sample one",
                    ref_code=torch.tensor(self.ref_codes_a, dtype=torch.long),
                )
                self.assertEqual(sft_prefill.shape, gen_prefill.shape)
                max_diff = float((sft_prefill - gen_prefill).abs().max().item())
                self.assertLessEqual(max_diff, 1e-6, f"ICL prefill mismatch for ({text_dim}->{hidden_dim}, lang={lang})")
                self.assertEqual(float((sft_prefill.bfloat16() - gen_prefill.bfloat16()).abs().max().item()), 0.0)

                # Reference prompt frames must be -100 in labels & False in codec_mask, but True in codec_input_mask.
                self.assertTrue((batch["codec_0_labels"][0, :first_target_frame] == -100).all())
                expected_targets = torch.tensor(
                    [row[0] for row in self.target_codes_a] + [cfg.talker_config.codec_eos_token_id],
                    dtype=torch.long,
                )
                torch.testing.assert_close(batch["codec_0_labels"][0, first_target_frame:], expected_targets)

    def test_mixed_auto_and_explicit_language_batch_alignment(self):
        cfg = _make_tiny_config(text_hidden_size=48, hidden_size=32)
        torch.manual_seed(23)
        model = Qwen3TTSForConditionalGeneration(cfg).eval()
        ds = TTSDataset(
            [
                {
                    "audio": self.wav_short,
                    "text": "hello",
                    "audio_codes": self.target_codes_a,
                    "language": "Auto",
                    "ref_audio": self.wav_short,
                },
                {
                    "audio": self.wav_long,
                    "text": "ola mundo three",
                    "audio_codes": self.target_codes_b,
                    "language": "Portuguese",
                    "ref_audio": self.wav_long,
                },
            ],
            self.processor,
            cfg,
        )
        batch = ds.collate_fn([ds[0], ds[1]])
        self.assertEqual(batch["speaker_positions"].tolist(), [6, 7])
        embeds, spk_emb = _build_sft_input_embeddings(model, batch)

        for row_idx, (txt, lang) in enumerate([("hello", "Auto"), ("ola mundo three", "Portuguese")]):
            first_frame = int(batch["codec_mask"][row_idx].nonzero()[0].item())
            gen_prefill = _capture_generate_prefill(
                model=model,
                processor=self.processor,
                text=txt,
                language=lang,
                spk_emb=spk_emb[row_idx],
                icl_mode=False,
            )
            max_diff = float((embeds[row_idx : row_idx + 1, :first_frame, :] - gen_prefill).abs().max().item())
            self.assertLessEqual(max_diff, 1e-6)
            bf16_diff = float(
                (embeds[row_idx : row_idx + 1, :first_frame, :].bfloat16() - gen_prefill.bfloat16()).abs().max().item()
            )
            self.assertEqual(bf16_diff, 0.0)

    def test_talker_and_sub_talker_loss_causality_and_codebook_gradients(self):
        cfg = _make_tiny_config(text_hidden_size=48, hidden_size=32)
        torch.manual_seed(31)
        model = Qwen3TTSForConditionalGeneration(cfg).eval()
        ds = TTSDataset(
            [
                {
                    "audio": self.wav_short,
                    "text": "hello",
                    "audio_codes": self.target_codes_a,
                    "language": "English",
                    "ref_audio": self.wav_short,
                },
                {
                    "audio": self.wav_long,
                    "text": "hello world two",
                    "audio_codes": self.target_codes_b,
                    "language": "English",
                    "ref_audio": self.wav_long,
                },
            ],
            self.processor,
            cfg,
        )
        batch = ds.collate_fn([ds[0], ds[1]])

        # Verify every sample's codec_eos_token_id (including longest sequence at max_length - 1) is supervised.
        eos_id = cfg.talker_config.codec_eos_token_id
        self.assertEqual(int((batch["codec_0_labels"][:, 1:] == eos_id).sum().item()), 2)

        loss, talker_loss, sub_talker_loss, _ = sft_12hz.compute_sft_step(model, batch)
        self.assertTrue(torch.isfinite(loss))

        # Verify exact single-shift Talker CE and unshifted 15-codebook Sub-Talker CE.
        embeds, _ = _build_sft_input_embeddings(model, batch)
        out = model.talker(
            inputs_embeds=embeds,
            attention_mask=batch["attention_mask"],
            labels=batch["codec_0_labels"],
            output_hidden_states=True,
            use_cache=False,
        )
        expected_talker_ce = F.cross_entropy(
            out.logits[:, :-1, :].reshape(-1, cfg.talker_config.vocab_size),
            batch["codec_0_labels"][:, 1:].reshape(-1),
            ignore_index=-100,
        )
        torch.testing.assert_close(talker_loss, expected_talker_ce)

        hs = out.hidden_states[0][-1]
        cond_hs = hs[:, :-1][batch["codec_mask"][:, 1:]]
        target_codes = batch["codec_ids"][batch["codec_mask"]]
        st_logits, st_loss = model.talker.forward_sub_talker_finetune(target_codes, cond_hs)
        expected_st_ce = F.cross_entropy(
            st_logits.reshape(-1, cfg.talker_config.code_predictor_config.vocab_size),
            target_codes[:, 1:].reshape(-1),
        )
        torch.testing.assert_close(st_loss, expected_st_ce)

        # Verify zero own-frame residual leakage into cond_hs.
        first_pos = int(batch["codec_mask"][0].nonzero()[0].item())
        perturbed = dict(batch)
        perturbed["codec_ids"] = batch["codec_ids"].clone()
        perturbed["codec_ids"][0, first_pos, 1:] = (perturbed["codec_ids"][0, first_pos, 1:] + 7) % 64
        embeds_p, _ = _build_sft_input_embeddings(model, perturbed)
        out_p = model.talker(
            inputs_embeds=embeds_p,
            attention_mask=perturbed["attention_mask"],
            output_hidden_states=True,
            use_cache=False,
        )
        cond_hs_p = out_p.hidden_states[0][-1][:, :-1][perturbed["codec_mask"][:, 1:]]
        self.assertEqual(float((cond_hs[0] - cond_hs_p[0]).abs().max().item()), 0.0)
        self.assertGreater(float((cond_hs[1] - cond_hs_p[1]).abs().max().item()), 0.0)

        # Verify all 15 residual heads (including codebook-15 head lm_head[14]) receive non-zero gradients.
        model.zero_grad()
        loss.backward()
        self.assertGreater(float(model.talker.text_projection.linear_fc1.weight.grad.abs().sum().item()), 0.0)
        for head_idx, head in enumerate(model.talker.code_predictor.lm_head):
            self.assertIsNotNone(head.weight.grad, f"lm_head[{head_idx}] received None grad")
            self.assertGreater(
                float(head.weight.grad.abs().sum().item()),
                0.0,
                f"lm_head[{head_idx}] received zero grad",
            )

    def test_variable_length_ref_mels_exact_parity_and_speaker_encoder_freeze(self):
        cfg = _make_tiny_config(text_hidden_size=48, hidden_size=32)
        torch.manual_seed(37)
        model = Qwen3TTSForConditionalGeneration(cfg).eval()
        ds = TTSDataset(
            [
                {"audio": self.wav_short, "text": "one", "audio_codes": self.target_codes_a, "ref_audio": self.wav_short},
                {"audio": self.wav_long, "text": "two", "audio_codes": self.target_codes_b, "ref_audio": self.wav_long},
                {"audio": self.wav_short, "text": "three", "audio_codes": self.target_codes_a, "ref_audio": self.wav_short},
            ],
            self.processor,
            cfg,
        )
        batch = ds.collate_fn([ds[0], ds[1], ds[2]])
        self.assertIsInstance(batch["ref_mels"], list)

        # Attach a BatchNorm1d probe inside speaker_encoder to verify .eval() invariance under model.train().
        probe_bn = torch.nn.BatchNorm1d(16)
        model.speaker_encoder.add_module("_probe_bn", probe_bn)
        model.speaker_encoder.requires_grad_(False)
        model.train()
        model.speaker_encoder.eval()
        bn_mean_before = probe_bn.running_mean.detach().clone()
        spk_weight_before = model.speaker_encoder.fc.weight.detach().clone()

        embs = sft_12hz.extract_speaker_embeddings(
            model.speaker_encoder, batch["ref_mels"], device=torch.device("cpu"), dtype=torch.float32
        )
        self.assertFalse(embs.requires_grad)
        self.assertFalse(model.speaker_encoder.training)
        self.assertEqual(float((probe_bn.running_mean - bn_mean_before).abs().max().item()), 0.0)
        self.assertEqual(float((model.speaker_encoder.fc.weight - spk_weight_before).abs().max().item()), 0.0)

        single_short = model.extract_speaker_embedding(audio=self.wav_short[0], sr=24000)
        single_long = model.extract_speaker_embedding(audio=self.wav_long[0], sr=24000)
        self.assertEqual(float((embs[0] - single_short).abs().max().item()), 0.0)
        self.assertEqual(float((embs[1] - single_long).abs().max().item()), 0.0)
        self.assertEqual(float((embs[2] - single_short).abs().max().item()), 0.0)

        # Norm-preserved mean preserves average L2 norm instead of shrinking it.
        spk_sum = embs.float().sum(dim=0)
        spk_norm_sum = torch.linalg.vector_norm(embs.float(), dim=-1).sum()
        mean_emb = sft_12hz.compute_norm_preserved_mean_embedding(spk_sum, spk_norm_sum, embs.size(0))
        expected_norm = float(torch.linalg.vector_norm(embs.float(), dim=-1).mean().item())
        actual_norm = float(torch.linalg.vector_norm(mean_emb).item())
        self.assertAlmostEqual(actual_norm, expected_norm, places=6)

    def test_invalid_language_raises_clear_error(self):
        cfg = _make_tiny_config()
        ds = TTSDataset(
            [{"audio": self.wav_short, "text": "hello", "audio_codes": self.target_codes_a, "ref_audio": self.wav_short}],
            self.processor,
            cfg,
            language="UnsupportedLangXYZ",
        )
        with self.assertRaises(ValueError):
            _ = ds[0]

        bad_codes = [row[:8] for row in self.target_codes_a]
        ds_bad_q = TTSDataset(
            [{"audio": self.wav_short, "text": "hello", "audio_codes": bad_codes, "ref_audio": self.wav_short}],
            self.processor,
            cfg,
        )
        with self.assertRaises(ValueError):
            _ = ds_bad_q[0]

    def test_mixed_fp32_speaker_encoder_with_bf16_talker(self):
        cfg = _make_tiny_config(text_hidden_size=48, hidden_size=32)
        torch.manual_seed(53)
        model = Qwen3TTSForConditionalGeneration(cfg)
        model.talker.to(dtype=torch.bfloat16)
        model.speaker_encoder.to(dtype=torch.float32)
        model.speaker_encoder.requires_grad_(False)
        model.speaker_encoder.eval()

        ds = TTSDataset(
            [{"audio": self.wav_short, "text": "hello", "audio_codes": self.target_codes_a, "ref_audio": self.wav_short}],
            self.processor,
            cfg,
            language="English",
        )
        batch = ds.collate_fn([ds[0]])
        loss, _, _, spk_emb = sft_12hz.compute_sft_step(model, batch)
        self.assertEqual(spk_emb.dtype, torch.bfloat16)
        self.assertTrue(torch.isfinite(loss))

    def test_real_06b_2048_1024_and_17b_2048_2048_widths_forward_backward(self):
        """Verify literal 0.6B (2048->1024) and 1.7B (2048->2048) hidden dimensions through SFT forward+backward."""
        for text_dim, hidden_dim in [(2048, 1024), (2048, 2048)]:
            cfg = _make_tiny_config(text_hidden_size=text_dim, hidden_size=hidden_dim)
            cfg.talker_config.num_hidden_layers = 1
            cfg.talker_config.num_attention_heads = 8
            cfg.talker_config.num_key_value_heads = 4
            cfg.talker_config.head_dim = hidden_dim // 8
            cfg.talker_config.rope_scaling = {
                "rope_type": "default",
                "mrope_section": [16, 24, 24] if hidden_dim == 1024 else [32, 48, 48],
                "interleaved": False,
            }
            cfg.talker_config.code_predictor_config.num_hidden_layers = 1
            cfg.talker_config.code_predictor_config.hidden_size = 1024
            cfg.talker_config.code_predictor_config.intermediate_size = 2048
            cfg.talker_config.code_predictor_config.num_attention_heads = 8
            cfg.talker_config.code_predictor_config.num_key_value_heads = 4
            cfg.talker_config.code_predictor_config.head_dim = 128

            torch.manual_seed(41)
            model = Qwen3TTSForConditionalGeneration(cfg).to(dtype=torch.bfloat16)
            model.speaker_encoder.requires_grad_(False)
            model.train()
            model.speaker_encoder.eval()

            ds = TTSDataset(
                [
                    {
                        "audio": self.wav_short,
                        "text": "ola mundo",
                        "audio_codes": self.target_codes_a,
                        "ref_audio": self.wav_short,
                        "ref_text": "ref one",
                        "ref_audio_codes": self.ref_codes_a,
                    },
                    {
                        "audio": self.wav_long,
                        "text": "hello world two",
                        "audio_codes": self.target_codes_b,
                        "ref_audio": self.wav_long,
                        "ref_text": "ref sample two",
                        "ref_audio_codes": self.ref_codes_b,
                    },
                ],
                self.processor,
                cfg,
                language="Portuguese",
                icl_mode=True,
            )
            batch = ds.collate_fn([ds[0], ds[1]])
            loss, _, _, spk_emb = sft_12hz.compute_sft_step(model, batch)
            self.assertEqual(spk_emb.shape, (2, hidden_dim))
            self.assertTrue(torch.isfinite(loss))

            # Verify prefill parity on literal 2048->1024 and 2048->2048 widths (within 1 bf16 ULP across 16-codebook sum, and <=1e-6 in fp32).
            model.eval()
            embeds, spk_eval = _build_sft_input_embeddings(model, batch)
            first_frame = int(batch["codec_mask"][0].nonzero()[0].item())
            gen_prefill = _capture_generate_prefill(
                model=model,
                processor=self.processor,
                text="ola mundo",
                language="Portuguese",
                spk_emb=spk_eval[0],
                icl_mode=True,
                ref_text="ref one",
                ref_code=torch.tensor(self.ref_codes_a, dtype=torch.long),
            )
            self.assertLessEqual(float((embeds[0:1, :first_frame, :] - gen_prefill).abs().max().item()), 4e-3)

            model_fp32 = model.float()
            embeds_fp32, spk_fp32 = _build_sft_input_embeddings(model_fp32, batch)
            gen_prefill_fp32 = _capture_generate_prefill(
                model=model_fp32,
                processor=self.processor,
                text="ola mundo",
                language="Portuguese",
                spk_emb=spk_fp32[0],
                icl_mode=True,
                ref_text="ref one",
                ref_code=torch.tensor(self.ref_codes_a, dtype=torch.long),
            )
            self.assertLessEqual(float((embeds_fp32[0:1, :first_frame, :] - gen_prefill_fp32).abs().max().item()), 1e-6)

            model.train()
            model.speaker_encoder.eval()
            loss.backward()
            self.assertIsNone(model.speaker_encoder.fc.weight.grad)
            self.assertGreater(float(model.talker.text_projection.linear_fc1.weight.grad.float().abs().sum()), 0.0)
            self.assertGreater(float(model.talker.code_predictor.lm_head[14].weight.grad.float().abs().sum()), 0.0)


class EndToEndTrainingAndInferenceRegressionTests(unittest.TestCase):
    """End-to-end tests covering prepare_data -> sft_12hz.train() -> checkpoint reload -> inference APIs."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.root = Path(self.tmpdir.name)

        self.wav1_path = self.root / "utt1.wav"
        self.wav2_path = self.root / "utt2.wav"
        self.ref1_path = self.root / "ref1.wav"
        self.ref2_path = self.root / "ref2.wav"
        sr = 24000
        sf.write(self.wav1_path, 0.15 * np.sin(np.linspace(0, 80, int(sr * 1.1), dtype=np.float32)), sr)
        sf.write(self.wav2_path, 0.15 * np.cos(np.linspace(0, 90, int(sr * 1.5), dtype=np.float32)), sr)
        sf.write(self.ref1_path, 0.15 * np.sin(np.linspace(0, 60, int(sr * 1.2), dtype=np.float32)), sr)
        sf.write(self.ref2_path, 0.15 * np.cos(np.linspace(0, 70, int(sr * 1.9), dtype=np.float32)), sr)

    def tearDown(self):
        self.tmpdir.cleanup()

    def _run_sft_cli(self, argv_extra):
        with mock.patch(
            "qwen_tts.core.models.modeling_qwen3_tts.Qwen3TTSTokenizer.from_pretrained",
            return_value=FakeSpeechTokenizer(),
        ), mock.patch.object(sys, "argv", ["sft_12hz.py", *argv_extra]):
            sft_12hz.train()

    def _load_tts(self, model_dir: Path) -> Qwen3TTSModel:
        with mock.patch(
            "qwen_tts.core.models.modeling_qwen3_tts.Qwen3TTSTokenizer.from_pretrained",
            return_value=FakeSpeechTokenizer(),
        ):
            return Qwen3TTSModel.from_pretrained(str(model_dir), attn_implementation="eager")

    def test_zero_regression_legacy_default_cli_and_custom_voice_inference(self):
        base_dir = self.root / "base_06b"
        _write_local_model_fixture(base_dir, text_hidden_size=48, hidden_size=32)

        raw_jsonl = self.root / "raw.jsonl"
        prepared_jsonl = self.root / "train_codes.jsonl"
        rows = [
            {"audio": str(self.wav1_path), "text": "hello world", "ref_audio": str(self.ref1_path)},
            {"audio": str(self.wav2_path), "text": "sample two", "ref_audio": str(self.ref1_path)},
        ]
        raw_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        with mock.patch.object(prepare_data.Qwen3TTSTokenizer, "from_pretrained", return_value=FakeSpeechTokenizer()), \
                mock.patch.object(
                    sys,
                    "argv",
                    [
                        "prepare_data.py",
                        "--tokenizer_model_path",
                        "dummy",
                        "--input_jsonl",
                        str(raw_jsonl),
                        "--output_jsonl",
                        str(prepared_jsonl),
                    ],
                ):
            prepare_data.main()

        out_dir = self.root / "out_legacy"
        # Run with ZERO new SFT flags (only legacy flags + --attn_implementation eager for CPU).
        self._run_sft_cli(
            [
                "--init_model_path",
                str(base_dir),
                "--output_model_path",
                str(out_dir),
                "--train_jsonl",
                str(prepared_jsonl),
                "--batch_size",
                "2",
                "--lr",
                "1e-4",
                "--num_epochs",
                "1",
                "--speaker_name",
                "Speaker_Test",
                "--attn_implementation",
                "eager",
            ]
        )

        ckpt_dir = out_dir / "checkpoint-epoch-0"
        self.assertTrue((ckpt_dir / "model.safetensors").exists())
        saved_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_cfg["tts_model_type"], "custom_voice")
        self.assertEqual(saved_cfg["talker_config"]["spk_id"], {"speaker_test": 3000})
        saved_sd = load_file(str(ckpt_dir / "model.safetensors"))
        self.assertFalse(any(k.startswith("speaker_encoder") for k in saved_sd))

        tts = self._load_tts(ckpt_dir)
        wavs, sr = tts.generate_custom_voice(text="hello world", speaker="Speaker_Test", max_new_tokens=4)
        self.assertEqual(sr, 24000)
        self.assertEqual(len(wavs), 1)
        self.assertGreater(len(wavs[0]), 0)

    def test_e2e_explicit_language_and_icl_base_preservation_and_resume(self):
        for tag, (text_dim, hidden_dim) in [("06b", (48, 32)), ("17b", (32, 32))]:
            base_dir = self.root / f"base_{tag}"
            _write_local_model_fixture(base_dir, text_hidden_size=text_dim, hidden_size=hidden_dim)

            # Unequal-length ref_audio, ref_text, and target text; omit ref_audio_codes on row 1 to test auto-encoding.
            icl_jsonl = self.root / f"icl_{tag}.jsonl"
            fake_tok = FakeSpeechTokenizer()
            c1 = fake_tok.encode(str(self.wav1_path)).audio_codes[0].tolist()
            c2 = fake_tok.encode(str(self.wav2_path)).audio_codes[0].tolist()
            rc1 = fake_tok.encode(str(self.ref1_path)).audio_codes[0].tolist()
            rows = [
                {
                    "audio": str(self.wav1_path),
                    "text": "ola mundo",
                    "audio_codes": c1,
                    "ref_audio": str(self.ref1_path),
                    "ref_text": "ref one",
                    "ref_audio_codes": rc1,
                },
                {
                    "audio": str(self.wav2_path),
                    "text": "ola mundo sample two",
                    "audio_codes": c2,
                    "ref_audio": str(self.ref2_path),
                    "ref_text": "ref sample two three",
                },
            ]
            icl_jsonl.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

            out_icl = self.root / f"out_icl_{tag}"
            self._run_sft_cli(
                [
                    "--init_model_path",
                    str(base_dir),
                    "--output_model_path",
                    str(out_icl),
                    "--train_jsonl",
                    str(icl_jsonl),
                    "--batch_size",
                    "2",
                    "--lr",
                    "1e-4",
                    "--num_epochs",
                    "1",
                    "--language",
                    "Portuguese",
                    "--icl_mode",
                    "--keep_base_icl",
                    "--attn_implementation",
                    "eager",
                ]
            )

            ckpt_dir = out_icl / "checkpoint-epoch-0"
            saved_cfg = json.loads((ckpt_dir / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved_cfg["tts_model_type"], "base")
            saved_sd = load_file(str(ckpt_dir / "model.safetensors"))
            self.assertTrue(any(k.startswith("speaker_encoder.") for k in saved_sd))

            # Verify speaker_encoder weights remained 100% bit-identical to initial Base checkpoint (loaded in bf16).
            orig_sd = load_file(str(base_dir / "model.safetensors"))
            for k in orig_sd:
                if k.startswith("speaker_encoder."):
                    self.assertEqual(
                        float((orig_sd[k].to(saved_sd[k].dtype).float() - saved_sd[k].float()).abs().max().item()),
                        0.0,
                        f"speaker_encoder weight {k} drifted during SFT!",
                    )

            # Reload fine-tuned Base checkpoint and test ALL voice-cloning modes.
            tts = self._load_tts(ckpt_dir)
            wavs_icl_ns, sr = tts.generate_voice_clone(
                text="ola mundo",
                language="Portuguese",
                ref_audio=str(self.ref1_path),
                ref_text="ref one",
                x_vector_only_mode=False,
                non_streaming_mode=True,
                max_new_tokens=4,
            )
            self.assertEqual(sr, 24000)
            self.assertGreater(len(wavs_icl_ns[0]), 0)

            wavs_icl_stream, _ = tts.generate_voice_clone(
                text="ola mundo",
                language="Portuguese",
                ref_audio=str(self.ref1_path),
                ref_text="ref one",
                x_vector_only_mode=False,
                non_streaming_mode=False,
                max_new_tokens=4,
            )
            self.assertGreater(len(wavs_icl_stream[0]), 0)

            wavs_xvec, _ = tts.generate_voice_clone(
                text="ola mundo",
                language="Portuguese",
                ref_audio=str(self.ref2_path),
                x_vector_only_mode=True,
                non_streaming_mode=True,
                max_new_tokens=4,
            )
            self.assertGreater(len(wavs_xvec[0]), 0)

            # Verify checkpoint resume works cleanly from saved Base checkpoint.
            if tag == "06b":
                resume_out = self.root / "out_resumed"
                self._run_sft_cli(
                    [
                        "--init_model_path",
                        str(ckpt_dir),
                        "--output_model_path",
                        str(resume_out),
                        "--train_jsonl",
                        str(icl_jsonl),
                        "--batch_size",
                        "2",
                        "--lr",
                        "1e-4",
                        "--num_epochs",
                        "1",
                        "--language",
                        "Portuguese",
                        "--icl_mode",
                        "--attn_implementation",
                        "eager",
                    ]
                )
                self.assertTrue((resume_out / "checkpoint-epoch-0" / "model.safetensors").exists())

    def test_existing_voice_design_inference_api_unbroken(self):
        vd_dir = self.root / "voice_design_fixture"
        _write_local_model_fixture(vd_dir, text_hidden_size=32, hidden_size=32, tts_model_type="voice_design")
        tts = self._load_tts(vd_dir)
        wavs, sr = tts.generate_voice_design(
            text="hello world",
            instruct="warm voice",
            language="English",
            max_new_tokens=4,
        )
        self.assertEqual(sr, 24000)
        self.assertGreater(len(wavs[0]), 0)

    def test_e2e_keep_base_without_icl_and_dialect_custom_voice_save_reload(self):
        base_dir = self.root / "base_xvec_keep"
        _write_local_model_fixture(base_dir, text_hidden_size=48, hidden_size=32)
        fake_tok = FakeSpeechTokenizer()
        c1 = fake_tok.encode(str(self.wav1_path)).audio_codes[0].tolist()
        c2 = fake_tok.encode(str(self.wav2_path)).audio_codes[0].tolist()

        jsonl_path = self.root / "train_xvec.jsonl"
        rows = [
            {"audio": str(self.wav1_path), "text": "nihao world", "audio_codes": c1, "ref_audio": str(self.ref1_path)},
            {"audio": str(self.wav2_path), "text": "hello world", "audio_codes": c2, "ref_audio": str(self.ref2_path)},
        ]
        jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

        # 1) --keep_base_icl without --icl_mode: trains x-vector SFT while preserving Base + speaker_encoder
        out_keep = self.root / "out_keep_base"
        self._run_sft_cli(
            [
                "--init_model_path",
                str(base_dir),
                "--output_model_path",
                str(out_keep),
                "--train_jsonl",
                str(jsonl_path),
                "--batch_size",
                "2",
                "--num_epochs",
                "1",
                "--language",
                "English",
                "--keep_base_icl",
                "--attn_implementation",
                "eager",
            ]
        )
        tts_base = self._load_tts(out_keep / "checkpoint-epoch-0")
        prompt_items = tts_base.create_voice_clone_prompt(ref_audio=str(self.ref1_path), x_vector_only_mode=True)
        wavs, sr = tts_base.generate_voice_clone(
            text="hello world",
            language="English",
            voice_clone_prompt=prompt_items,
            non_streaming_mode=True,
            max_new_tokens=4,
        )
        self.assertEqual(sr, 24000)
        self.assertGreater(len(wavs[0]), 0)

        # 2) Dialect custom_voice E2E (--language sichuan_dialect -> spk_is_dialect saved -> language="Chinese" works)
        out_dialect = self.root / "out_dialect"
        self._run_sft_cli(
            [
                "--init_model_path",
                str(base_dir),
                "--output_model_path",
                str(out_dialect),
                "--train_jsonl",
                str(jsonl_path),
                "--batch_size",
                "2",
                "--num_epochs",
                "1",
                "--speaker_name",
                "sichuan_spk",
                "--language",
                "sichuan_dialect",
                "--attn_implementation",
                "eager",
            ]
        )
        dialect_cfg = json.loads((out_dialect / "checkpoint-epoch-0" / "config.json").read_text(encoding="utf-8"))
        self.assertEqual(dialect_cfg["talker_config"]["spk_is_dialect"], {"sichuan_spk": "sichuan_dialect"})
        tts_dialect = self._load_tts(out_dialect / "checkpoint-epoch-0")
        wavs_zh, sr_zh = tts_dialect.generate_custom_voice(
            text="nihao world",
            speaker="sichuan_spk",
            language="Chinese",
            max_new_tokens=4,
        )
        self.assertEqual(sr_zh, 24000)
        self.assertGreater(len(wavs_zh[0]), 0)

        # 3) Per-row JSONL dialect WITHOUT --language CLI flag + read-only (0444) source config.json
        ro_base_dir = self.root / "ro_base_dir"
        shutil.copytree(base_dir, ro_base_dir)
        ro_cfg_file = ro_base_dir / "config.json"
        ro_cfg_file.chmod(stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        try:
            jsonl_dialect_rows = [
                {
                    "audio": str(self.wav1_path),
                    "text": "nihao world",
                    "audio_codes": c1,
                    "ref_audio": str(self.ref1_path),
                    "language": "sichuan_dialect",
                },
                {
                    "audio": str(self.wav2_path),
                    "text": "hello world",
                    "audio_codes": c2,
                    "ref_audio": str(self.ref2_path),
                    "language": "sichuan_dialect",
                },
            ]
            jsonl_dialect_path = self.root / "train_jsonl_dialect.jsonl"
            jsonl_dialect_path.write_text("\n".join(json.dumps(r) for r in jsonl_dialect_rows) + "\n", encoding="utf-8")

            out_ro_dialect = self.root / "out_ro_dialect"
            self._run_sft_cli(
                [
                    "--init_model_path",
                    str(ro_base_dir),
                    "--output_model_path",
                    str(out_ro_dialect),
                    "--train_jsonl",
                    str(jsonl_dialect_path),
                    "--batch_size",
                    "2",
                    "--num_epochs",
                    "1",
                    "--speaker_name",
                    "jsonl_sichuan_spk",
                    "--attn_implementation",
                    "eager",
                ]
            )
            ro_saved_cfg = json.loads((out_ro_dialect / "checkpoint-epoch-0" / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(
                ro_saved_cfg["talker_config"]["spk_is_dialect"],
                {"jsonl_sichuan_spk": "sichuan_dialect"},
            )
        finally:
            ro_cfg_file.chmod(stat.S_IWUSR | stat.S_IRUSR)

        # 4) Empty train_jsonl raises clear ValueError
        empty_jsonl = self.root / "empty.jsonl"
        empty_jsonl.write_text("", encoding="utf-8")
        with self.assertRaises(ValueError):
            self._run_sft_cli(
                [
                    "--init_model_path",
                    str(base_dir),
                    "--output_model_path",
                    str(self.root / "out_empty"),
                    "--train_jsonl",
                    str(empty_jsonl),
                    "--attn_implementation",
                    "eager",
                ]
            )

    def test_two_process_ddp_gradient_synchronization(self):
        """Verify _SFTForwardWrapper synchronizes all gradients across DDP ranks (including small_to_mtp_projection)."""
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        out_file = self.root / "ddp_weights.pt"
        proc_dir = self.root / "ddp_proc"
        _build_tiny_processor(proc_dir)
        mp.spawn(_ddp_worker_entry, args=(2, port, str(proc_dir), str(out_file)), nprocs=2, join=True)
        rank_state = torch.load(out_file, weights_only=True)
        for key in rank_state["rank0"]:
            diff = float((rank_state["rank0"][key] - rank_state["rank1"][key]).abs().max().item())
            self.assertEqual(diff, 0.0, f"DDP weight divergence on {key}: {diff}")
        self.assertGreater(rank_state["step_delta"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
