# coding=utf-8
"""Weight-free CPU structural tests for streaming TTS (architecture doc §13.1).

The fixtures build tiny programmatically-configured models with random
initialization, so the whole suite runs on CPU without any pretrained weights.
"""

from typing import List, Optional

import numpy as np
import pytest
import torch

import qwen_tts
from qwen_tts.core import Qwen3TTSTokenizerV2Config, Qwen3TTSTokenizerV2Model
from qwen_tts.core.models import Qwen3TTSConfig, Qwen3TTSForConditionalGeneration
from qwen_tts.core.models.modeling_qwen3_tts import _sample_next_token
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel, VoiceClonePromptItem
from qwen_tts.inference.qwen3_tts_tokenizer import Qwen3TTSTokenizer
from qwen_tts.inference.streaming import (
    AudioChunk,
    StreamingCodecDecoder,
    _stream_audio,
)

# ---------------------------------------------------------------------------
# Tiny model builders (no pretrained weights)
# ---------------------------------------------------------------------------

TOKER_CODEBOOK_SIZE = 1100  # == talker vocab_size, so generated codes are valid
TALKER_VOCAB_SIZE = 1100
CODEBOOK_SIZE_SMALL = 16  # subtalker / random-code book size
NUM_CODE_GROUPS = 2
TALKER_HIDDEN = 32
TTS_EOS_TOKEN_ID = 50
RANDOM_CODES_MAX = 16

EXPECTED_25HZ_MESSAGE = (
    "Streaming audio output is only supported for 12Hz (tokenizer_v2) models. "
    "25Hz tokenizer requires full-sequence non-causal decode; use the non-streaming "
    "generate_* APIs."
)


def _build_tiny_tokenizer(seed: int = 0):
    torch.manual_seed(seed)
    cfg = Qwen3TTSTokenizerV2Config(
        encoder_config=dict(
            hidden_size=16,
            num_filters=16,
            num_residual_layers=1,
            kernel_size=3,
            last_kernel_size=3,
            residual_kernel_size=3,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=8,
            intermediate_size=32,
            codebook_size=CODEBOOK_SIZE_SMALL,
            codebook_dim=8,
            num_quantizers=NUM_CODE_GROUPS,
            num_semantic_quantizers=1,
            upsample_groups=8,
            compress=2,
            max_position_embeddings=1024,
            sliding_window=16,
        ),
        decoder_config=dict(
            codebook_size=TOKER_CODEBOOK_SIZE,
            hidden_size=32,
            latent_dim=16,
            num_attention_heads=4,
            num_key_value_heads=4,
            intermediate_size=64,
            num_hidden_layers=2,
            num_quantizers=NUM_CODE_GROUPS,
            upsample_rates=(2,),
            upsampling_ratios=(2,),
            decoder_dim=32,
            sliding_window=72,
            codebook_dim=8,
            max_position_embeddings=64,
        ),
        encoder_valid_num_quantizers=NUM_CODE_GROUPS,
        input_sample_rate=24000,
        output_sample_rate=24000,
        decode_upsample_rate=4,
        encode_downsample_rate=4,
    )
    model = Qwen3TTSTokenizerV2Model(cfg)
    _randomize_decoder(model.decoder)
    model.eval()

    wrapper = Qwen3TTSTokenizer()
    wrapper.model = model
    wrapper.config = model.config
    wrapper.device = torch.device("cpu")
    wrapper.feature_extractor = None
    return model, wrapper


def _randomize_decoder(decoder: torch.nn.Module) -> None:
    """Randomize the decoder so its output is non-trivial (codebooks init to 0)."""
    for name, param in decoder.named_parameters():
        if "cluster_usage" in name:
            torch.nn.init.uniform_(param, 0.5, 1.5)
        else:
            torch.nn.init.normal_(param, std=0.1)


def _build_tiny_tts_model(tts_model_type: str, seed: int = 0) -> Qwen3TTSForConditionalGeneration:
    torch.manual_seed(seed)
    code_predictor_cfg = dict(
        vocab_size=CODEBOOK_SIZE_SMALL,
        hidden_size=TALKER_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        max_position_embeddings=64,
        rope_theta=10000,
    )
    talker_cfg = dict(
        vocab_size=TALKER_VOCAB_SIZE,
        hidden_size=TALKER_HIDDEN,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        max_position_embeddings=128,
        num_code_groups=NUM_CODE_GROUPS,
        text_vocab_size=600,
        text_hidden_size=TALKER_HIDDEN,
        codec_eos_token_id=TTS_EOS_TOKEN_ID,
        codec_think_id=51,
        codec_nothink_id=52,
        codec_think_bos_id=53,
        codec_think_eos_id=54,
        codec_pad_id=55,
        codec_bos_id=56,
        spk_id={"dylan": 60, "serena": 61},
        spk_is_dialect={"dylan": False, "serena": False},
        codec_language_id={"chinese": 3, "english": 4},
        rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2], "interleaved": False},
        code_predictor_config=code_predictor_cfg,
    )
    spk_encoder_cfg = dict(
        mel_dim=128,
        enc_dim=8,
        enc_channels=[8, 8, 8],
        enc_kernel_sizes=[3, 3, 3],
        enc_dilations=[1, 1, 1],
        enc_attention_channels=4,
        enc_res2net_scale=2,
        enc_se_channels=4,
        sample_rate=24000,
    )
    cfg = Qwen3TTSConfig(
        talker_config=talker_cfg,
        speaker_encoder_config=spk_encoder_cfg,
        tokenizer_type="qwen3_tts_tokenizer_12hz",
        tts_model_size="1b7",
        tts_model_type=tts_model_type,
        tts_bos_token_id=10,
        tts_eos_token_id=11,
        tts_pad_token_id=12,
    )
    model = Qwen3TTSForConditionalGeneration(cfg)
    model.eval()
    return model


class _FakeProcessor:
    """Deterministic fake text processor: fixed-shape ids from text length."""

    def __call__(self, text=None, return_tensors="pt", padding=True, **kwargs):
        n = 9 + (len(text) % 3)
        ids = torch.arange(1, n + 1, dtype=torch.long).unsqueeze(0)
        return {"input_ids": ids}


def build_bundle(tts_model_type: str, seed: int = 0):
    tok_model, tok_wrapper = _build_tiny_tokenizer(seed=seed)
    model = _build_tiny_tts_model(tts_model_type, seed=seed)
    model.load_speech_tokenizer(tok_wrapper)
    tts = Qwen3TTSModel(model, _FakeProcessor(), generate_defaults={})
    return tts, tok_model


# ---------------------------------------------------------------------------
# Reference helpers
# ---------------------------------------------------------------------------


def _collect_stream_blocks(
    tok_model,
    codes: torch.Tensor,
    chunk_frames: int = 25,
    first_chunk_frames: Optional[int] = None,
    prefix_codes: Optional[torch.Tensor] = None,
) -> List[np.ndarray]:
    """Feed frame rows into StreamingCodecDecoder and return all emitted blocks."""
    dec = StreamingCodecDecoder(
        tok_model,
        chunk_frames=chunk_frames,
        first_chunk_frames=first_chunk_frames,
        prefix_codes=prefix_codes,
    )
    blocks: List[np.ndarray] = []
    for row in codes:
        audio = dec.push(row)
        if audio is not None:
            blocks.append(audio)
    blocks.append(dec.finalize())
    return blocks


def _reference_windows(
    decoder: torch.nn.Module,
    codes: torch.Tensor,
    chunk_frames: int = 25,
    first_chunk_frames: Optional[int] = None,
    prefix_codes: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Independent reference following §5.1 crop/context rules window by window."""
    upsample = int(decoder.total_upsample)
    history = None
    if prefix_codes is not None:
        tail = prefix_codes[-StreamingCodecDecoder.LEFT_CONTEXT_FRAMES :]
        if tail.shape[0] > 0:
            history = tail.clone()

    outs: List[torch.Tensor] = []
    pos = 0
    block_idx = 0
    total = codes.shape[0]
    while pos < total:
        target = (
            first_chunk_frames
            if block_idx == 0 and first_chunk_frames is not None
            else chunk_frames
        )
        block = codes[pos : pos + target]
        n = block.shape[0]
        if history is not None:
            window = torch.cat([history, block], dim=0)
            ctx = history.shape[0]
        else:
            window = block
            ctx = 0
        decoder_codes = window.clamp(min=0).transpose(0, 1).unsqueeze(0)
        with torch.no_grad():
            wav = decoder(decoder_codes)
        outs.append(wav[0, 0, ctx * upsample : (ctx + n) * upsample].to(torch.float32))
        history = window[-StreamingCodecDecoder.LEFT_CONTEXT_FRAMES :].clone()
        pos += n
        block_idx += 1

    if not outs:
        return torch.zeros((0,), dtype=torch.float32)
    return torch.cat(outs, dim=-1)


def _concat_blocks(blocks: List[np.ndarray]) -> torch.Tensor:
    if not blocks:
        return torch.zeros((0,), dtype=torch.float32)
    return torch.cat([torch.from_numpy(np.asarray(b, dtype=np.float32)) for b in blocks])


# ---------------------------------------------------------------------------
# Test A: greedy parity between generate_stream and generate()
# ---------------------------------------------------------------------------


class TestGreedyParity:
    def _prompt_args(self, tts: Qwen3TTSModel, text: str = "hello"):
        input_ids = tts._tokenize_texts([tts._build_assistant_text(text)])
        return dict(
            input_ids=input_ids,
            instruct_ids=[None],
            languages=["Auto"],
            speakers=["dylan"],
            non_streaming_mode=True,
        )

    def test_stream_codes_equal_sync_codes(self):
        tts, _ = build_bundle("custom_voice")
        model = tts.model
        args = self._prompt_args(tts)

        for max_new_tokens in (2, 3, 6, 12):
            sync_codes_list, _ = model.generate(
                **args,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                subtalker_dosample=False,
            )
            stream_codes = list(
                model.generate_stream(
                    **args,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    subtalker_dosample=False,
                )
            )
            if stream_codes:
                stacked = torch.stack(stream_codes, dim=0)
            else:
                stacked = torch.zeros((0, NUM_CODE_GROUPS), dtype=torch.long)

            assert torch.equal(sync_codes_list[0], stacked)
            assert stacked.shape[0] <= max_new_tokens
            assert stacked.shape[1] == NUM_CODE_GROUPS
            # EOS row must never be emitted.
            eos_id = model.config.talker_config.codec_eos_token_id
            assert not (stacked[:, 0] == eos_id).any()

    def test_eos_stops_stream_and_is_trimmed_from_sync(self):
        tts, _ = build_bundle("custom_voice")
        model = tts.model
        args = self._prompt_args(tts)

        baseline, _ = model.generate(
            **args,
            max_new_tokens=20,
            do_sample=False,
            subtalker_dosample=False,
        )
        first_col = baseline[0][:, 0].tolist()
        # Pick a non-EOS, non-suppressed token at/after index 2 to use as EOS.
        suppressed_floor = model.config.talker_config.vocab_size - 1024
        eos_id = model.config.talker_config.codec_eos_token_id
        candidates = [
            i
            for i, tok in enumerate(first_col)
            if i >= 2 and tok != eos_id and tok < suppressed_floor
        ]
        assert candidates, "expected at least one usable token in baseline sequence"
        stop_index = candidates[0]
        override_eos = first_col[stop_index]

        sync_codes_list, _ = model.generate(
            **args,
            max_new_tokens=20,
            eos_token_id=override_eos,
            do_sample=False,
            subtalker_dosample=False,
        )
        stream_codes = list(
            model.generate_stream(
                **args,
                max_new_tokens=20,
                eos_token_id=override_eos,
                do_sample=False,
                subtalker_dosample=False,
            )
        )
        stacked = torch.stack(stream_codes, dim=0)
        assert torch.equal(sync_codes_list[0], stacked)
        assert stacked.shape[0] == stop_index
        assert not (stacked[:, 0] == override_eos).any()

    def test_sample_next_token_min_new_tokens_masks_eos(self):
        vocab = TALKER_VOCAB_SIZE
        eos_id = TTS_EOS_TOKEN_ID
        logits = torch.zeros(1, vocab)
        logits[0, eos_id] = 10.0
        common = dict(
            suppress_ids=[],
            do_sample=False,
            top_k=50,
            top_p=1.0,
            temperature=0.9,
            repetition_penalty=1.0,
        )

        # First two samples cannot be EOS when min_new_tokens=2.
        for n_sampled in (0, 1):
            tok = _sample_next_token(
                logits, None, n_sampled, eos_id, min_new_tokens=2, **common
            )
            assert tok.item() != eos_id

        # Third sample may be EOS.
        tok = _sample_next_token(logits, None, 2, eos_id, min_new_tokens=2, **common)
        assert tok.item() == eos_id

        # min_new_tokens=0 allows EOS immediately.
        tok = _sample_next_token(logits, None, 0, eos_id, min_new_tokens=0, **common)
        assert tok.item() == eos_id

    def test_sample_next_token_processor_order(self):
        vocab = TALKER_VOCAB_SIZE
        eos_id = TTS_EOS_TOKEN_ID

        # suppress_tokens masks the top token
        logits = torch.zeros(1, vocab)
        logits[0, 100] = 10.0
        logits[0, 7] = 1.0
        tok = _sample_next_token(
            logits,
            None,
            0,
            eos_id,
            suppress_ids=[100],
            min_new_tokens=0,
            do_sample=False,
            top_k=50,
            top_p=1.0,
            temperature=0.9,
            repetition_penalty=1.0,
        )
        assert tok.item() == 7

        # repetition penalty pushes the repeated token below its runner-up
        logits = torch.zeros(1, vocab)
        logits[0, 5] = 1.0
        logits[0, 6] = 0.9
        hist = torch.tensor([[5]], dtype=torch.long)
        tok = _sample_next_token(
            logits,
            hist,
            0,
            eos_id,
            suppress_ids=[],
            min_new_tokens=0,
            do_sample=False,
            top_k=50,
            top_p=1.0,
            temperature=0.9,
            repetition_penalty=1.2,
        )
        assert tok.item() == 6

        # top_k=1 picks the argmax among non-suppressed tokens
        logits = torch.zeros(1, vocab)
        logits[0, 8] = 5.0
        logits[0, 9] = 4.0
        tok = _sample_next_token(
            logits,
            None,
            0,
            eos_id,
            suppress_ids=[8],
            min_new_tokens=0,
            do_sample=True,
            top_k=1,
            top_p=1.0,
            temperature=0.5,
            repetition_penalty=1.0,
        )
        assert tok.item() == 9

    def test_wrapper_custom_voice_stream_matches_sync_greedy(self):
        tts, _ = build_bundle("custom_voice")
        chunks = list(
            tts.stream_generate_custom_voice(
                text="hello there",
                speaker="dylan",
                language="Auto",
                instruct="be nice",
                non_streaming_mode=True,
                chunk_frames=4,
                first_chunk_frames=4,
                max_new_tokens=12,
                do_sample=False,
                subtalker_dosample=False,
            )
        )
        wavs, fs = tts.generate_custom_voice(
            text="hello there",
            speaker="dylan",
            language="Auto",
            instruct="be nice",
            non_streaming_mode=True,
            max_new_tokens=12,
            do_sample=False,
            subtalker_dosample=False,
        )
        cat = np.concatenate([c.audio for c in chunks])
        assert fs == 24000
        assert cat.dtype == np.float32
        assert cat.shape == wavs[0].shape
        assert np.max(np.abs(cat - wavs[0])) <= 1e-5


# ---------------------------------------------------------------------------
# Test B: streaming decoder equivalence + exact block lengths
# ---------------------------------------------------------------------------


class TestDecoderEquivalence:
    def test_streaming_blocks_equal_chunked_decode_and_exact_lengths(self):
        _, tok_model = build_bundle("custom_voice")
        decoder = tok_model.decoder
        upsample = int(decoder.total_upsample)
        gen = torch.Generator().manual_seed(123)

        # T = 80, chunk_frames = 25 -> blocks 25, 25, 25 and tail 5.
        codes = torch.randint(0, RANDOM_CODES_MAX, (80, NUM_CODE_GROUPS), generator=gen)
        blocks = _collect_stream_blocks(tok_model, codes, chunk_frames=25)
        push_lengths = [b.shape[0] for b in blocks[:-1]]
        final = blocks[-1]
        assert push_lengths == [25 * upsample, 25 * upsample, 25 * upsample]
        assert final.shape == (5 * upsample,)
        assert all(b.dtype == np.float32 and b.ndim == 1 for b in blocks)

        streamed = _concat_blocks(blocks)
        assert streamed.shape[0] == 80 * upsample

        ref = decoder.chunked_decode(
            codes.transpose(0, 1).unsqueeze(0),
            chunk_size=25,
            left_context_size=25,
        )[0, 0]
        assert torch.allclose(streamed, ref.to(torch.float32), atol=1e-5, rtol=0)

    def test_tail_block_and_non_uniform_chunk_frames(self):
        _, tok_model = build_bundle("custom_voice")
        decoder = tok_model.decoder
        upsample = int(decoder.total_upsample)
        gen = torch.Generator().manual_seed(7)

        # Non-divisible tail: T = 37, chunk_frames = 10 -> 10, 10, 10, tail 7.
        codes = torch.randint(0, RANDOM_CODES_MAX, (37, NUM_CODE_GROUPS), generator=gen)
        blocks = _collect_stream_blocks(tok_model, codes, chunk_frames=10)
        assert [b.shape[0] for b in blocks[:-1]] == [10 * upsample] * 3
        assert blocks[-1].shape == (7 * upsample,)
        streamed = _concat_blocks(blocks)
        assert streamed.shape[0] == 37 * upsample

        ref = decoder.chunked_decode(
            codes.transpose(0, 1).unsqueeze(0),
            chunk_size=10,
            left_context_size=25,
        )[0, 0]
        assert torch.allclose(streamed, ref.to(torch.float32), atol=1e-5, rtol=0)

        # first_chunk_frames different from chunk_frames: T = 20, first 3, then 8.
        codes = torch.randint(0, RANDOM_CODES_MAX, (20, NUM_CODE_GROUPS), generator=gen)
        blocks = _collect_stream_blocks(
            tok_model, codes, chunk_frames=8, first_chunk_frames=3
        )
        assert [b.shape[0] for b in blocks] == [
            3 * upsample,
            8 * upsample,
            8 * upsample,
            1 * upsample,
        ]
        streamed = _concat_blocks(blocks)
        expected = _reference_windows(
            decoder, codes, chunk_frames=8, first_chunk_frames=3
        )
        assert torch.allclose(streamed, expected, atol=1e-5, rtol=0)

    def test_short_sequence_matches_sync_decode(self):
        """Full-context sync decode equals streaming when total frames <= left context."""
        _, tok_model = build_bundle("custom_voice")
        decoder = tok_model.decoder
        upsample = int(decoder.total_upsample)
        gen = torch.Generator().manual_seed(31)

        codes = torch.randint(0, RANDOM_CODES_MAX, (20, NUM_CODE_GROUPS), generator=gen)
        blocks = _collect_stream_blocks(
            tok_model, codes, chunk_frames=6, first_chunk_frames=3
        )
        streamed = _concat_blocks(blocks)
        assert streamed.shape[0] == 20 * upsample

        sync_out = tok_model.decode(codes.unsqueeze(0)).audio_values[0]
        assert sync_out.shape[0] == 20 * upsample
        assert torch.allclose(streamed, sync_out.to(torch.float32), atol=1e-5, rtol=0)

    def test_prefix_codes_only_use_tail_and_are_never_emitted(self):
        _, tok_model = build_bundle("custom_voice")
        decoder = tok_model.decoder
        upsample = int(decoder.total_upsample)
        gen = torch.Generator().manual_seed(99)

        ref = torch.randint(0, RANDOM_CODES_MAX, (40, NUM_CODE_GROUPS), generator=gen)
        codes = torch.randint(0, RANDOM_CODES_MAX, (30, NUM_CODE_GROUPS), generator=gen)

        blocks_full = _collect_stream_blocks(
            tok_model, codes, chunk_frames=10, prefix_codes=ref
        )
        blocks_tail = _collect_stream_blocks(
            tok_model,
            codes,
            chunk_frames=10,
            prefix_codes=ref[-25:],
        )
        blocks_mutated_head = _collect_stream_blocks(
            tok_model,
            codes,
            chunk_frames=10,
            prefix_codes=torch.cat(
                [
                    torch.randint(0, RANDOM_CODES_MAX, (15, NUM_CODE_GROUPS), generator=gen),
                    ref[-25:],
                ],
                dim=0,
            ),
        )
        streamed = _concat_blocks(blocks_full)
        assert streamed.shape[0] == 30 * upsample
        assert torch.allclose(streamed, _concat_blocks(blocks_tail), atol=0, rtol=0)
        assert torch.allclose(
            streamed, _concat_blocks(blocks_mutated_head), atol=0, rtol=0
        )

        expected = _reference_windows(
            decoder, codes, chunk_frames=10, prefix_codes=ref
        )
        assert torch.allclose(streamed, expected, atol=1e-5, rtol=0)


# ---------------------------------------------------------------------------
# Test C: API contract (errors, AudioChunk invariants, close/reuse)
# ---------------------------------------------------------------------------


class TestContract:
    def test_package_exports(self):
        assert qwen_tts.AudioChunk is AudioChunk
        for name in (
            "AudioChunk",
            "Qwen3TTSModel",
            "VoiceClonePromptItem",
            "Qwen3TTSTokenizer",
        ):
            assert name in qwen_tts.__all__

    def test_chunk_invariants_and_empty_final_chunk(self):
        tts, _ = build_bundle("custom_voice")

        # max_new_tokens=12 -> 11 frames -> 4, 4, tail 3
        chunks = list(
            tts.stream_generate_custom_voice(
                text="hello",
                speaker="dylan",
                language="Auto",
                chunk_frames=4,
                first_chunk_frames=4,
                max_new_tokens=12,
                do_sample=False,
                subtalker_dosample=False,
            )
        )
        assert [c.index for c in chunks] == list(range(len(chunks)))
        assert [c.is_final for c in chunks] == [False] * (len(chunks) - 1) + [True]
        for c in chunks:
            assert isinstance(c, AudioChunk)
            assert c.audio.dtype == np.float32
            assert c.audio.ndim == 1
            assert c.sample_rate == 24000
        assert [c.audio.shape[0] for c in chunks] == [16, 16, 12]

        # max_new_tokens=9 -> 8 frames -> exactly two full blocks; final chunk empty
        chunks = list(
            tts.stream_generate_custom_voice(
                text="hello",
                speaker="dylan",
                language="Auto",
                chunk_frames=4,
                first_chunk_frames=4,
                max_new_tokens=9,
                do_sample=False,
                subtalker_dosample=False,
            )
        )
        assert [c.audio.shape[0] for c in chunks] == [16, 16, 0]
        assert chunks[-1].is_final is True
        assert chunks[-1].audio.dtype == np.float32
        assert sum(c.is_final for c in chunks) == 1

    def test_model_type_mismatch_errors_are_eager(self):
        cv, _ = build_bundle("custom_voice")
        vd, _ = build_bundle("voice_design")

        with pytest.raises(ValueError, match="does not support stream_generate_custom_voice"):
            vd.stream_generate_custom_voice(text="a", speaker="dylan")
        with pytest.raises(ValueError, match="does not support stream_generate_voice_design"):
            cv.stream_generate_voice_design(text="a", instruct="b")
        with pytest.raises(ValueError, match="does not support stream_generate_voice_clone"):
            cv.stream_generate_voice_clone(text="a", ref_audio="x.wav")

    def test_list_inputs_rejected_eagerly(self):
        cv, _ = build_bundle("custom_voice")
        vd, _ = build_bundle("voice_design")
        base, _ = build_bundle("base")

        cases = [
            lambda: cv.stream_generate_custom_voice(text=["a", "b"], speaker="dylan"),
            lambda: cv.stream_generate_custom_voice(text="a", speaker=["dylan"]),
            lambda: cv.stream_generate_custom_voice(text="a", speaker="dylan", language=["Auto"]),
            lambda: cv.stream_generate_custom_voice(text="a", speaker="dylan", instruct=["x"]),
            lambda: vd.stream_generate_voice_design(text=["a"], instruct="x"),
            lambda: vd.stream_generate_voice_design(text="a", instruct=["x"]),
            lambda: vd.stream_generate_voice_design(text="a", instruct="x", language=["Auto"]),
            lambda: base.stream_generate_voice_clone(text="a", ref_audio=[("x", 1)]),
        ]
        for call in cases:
            with pytest.raises(ValueError, match="only supports batch size 1"):
                call()

    def test_chunk_frames_validation_eager(self):
        cv, _ = build_bundle("custom_voice")
        with pytest.raises(ValueError, match="chunk_frames must be >= 1"):
            cv.stream_generate_custom_voice(text="a", speaker="dylan", chunk_frames=0)
        with pytest.raises(ValueError, match="chunk_frames must be >= 1"):
            cv.stream_generate_custom_voice(text="a", speaker="dylan", chunk_frames=-3)
        with pytest.raises(ValueError, match="first_chunk_frames must be >= 1 or None"):
            cv.stream_generate_custom_voice(
                text="a", speaker="dylan", first_chunk_frames=0
            )

    def test_language_speaker_validation_eager(self):
        cv, _ = build_bundle("custom_voice")
        with pytest.raises(ValueError, match="Unsupported languages"):
            cv.stream_generate_custom_voice(
                text="a", speaker="dylan", language="klingon"
            )
        with pytest.raises(ValueError, match="Unsupported speakers"):
            cv.stream_generate_custom_voice(text="a", speaker="nobody")

    def test_25hz_value_error_message(self):
        class _Stub25Hz:
            def get_model_type(self):
                return "qwen3_tts_tokenizer_25hz"

        stub_wrapper = Qwen3TTSTokenizer()
        stub_wrapper.model = _Stub25Hz()
        with pytest.raises(ValueError) as excinfo:
            stub_wrapper.create_stream_decoder()
        assert str(excinfo.value) == EXPECTED_25HZ_MESSAGE

        # Through the public stream method as well.
        cv, _ = build_bundle("custom_voice")
        cv.model.speech_tokenizer = stub_wrapper
        with pytest.raises(ValueError) as excinfo:
            cv.stream_generate_custom_voice(text="a", speaker="dylan")
        assert str(excinfo.value) == EXPECTED_25HZ_MESSAGE

    def test_voice_clone_validation_errors(self):
        base, _ = build_bundle("base")
        with pytest.raises(ValueError, match="Either `voice_clone_prompt` or `ref_audio`"):
            base.stream_generate_voice_clone(text="a")

        with pytest.raises(TypeError):
            base.stream_generate_voice_clone(text="a", ref_audio=123)

        item = VoiceClonePromptItem(
            ref_code=None,
            ref_spk_embedding=torch.randn(TALKER_HIDDEN),
            x_vector_only_mode=True,
            icl_mode=False,
            ref_text=None,
        )
        with pytest.raises(ValueError, match="only supports batch size 1; got 2 prompts"):
            base.stream_generate_voice_clone(text="a", voice_clone_prompt=[item, item])

    def test_stream_decoder_input_validation(self):
        _, tok_wrapper = _build_tiny_tokenizer()
        with pytest.raises(ValueError):
            tok_wrapper.create_stream_decoder(prefix_codes=torch.zeros(2, 2, 2, dtype=torch.long))

        dec = tok_wrapper.create_stream_decoder()
        with pytest.raises(ValueError):
            dec.push(torch.zeros(2, 2, dtype=torch.long))
        with pytest.raises(ValueError):
            tok_wrapper.create_stream_decoder(chunk_frames=0)

    def test_generate_stream_batch_size_error(self):
        tts, _ = build_bundle("custom_voice")
        input_ids = tts._tokenize_texts([tts._build_assistant_text("a")])
        with pytest.raises(ValueError, match="generate_stream only supports batch size 1"):
            tts.model.generate_stream(
                input_ids=input_ids + input_ids,
                languages=["Auto", "Auto"],
                speakers=["dylan", "dylan"],
            )

    def test_generation_exception_propagates_and_invalidates_iterator(self, monkeypatch):
        tts, _ = build_bundle("custom_voice")
        gen = tts.stream_generate_custom_voice(
            text="hello",
            speaker="dylan",
            chunk_frames=4,
            do_sample=False,
            subtalker_dosample=False,
        )

        def _boom(*args, **kwargs):
            raise RuntimeError("boom")

        monkeypatch.setattr(tts.model.talker, "forward", _boom)
        with pytest.raises(RuntimeError, match="boom"):
            next(gen)
        with pytest.raises(StopIteration):
            next(gen)

    def test_close_mid_iteration_and_instance_reuse(self):
        tts, _ = build_bundle("custom_voice")
        params = dict(
            text="hello",
            speaker="dylan",
            language="Auto",
            chunk_frames=4,
            first_chunk_frames=4,
            max_new_tokens=12,
            do_sample=False,
            subtalker_dosample=False,
        )
        expected = list(tts.stream_generate_custom_voice(**params))

        gen = tts.stream_generate_custom_voice(**params)
        first = next(gen)
        assert first.index == 0
        gen.close()

        chunks = list(tts.stream_generate_custom_voice(**params))
        assert [c.index for c in chunks] == [c.index for c in expected]
        assert [c.is_final for c in chunks] == [c.is_final for c in expected]
        np.testing.assert_allclose(
            np.concatenate([c.audio for c in chunks]),
            np.concatenate([c.audio for c in expected]),
            atol=1e-5,
        )


# ---------------------------------------------------------------------------
# Test D: ICL equivalence (prefix_codes vs sync ref+codes decode + crop)
# ---------------------------------------------------------------------------


class TestICLEquivalence:
    def _make_item(self, ref_len: int, x_vector_only: bool = False, seed: int = 11):
        gen = torch.Generator().manual_seed(seed)
        ref_code = None
        if not x_vector_only:
            ref_code = torch.randint(0, RANDOM_CODES_MAX, (ref_len, NUM_CODE_GROUPS), generator=gen)
        return VoiceClonePromptItem(
            ref_code=ref_code,
            ref_spk_embedding=torch.randn(TALKER_HIDDEN, generator=gen),
            x_vector_only_mode=x_vector_only,
            icl_mode=not x_vector_only,
            ref_text=None if x_vector_only else "reference words",
        )

    def test_icl_stream_matches_sync_decode_and_crop(self):
        base, tok_model = build_bundle("base")
        upsample = int(tok_model.decoder.total_upsample)
        ref_len = 6
        item = self._make_item(ref_len, seed=11)

        gen_params = dict(
            text="hello",
            language="Auto",
            voice_clone_prompt=[item],
            non_streaming_mode=False,
            max_new_tokens=13,
            do_sample=False,
            subtalker_dosample=False,
        )
        chunks = list(
            base.stream_generate_voice_clone(
                **gen_params,
                chunk_frames=5,
                first_chunk_frames=2,
            )
        )
        wavs, fs = base.generate_voice_clone(**gen_params)
        sync_wav = wavs[0]
        stream_wav = np.concatenate([c.audio for c in chunks])

        assert fs == 24000
        assert stream_wav.dtype == np.float32
        gen_frames = stream_wav.shape[0] // upsample
        assert stream_wav.shape[0] == gen_frames * upsample
        # Total frames must be within the 25-frame left context window for exact
        # sync parity (see the sliding-window note in the task report).
        assert ref_len + gen_frames <= StreamingCodecDecoder.LEFT_CONTEXT_FRAMES
        assert stream_wav.shape == sync_wav.shape
        assert np.max(np.abs(stream_wav - sync_wav)) <= 1e-5

        # Sync path: cat([ref_code, codes]) -> decode -> ratio crop.
        input_ids = base._tokenize_texts([base._build_assistant_text("hello")])
        ref_ids = [base._tokenize_texts([base._build_ref_text("reference words")])[0]]
        prompt_dict = base._prompt_items_to_voice_clone_prompt([item])
        codes_list, _ = base.model.generate(
            input_ids=input_ids,
            ref_ids=ref_ids,
            voice_clone_prompt=prompt_dict,
            languages=["Auto"],
            non_streaming_mode=False,
            max_new_tokens=13,
            do_sample=False,
            subtalker_dosample=False,
        )
        codes = codes_list[0]
        assert codes.shape[0] == gen_frames
        full_codes = torch.cat([item.ref_code, codes], dim=0)
        full_wav = tok_model.decode(full_codes.unsqueeze(0)).audio_values[0]
        cut = int(ref_len / full_codes.shape[0] * full_wav.shape[0])
        assert cut == ref_len * upsample
        assert full_wav.shape[0] - cut == gen_frames * upsample
        assert np.allclose(
            full_wav[cut:].numpy(), stream_wav, atol=1e-5
        )

    def test_icl_does_not_leak_prefix_audio_for_long_prefix(self):
        base, tok_model = build_bundle("base")
        upsample = int(tok_model.decoder.total_upsample)
        ref_len = 40  # > 25, only the tail 25 frames are used as left context
        item = self._make_item(ref_len, seed=21)

        chunks = list(
            base.stream_generate_voice_clone(
                text="hello",
                language="Auto",
                voice_clone_prompt=[item],
                non_streaming_mode=False,
                chunk_frames=4,
                max_new_tokens=13,
                do_sample=False,
                subtalker_dosample=False,
            )
        )
        total = np.concatenate([c.audio for c in chunks])
        gen_frames = total.shape[0] // upsample
        assert total.shape[0] == gen_frames * upsample
        # Streaming never emits reference audio: length is generated frames only.
        assert total.shape[0] < (ref_len + gen_frames) * upsample

        # Mutating frames outside the tail-25 prefix must not change output.
        item_mutated = VoiceClonePromptItem(
            ref_code=torch.cat(
                [
                    torch.randint(0, RANDOM_CODES_MAX, (15, NUM_CODE_GROUPS)),
                    item.ref_code[-25:],
                ],
                dim=0,
            ),
            ref_spk_embedding=item.ref_spk_embedding,
            x_vector_only_mode=False,
            icl_mode=True,
            ref_text="reference words",
        )
        chunks_mutated = list(
            base.stream_generate_voice_clone(
                text="hello",
                language="Auto",
                voice_clone_prompt=[item_mutated],
                non_streaming_mode=False,
                chunk_frames=4,
                max_new_tokens=13,
                do_sample=False,
                subtalker_dosample=False,
            )
        )
        mutated_total = np.concatenate([c.audio for c in chunks_mutated])
        assert mutated_total.shape == total.shape
        assert np.array_equal(mutated_total, total)

    def test_x_vector_only_stream_matches_sync(self):
        base, tok_model = build_bundle("base")
        upsample = int(tok_model.decoder.total_upsample)
        item = self._make_item(0, x_vector_only=True, seed=41)

        gen_params = dict(
            text="hello",
            language="Auto",
            voice_clone_prompt=[item],
            non_streaming_mode=False,
            max_new_tokens=13,
            do_sample=False,
            subtalker_dosample=False,
        )
        chunks = list(
            base.stream_generate_voice_clone(
                **gen_params, chunk_frames=4, first_chunk_frames=4
            )
        )
        wavs, fs = base.generate_voice_clone(**gen_params)
        stream_wav = np.concatenate([c.audio for c in chunks])
        gen_frames = stream_wav.shape[0] // upsample
        assert gen_frames <= StreamingCodecDecoder.LEFT_CONTEXT_FRAMES
        assert stream_wav.shape == wavs[0].shape
        assert np.max(np.abs(stream_wav - wavs[0])) <= 1e-5
