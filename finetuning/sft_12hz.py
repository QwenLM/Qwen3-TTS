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
import os
import shutil
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
FINETUNING_DIR = os.path.abspath(os.path.dirname(__file__))
if FINETUNING_DIR not in sys.path:
    sys.path.insert(0, FINETUNING_DIR)

import torch
from accelerate import Accelerator
from dataset import TTSDataset
from huggingface_hub import snapshot_download
from qwen_tts.inference.qwen3_tts_model import Qwen3TTSModel
from safetensors.torch import save_file
from torch.optim import AdamW
from torch.utils.data import DataLoader
from transformers import AutoConfig

target_speaker_embedding = None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--init_model_path", type=str, default="Qwen/Qwen3-TTS-12Hz-1.7B-Base")
    parser.add_argument("--output_model_path", type=str, default="output")
    parser.add_argument("--train_jsonl", type=str, required=True)
    parser.add_argument("--batch_size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_epochs", type=int, default=3)
    parser.add_argument("--speaker_name", type=str, default="speaker_test")
    parser.add_argument(
        "--language",
        type=str,
        default=None,
        help="Optional language name (e.g. 'English', 'Portuguese', 'Chinese', or 'Auto') overriding JSONL 'language'.",
    )
    parser.add_argument(
        "--icl_mode",
        action="store_true",
        help="Train with Base model ICL prefill layout (ref_text + ref_audio_codes) and preserve Base checkpoint format.",
    )
    parser.add_argument(
        "--keep_base_icl",
        action="store_true",
        help="Preserve tts_model_type='base' and speaker_encoder weights in saved checkpoints for generate_voice_clone.",
    )
    parser.add_argument(
        "--attn_implementation",
        type=str,
        default="flash_attention_2",
        help="Attention implementation forwarded to Qwen3TTSModel.from_pretrained.",
    )
    return parser


@torch.no_grad()
def extract_speaker_embeddings(speaker_encoder, ref_mels, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    speaker_encoder.eval()
    try:
        enc_param = next(speaker_encoder.parameters())
        enc_device = enc_param.device
        enc_dtype = enc_param.dtype
    except StopIteration:
        enc_device = device
        enc_dtype = dtype

    if isinstance(ref_mels, torch.Tensor):
        return speaker_encoder(ref_mels.to(device=enc_device, dtype=enc_dtype)).detach().to(device=device, dtype=dtype)

    # Variable-length reference mels: group identical frame lengths rather than zero-padding,
    # because AttentiveStatisticsPooling / SqueezeExcitationBlock pool across all frames without a mask.
    embeddings = [None] * len(ref_mels)
    length_groups = {}
    for idx, mel in enumerate(ref_mels):
        length_groups.setdefault(mel.shape[1], []).append((idx, mel))
    for group in length_groups.values():
        indices = [idx for idx, _ in group]
        stacked = torch.cat([mel for _, mel in group], dim=0).to(device=enc_device, dtype=enc_dtype)
        group_embs = speaker_encoder(stacked).detach().to(device=device, dtype=dtype)
        for out_idx, emb in zip(indices, group_embs):
            embeddings[out_idx] = emb
    return torch.stack(embeddings, dim=0)


def compute_norm_preserved_mean_embedding(
    spk_sum: torch.Tensor,
    spk_norm_sum: torch.Tensor,
    spk_count: int,
    eps: float = 1e-12,
) -> torch.Tensor:
    if spk_count <= 0:
        raise ValueError("Cannot compute mean speaker embedding from zero samples.")
    mean_dir = spk_sum / float(spk_count)
    mean_dir_norm = torch.linalg.vector_norm(mean_dir)
    mean_target_norm = spk_norm_sum / float(spk_count)
    if float(mean_dir_norm) <= eps:
        return mean_dir
    return mean_dir * (mean_target_norm / mean_dir_norm)


def compute_sft_step(raw_model, batch):
    talker_param = next(raw_model.talker.parameters())
    device = talker_param.device
    dtype = talker_param.dtype

    input_ids = batch["input_ids"].to(device)
    codec_ids = batch["codec_ids"].to(device)
    ref_mels = batch["ref_mels"]
    text_embedding_mask = batch["text_embedding_mask"].to(device)
    codec_embedding_mask = batch["codec_embedding_mask"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    codec_0_labels = batch["codec_0_labels"].to(device)
    codec_mask = batch["codec_mask"].to(device)
    codec_input_mask = batch.get("codec_input_mask", codec_mask).to(device)
    speaker_positions = batch.get("speaker_positions")

    speaker_embedding = extract_speaker_embeddings(
        raw_model.speaker_encoder, ref_mels, device=device, dtype=dtype
    )

    input_text_ids = input_ids[:, :, 0]
    input_codec_ids = input_ids[:, :, 1]

    input_text_embedding = (
        raw_model.talker.text_projection(raw_model.talker.model.text_embedding(input_text_ids))
        * text_embedding_mask
    )
    input_codec_embedding = raw_model.talker.model.codec_embedding(input_codec_ids) * codec_embedding_mask
    speaker_embedding_for_codec = speaker_embedding.to(dtype=input_codec_embedding.dtype)
    if speaker_positions is None:
        input_codec_embedding[:, 6, :] = speaker_embedding_for_codec
    else:
        batch_indices = torch.arange(input_codec_embedding.size(0), device=device)
        input_codec_embedding[batch_indices, speaker_positions.to(device), :] = speaker_embedding_for_codec

    input_embeddings = input_text_embedding + input_codec_embedding

    codec_input_mask_3d = codec_input_mask.unsqueeze(-1)
    num_code_groups = raw_model.talker.config.num_code_groups
    for i in range(1, num_code_groups):
        codec_i_embedding = raw_model.talker.code_predictor.get_input_embeddings()[i - 1](codec_ids[:, :, i])
        codec_i_embedding = codec_i_embedding * codec_input_mask_3d
        input_embeddings = input_embeddings + codec_i_embedding

    # ForCausalLMLoss inside talker.forward shifts labels left by 1 internally.
    outputs = raw_model.talker(
        inputs_embeds=input_embeddings,
        attention_mask=attention_mask,
        labels=codec_0_labels,
        output_hidden_states=True,
        use_cache=False,
    )

    hidden_states = outputs.hidden_states[0][-1]
    # Condition the code predictor on h_{p-1} (the hidden state that predicted frame p's codebook-0 token).
    talker_hidden_states = hidden_states[:, :-1][codec_mask[:, 1:]]
    talker_codec_ids = codec_ids[codec_mask]

    sub_talker_logits, sub_talker_loss = raw_model.talker.forward_sub_talker_finetune(
        talker_codec_ids, talker_hidden_states
    )

    loss = outputs.loss + 0.3 * sub_talker_loss
    return loss, outputs.loss, sub_talker_loss, speaker_embedding


class _SFTForwardWrapper(torch.nn.Module):
    """Routes SFT forward calls through Module.__call__ so Accelerate DDP/autocast hooks execute properly."""

    def __init__(self, tts_model: torch.nn.Module):
        super().__init__()
        self.tts_model = tts_model

    def forward(self, batch):
        return compute_sft_step(self.tts_model, batch)


def _resolve_dialect_value(cli_language, train_data, talker_config):
    raw_lang_map = talker_config.get("codec_language_id") or {}
    dialect_lookup = {str(k).lower(): k for k in raw_lang_map.keys()}

    if cli_language is not None:
        lang_key = cli_language.strip().lower()
        if "dialect" in lang_key and lang_key in dialect_lookup:
            return dialect_lookup[lang_key]
        return False

    row_langs = {
        str(row.get("language", "Auto")).strip().lower()
        for row in train_data
        if str(row.get("language", "Auto")).strip().lower() not in ("", "auto")
    }
    if len(row_langs) == 1:
        only_lang = next(iter(row_langs))
        if "dialect" in only_lang and only_lang in dialect_lookup:
            return dialect_lookup[only_lang]
    return False


def _ignore_root_safetensors(root_dir: str):
    abs_root = os.path.abspath(root_dir)

    def _ignore(dirpath, names):
        if os.path.abspath(dirpath) != abs_root:
            return []
        return [
            n
            for n in names
            if n in ("model.safetensors", "model.safetensors.index.json")
            or (n.startswith("model-") and n.endswith(".safetensors"))
        ]

    return _ignore


def train():
    global target_speaker_embedding
    target_speaker_embedding = None

    args = build_arg_parser().parse_args()

    accelerator = Accelerator(
        gradient_accumulation_steps=4,
        mixed_precision="bf16",
        log_with="tensorboard",
        project_dir=args.output_model_path,
    )

    MODEL_PATH = args.init_model_path

    qwen3tts = Qwen3TTSModel.from_pretrained(
        MODEL_PATH,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_implementation,
    )
    config = AutoConfig.from_pretrained(MODEL_PATH)

    if qwen3tts.model.speaker_encoder is None:
        raise ValueError(
            f"Loaded model from {MODEL_PATH!r} has speaker_encoder=None (tts_model_type={qwen3tts.model.tts_model_type!r}). "
            "SFT requires a Base checkpoint containing speaker_encoder weights."
        )
    qwen3tts.model.speaker_encoder.requires_grad_(False)
    qwen3tts.model.speaker_encoder.eval()

    with open(args.train_jsonl, "r", encoding="utf-8") as f:
        train_data = [json.loads(line) for line in f if line.strip()]
    if len(train_data) == 0:
        raise ValueError(f"Training JSONL {args.train_jsonl!r} is empty.")

    if args.icl_mode:
        missing_ref_codes = [row for row in train_data if row.get("ref_audio_codes") is None]
        if missing_ref_codes:
            if qwen3tts.model.speech_tokenizer is None:
                raise ValueError(
                    "ICL mode requires 'ref_audio_codes' in train_jsonl or a loaded speech_tokenizer to encode 'ref_audio'."
                )
            ref_code_cache = {}
            for row in missing_ref_codes:
                ref_audio = row["ref_audio"]
                cache_key = ref_audio if isinstance(ref_audio, str) else None
                if cache_key is not None and cache_key in ref_code_cache:
                    row["ref_audio_codes"] = ref_code_cache[cache_key]
                else:
                    enc = qwen3tts.model.speech_tokenizer.encode(ref_audio)
                    codes = enc.audio_codes[0].cpu().tolist()
                    if cache_key is not None:
                        ref_code_cache[cache_key] = codes
                    row["ref_audio_codes"] = codes

    dataset = TTSDataset(
        train_data,
        qwen3tts.processor,
        config,
        language=args.language,
        icl_mode=args.icl_mode,
    )
    train_dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, collate_fn=dataset.collate_fn)

    wrapped_model = _SFTForwardWrapper(qwen3tts.model)
    trainable_params = [p for p in wrapped_model.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=0.01)

    model, optimizer, train_dataloader = accelerator.prepare(
        wrapped_model, optimizer, train_dataloader
    )

    num_epochs = args.num_epochs
    model.train()
    accelerator.unwrap_model(model).tts_model.speaker_encoder.eval()

    local_model_path = None

    for epoch in range(num_epochs):
        model.train()
        raw_tts_model = accelerator.unwrap_model(model).tts_model
        raw_tts_model.speaker_encoder.eval()

        spk_sum = None
        spk_norm_sum = None
        spk_count = 0

        for step, batch in enumerate(train_dataloader):
            with accelerator.accumulate(model):
                with accelerator.autocast():
                    loss, _, _, speaker_embedding = model(batch)

                spk_fp32 = speaker_embedding.detach().float()
                batch_sum = spk_fp32.sum(dim=0)
                batch_norm_sum = torch.linalg.vector_norm(spk_fp32, dim=-1).sum()
                spk_sum = batch_sum if spk_sum is None else (spk_sum + batch_sum)
                spk_norm_sum = batch_norm_sum if spk_norm_sum is None else (spk_norm_sum + batch_norm_sum)
                spk_count += int(spk_fp32.size(0))

                if target_speaker_embedding is None:
                    target_speaker_embedding = speaker_embedding[:1].detach().clone()

                accelerator.backward(loss)

                if accelerator.sync_gradients:
                    accelerator.clip_grad_norm_(trainable_params, 1.0)

                optimizer.step()
                optimizer.zero_grad()

            if step % 10 == 0:
                accelerator.print(f"Epoch {epoch} | Step {step} | Loss: {loss.item():.4f}")

        if spk_sum is not None and spk_count > 0:
            if accelerator.num_processes > 1:
                count_tensor = torch.tensor([spk_count], device=spk_sum.device, dtype=torch.long)
                spk_sum = accelerator.reduce(spk_sum, reduction="sum")
                spk_norm_sum = accelerator.reduce(spk_norm_sum, reduction="sum")
                spk_count = int(accelerator.reduce(count_tensor, reduction="sum").item())
            mean_spk_vec = compute_norm_preserved_mean_embedding(spk_sum, spk_norm_sum, spk_count)
            target_speaker_embedding = mean_spk_vec.unsqueeze(0)

        accelerator.wait_for_everyone()
        if accelerator.is_main_process:
            if local_model_path is None:
                local_model_path = MODEL_PATH if os.path.isdir(MODEL_PATH) else snapshot_download(MODEL_PATH)

            output_dir = os.path.join(args.output_model_path, f"checkpoint-epoch-{epoch}")
            shutil.copytree(
                local_model_path,
                output_dir,
                dirs_exist_ok=True,
                copy_function=shutil.copyfile,
                ignore=_ignore_root_safetensors(local_model_path),
            )

            input_config_file = os.path.join(local_model_path, "config.json")
            output_config_file = os.path.join(output_dir, "config.json")
            with open(input_config_file, "r", encoding="utf-8") as f:
                config_dict = json.load(f)

            keep_base = bool(args.keep_base_icl or args.icl_mode)
            if not keep_base:
                speaker_key = args.speaker_name.lower()
                config_dict["tts_model_type"] = "custom_voice"
                talker_config = config_dict.get("talker_config", {})
                talker_config["spk_id"] = {
                    speaker_key: 3000
                }
                dialect_value = _resolve_dialect_value(args.language, train_data, talker_config)
                talker_config["spk_is_dialect"] = {
                    speaker_key: dialect_value
                }
                config_dict["talker_config"] = talker_config

            with open(output_config_file, "w", encoding="utf-8") as f:
                json.dump(config_dict, f, indent=2, ensure_ascii=False)

            unwrapped_tts_model = accelerator.unwrap_model(model).tts_model
            state_dict = {k: v.detach().to("cpu") for k, v in unwrapped_tts_model.state_dict().items()}

            if not keep_base:
                drop_prefix = "speaker_encoder"
                keys_to_drop = [k for k in state_dict.keys() if k.startswith(drop_prefix)]
                for k in keys_to_drop:
                    del state_dict[k]

                weight = state_dict["talker.model.codec_embedding.weight"]
                state_dict["talker.model.codec_embedding.weight"][3000] = (
                    target_speaker_embedding[0].detach().to(device=weight.device, dtype=weight.dtype)
                )

            save_path = os.path.join(output_dir, "model.safetensors")
            save_file(state_dict, save_path)
        accelerator.wait_for_everyone()


if __name__ == "__main__":
    train()
