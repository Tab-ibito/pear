#!/usr/bin/env python3
"""Single-GPU (RTX 4090 48GB) 4-bit QLoRA Turn-Level Anti-Overthinking SimPO + SFT Trainer for Qwen3.8-27B-PEAR.

Key design choices:
  1. LoRA targets Attention + MLP ONLY (``q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj``),
     leaving Gated DeltaNet's sensitive recurrent gate projections (``in_proj_a/b/z``) untouched.
  2. Exact memory-halving SimPO decomposition: computes ``r_l`` under ``torch.no_grad()``, then runs separate
     forward+backward on ``chosen`` and ``rejected`` with exact analytical chain-rule weights so peak VRAM stays
     identical to single-sequence SFT (<= 42 GiB on 4090 48GB) with zero approximation error.
  3. On ``rejected``, loss is masked strictly to the final overthinking turn (not earlier valid turns), directly
     suppressing blind rumination spirals while SFT regularization anchors concise successful reasoning & JSON syntax.

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /opt/pear_work/envs/verl/bin/python scripts/train_qlora_simpo.py \
      --model /opt/pear_work/models/Qwen3.8-27B-PEAR \
      --pairs /opt/pear_work/datasets/simpo_v1/simpo_pairs.jsonl \
      --out-dir /opt/pear_work/runs/qlora_simpo_v1 \
      --epochs 3 --lr 3e-5 --beta 2.0 --gamma 0.5 --sft-weight 1.0 --grad-accum 4
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_qlora_rft import _build_assistant_only_labels, _cosine_lr, _prepare_sample

ATTN_MLP_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def _build_last_assistant_turn_labels(
    input_ids: torch.Tensor,
    asst_prefix_ids: list[int],
    im_end_id: int,
) -> torch.Tensor:
    """Masks everything to -100 except the LAST assistant turn (the overthinking spiral turn)."""
    ids = input_ids[0].tolist()
    labels = [-100] * len(ids)
    plen = len(asst_prefix_ids)
    last_start = -1
    for i in range(len(ids) - plen + 1):
        if ids[i : i + plen] == asst_prefix_ids:
            last_start = i + plen
    if last_start >= 0:
        j = last_start
        while j < len(ids):
            labels[j] = ids[j]
            if ids[j] == im_end_id:
                break
            j += 1
    return torch.tensor([labels], dtype=torch.long, device=input_ids.device)


def _chunked_avg_logprob(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Returns exact mean log-probability over unmasked tokens (= -chunked_ce_loss)."""
    shift_h = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
    shift_y = labels[:, 1:].contiguous().view(-1)
    valid_tokens = (shift_y != -100).sum().clamp(min=1)
    total_nll = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    for start in range(0, shift_h.size(0), chunk_size):
        end = min(start + chunk_size, shift_h.size(0))
        y_chunk = shift_y[start:end]
        if (y_chunk != -100).any():
            logits = lm_head(shift_h[start:end]).float()
            total_nll = total_nll + torch.nn.functional.cross_entropy(
                logits, y_chunk, ignore_index=-100, reduction="sum"
            )
    return -(total_nll / valid_tokens)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-bit QLoRA Turn-Level Anti-Overthinking SimPO + SFT trainer.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--pairs", required=True, help="Path to simpo_pairs.jsonl from build_simpo_dataset.py.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--beta", type=float, default=2.0)
    parser.add_argument("--gamma", type=float, default=0.5)
    parser.add_argument("--sft-weight", type=float, default=1.0)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--ce-chunk-size", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=20480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = [json.loads(l) for l in open(args.pairs) if l.strip()]
    if not pairs:
        raise RuntimeError(f"Empty pairs file: {args.pairs}")
    print(f"Loaded {len(pairs)} SimPO pairs from {args.pairs}", flush=True)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tokenizer = processor.tokenizer
    asst_prefix_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_id = tokenizer.encode("<|im_end|>", add_special_tokens=False)[0]

    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["visual", "lm_head", "mtp"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        quantization_config=bnb_cfg,
        device_map={"": 0},
        dtype=torch.bfloat16,
        attn_implementation="flash_attention_2",
        trust_remote_code=True,
    )
    print(f"Loaded 4-bit base model in {time.time() - t0:.1f}s | alloc={torch.cuda.memory_allocated() / 1024**3:.2f} GiB", flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=0.0,
        bias="none",
        target_modules=ATTN_MLP_TARGETS,
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.train()
    model.print_trainable_parameters()

    lm_head = model.get_output_embeddings()
    base_backbone = model.base_model.model.model
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_opt_steps = max(1, math.ceil(len(pairs) * args.epochs / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))
    print(
        f"SimPO plan: epochs={args.epochs}, pairs={len(pairs)}, grad_accum={args.grad_accum}, opt_steps={total_opt_steps}, "
        f"beta={args.beta}, gamma={args.gamma}, sft_w={args.sft_weight}, lr={args.lr}, targets={ATTN_MLP_TARGETS}",
        flush=True,
    )

    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    log_path = out_dir / "train_log.jsonl"

    opt_step = 0
    accum_count = 0
    optim.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(pairs)))
        random.shuffle(order)
        ep_simpo: list[float] = []
        ep_sft: list[float] = []
        ep_margin: list[float] = []

        for step_in_epoch, p_idx in enumerate(order, start=1):
            pair = pairs[p_idx]
            st = time.time()

            batch_w, seq_w = _prepare_sample(pair["chosen"], Path(pair["chosen_root"]), processor)
            batch_l, seq_l = _prepare_sample(pair["rejected"], Path(pair["rejected_root"]), processor)
            if seq_w > args.max_seq_len or seq_l > args.max_seq_len:
                print(f"  [SKIP] seq_w={seq_w}, seq_l={seq_l} > {args.max_seq_len}", flush=True)
                continue

            torch.cuda.reset_peak_memory_stats()

            # Step 1: fast no_grad forward on rejected to obtain exact scalar r_l
            batch_l_gpu = {k: v.to(0) for k, v in batch_l.items()}
            labels_l = _build_last_assistant_turn_labels(batch_l_gpu["input_ids"], asst_prefix_ids, im_end_id)
            n_sup_l = int((labels_l != -100).sum().item())
            if n_sup_l == 0:
                continue
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_l_ng = base_backbone(**batch_l_gpu, use_cache=False, return_dict=True)
                r_l_val = float(_chunked_avg_logprob(lm_head, out_l_ng.last_hidden_state, labels_l, args.ce_chunk_size).item())
            del out_l_ng, batch_l_gpu, labels_l
            torch.cuda.empty_cache()

            # Step 2: forward + exact weighted backward on chosen
            batch_w_gpu = {k: v.to(0) for k, v in batch_w.items()}
            labels_w = _build_assistant_only_labels(batch_w_gpu["input_ids"], asst_prefix_ids, im_end_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_w = base_backbone(**batch_w_gpu, use_cache=False, return_dict=True)
                r_w = _chunked_avg_logprob(lm_head, out_w.last_hidden_state, labels_w, args.ce_chunk_size)

            r_w_val = float(r_w.item())
            margin = r_w_val - r_l_val
            u = args.beta * margin - args.gamma
            p_neg = 1.0 / (1.0 + math.exp(min(50.0, max(-50.0, u))))  # sigmoid(-u)
            simpo_loss_val = math.log1p(math.exp(-min(50.0, max(-50.0, u))))
            sft_loss_val = -r_w_val

            coeff_w = -(args.beta * p_neg + args.sft_weight) / args.grad_accum
            (coeff_w * r_w).backward()
            del out_w, r_w, batch_w_gpu, labels_w
            torch.cuda.empty_cache()

            # Step 3: forward + exact weighted backward on rejected overthinking turn
            batch_l_gpu = {k: v.to(0) for k, v in batch_l.items()}
            labels_l = _build_last_assistant_turn_labels(batch_l_gpu["input_ids"], asst_prefix_ids, im_end_id)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out_l = base_backbone(**batch_l_gpu, use_cache=False, return_dict=True)
                r_l = _chunked_avg_logprob(lm_head, out_l.last_hidden_state, labels_l, args.ce_chunk_size)

            coeff_l = (+args.beta * p_neg) / args.grad_accum
            (coeff_l * r_l).backward()
            del out_l, r_l, batch_l_gpu, labels_l

            accum_count += 1
            ep_simpo.append(simpo_loss_val)
            ep_sft.append(sft_loss_val)
            ep_margin.append(margin)

            grad_norm: float | None = None
            cur_lr: float | None = None
            is_last = epoch == args.epochs and step_in_epoch == len(order)
            if accum_count >= args.grad_accum or is_last:
                cur_lr = _cosine_lr(opt_step, total_opt_steps, warmup_steps, args.lr)
                for pg in optim.param_groups:
                    pg["lr"] = cur_lr
                grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, args.max_grad_norm))
                optim.step()
                optim.zero_grad(set_to_none=True)
                opt_step += 1
                accum_count = 0

            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            dt = time.time() - st
            rec = {
                "epoch": epoch,
                "step_in_epoch": step_in_epoch,
                "opt_step": opt_step,
                "chosen_id": pair["chosen"]["id"],
                "rejected_id": pair["rejected"]["id"],
                "seq_w": seq_w,
                "seq_l": seq_l,
                "r_w": round(r_w_val, 5),
                "r_l": round(r_l_val, 5),
                "margin": round(margin, 5),
                "simpo_loss": round(simpo_loss_val, 5),
                "sft_loss": round(sft_loss_val, 5),
                "grad_norm": None if grad_norm is None else round(grad_norm, 4),
                "lr": None if cur_lr is None else round(cur_lr, 8),
                "peak_vram_gb": round(peak_gb, 2),
                "seconds": round(dt, 1),
            }
            with open(log_path, "a") as lf:
                lf.write(json.dumps(rec) + "\n")

            gn_s = f"{grad_norm:.3f}" if grad_norm is not None else "-"
            print(
                f"ep={epoch}/{args.epochs} [{step_in_epoch:2d}/{len(order)}] opt={opt_step:2d} | "
                f"seq=({seq_w:5d},{seq_l:5d}) | r_w={r_w_val:.3f} r_l={r_l_val:.3f} m={margin:+.3f} | "
                f"simpo={simpo_loss_val:.3f} sft={sft_loss_val:.3f} gn={gn_s} | vram={peak_gb:.2f}GiB | {dt:.1f}s",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

        print(
            f"=== Epoch {epoch} done | mean_simpo={sum(ep_simpo)/max(1,len(ep_simpo)):.4f} "
            f"| mean_sft={sum(ep_sft)/max(1,len(ep_sft)):.4f} | mean_margin={sum(ep_margin)/max(1,len(ep_margin)):+.4f} ===",
            flush=True,
        )
        model.save_pretrained(out_dir / f"lora_epoch{epoch}")

    final_dir = out_dir / "lora_final"
    model.save_pretrained(final_dir)
    print(f"ALL DONE | saved final SimPO LoRA adapter to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
