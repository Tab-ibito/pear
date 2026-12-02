#!/usr/bin/env python3
"""Single-GPU (RTX 4090 48GB) 4-bit NF4 QLoRA Rejection-Sampling SFT (RFT) trainer for Qwen3.8-27B-PEAR.

Trains strictly on assistant-generated tokens (<think>...</think> + JSON action + <|im_end|>) across full
multi-turn multimodal PEAR episodes, keeping the inference protocol 100% No-harness.

Usage:
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  /opt/pear_work/envs/verl/bin/python scripts/train_qlora_rft.py \
      --model /opt/pear_work/models/Qwen3.8-27B-PEAR \
      --dataset /opt/pear_work/datasets/rft_bestofn_v1/train.jsonl \
      --out-dir /opt/pear_work/runs/qlora_rft_v1 \
      --epochs 3 --lr 5e-5 --grad-accum 4 --lora-r 16 --ce-chunk-size 256
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import bitsandbytes as bnb
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig


def _build_assistant_only_labels(
    input_ids: torch.Tensor,
    asst_prefix_ids: list[int],
    im_end_id: int,
) -> torch.Tensor:
    """Masks everything to -100 except assistant-generated spans (between ``<|im_start|>assistant\\n`` and ``<|im_end|>``)."""
    ids = input_ids[0].tolist()
    labels = [-100] * len(ids)
    plen = len(asst_prefix_ids)
    i = 0
    n = len(ids)
    while i <= n - plen:
        if ids[i : i + plen] == asst_prefix_ids:
            j = i + plen
            while j < n:
                labels[j] = ids[j]
                if ids[j] == im_end_id:
                    j += 1
                    break
                j += 1
            i = j
        else:
            i += 1
    return torch.tensor([labels], dtype=torch.long, device=input_ids.device)


def _prepare_sample(
    record: dict[str, Any],
    data_root: Path,
    processor: Any,
) -> tuple[dict[str, torch.Tensor], int]:
    """Loads turn images, renders exact Qwen3.8 chat template (preserve_thinking=True), and tokenizes."""
    images: list[Image.Image] = []
    messages: list[dict[str, Any]] = []
    for msg in record["messages"]:
        if isinstance(msg.get("content"), list):
            new_blocks: list[dict[str, Any]] = []
            for blk in msg["content"]:
                if blk.get("type") == "image":
                    img = Image.open(data_root / blk["image"]).convert("RGB")
                    images.append(img)
                    new_blocks.append({"type": "image", "image": img})
                else:
                    new_blocks.append(blk)
            messages.append({"role": msg["role"], "content": new_blocks})
        else:
            messages.append(msg)

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        enable_thinking=True,
        preserve_thinking=True,
    )
    batch = processor(text=[text], images=images if images else None, return_tensors="pt")
    seq_len = int(batch["input_ids"].size(1))
    return batch, seq_len


def _chunked_ce_loss(
    lm_head: torch.nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    shift_h = hidden_states[:, :-1, :].contiguous().view(-1, hidden_states.size(-1))
    shift_y = labels[:, 1:].contiguous().view(-1)
    valid_tokens = (shift_y != -100).sum().clamp(min=1)
    total_loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
    for start in range(0, shift_h.size(0), chunk_size):
        end = min(start + chunk_size, shift_h.size(0))
        y_chunk = shift_y[start:end]
        if (y_chunk != -100).any():
            logits = lm_head(shift_h[start:end]).float()
            total_loss = total_loss + torch.nn.functional.cross_entropy(
                logits, y_chunk, ignore_index=-100, reduction="sum"
            )
    return total_loss / valid_tokens


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.1) -> float:
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def main() -> None:
    parser = argparse.ArgumentParser(description="4-bit QLoRA RFT trainer for Qwen3.8-27B-PEAR on 1x RTX 4090 48GB.")
    parser.add_argument("--model", required=True, help="Base BF16 model path.")
    parser.add_argument("--dataset", required=True, help="Path to train.jsonl produced by build_rft_dataset.py.")
    parser.add_argument("--out-dir", required=True, help="Output directory for LoRA checkpoints and logs.")
    parser.add_argument("--resume-lora", default="", help="Optional existing LoRA adapter path to resume from.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--ce-chunk-size", type=int, default=256)
    parser.add_argument("--max-seq-len", type=int, default=20480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_path = Path(args.dataset)
    data_root = dataset_path.parent

    records = [json.loads(line) for line in open(dataset_path) if line.strip()]
    if not records:
        raise RuntimeError(f"Empty dataset: {dataset_path}")
    print(f"Loaded {len(records)} training episodes from {dataset_path}", flush=True)

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    tokenizer = processor.tokenizer
    asst_prefix_ids = tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)
    im_end_ids = tokenizer.encode("<|im_end|>", add_special_tokens=False)
    assert len(im_end_ids) == 1, f"Expected single <|im_end|> token, got {im_end_ids}"
    im_end_id = im_end_ids[0]
    print(f"Assistant mask markers: prefix={asst_prefix_ids}, im_end={im_end_id}", flush=True)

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
    print(
        f"Loaded 4-bit base model in {time.time() - t0:.1f}s | alloc={torch.cuda.memory_allocated() / 1024**3:.2f} GiB",
        flush=True,
    )

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    if args.resume_lora:
        model = PeftModel.from_pretrained(model, args.resume_lora, is_trainable=True)
    else:
        l0 = {n.split(".")[-1] for n, m in model.named_modules() if ".layers.0." in n and "Linear" in type(m).__name__}
        l3 = {n.split(".")[-1] for n, m in model.named_modules() if ".layers.3." in n and "Linear" in type(m).__name__}
        target_modules = sorted((l0 | l3) - {"lm_head"})
        lora_cfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            bias="none",
            target_modules=target_modules,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_cfg)

    model.train()
    model.print_trainable_parameters()

    lm_head = model.get_output_embeddings()
    base_backbone = model.base_model.model.model
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optim = bnb.optim.AdamW8bit(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    total_micro_steps = len(records) * args.epochs
    total_opt_steps = max(1, math.ceil(total_micro_steps / args.grad_accum))
    warmup_steps = max(1, int(total_opt_steps * args.warmup_ratio))
    print(
        f"Training plan: epochs={args.epochs}, samples={len(records)}, grad_accum={args.grad_accum}, "
        f"opt_steps={total_opt_steps}, warmup={warmup_steps}, lr={args.lr}",
        flush=True,
    )

    (out_dir / "train_args.json").write_text(json.dumps(vars(args), indent=2))
    log_path = out_dir / "train_log.jsonl"

    opt_step = 0
    accum_count = 0
    accum_loss = 0.0
    sanitized_logged = False
    optim.zero_grad(set_to_none=True)

    for epoch in range(1, args.epochs + 1):
        order = list(range(len(records)))
        random.shuffle(order)
        epoch_losses: list[float] = []

        for step_in_epoch, rec_idx in enumerate(order, start=1):
            rec = records[rec_idx]
            st = time.time()
            batch, seq_len = _prepare_sample(rec, data_root, processor)
            if seq_len > args.max_seq_len:
                print(f"  [SKIP] {rec['id']} seq_len={seq_len} > max_seq_len={args.max_seq_len}", flush=True)
                continue

            batch = {k: v.to(0) for k, v in batch.items()}
            labels = _build_assistant_only_labels(batch["input_ids"], asst_prefix_ids, im_end_id)
            n_sup = int((labels != -100).sum().item())
            if n_sup == 0:
                print(f"  [SKIP] {rec['id']} has 0 supervised assistant tokens", flush=True)
                continue

            if not sanitized_logged:
                sup_ids = batch["input_ids"][0][labels[0] != -100].tolist()
                print(
                    f"Mask sanity check ({rec['id']}): supervised={n_sup}/{seq_len} ({100.0 * n_sup / seq_len:.1f}%)\n"
                    f"  first_30_sup: {tokenizer.decode(sup_ids[:30])!r}\n"
                    f"  last_30_sup : {tokenizer.decode(sup_ids[-30:])!r}",
                    flush=True,
                )
                sanitized_logged = True

            torch.cuda.reset_peak_memory_stats()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = base_backbone(**batch, use_cache=False, return_dict=True)
                loss = _chunked_ce_loss(lm_head, out.last_hidden_state, labels, chunk_size=args.ce_chunk_size)

            loss_val = float(loss.item())
            (loss / args.grad_accum).backward()
            del out, loss, batch, labels
            accum_count += 1
            accum_loss += loss_val
            epoch_losses.append(loss_val)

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
                accum_loss = 0.0

            peak_gb = torch.cuda.max_memory_allocated() / 1024**3
            dt = time.time() - st
            log_rec = {
                "epoch": epoch,
                "step_in_epoch": step_in_epoch,
                "opt_step": opt_step,
                "id": rec["id"],
                "seq_len": seq_len,
                "sup_tokens": n_sup,
                "loss": round(loss_val, 5),
                "grad_norm": None if grad_norm is None else round(grad_norm, 4),
                "lr": None if cur_lr is None else round(cur_lr, 8),
                "peak_vram_gb": round(peak_gb, 2),
                "seconds": round(dt, 1),
            }
            with open(log_path, "a") as lf:
                lf.write(json.dumps(log_rec) + "\n")

            gn_s = f"{grad_norm:.3f}" if grad_norm is not None else "-"
            print(
                f"ep={epoch}/{args.epochs} [{step_in_epoch:3d}/{len(order)}] opt={opt_step:3d} | "
                f"{rec['id']} seq={seq_len:5d} sup={n_sup:5d} | loss={loss_val:.4f} gn={gn_s} | "
                f"vram={peak_gb:.2f}GiB | {dt:.1f}s",
                flush=True,
            )
            gc.collect()
            torch.cuda.empty_cache()

        mean_ep_loss = sum(epoch_losses) / max(1, len(epoch_losses))
        ckpt_dir = out_dir / f"lora_epoch{epoch}"
        model.save_pretrained(ckpt_dir)
        print(f"=== Epoch {epoch} done | mean_loss={mean_ep_loss:.4f} | saved {ckpt_dir} ===", flush=True)

    final_dir = out_dir / "lora_final"
    model.save_pretrained(final_dir)
    print(f"ALL DONE | saved final LoRA adapter to {final_dir}", flush=True)


if __name__ == "__main__":
    main()
