#!/usr/bin/env python3
"""1-step QLoRA (NF4 4-bit + BF16 LoRA) compatibility & peak-VRAM probe for Qwen3.8-27B-PEAR on 1x RTX 4090 48GB."""

from __future__ import annotations

import argparse
import gc
import importlib
import math
import time


def check_packages() -> dict[str, str]:
    pkgs = [
        "torch",
        "transformers",
        "accelerate",
        "peft",
        "bitsandbytes",
        "trl",
        "liger_kernel",
        "fla",
        "causal_conv1d",
        "flash_attn",
    ]
    versions: dict[str, str] = {}
    print("=== Package Versions ===")
    for pkg in pkgs:
        try:
            mod = importlib.import_module(pkg)
            ver = str(getattr(mod, "__version__", "installed"))
        except Exception as exc:
            ver = f"MISSING ({type(exc).__name__})"
        versions[pkg] = ver
        print(f"  {pkg:16s}: {ver}")
    return versions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="/opt/pear_work/models/Qwen3.8-27B-PEAR")
    parser.add_argument("--seq-lens", type=int, nargs="+", default=[4096, 8192, 16384])
    parser.add_argument("--num-images", type=int, default=4, help="Synthetic 480x480 camera frames per sample")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--attn-impl", default="flash_attention_2")
    args = parser.parse_args()

    check_packages()

    import numpy as np
    import torch
    from PIL import Image
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    assert torch.cuda.is_available(), "CUDA GPU is required"
    dev_name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"\n=== GPU: {dev_name} ({total_gb:.2f} GiB) ===")

    t0 = time.monotonic()
    processor = AutoProcessor.from_pretrained(args.model, trust_remote_code=True)
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        llm_int8_skip_modules=["visual", "lm_head", "A_log", "dt_bias"],
    )
    model = AutoModelForImageTextToText.from_pretrained(
        args.model,
        trust_remote_code=True,
        quantization_config=bnb_cfg,
        torch_dtype=torch.bfloat16,
        attn_implementation=args.attn_impl,
        device_map={"": 0},
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    load_s = time.monotonic() - t0
    base_mem_gb = torch.cuda.memory_allocated(0) / (1024**3)
    print(f"Loaded NF4 + LoRA in {load_s:.1f}s | Static VRAM: {base_mem_gb:.2f} GiB")

    try:
        import bitsandbytes as bnb

        optimizer = bnb.optim.AdamW8bit(
            [p for p in model.parameters() if p.requires_grad], lr=1e-4
        )
        opt_name = "AdamW8bit"
    except Exception:
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
        opt_name = "torch.AdamW"
    print(f"Optimizer: {opt_name}\n")

    # Build base multimodal prompt with realistic 480x480 camera frames
    images = [
        Image.fromarray(np.random.randint(0, 255, (480, 480, 3), dtype=np.uint8))
        for _ in range(args.num_images)
    ]
    user_content = [{"type": "text", "text": "Control the robot based on camera frames."}]
    for i in range(args.num_images):
        user_content.append({"type": "text", "text": f"[cam_{i}]"})
        user_content.append({"type": "image"})

    for target_len in args.seq_lens:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(0)

        # Pad assistant text to approximate target_len tokens
        filler_words = " ".join(["move"] * max(16, target_len - args.num_images * 260))
        messages = [
            {"role": "system", "content": "You are controlling a robot."},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": f"<think>\n{filler_words}\n</think>\n```json\n{{\"arm\": {{\"x\": 1}}}}\n```"},
        ]
        prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        batch = processor(text=[prompt], images=images, return_tensors="pt")
        # Trim to exact target_len if slightly over (keeping image tokens intact at the front)
        if batch["input_ids"].shape[1] > target_len:
            batch["input_ids"] = batch["input_ids"][:, :target_len]
            batch["attention_mask"] = batch["attention_mask"][:, :target_len]
        actual_len = int(batch["input_ids"].shape[1])
        batch = {k: v.to(0) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
        batch["labels"] = batch["input_ids"].clone()

        step_t0 = time.monotonic()
        try:
            optimizer.zero_grad(set_to_none=True)
            out = model(**batch)
            loss = out.loss
            loss.backward()
            grad_norm = sum(
                float(p.grad.detach().float().norm().item())
                for p in model.parameters()
                if p.requires_grad and p.grad is not None
            )
            optimizer.step()
            torch.cuda.synchronize()
            step_s = time.monotonic() - step_t0
            peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
            loss_val = float(loss.detach().float().item())
            status = "PASS" if (math.isfinite(loss_val) and grad_norm > 0.0) else "WARN_NAN_OR_ZERO_GRAD"
            print(
                f"[seq={actual_len:5d}, imgs={args.num_images}] {status} | "
                f"loss={loss_val:.4f} | grad_norm={grad_norm:.2f} | "
                f"peak_vram={peak_gb:.2f}/{total_gb:.2f} GiB | step={step_s:.2f}s"
            )
        except torch.cuda.OutOfMemoryError:
            peak_gb = torch.cuda.max_memory_allocated(0) / (1024**3)
            print(f"[seq={actual_len:5d}, imgs={args.num_images}] OOM (peak={peak_gb:.2f} GiB)")
            optimizer.zero_grad(set_to_none=True)
            del batch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception as exc:
            print(f"[seq={actual_len:5d}, imgs={args.num_images}] ERROR: {type(exc).__name__}: {exc}")
            raise


if __name__ == "__main__":
    main()
