#!/usr/bin/env python3
"""Shard-by-shard streaming LoRA merger for Qwen3.8-27B-PEAR (low RAM, supports BF16 or vLLM-ready dynamic FP8).

Merges a PEFT LoRA adapter (``adapter_model.safetensors`` + ``adapter_config.json``) into the base safetensors
checkpoint one shard at a time:
  - ``--format bf16``: saves full BF16 weights (~52 GB).
  - ``--format fp8``: quantizes merged 2D linear weights inside ``model.language_model.layers.*`` to
    ``float8_e4m3fn`` with per-tensor ``weight_scale`` (~27 GB, fits on 32 GB free disk and loads directly in vLLM).

Usage:
  /opt/pear_work/envs/verl/bin/python scripts/merge_lora_model.py \
      --base-model /opt/pear_work/models/Qwen3.8-27B-PEAR \
      --lora-dir /opt/pear_work/runs/qlora_rft_v1/lora_final \
      --out-dir /opt/pear_work/models/Qwen3.8-27B-PEAR-RFT-v1-FP8 \
      --format fp8
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FP8_MAX = float(torch.finfo(torch.float8_e4m3fn).max)
FP8_SKIP_PREFIXES = ("model.visual.", "visual.", "lm_head", "mtp.")


def _should_quantize_fp8(key: str, tensor: torch.Tensor) -> bool:
    if tensor.ndim != 2 or not key.endswith(".weight"):
        return False
    if any(key.startswith(p) for p in FP8_SKIP_PREFIXES):
        return False
    return key.startswith("model.language_model.layers.")


def _quantize_per_tensor_fp8(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w_fp32.abs().amax().clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.float32)
    q = (w_fp32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-merge PEFT LoRA into Qwen3.8-27B-PEAR (BF16 or FP8).")
    parser.add_argument("--base-model", required=True, help="Base BF16 model directory.")
    parser.add_argument("--lora-dir", required=True, help="PEFT LoRA adapter directory.")
    parser.add_argument("--out-dir", required=True, help="Output merged model directory.")
    parser.add_argument("--format", choices=("bf16", "fp8"), default="fp8", help="Output weight format.")
    args = parser.parse_args()

    t0 = time.time()
    base_dir = Path(args.base_model)
    lora_dir = Path(args.lora_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    adapter_cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    r = float(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / r
    print(f"LoRA config: r={r}, alpha={alpha}, scaling={scaling:.4f} | output format={args.format}", flush=True)

    # Load all LoRA A/B pairs into CPU memory (~450 MB)
    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with safe_open(str(lora_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as lf:
        all_keys = list(lf.keys())
        for k in all_keys:
            if k.endswith(".lora_A.weight"):
                b_key = k[: -len(".lora_A.weight")] + ".lora_B.weight"
                base_key = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
                lora_pairs[base_key] = (lf.get_tensor(k).float(), lf.get_tensor(b_key).float())
    print(f"Loaded {len(lora_pairs)} LoRA pairs from {lora_dir}", flush=True)

    index_path = base_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index_data["weight_map"]
    shards = sorted(set(weight_map.values()))

    new_weight_map: dict[str, str] = {}
    total_size_bytes = 0
    merged_count = 0
    quantized_count = 0

    for s_idx, shard_name in enumerate(shards, start=1):
        st = time.time()
        in_shard = base_dir / shard_name
        out_tensors: dict[str, torch.Tensor] = {}
        with safe_open(str(in_shard), framework="pt", device="cpu") as sf:
            for key in sf.keys():
                tensor = sf.get_tensor(key)
                if key in lora_pairs:
                    lora_a, lora_b = lora_pairs[key]
                    w_fp32 = tensor.float() + (lora_b @ lora_a) * scaling
                    merged_count += 1
                else:
                    w_fp32 = None

                if args.format == "fp8" and _should_quantize_fp8(key, tensor):
                    if w_fp32 is None:
                        w_fp32 = tensor.float()
                    q, scale = _quantize_per_tensor_fp8(w_fp32)
                    scale_key = key[: -len(".weight")] + ".weight_scale"
                    out_tensors[key] = q
                    out_tensors[scale_key] = scale
                    new_weight_map[key] = shard_name
                    new_weight_map[scale_key] = shard_name
                    total_size_bytes += q.numel() * q.element_size() + scale.numel() * scale.element_size()
                    quantized_count += 1
                else:
                    out_t = w_fp32.to(tensor.dtype) if w_fp32 is not None else tensor
                    out_tensors[key] = out_t
                    new_weight_map[key] = shard_name
                    total_size_bytes += out_t.numel() * out_t.element_size()

        save_file(out_tensors, str(out_dir / shard_name))
        print(
            f"  [{s_idx:2d}/{len(shards)}] {shard_name} done in {time.time() - st:.1f}s "
            f"(merged={merged_count}, fp8={quantized_count})",
            flush=True,
        )

    assert merged_count == len(lora_pairs), f"Expected to merge {len(lora_pairs)} keys, got {merged_count}"

    # Write updated safetensors index
    new_index = {
        "metadata": {"total_size": total_size_bytes},
        "weight_map": new_weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))

    # Copy tokenizer, processor, chat template, and config files
    for item in base_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        if item.is_file():
            shutil.copy2(item, out_dir / item.name)

    if args.format == "fp8":
        cfg_path = out_dir / "config.json"
        cfg: dict[str, Any] = json.loads(cfg_path.read_text())
        cfg["quantization_config"] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "modules_to_not_convert": ["model.visual", "visual", "lm_head", "mtp"],
        }
        cfg_path.write_text(json.dumps(cfg, indent=2))

    print(
        f"MERGE COMPLETE in {time.time() - t0:.1f}s | merged={merged_count} | fp8_layers={quantized_count} | "
        f"total_size={total_size_bytes / 1024**3:.2f} GiB -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
