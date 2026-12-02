#!/usr/bin/env python3
"""Shard-by-shard streaming LoRA merger for Qwen3.8-27B-PEAR (supports BF16, blockwise 128x128 FP8, or per-tensor FP8).

Merges a PEFT LoRA adapter (``adapter_model.safetensors`` + ``adapter_config.json``) into the base safetensors
checkpoint one shard at a time (optionally accelerated on GPU):
  - ``--format bf16``: saves full BF16 weights (~52 GB).
  - ``--format fp8_block128`` (recommended): quantizes merged 2D linear weights inside
    ``model.language_model.layers.*`` (whose dims are divisible by 128) to DeepSeek/Qwen-style
    128x128 blockwise ``float8_e4m3fn`` with ``weight_scale_inv`` (~29 GB, near-lossless vs BF16,
    keeps GDN ``in_proj_a/b``, ``visual``, ``lm_head``, ``mtp`` in full native BF16).
  - ``--format fp8_per_tensor``: legacy per-tensor FP8 with scalar ``weight_scale``.

Usage:
  /opt/pear_work/envs/verl/bin/python scripts/merge_lora_model.py \
      --base-model /opt/pear_work/models/Qwen3.8-27B-PEAR \
      --lora-dir /opt/pear_work/runs/qlora_rft_v1/lora_final \
      --out-dir /opt/pear_work/models/Qwen3.8-27B-PEAR-RFT-v1-FP8B128 \
      --format fp8_block128 --device cuda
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


def _should_quantize_fp8(key: str, tensor: torch.Tensor, block_size: int | None) -> bool:
    if tensor.ndim != 2 or not key.endswith(".weight"):
        return False
    if any(key.startswith(p) for p in FP8_SKIP_PREFIXES):
        return False
    if not key.startswith("model.language_model.layers."):
        return False
    if block_size is not None:
        return (tensor.shape[0] % block_size == 0) and (tensor.shape[1] % block_size == 0)
    return True


def _quantize_per_tensor_fp8(w_fp32: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    amax = w_fp32.abs().amax().clamp(min=1e-12)
    scale = (amax / FP8_MAX).to(torch.float32)
    q = (w_fp32 / scale).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    return q, scale


def _quantize_block128_fp8(w_fp32: torch.Tensor, block_size: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = w_fp32.shape
    rb, cb = rows // block_size, cols // block_size
    blocks = w_fp32.view(rb, block_size, cb, block_size).permute(0, 2, 1, 3)  # [rb, cb, B, B]
    amax = blocks.abs().amax(dim=(-2, -1)).clamp(min=1e-12)  # [rb, cb]
    scale_inv = (amax / FP8_MAX).to(torch.float32)  # [rb, cb]
    q_blocks = (blocks / scale_inv.unsqueeze(-1).unsqueeze(-1)).clamp(-FP8_MAX, FP8_MAX).to(torch.float8_e4m3fn)
    q = q_blocks.permute(0, 2, 1, 3).contiguous().view(rows, cols)
    return q, scale_inv.contiguous()


def main() -> None:
    parser = argparse.ArgumentParser(description="Stream-merge PEFT LoRA into Qwen3.8-27B-PEAR (BF16 or FP8).")
    parser.add_argument("--base-model", required=True, help="Base BF16 model directory.")
    parser.add_argument("--lora-dir", required=True, help="PEFT LoRA adapter directory.")
    parser.add_argument("--out-dir", required=True, help="Output merged model directory.")
    parser.add_argument(
        "--format",
        choices=("bf16", "fp8_block128", "fp8_per_tensor"),
        default="fp8_block128",
        help="Output weight format.",
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    t0 = time.time()
    base_dir = Path(args.base_model)
    lora_dir = Path(args.lora_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    adapter_cfg = json.loads((lora_dir / "adapter_config.json").read_text())
    r = float(adapter_cfg["r"])
    alpha = float(adapter_cfg["lora_alpha"])
    scaling = alpha / r
    print(f"LoRA config: r={r}, alpha={alpha}, scaling={scaling:.4f} | format={args.format} | device={dev}", flush=True)

    lora_pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    with safe_open(str(lora_dir / "adapter_model.safetensors"), framework="pt", device="cpu") as lf:
        for k in lf.keys():
            if k.endswith(".lora_A.weight"):
                b_key = k[: -len(".lora_A.weight")] + ".lora_B.weight"
                base_key = k.removeprefix("base_model.model.").removesuffix(".lora_A.weight") + ".weight"
                lora_pairs[base_key] = (lf.get_tensor(k).float(), lf.get_tensor(b_key).float())
    print(f"Loaded {len(lora_pairs)} LoRA pairs from {lora_dir}", flush=True)

    index_path = base_dir / "model.safetensors.index.json"
    index_data = json.loads(index_path.read_text())
    weight_map: dict[str, str] = index_data["weight_map"]
    shards = sorted(set(weight_map.values()))

    block_size = 128 if args.format == "fp8_block128" else None
    new_weight_map: dict[str, str] = {}
    skipped_linear_modules: list[str] = []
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
                has_lora = key in lora_pairs
                quantize = args.format != "bf16" and _should_quantize_fp8(key, tensor, block_size)

                if has_lora or quantize:
                    w_fp32 = tensor.to(dev, dtype=torch.float32)
                    if has_lora:
                        lora_a, lora_b = lora_pairs[key]
                        w_fp32 = w_fp32 + (lora_b.to(dev) @ lora_a.to(dev)) * scaling
                        merged_count += 1
                    if quantize:
                        if args.format == "fp8_block128":
                            q, scale = _quantize_block128_fp8(w_fp32, 128)
                            scale_key = key[: -len(".weight")] + ".weight_scale_inv"
                        else:
                            q, scale = _quantize_per_tensor_fp8(w_fp32)
                            scale_key = key[: -len(".weight")] + ".weight_scale"
                        q_cpu, s_cpu = q.cpu(), scale.cpu()
                        out_tensors[key] = q_cpu
                        out_tensors[scale_key] = s_cpu
                        new_weight_map[key] = shard_name
                        new_weight_map[scale_key] = shard_name
                        total_size_bytes += q_cpu.numel() * q_cpu.element_size() + s_cpu.numel() * s_cpu.element_size()
                        quantized_count += 1
                    else:
                        out_t = w_fp32.to(tensor.dtype).cpu()
                        out_tensors[key] = out_t
                        new_weight_map[key] = shard_name
                        total_size_bytes += out_t.numel() * out_t.element_size()
                        if args.format != "bf16" and tensor.ndim == 2 and key.endswith(".weight"):
                            skipped_linear_modules.append(key[: -len(".weight")])
                    del w_fp32
                else:
                    out_tensors[key] = tensor
                    new_weight_map[key] = shard_name
                    total_size_bytes += tensor.numel() * tensor.element_size()
                    if args.format != "bf16" and tensor.ndim == 2 and key.endswith(".weight"):
                        skipped_linear_modules.append(key[: -len(".weight")])

        save_file(out_tensors, str(out_dir / shard_name))
        print(
            f"  [{s_idx:2d}/{len(shards)}] {shard_name} done in {time.time() - st:.1f}s "
            f"(merged={merged_count}, fp8={quantized_count})",
            flush=True,
        )

    assert merged_count == len(lora_pairs), f"Expected to merge {len(lora_pairs)} keys, got {merged_count}"

    new_index = {
        "metadata": {"total_size": total_size_bytes},
        "weight_map": new_weight_map,
    }
    (out_dir / "model.safetensors.index.json").write_text(json.dumps(new_index, indent=2))

    for item in base_dir.iterdir():
        if item.name.endswith(".safetensors") or item.name == "model.safetensors.index.json":
            continue
        if item.is_file():
            shutil.copy2(item, out_dir / item.name)

    if args.format != "bf16":
        cfg_path = out_dir / "config.json"
        cfg: dict[str, Any] = json.loads(cfg_path.read_text())
        qcfg: dict[str, Any] = {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "fmt": "e4m3",
            "modules_to_not_convert": sorted(set(skipped_linear_modules + ["model.visual", "visual", "lm_head", "mtp"])),
        }
        if args.format == "fp8_block128":
            qcfg["weight_block_size"] = [128, 128]
        cfg["quantization_config"] = qcfg
        cfg_path.write_text(json.dumps(cfg, indent=2))

    print(
        f"MERGE COMPLETE in {time.time() - t0:.1f}s | merged={merged_count} | fp8_layers={quantized_count} | "
        f"kept_bf16_linears={len(skipped_linear_modules)} | total_size={total_size_bytes / 1024**3:.2f} GiB -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
