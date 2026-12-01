#!/usr/bin/env python3
"""Replay saved LIBERO evaluation trajectories from eval_*.jsonl into dual-view (agentview | wrist) MP4 videos.

Runs inside the LIBERO simulator Python environment (with Mesa EGL env vars set):
  LIBERO_CONFIG_PATH=/opt/pear_work/envs/libero/etc/libero \
  LIBERO_MESA_DIR=/opt/pear_work/envs/mesa \
  LD_LIBRARY_PATH=/opt/pear_work/envs/mesa/lib \
  __EGL_VENDOR_LIBRARY_FILENAMES=/opt/pear_work/envs/mesa/share/glvnd/egl_vendor.d/50_mesa.json \
  LIBGL_DRIVERS_PATH=/opt/pear_work/envs/mesa/lib/dri \
  GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4 \
  XDG_RUNTIME_DIR=/tmp/xdg_root PYTHONPATH=/opt/pear \
  /opt/pear_work/envs/libero/bin/python scripts/render_libero_videos.py \
      --eval-jsonl /path/to/eval_0.jsonl --out-dir /tmp/videos \
      --filter libero_object:1:2 libero_object:3:0 --tag cap2000
"""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path
from typing import Any

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from pear.envs.libero.env import LiberoEnv


def _parse_filter(spec: str) -> tuple[str, int, int]:
    parts = spec.split(":")
    if len(parts) != 3:
        raise ValueError(f"Expected suite:task_id:trial_id, got {spec!r}")
    return parts[0], int(parts[1]), int(parts[2])


def _compose_frame(
    obs: dict[str, np.ndarray],
    *,
    header: str,
    subheader: str,
    status_color: tuple[int, int, int],
) -> np.ndarray:
    agent = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1], dtype=np.uint8)
    wrist = np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1], dtype=np.uint8)
    h, w, _ = agent.shape
    bar_h = 48
    canvas = np.zeros((h + bar_h, w * 2, 3), dtype=np.uint8)
    canvas[:bar_h, :, :] = (22, 24, 30)
    canvas[bar_h:, :w, :] = agent
    canvas[bar_h:, w:, :] = wrist

    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    draw.rectangle([(0, 0), (10, bar_h)], fill=status_color)
    draw.text((18, 6), header, fill=(245, 247, 250))
    draw.text((18, 26), subheader, fill=(185, 195, 210))
    draw.text((12, bar_h + 8), "agentview", fill=(255, 255, 255))
    draw.text((w + 12, bar_h + 8), "wrist", fill=(255, 255, 255))
    return np.asarray(img, dtype=np.uint8)


def render_episode(
    ep: dict[str, Any],
    *,
    out_dir: Path,
    tag: str,
    fps: int,
    stride: int,
) -> Path:
    env_args = ep["env"]
    suite = env_args["suite"]
    task_id = int(env_args["task_id"])
    trial_id = int(env_args["trial_id"])
    success = bool(ep.get("success", False))
    actions = ep.get("actions") or []
    num_chunks = ep.get("num_chunks", 0)
    end_reason = ep.get("end_reason", "unknown")

    status = "PASS" if success else f"FAIL_{end_reason}"
    status_color = (46, 204, 113) if success else (231, 76, 60)
    prefix = f"{tag}_" if tag else ""
    out_path = out_dir / f"{prefix}{status}_{suite}_t{task_id}_r{trial_id}.mp4"

    env = LiberoEnv(suite=suite, task_id=task_id, trial_id=trial_id)
    try:
        obs = env._open_scene()
        instruction = re.sub(
            r"\b(left|right)\b",
            lambda m: LiberoEnv.MIRRORED_SIDE_BY_SIDE[m.group(1)],
            str(env._benchmark().get_task(task_id).language),
        )
        total_steps = len(actions)
        sub = f"Task: {instruction}"

        writer = imageio.get_writer(
            str(out_path),
            fps=fps,
            codec="libx264",
            quality=8,
            macro_block_size=16,
            ffmpeg_log_level="error",
        )
        try:
            hdr = f"{tag.upper() if tag else 'PEAR'} | {suite}/t{task_id}/r{trial_id} | {status} | chunks={num_chunks} | step 0/{total_steps}"
            writer.append_data(_compose_frame(obs, header=hdr, subheader=sub, status_color=status_color))
            for idx, act in enumerate(actions, start=1):
                arr = np.asarray(act, dtype=np.float64)
                if stride > 1 and (idx % stride != 0) and idx != total_steps:
                    obs = env._step(arr)
                else:
                    obs, _, _, _ = env.scene.step(arr)
                    hdr = (
                        f"{tag.upper() if tag else 'PEAR'} | {suite}/t{task_id}/r{trial_id} | "
                        f"{status} | chunks={num_chunks} | step {idx}/{total_steps}"
                    )
                    writer.append_data(_compose_frame(obs, header=hdr, subheader=sub, status_color=status_color))
            # Hold final frame briefly (~0.75s) so outcome is easy to see
            final_frame = _compose_frame(obs, header=hdr, subheader=sub, status_color=status_color)
            for _ in range(max(1, fps // 2)):
                writer.append_data(final_frame)
        finally:
            writer.close()
    finally:
        env._close_scene()

    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Render LIBERO evaluation episodes into side-by-side MP4 videos.")
    parser.add_argument("--eval-jsonl", required=True, help="Path to val_dumps/eval_0.jsonl")
    parser.add_argument("--out-dir", required=True, help="Directory to write MP4 videos")
    parser.add_argument(
        "--filter",
        nargs="*",
        default=None,
        help="Optional list of suite:task_id:trial_id specs to render (default: render all episodes)",
    )
    parser.add_argument("--tag", default="", help="Filename and banner tag (e.g. baseline, cap2000)")
    parser.add_argument("--fps", type=int, default=20, help="Output video FPS (LIBERO native is 20 Hz)")
    parser.add_argument("--stride", type=int, default=1, help="Render every Nth native step (default: 1 = every step)")
    parser.add_argument("--limit", type=int, default=0, help="Max episodes to render (0 = no limit)")
    args = parser.parse_args()

    os.environ.setdefault("XDG_RUNTIME_DIR", f"/tmp/xdg_{os.getuid()}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = {_parse_filter(s) for s in args.filter} if args.filter else None
    rendered = 0
    with open(args.eval_jsonl) as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            ep = row.get("extra_fields", {}).get("episode")
            if not ep or not ep.get("env"):
                continue
            key = (ep["env"]["suite"], int(ep["env"]["task_id"]), int(ep["env"]["trial_id"]))
            if wanted is not None and key not in wanted:
                continue
            out_path = render_episode(ep, out_dir=out_dir, tag=args.tag, fps=args.fps, stride=args.stride)
            print(f"RENDERED: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)", flush=True)
            rendered += 1
            if args.limit and rendered >= args.limit:
                break

    print(f"Done: rendered {rendered} videos into {out_dir}")


if __name__ == "__main__":
    main()
