#!/usr/bin/env python3
"""Build a No-harness Rejection-Sampling SFT (RFT) multimodal dataset from pure PEAR rollout runs.

Selects successful episodes via embodiment-agnostic efficiency ranking (Pure Best-of-N: lowest total
thinking tokens per task, unmodified model reasoning & actions), deterministically replays each
selected episode in ``LiberoEnv`` to reconstruct exact pixel-identical dual-view frames
(``agentview`` + ``wrist``), and exports exact Qwen3.8 / PEAR multi-turn conversations to JSONL.

Runs inside the LIBERO simulator Python environment (with Mesa EGL env vars set):
  LIBERO_CONFIG_PATH=/opt/pear_work/envs/libero/etc/libero \
  LIBERO_MESA_DIR=/opt/pear_work/envs/mesa \
  LD_LIBRARY_PATH=/opt/pear_work/envs/mesa/lib \
  __EGL_VENDOR_LIBRARY_FILENAMES=/opt/pear_work/envs/mesa/share/glvnd/egl_vendor.d/50_mesa.json \
  LIBGL_DRIVERS_PATH=/opt/pear_work/envs/mesa/lib/dri \
  GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4 \
  XDG_RUNTIME_DIR=/tmp/xdg_root PYTHONPATH=/opt/pear \
  /opt/pear_work/envs/libero/bin/python scripts/build_rft_dataset.py \
      --run-dirs /opt/pear_work/runs/eval_libero_baseline400_fp8 \
      --out-dir /opt/pear_work/datasets/rft_bestofn_v1 \
      --max-trial-id 29 --max-cum-tokens 18000 --top-k-per-task 2
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pear.agent_loop.protocol import JsonBlockProtocol
from pear.envs.libero.controller import MotionController
from pear.envs.libero.env import LiberoEnv

SYSTEM_PROMPT_TEMPLATE = (Path(__file__).resolve().parents[1] / "pear" / "envs" / "system_prompt.md").read_text()
REMINDER = "The current camera frames follow. End your response with one json block containing the next action."


def _read_jsonl(path: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with open(path, errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _split_assistant_turn(raw_text: str) -> tuple[str, str]:
    """Splits a logged assistant turn into ``(reasoning_content, content)`` matching Qwen3.8 chat template.

    In ``turns_*.jsonl``, Qwen3.8 output begins inside ``<think>`` (the prompt already carried ``<think>\\n``)
    and ends with ``</think>\\n\\n```json...```<|im_end|>``.
    """
    text = raw_text
    if text.endswith("<|im_end|>"):
        text = text[: -len("<|im_end|>")]
    if text.startswith("<think>\n"):
        text = text[len("<think>\n") :]
    elif text.startswith("<think>"):
        text = text[len("<think>") :]
    if "</think>" in text:
        think_part, _, ans_part = text.rpartition("</think>")
        return think_part.strip("\n"), ans_part.strip()
    return "", text.strip()


def _load_candidate_episodes(run_dirs: list[str]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for run_dir in run_dirs:
        eval_files = sorted(glob.glob(os.path.join(run_dir, "val_dumps", "eval_*.jsonl")))
        if not eval_files:
            fallback = os.path.join(run_dir, "eval_0.jsonl")
            if os.path.exists(fallback):
                eval_files = [fallback]

        turns_by_uid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for p in sorted(glob.glob(os.path.join(run_dir, "sim", "turns_*.jsonl"))):
            for row in _read_jsonl(p):
                uid = row.get("uid")
                if uid:
                    turns_by_uid[uid].append(row)

        actions_by_uid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for p in sorted(glob.glob(os.path.join(run_dir, "sim", "actions_*.jsonl"))):
            for row in _read_jsonl(p):
                uid = row.get("uid")
                if uid and row.get("action") is not None:
                    actions_by_uid[uid].append(row)

        for ef in eval_files:
            for row in _read_jsonl(ef):
                ep = (row.get("extra_fields") or {}).get("episode") or {}
                uid = ep.get("uid")
                env = ep.get("env") or {}
                if not uid or "suite" not in env:
                    continue
                success = bool(ep.get("success", row.get("score", 0.0) > 0.5))
                end_reason = str(ep.get("end_reason") or "unknown")
                t_rows = sorted(turns_by_uid.get(uid, []), key=lambda x: int(x.get("turn", 0)))
                a_rows = actions_by_uid.get(uid, [])
                if not t_rows or len(t_rows) != len(a_rows):
                    continue
                think_tokens = sum(int(r.get("think_tokens") or 0) for r in t_rows)
                cum_resp = int(t_rows[-1].get("cum_response_tokens") or 0)
                if cum_resp <= 0:
                    cum_resp = think_tokens + len(t_rows) * 700
                candidates.append(
                    {
                        "run_dir": run_dir,
                        "uid": uid,
                        "env": {
                            "suite": str(env["suite"]),
                            "task_id": int(env["task_id"]),
                            "trial_id": int(env["trial_id"]),
                        },
                        "success": success,
                        "end_reason": end_reason,
                        "num_chunks": len(t_rows),
                        "think_tokens": think_tokens,
                        "cum_response_tokens": cum_resp,
                        "turns": t_rows,
                        "actions": a_rows,
                    }
                )
    return candidates


def _replay_and_export(
    ep: dict[str, Any], out_dir: Path, ep_idx: int, max_prefix_cum_tokens: int = 0
) -> dict[str, Any] | None:
    env_args = ep["env"]
    suite = env_args["suite"]
    task_id = env_args["task_id"]
    trial_id = env_args["trial_id"]

    img_dir = out_dir / "images" / f"ep{ep_idx:04d}_{suite}_t{task_id}_r{trial_id}_{ep['uid'][:8]}"
    img_dir.mkdir(parents=True, exist_ok=True)

    env = LiberoEnv(suite=suite, task_id=task_id, trial_id=trial_id)
    max_step_n = env.MAX_STEP_N_BY_SUITE[suite]
    try:
        observation = env._open_scene()
        instruction = re.sub(
            r"\b(left|right)\b",
            lambda match: env.MIRRORED_SIDE_BY_SIDE[match.group(1)],
            str(env._benchmark().get_task(task_id).language),
        )
        sys_prompt = JsonBlockProtocol.system_prompt(
            SYSTEM_PROMPT_TEMPLATE, LiberoEnv.environment_prompt({"instruction": instruction}), instruction
        )
        messages: list[dict[str, Any]] = [{"role": "system", "content": sys_prompt}]
        image_paths: list[str] = []

        def _append_user_obs(obs: dict[str, np.ndarray], turn_idx: int) -> None:
            state = MotionController.state(env.scene, obs)
            text = JsonBlockProtocol.turn_text(state, REMINDER)
            blocks: list[dict[str, Any]] = [{"type": "text", "text": text}]
            for cam_name in env.CAMERAS:
                rel_path = f"images/{img_dir.name}/t{turn_idx:02d}_{cam_name}.png"
                abs_path = out_dir / rel_path
                arr = np.ascontiguousarray(obs[env.OBSERVATION_KEY_BY_CAMERA[cam_name]][::-1, ::-1], dtype=np.uint8)
                Image.fromarray(arr).save(abs_path)
                image_paths.append(rel_path)
                blocks.append({"type": "text", "text": f"[{cam_name}]"})
                blocks.append({"type": "image", "image": rel_path})
            messages.append({"role": "user", "content": blocks})

        _append_user_obs(observation, 0)

        turns_to_run = list(zip(ep["turns"], ep["actions"]))
        is_prefix = False
        if max_prefix_cum_tokens > 0 and ep["cum_response_tokens"] > max_prefix_cum_tokens:
            fit_turns = [
                (t_row, a_row)
                for t_row, a_row in turns_to_run
                if int(t_row.get("cum_response_tokens") or 0) <= max_prefix_cum_tokens
            ]
            if len(fit_turns) < 3:
                return None
            turns_to_run = fit_turns
            is_prefix = True

        executed_total = 0
        done = False
        outcome = "unknown"
        for idx, (t_row, a_row) in enumerate(turns_to_run):
            reasoning, answer = _split_assistant_turn(t_row["text"])
            if not answer:
                return None
            messages.append({"role": "assistant", "reasoning_content": reasoning, "content": answer})

            action = a_row["action"]
            with env._no_render():
                observation, step_actions, _, done, outcome = MotionController(env.scene, observation, action).move(
                    max_step_n - executed_total
                )
            executed_total += len(step_actions)
            if done:
                break
            if idx + 1 < len(turns_to_run):
                observation = env.scene.env._get_observations(force_update=True)
                _append_user_obs(observation, idx + 1)

        if not is_prefix:
            replayed_success = bool(done and outcome == "done")
            if not replayed_success:
                return None

        used_turns = [t for t, _ in turns_to_run]
        return {
            "id": f"ep{ep_idx:04d}_{suite}_t{task_id}_r{trial_id}",
            "uid": ep["uid"],
            "env": env_args,
            "is_prefix": is_prefix,
            "num_turns": len(used_turns),
            "think_tokens": sum(int(t.get("think_tokens") or 0) for t in used_turns),
            "cum_response_tokens": int(used_turns[-1].get("cum_response_tokens") or ep["cum_response_tokens"]),
            "num_images": len(image_paths),
            "messages": messages,
        }
    finally:
        env._close_scene()


def main() -> None:
    parser = argparse.ArgumentParser(description="Export Pure Best-of-N No-harness RFT dataset from PEAR runs.")
    parser.add_argument("--run-dirs", nargs="+", required=True, help="One or more pure No-harness run directories.")
    parser.add_argument("--out-dir", required=True, help="Output directory for train.jsonl, images/, and stats.json.")
    parser.add_argument("--max-trial-id", type=int, default=29, help="Keep only trial_id <= this value (train split).")
    parser.add_argument("--max-task-id", type=int, default=-1, help="If >=0, keep only task_id <= this value.")
    parser.add_argument(
        "--max-cum-tokens",
        type=int,
        default=18000,
        help="Max cumulative response tokens per trajectory to fit single-GPU 48GB QLoRA.",
    )
    parser.add_argument(
        "--prefix-max-cum-tokens",
        type=int,
        default=0,
        help="If > max-cum-tokens, also allow successful episodes up to this total length by exporting their prefix <= max-cum-tokens.",
    )
    parser.add_argument(
        "--top-k-per-task",
        type=int,
        default=0,
        help="Pure Best-of-N: keep at most K shortest successful episodes per (suite, task_id). 0 keeps all passing.",
    )
    parser.add_argument(
        "--keep-quantile",
        type=float,
        default=1.0,
        help="Optional per-task shortest fraction to keep (e.g. 0.5 keeps shortest 50% of successful trials per task).",
    )
    parser.add_argument("--max-episodes", type=int, default=0, help="Optional cap on total exported episodes (0=all).")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_cands = _load_candidate_episodes(args.run_dirs)
    eff_max_cum = max(args.max_cum_tokens, args.prefix_max_cum_tokens)
    passed = [
        ep
        for ep in all_cands
        if ep["success"]
        and ep["end_reason"] == "env"
        and ep["env"]["trial_id"] <= args.max_trial_id
        and (args.max_task_id < 0 or ep["env"]["task_id"] <= args.max_task_id)
        and ep["cum_response_tokens"] <= eff_max_cum
    ]

    by_task: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    for ep in passed:
        by_task[(ep["env"]["suite"], ep["env"]["task_id"])].append(ep)

    selected: list[dict[str, Any]] = []
    for task_key in sorted(by_task):
        group = sorted(by_task[task_key], key=lambda x: (x["think_tokens"], x["num_chunks"]))
        if args.keep_quantile < 1.0:
            n_keep = max(1, int(len(group) * args.keep_quantile + 0.5))
            group = group[:n_keep]
        if args.top_k_per_task > 0:
            group = group[: args.top_k_per_task]
        selected.extend(group)

    if args.max_episodes > 0:
        selected = selected[: args.max_episodes]

    print(
        f"Loaded {len(all_cands)} total episodes -> {len(passed)} eligible (success, trial<={args.max_trial_id}, "
        f"cum_tok<={args.max_cum_tokens}) -> {len(selected)} selected across {len(by_task)} tasks.",
        flush=True,
    )

    exported: list[dict[str, Any]] = []
    replay_failures = 0
    train_path = out_dir / "train.jsonl"
    with open(train_path, "w") as out_f:
        for idx, ep in enumerate(selected):
            rec = _replay_and_export(
                ep, out_dir, idx, max_prefix_cum_tokens=args.max_cum_tokens if args.prefix_max_cum_tokens > 0 else 0
            )
            if rec is None:
                replay_failures += 1
                print(f"  [SKIP] replay mismatch: {ep['env']} uid={ep['uid'][:8]}", flush=True)
                continue
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            exported.append(rec)
            print(
                f"  [{len(exported):3d}/{len(selected)}] {rec['id']} | turns={rec['num_turns']} | "
                f"think={rec['think_tokens']} | cum={rec['cum_response_tokens']} | imgs={rec['num_images']}",
                flush=True,
            )

    suite_counts = collections.Counter(r["env"]["suite"] for r in exported)
    stats = {
        "run_dirs": args.run_dirs,
        "filters": {
            "max_trial_id": args.max_trial_id,
            "max_cum_tokens": args.max_cum_tokens,
            "top_k_per_task": args.top_k_per_task,
            "keep_quantile": args.keep_quantile,
        },
        "total_loaded": len(all_cands),
        "eligible_before_selection": len(passed),
        "selected": len(selected),
        "exported": len(exported),
        "replay_failures": replay_failures,
        "by_suite": dict(suite_counts),
        "mean_think_tokens": round(sum(r["think_tokens"] for r in exported) / len(exported), 1) if exported else 0.0,
        "mean_cum_response_tokens": (
            round(sum(r["cum_response_tokens"] for r in exported) / len(exported), 1) if exported else 0.0
        ),
        "mean_turns": round(sum(r["num_turns"] for r in exported) / len(exported), 2) if exported else 0.0,
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print("DONE:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
