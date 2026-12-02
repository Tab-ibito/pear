#!/usr/bin/env python3
"""Build a Turn-Level Anti-Overthinking SimPO preference dataset from pure No-harness PEAR runs.

Pairs concise successful trajectories (``chosen`` from ``build_rft_dataset.py``) with real overthinking
trajectory prefixes (``rejected``: deterministic LIBERO replay ending right on an overthinking turn with
``think_tokens >= min_ot_tokens`` and ``cum_response_tokens <= max_cum_tokens``). During SimPO training,
the rejected penalty is applied strictly to the overthinking turn itself (leaving valid earlier turns intact).

Usage (in LIBERO simulator Python env):
  LIBERO_CONFIG_PATH=/opt/pear_work/envs/libero/etc/libero \
  LIBERO_MESA_DIR=/opt/pear_work/envs/mesa \
  LD_LIBRARY_PATH=/opt/pear_work/envs/mesa/lib \
  __EGL_VENDOR_LIBRARY_FILENAMES=/opt/pear_work/envs/mesa/share/glvnd/egl_vendor.d/50_mesa.json \
  LIBGL_DRIVERS_PATH=/opt/pear_work/envs/mesa/lib/dri \
  GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=4 \
  XDG_RUNTIME_DIR=/tmp/xdg_root PYTHONPATH=/opt/pear \
  /opt/pear_work/envs/libero/bin/python scripts/build_simpo_dataset.py \
      --run-dirs /opt/pear_work/runs/eval_libero_baseline400_fp8 \
      --chosen-jsonl /opt/pear_work/datasets/rft_bestofn_v1/train.jsonl \
      --out-dir /opt/pear_work/datasets/simpo_v1 \
      --max-trial-id 9 --min-ot-tokens 2500 --max-cum-tokens 17500
"""

from __future__ import annotations

import argparse
import collections
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from pear.agent_loop.protocol import JsonBlockProtocol
from pear.envs.libero.controller import MotionController
from pear.envs.libero.env import LiberoEnv
from scripts.build_rft_dataset import REMINDER, SYSTEM_PROMPT_TEMPLATE, _load_candidate_episodes, _split_assistant_turn


def _replay_rejected_prefix(
    ep: dict[str, Any], target_turn_idx: int, out_dir: Path, rej_idx: int
) -> dict[str, Any] | None:
    """Replays ``ep`` up through ``target_turn_idx`` (inclusive) and exports exact multimodal prefix."""
    env_args = ep["env"]
    suite = env_args["suite"]
    task_id = env_args["task_id"]
    trial_id = env_args["trial_id"]

    img_dir = out_dir / "rejected_images" / f"rej{rej_idx:04d}_{suite}_t{task_id}_r{trial_id}_turn{target_turn_idx}"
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
                rel_path = f"rejected_images/{img_dir.name}/t{turn_idx:02d}_{cam_name}.png"
                abs_path = out_dir / rel_path
                arr = np.ascontiguousarray(obs[env.OBSERVATION_KEY_BY_CAMERA[cam_name]][::-1, ::-1], dtype=np.uint8)
                Image.fromarray(arr).save(abs_path)
                image_paths.append(rel_path)
                blocks.append({"type": "text", "text": f"[{cam_name}]"})
                blocks.append({"type": "image", "image": rel_path})
            messages.append({"role": "user", "content": blocks})

        _append_user_obs(observation, 0)

        executed_total = 0
        for idx in range(target_turn_idx + 1):
            t_row = ep["turns"][idx]
            a_row = ep["actions"][idx]
            reasoning, answer = _split_assistant_turn(t_row["text"])
            if not answer:
                return None
            messages.append({"role": "assistant", "reasoning_content": reasoning, "content": answer})

            if idx == target_turn_idx:
                break

            with env._no_render():
                observation, step_actions, _, done, _ = MotionController(env.scene, observation, a_row["action"]).move(
                    max_step_n - executed_total
                )
            executed_total += len(step_actions)
            if done:
                return None
            observation = env.scene.env._get_observations(force_update=True)
            _append_user_obs(observation, idx + 1)

        ot_turn = ep["turns"][target_turn_idx]
        return {
            "id": f"rej{rej_idx:04d}_{suite}_t{task_id}_r{trial_id}_turn{target_turn_idx}",
            "uid": ep["uid"],
            "env": env_args,
            "episode_success": ep["success"],
            "target_turn_idx": target_turn_idx,
            "target_think_tokens": int(ot_turn["think_tokens"]),
            "cum_response_tokens": int(ot_turn["cum_response_tokens"]),
            "num_images": len(image_paths),
            "messages": messages,
        }
    finally:
        env._close_scene()


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Turn-Level Anti-Overthinking SimPO preference dataset.")
    parser.add_argument("--run-dirs", nargs="+", required=True)
    parser.add_argument("--chosen-jsonl", required=True, help="Path to chosen train.jsonl from build_rft_dataset.py.")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--max-trial-id", type=int, default=9)
    parser.add_argument("--max-task-id", type=int, default=-1, help="If >=0, keep only task_id <= this value (strict unseen-task split).")
    parser.add_argument("--min-ot-tokens", type=int, default=2500, help="Min think tokens to qualify as overthinking.")
    parser.add_argument("--min-t0-ot-tokens", type=int, default=4500, help="Min turn_0 think tokens to qualify as overthinking.")
    parser.add_argument("--max-ot-per-ep", type=int, default=1, help="Max overthinking turns to extract per episode.")
    parser.add_argument("--max-cum-tokens", type=int, default=17500, help="Max prefix cum tokens for 48GB QLoRA.")
    parser.add_argument(
        "--pair-mode",
        choices=("chosen", "union"),
        default="chosen",
        help="'chosen': 1 pair per chosen; 'union': also ensure every exported rejected overthinking turn is paired.",
    )
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    chosen_root = str(Path(args.chosen_jsonl).resolve().parent)
    chosen_records = [json.loads(l) for l in open(args.chosen_jsonl) if l.strip()]

    all_eps = _load_candidate_episodes(args.run_dirs)
    rej_cands: list[tuple[dict[str, Any], int]] = []
    for ep in all_eps:
        if ep["env"]["trial_id"] > args.max_trial_id:
            continue
        if args.max_task_id >= 0 and ep["env"]["task_id"] > args.max_task_id:
            continue
        # Select overthinking turns fitting within max_cum_tokens
        ot_turns = [
            (idx, t)
            for idx, t in enumerate(ep["turns"])
            if int(t.get("cum_response_tokens") or 0) <= args.max_cum_tokens
            and (
                (idx >= 1 and int(t.get("think_tokens") or 0) >= args.min_ot_tokens)
                or (idx == 0 and int(t.get("think_tokens") or 0) >= max(args.min_t0_ot_tokens, args.min_ot_tokens))
            )
        ]
        if not ot_turns:
            continue
        if (not ep["success"]) or ep["think_tokens"] >= 12000:
            ot_turns.sort(key=lambda x: -int(x[1].get("think_tokens") or 0))
            for best_idx, _ in ot_turns[: max(1, args.max_ot_per_ep)]:
                rej_cands.append((ep, best_idx))

    print(
        f"Loaded {len(chosen_records)} chosen trajectories and {len(rej_cands)} overthinking rejected prefixes.",
        flush=True,
    )

    exported_rej: list[dict[str, Any]] = []
    for idx, (ep, t_idx) in enumerate(rej_cands):
        rec = _replay_rejected_prefix(ep, t_idx, out_dir, idx)
        if rec is None:
            print(f"  [SKIP] rejected replay failed: {ep['env']} t={t_idx}", flush=True)
            continue
        exported_rej.append(rec)
        print(
            f"  [REJ {len(exported_rej):2d}/{len(rej_cands)}] {rec['id']} | ot_think={rec['target_think_tokens']} | "
            f"cum={rec['cum_response_tokens']} | imgs={rec['num_images']}",
            flush=True,
        )

    rej_by_task: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
    rej_by_suite: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for r in exported_rej:
        rej_by_task[(r["env"]["suite"], r["env"]["task_id"])].append(r)
        rej_by_suite[r["env"]["suite"]].append(r)

    for grp in list(rej_by_task.values()) + list(rej_by_suite.values()):
        grp.sort(key=lambda x: -x["target_think_tokens"])

    # Pair every chosen trajectory with the strongest available rejected overthinking prefix
    # (prefer exact same (suite, task_id), fallback to same suite, fallback to global pool).
    pairs: list[dict[str, Any]] = []
    rr_task: dict[tuple[str, int], int] = collections.defaultdict(int)
    rr_suite: dict[str, int] = collections.defaultdict(int)
    rr_global = 0
    same_task_cnt = 0

    used_rej_ids: set[str] = set()
    for c in chosen_records:
        tk = (c["env"]["suite"], c["env"]["task_id"])
        st_name = c["env"]["suite"]
        if rej_by_task[tk]:
            pool = rej_by_task[tk]
            r = pool[rr_task[tk] % len(pool)]
            rr_task[tk] += 1
            match_type = "same_task"
            same_task_cnt += 1
        elif rej_by_suite[st_name]:
            pool = rej_by_suite[st_name]
            r = pool[rr_suite[st_name] % len(pool)]
            rr_suite[st_name] += 1
            match_type = "same_suite"
        else:
            r = exported_rej[rr_global % len(exported_rej)]
            rr_global += 1
            match_type = "cross_suite"
        used_rej_ids.add(r["id"])
        pairs.append(
            {
                "match_type": match_type,
                "chosen_root": chosen_root,
                "rejected_root": str(out_dir.resolve()),
                "chosen": c,
                "rejected": r,
            }
        )

    if args.pair_mode == "union":
        chosen_by_task: dict[tuple[str, int], list[dict[str, Any]]] = collections.defaultdict(list)
        chosen_by_suite: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
        for c in chosen_records:
            chosen_by_task[(c["env"]["suite"], c["env"]["task_id"])].append(c)
            chosen_by_suite[c["env"]["suite"]].append(c)
        rr_ct: dict[tuple[str, int], int] = collections.defaultdict(int)
        rr_cs: dict[str, int] = collections.defaultdict(int)
        rr_cg = 0
        for r in exported_rej:
            if r["id"] in used_rej_ids:
                continue
            tk = (r["env"]["suite"], r["env"]["task_id"])
            st_name = r["env"]["suite"]
            if chosen_by_task[tk]:
                c = chosen_by_task[tk][rr_ct[tk] % len(chosen_by_task[tk])]
                rr_ct[tk] += 1
                match_type = "same_task_union"
                same_task_cnt += 1
            elif chosen_by_suite[st_name]:
                c = chosen_by_suite[st_name][rr_cs[st_name] % len(chosen_by_suite[st_name])]
                rr_cs[st_name] += 1
                match_type = "same_suite_union"
            else:
                c = chosen_records[rr_cg % len(chosen_records)]
                rr_cg += 1
                match_type = "cross_suite_union"
            pairs.append(
                {
                    "match_type": match_type,
                    "chosen_root": chosen_root,
                    "rejected_root": str(out_dir.resolve()),
                    "chosen": c,
                    "rejected": r,
                }
            )

    pairs_path = out_dir / "simpo_pairs.jsonl"
    with open(pairs_path, "w") as f:
        for p in pairs:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    stats = {
        "chosen_count": len(chosen_records),
        "rejected_exported": len(exported_rej),
        "pairs_count": len(pairs),
        "same_task_pairs": same_task_cnt,
        "mean_chosen_think": round(sum(p["chosen"]["think_tokens"] for p in pairs) / max(1, len(pairs)), 1),
        "mean_rejected_ot_turn_think": round(
            sum(p["rejected"]["target_think_tokens"] for p in pairs) / max(1, len(pairs)), 1
        ),
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, indent=2))
    print("DONE:", json.dumps(stats, indent=2), flush=True)


if __name__ == "__main__":
    main()
