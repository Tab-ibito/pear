#!/usr/bin/env python3
"""Offline diagnostic analyzer for PEAR rollout and evaluation runs.

Reads one or more PEAR run directories (``sim/turns_*.jsonl``, ``sim/actions_*.jsonl``,
``val_dumps/eval_*.jsonl``, ``train.log``, and ``progress.log`` / ``progress.json``) and computes
four diagnostic groups to guide CoT compression and action-chunk optimization:

1. Context & token breakdown (256K bottleneck attribution, success vs. failure).
2. CoT redundancy & adjacent-turn similarity (by turn bucket and action category).
3. Action-chunk granularity & merge potential (consecutive ``reached`` / same-direction runs).
4. End-to-end latency breakdown (generation vs. simulator execution, vLLM cache hit rate).

Uses only the Python standard library by default. Pass ``--tokenizer <model_dir>`` to compute exact
token counts on legacy logs that predate per-turn token telemetry.
"""

from __future__ import annotations

import argparse
import ast
import collections
import glob
import json
import math
import os
import re
import tarfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

EPISODE_END_PATTERN = re.compile(r"EPISODE_END (\{.*\})")
REPEAT_COUNT_PATTERN = re.compile(r"\[repeated (\d+)x across cluster\]")
PROGRESS_CACHEHIT_PATTERN = re.compile(r"cachehit ([0-9.]+)%")
PROGRESS_GEN_TPS_PATTERN = re.compile(r"gen ([0-9.]+)k tok/s")
PROGRESS_PROMPT_TPS_PATTERN = re.compile(r"prompt ([0-9.]+)k tok/s")
PROGRESS_PREEMPT_PATTERN = re.compile(r"preempt ([0-9.]+)/min")
WORD_PATTERN = re.compile(r"[a-zA-Z0-9_]+|[\u4e00-\u9fff]")

DEFAULT_THINK_END = "</think>"
TURN_BUCKETS = (
    ("turn_0", 0, 0),
    ("turns_1_3", 1, 3),
    ("turns_4_9", 4, 9),
    ("turns_10_19", 10, 19),
    ("turns_20_plus", 20, None),
)


def percentile(values: Sequence[float], q: float) -> float | None:
    """Linear-interpolated percentile ``q`` in [0, 100]; returns None for an empty sequence."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    weight = pos - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def summarize_dist(values: Sequence[float], *, digits: int = 2) -> dict[str, float | int | None]:
    """Summary statistics (count, mean, p50, p90, p99, max, sum) for numeric values."""
    if not values:
        return {"n": 0, "mean": None, "p50": None, "p90": None, "p99": None, "max": None, "sum": 0.0}
    total = float(sum(values))
    return {
        "n": len(values),
        "mean": round(total / len(values), digits),
        "p50": round(percentile(values, 50.0) or 0.0, digits),
        "p90": round(percentile(values, 90.0) or 0.0, digits),
        "p99": round(percentile(values, 99.0) or 0.0, digits),
        "max": round(float(max(values)), digits),
        "sum": round(total, digits),
    }


def split_think_and_answer(text: str, think_end: str = DEFAULT_THINK_END) -> tuple[str, str, bool]:
    """Splits model output text into ``(think_text, answer_text, has_think_end)``."""
    if think_end and think_end in text:
        before, _, after = text.rpartition(think_end)
        think_text = before.replace("<think>", "", 1).strip()
        return think_text, after.strip(), True
    if "<think>" in text:
        return text.replace("<think>", "", 1).strip(), "", False
    return "", text.strip(), False


def tokenize_words(text: str) -> list[str]:
    """Lightweight word/CJK tokenizer for lexical similarity metrics."""
    return [tok.lower() for tok in WORD_PATTERN.findall(text)]


def cosine_bow_similarity(tokens_a: Sequence[str], tokens_b: Sequence[str]) -> float | None:
    """Cosine similarity between bag-of-words frequency vectors; None if either side is empty."""
    if not tokens_a or not tokens_b:
        return None
    ca = collections.Counter(tokens_a)
    cb = collections.Counter(tokens_b)
    dot = sum(count * cb.get(word, 0) for word, count in ca.items())
    norm_a = math.sqrt(sum(c * c for c in ca.values()))
    norm_b = math.sqrt(sum(c * c for c in cb.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return None
    return dot / (norm_a * norm_b)


def ngram_jaccard(tokens_a: Sequence[str], tokens_b: Sequence[str], n: int = 3) -> float | None:
    """Jaccard similarity over word n-grams; None if either sequence is shorter than ``n``."""
    if len(tokens_a) < n or len(tokens_b) < n:
        return None
    grams_a = {tuple(tokens_a[i : i + n]) for i in range(len(tokens_a) - n + 1)}
    grams_b = {tuple(tokens_b[i : i + n]) for i in range(len(tokens_b) - n + 1)}
    union = len(grams_a | grams_b)
    if union == 0:
        return None
    return len(grams_a & grams_b) / union


@dataclass
class ActionGeometry:
    """Geometry summary extracted from one structured PEAR action dict."""

    translation_cm: float
    rotation_rad: float
    gripper_delta: float
    direction_vec: tuple[float, ...] | None
    category: str


def extract_action_geometry(
    action: Any,
    *,
    small_move_cm: float = 2.0,
    small_rot_rad: float = 0.1,
) -> ActionGeometry | None:
    """Extracts translational norm, rotational norm, gripper change, and action category from a PEAR action dict.

    Supports single-arm (``arm`` + ``gripper``) and dual-arm (``left_arm``/``right_arm`` + grippers) schemas.
    """
    if not isinstance(action, dict):
        return None

    xyz_components: list[float] = []
    rot_components: list[float] = []
    gripper_deltas: list[float] = []

    for part_name, quantities in sorted(action.items()):
        if not isinstance(quantities, dict):
            continue
        part_lower = str(part_name).lower()
        for key, raw_val in sorted(quantities.items()):
            if not isinstance(raw_val, (int, float)) or isinstance(raw_val, bool):
                continue
            val = float(raw_val)
            key_lower = str(key).lower()
            if key_lower in ("x", "y", "z"):
                xyz_components.append(val)
            elif key_lower in ("roll", "pitch", "yaw"):
                rot_components.append(val)
            elif "gripper" in part_lower or key_lower in ("width", "open", "gripper"):
                gripper_deltas.append(val)

    trans_cm = math.sqrt(sum(v * v for v in xyz_components)) if xyz_components else 0.0
    rot_rad = math.sqrt(sum(v * v for v in rot_components)) if rot_components else 0.0
    grip_delta = max((abs(v) for v in gripper_deltas), default=0.0)

    eps = 1e-6
    has_arm = trans_cm > eps or rot_rad > eps
    has_grip = grip_delta > eps

    if not has_arm and not has_grip:
        category = "zero_noop"
    elif has_grip and not has_arm:
        category = "gripper_only"
    elif has_grip and has_arm:
        category = "arm_and_gripper"
    elif trans_cm <= small_move_cm and rot_rad <= small_rot_rad:
        category = "micro_move"
    else:
        category = "large_move"

    direction = tuple(v / trans_cm for v in xyz_components) if trans_cm > eps else None
    return ActionGeometry(
        translation_cm=trans_cm,
        rotation_rad=rot_rad,
        gripper_delta=grip_delta,
        direction_vec=direction,
        category=category,
    )


def vec_cosine(a: Sequence[float] | None, b: Sequence[float] | None) -> float | None:
    if a is None or b is None or len(a) != len(b):
        return None
    return float(sum(x * y for x, y in zip(a, b)))


class TokenCounter:
    """Counts tokens using logged fields first, falling back to an optional HF tokenizer or char estimate."""

    def __init__(self, tokenizer_path: str | None = None) -> None:
        self._tokenizer = None
        if tokenizer_path:
            try:
                from transformers import AutoTokenizer  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("--tokenizer requires the 'transformers' package to be installed") from exc
            self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True)

    def count(self, text: str) -> tuple[int, str]:
        if not text:
            return 0, "exact_zero"
        if self._tokenizer is not None:
            return len(self._tokenizer.encode(text, add_special_tokens=False)), "tokenizer"
        # Fallback approximation (~4 chars/token) when analyzing legacy logs without --tokenizer.
        return max(1, round(len(text) / 4.0)), "estimated_chars"


@dataclass
class TurnInfo:
    turn_idx: int
    timestamp: float | None
    think_text: str
    answer_text: str
    has_think_end: bool
    think_tokens: int
    answer_tokens: int
    response_tokens: int
    token_source: str
    prompt_tokens: int | None
    cum_response_tokens: int | None
    cum_generated_tokens: int | None
    cum_obs_tokens: int | None
    response_budget: int | None
    gen_seconds: float | None
    gen_seconds_source: str | None
    soft_think_prompted: bool = False
    forced_think_close: bool = False
    mid_think_hinted: bool = False
    phys_feedback_triggered: bool = False
    action: Any = None
    outcome: str | None = None
    executed_steps: int = 0
    env_seconds: float | None = None
    geometry: ActionGeometry | None = None


@dataclass
class EpisodeData:
    uid: str
    run_dir: str
    env: dict[str, Any]
    task_name: str
    suite: str
    success: bool
    done: bool
    end_reason: str
    num_chunks: int
    executed_steps: int
    open_time: float | None = None
    open_seconds: float | None = None
    turns: list[TurnInfo] = field(default_factory=list)


def env_task_and_suite(env: dict[str, Any] | None, data_source: str | None = None) -> tuple[str, str]:
    """Derives readable ``(task_name, suite)`` from PEAR's ``env`` dict."""
    if not isinstance(env, dict):
        return "unknown", data_source or "unknown"
    if "suite" in env and "task_id" in env:
        suite = str(env["suite"])
        return f"{suite}/task_{env['task_id']}", suite
    if "task" in env:
        task = str(env["task"])
        return task, data_source or "task"
    return json.dumps(env, sort_keys=True), data_source or "unknown"


def read_jsonl(path: str) -> Iterable[dict[str, Any]]:
    with open(path, errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def read_sim_jsonl_streams(run_dir: str, prefix: str) -> Iterable[dict[str, Any]]:
    """Reads ``sim/<prefix>*.jsonl`` files from ``run_dir``, falling back to ``sim_logs.tar.gz`` if exported."""
    paths = sorted(glob.glob(os.path.join(run_dir, "sim", f"{prefix}*.jsonl")))
    if paths:
        for path in paths:
            yield from read_jsonl(path)
        return

    tar_path = os.path.join(run_dir, "sim_logs.tar.gz")
    if not os.path.exists(tar_path):
        return
    with tarfile.open(tar_path, "r:gz") as archive:
        members = sorted(
            (
                m
                for m in archive.getmembers()
                if m.isfile() and os.path.basename(m.name).startswith(prefix) and m.name.endswith(".jsonl")
            ),
            key=lambda m: m.name,
        )
        for member in members:
            extracted = archive.extractfile(member)
            if extracted is None:
                continue
            for raw_line in extracted:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue


def load_train_log_ends(run_dir: str) -> list[tuple[dict[str, Any], int]]:
    """Reads ``EPISODE_END`` records from ``train.log`` (respecting Ray dedup counts)."""
    log_path = os.path.join(run_dir, "train.log")
    if not os.path.exists(log_path):
        return []
    results: list[tuple[dict[str, Any], int]] = []
    with open(log_path, errors="replace") as handle:
        for line in handle:
            match = EPISODE_END_PATTERN.search(line)
            if match is None:
                continue
            try:
                record = ast.literal_eval(match.group(1))
            except (SyntaxError, ValueError):
                continue
            repeat_match = REPEAT_COUNT_PATTERN.search(line)
            count = int(repeat_match.group(1)) if repeat_match else 1
            results.append((record, count))
    return results


def load_vllm_metrics(run_dir: str) -> dict[str, list[float]]:
    """Extracts vLLM throughput and prefix-cache hit rate samples from ``progress.log`` / ``progress.json``."""
    samples: dict[str, list[float]] = {
        "cache_hit_pct": [],
        "gen_tps": [],
        "prompt_tps": [],
        "preempt_per_min": [],
    }
    progress_log = os.path.join(run_dir, "progress.log")
    if os.path.exists(progress_log):
        with open(progress_log, errors="replace") as handle:
            for line in handle:
                if match := PROGRESS_CACHEHIT_PATTERN.search(line):
                    samples["cache_hit_pct"].append(float(match.group(1)))
                if match := PROGRESS_GEN_TPS_PATTERN.search(line):
                    samples["gen_tps"].append(float(match.group(1)) * 1000.0)
                if match := PROGRESS_PROMPT_TPS_PATTERN.search(line):
                    samples["prompt_tps"].append(float(match.group(1)) * 1000.0)
                if match := PROGRESS_PREEMPT_PATTERN.search(line):
                    samples["preempt_per_min"].append(float(match.group(1)))

    if not any(samples.values()):
        progress_json = os.path.join(run_dir, "progress.json")
        if os.path.exists(progress_json):
            try:
                payload = json.loads(Path(progress_json).read_text())
                metrics = payload.get("engine_metrics") or {}
                if metrics.get("cache_hit") is not None:
                    samples["cache_hit_pct"].append(float(metrics["cache_hit"]) * 100.0)
                if metrics.get("gen_tps") is not None:
                    samples["gen_tps"].append(float(metrics["gen_tps"]))
                if metrics.get("prompt_tps") is not None:
                    samples["prompt_tps"].append(float(metrics["prompt_tps"]))
                if metrics.get("preempt_per_min") is not None:
                    samples["preempt_per_min"].append(float(metrics["preempt_per_min"]))
            except (OSError, json.JSONDecodeError, ValueError):
                pass
    return samples


def load_run_episodes(
    run_dir: str,
    token_counter: TokenCounter,
    *,
    think_end: str,
    small_move_cm: float,
    small_rot_rad: float,
) -> tuple[list[EpisodeData], collections.Counter, dict[str, list[float]]]:
    """Loads all episodes, ``train.log`` end counts, and vLLM metrics from one run directory."""
    turns_by_uid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in read_sim_jsonl_streams(run_dir, "turns_"):
        uid = row.get("uid")
        if uid is not None:
            turns_by_uid[str(uid)].append(row)

    actions_by_uid: dict[str, list[dict[str, Any]]] = collections.defaultdict(list)
    for row in read_sim_jsonl_streams(run_dir, "actions_"):
        uid = row.get("uid")
        if uid is not None:
            actions_by_uid[str(uid)].append(row)

    eval_by_uid: dict[str, dict[str, Any]] = {}
    for path in sorted(glob.glob(os.path.join(run_dir, "val_dumps", "eval_*.jsonl"))):
        for row in read_jsonl(path):
            ep = (row.get("extra_fields") or {}).get("episode") or {}
            uid = ep.get("uid")
            if uid is not None:
                eval_by_uid[str(uid)] = row

    train_ends = load_train_log_ends(run_dir)
    train_end_counter: collections.Counter = collections.Counter()
    train_end_by_key: dict[tuple[str, int, int, bool], list[str]] = collections.defaultdict(list)
    for rec, count in train_ends:
        reason = str(rec.get("end_reason", "unknown"))
        if reason == "env":
            train_end_counter["env_success" if rec.get("success") else "env_fail"] += count
        else:
            train_end_counter[reason] += count
        key = (
            json.dumps(rec.get("env"), sort_keys=True),
            int(rec.get("num_chunks", 0)),
            int(rec.get("executed_steps", 0)),
            bool(rec.get("success", False)),
        )
        train_end_by_key[key].extend([reason] * count)

    all_uids = sorted(set(eval_by_uid) | set(actions_by_uid) | set(turns_by_uid))
    episodes: list[EpisodeData] = []

    for uid in all_uids:
        eval_row = eval_by_uid.get(uid)
        raw_actions = sorted(
            actions_by_uid.get(uid, []),
            key=lambda r: (0 if r.get("action") is None else 1, int(r.get("steps_before", 0)), float(r.get("time", 0))),
        )
        raw_turns = sorted(
            turns_by_uid.get(uid, []),
            key=lambda r: (int(r.get("turn", 0)), float(r.get("time", 0))),
        )

        open_call = next((a for a in raw_actions if a.get("action") is None), None)
        step_calls = [a for a in raw_actions if a.get("action") is not None]

        ep_meta = ((eval_row or {}).get("extra_fields") or {}).get("episode") or {}
        env = ep_meta.get("env") or (raw_actions[0].get("env") if raw_actions else None) or (
            raw_turns[0].get("env") if raw_turns else {}
        )
        data_source = (eval_row or {}).get("data_source")
        task_name, suite = env_task_and_suite(env, data_source)

        if eval_row is not None:
            success = bool(ep_meta.get("success", float(eval_row.get("score", 0.0)) > 0.0))
            done = bool(ep_meta.get("done", False))
            num_chunks = int(ep_meta.get("num_chunks", len(step_calls)))
            executed_steps = int(ep_meta.get("executed_steps", sum(int(c.get("executed", 0)) for c in step_calls)))
        else:
            last_call = step_calls[-1] if step_calls else open_call
            success = bool(last_call.get("success", False)) if last_call else False
            done = bool(last_call.get("done", False)) if last_call else False
            num_chunks = len(step_calls)
            executed_steps = sum(int(c.get("executed", 0)) for c in step_calls)

        end_reason = ep_meta.get("end_reason")
        if not end_reason:
            match_key = (json.dumps(env, sort_keys=True), num_chunks, executed_steps, success)
            if train_end_by_key.get(match_key):
                end_reason = train_end_by_key[match_key].pop(0)
            elif done:
                end_reason = "env"
            else:
                end_reason = "unknown"

        prev_ready_time = float(open_call["time"]) if open_call and open_call.get("time") is not None else None
        turns: list[TurnInfo] = []
        turn_count = max(len(raw_turns), len(step_calls))

        for idx in range(turn_count):
            t_row = raw_turns[idx] if idx < len(raw_turns) else None
            a_row = step_calls[idx] if idx < len(step_calls) else None

            text = str(t_row.get("text", "")) if t_row else ""
            think_text, answer_text, has_think_end = split_think_and_answer(text, think_end=think_end)

            if t_row and t_row.get("think_tokens") is not None and t_row.get("answer_tokens") is not None:
                think_tokens = int(t_row["think_tokens"])
                answer_tokens = int(t_row["answer_tokens"])
                response_tokens = int(t_row.get("response_tokens", think_tokens + answer_tokens))
                has_think_end = bool(t_row.get("has_think_end", has_think_end))
                token_source = "logged"
            elif t_row:
                think_tokens, src_t = token_counter.count(think_text)
                answer_tokens, src_a = token_counter.count(answer_text)
                response_tokens = think_tokens + answer_tokens
                token_source = src_t if think_tokens > 0 else src_a
            else:
                think_tokens = answer_tokens = response_tokens = 0
                token_source = "missing"

            gen_seconds = None
            gen_seconds_source = None
            if t_row and t_row.get("gen_seconds") is not None:
                gen_seconds = float(t_row["gen_seconds"])
                gen_seconds_source = "logged"
            elif t_row and t_row.get("time") is not None and prev_ready_time is not None:
                delta = float(t_row["time"]) - prev_ready_time
                if delta >= 0.0:
                    gen_seconds = delta
                    gen_seconds_source = "estimated_wall"

            action_obj = a_row.get("action") if a_row else None
            geom = extract_action_geometry(
                action_obj, small_move_cm=small_move_cm, small_rot_rad=small_rot_rad
            )
            env_seconds = float(a_row["seconds"]) if a_row and a_row.get("seconds") is not None else None
            if a_row and a_row.get("time") is not None:
                prev_ready_time = float(a_row["time"])
            elif t_row and t_row.get("time") is not None:
                prev_ready_time = float(t_row["time"])

            turns.append(
                TurnInfo(
                    turn_idx=int(t_row.get("turn", idx)) if t_row else idx,
                    timestamp=float(t_row["time"]) if t_row and t_row.get("time") is not None else None,
                    think_text=think_text,
                    answer_text=answer_text,
                    has_think_end=has_think_end,
                    think_tokens=think_tokens,
                    answer_tokens=answer_tokens,
                    response_tokens=response_tokens,
                    token_source=token_source,
                    prompt_tokens=t_row.get("prompt_tokens") if t_row else None,
                    cum_response_tokens=t_row.get("cum_response_tokens") if t_row else None,
                    cum_generated_tokens=t_row.get("cum_generated_tokens") if t_row else None,
                    cum_obs_tokens=t_row.get("cum_obs_tokens") if t_row else None,
                    response_budget=t_row.get("response_budget") if t_row else None,
                    gen_seconds=gen_seconds,
                    gen_seconds_source=gen_seconds_source,
                    soft_think_prompted=bool(t_row.get("soft_think_prompted", False)) if t_row else False,
                    forced_think_close=bool(t_row.get("forced_think_close", False)) if t_row else False,
                    mid_think_hinted=bool(t_row.get("mid_think_hinted", False)) if t_row else False,
                    phys_feedback_triggered=bool(t_row.get("phys_feedback_triggered", False)) if t_row else False,
                    action=action_obj,
                    outcome=a_row.get("outcome") if a_row else None,
                    executed_steps=int(a_row.get("executed", 0)) if a_row else 0,
                    env_seconds=env_seconds,
                    geometry=geom,
                )
            )

        episodes.append(
            EpisodeData(
                uid=uid,
                run_dir=run_dir,
                env=env if isinstance(env, dict) else {},
                task_name=task_name,
                suite=suite,
                success=success,
                done=done,
                end_reason=end_reason,
                num_chunks=num_chunks,
                executed_steps=executed_steps,
                open_time=float(open_call["time"]) if open_call and open_call.get("time") is not None else None,
                open_seconds=float(open_call["seconds"]) if open_call and open_call.get("seconds") is not None else None,
                turns=turns,
            )
        )

    return episodes, train_end_counter, load_vllm_metrics(run_dir)


def compute_episode_flat_record(ep: EpisodeData, *, same_dir_cos: float) -> dict[str, Any]:
    """Computes a flat per-episode summary dict suitable for aggregation or JSONL export."""
    think_total = sum(t.think_tokens for t in ep.turns)
    answer_total = sum(t.answer_tokens for t in ep.turns)
    resp_total = sum(t.response_tokens for t in ep.turns)

    last_cum_resp = next((t.cum_response_tokens for t in reversed(ep.turns) if t.cum_response_tokens is not None), None)
    last_cum_gen = next((t.cum_generated_tokens for t in reversed(ep.turns) if t.cum_generated_tokens is not None), None)
    last_cum_obs = next((t.cum_obs_tokens for t in reversed(ep.turns) if t.cum_obs_tokens is not None), None)
    budget = next((t.response_budget for t in reversed(ep.turns) if t.response_budget is not None), None)

    peak_ctx = None
    ctx_values = [t.prompt_tokens + t.response_tokens for t in ep.turns if t.prompt_tokens is not None]
    if ctx_values:
        peak_ctx = max(ctx_values)

    gen_vals = [t.gen_seconds for t in ep.turns if t.gen_seconds is not None]
    env_vals = [t.env_seconds for t in ep.turns if t.env_seconds is not None]
    total_gen_s = sum(gen_vals) if gen_vals else None
    total_env_s = (sum(env_vals) + (ep.open_seconds or 0.0)) if (env_vals or ep.open_seconds is not None) else None

    # Consecutive reached streaks & same-direction streaks
    reached_streaks: list[int] = []
    cur_reached = 0
    same_dir_streaks: list[int] = []
    cur_same_dir = 0
    prev_dir: tuple[float, ...] | None = None
    prev_reached_arm = False

    for t in ep.turns:
        if t.outcome == "reached":
            cur_reached += 1
        else:
            if cur_reached > 0:
                reached_streaks.append(cur_reached)
                cur_reached = 0

        is_reached_arm = (
            t.outcome == "reached"
            and t.geometry is not None
            and t.geometry.category in ("micro_move", "large_move")
            and t.geometry.direction_vec is not None
        )
        if is_reached_arm:
            cos = vec_cosine(prev_dir, t.geometry.direction_vec) if prev_reached_arm else None
            if cos is not None and cos >= same_dir_cos:
                cur_same_dir += 1
            else:
                if cur_same_dir > 0:
                    same_dir_streaks.append(cur_same_dir)
                cur_same_dir = 1
            prev_dir = t.geometry.direction_vec
            prev_reached_arm = True
        else:
            if cur_same_dir > 0:
                same_dir_streaks.append(cur_same_dir)
                cur_same_dir = 0
            prev_dir = None
            prev_reached_arm = False

    if cur_reached > 0:
        reached_streaks.append(cur_reached)
    if cur_same_dir > 0:
        same_dir_streaks.append(cur_same_dir)

    adj_cosines: list[float] = []
    adj_jaccards: list[float] = []
    prev_words: list[str] | None = None
    for t in ep.turns:
        words = tokenize_words(t.think_text)
        if prev_words is not None and words:
            if (cos := cosine_bow_similarity(prev_words, words)) is not None:
                adj_cosines.append(cos)
            if (jac := ngram_jaccard(prev_words, words, n=3)) is not None:
                adj_jaccards.append(jac)
        prev_words = words if words else None

    end_label = (
        ("env_success" if ep.success else "env_fail") if ep.end_reason == "env" else ep.end_reason
    )
    return {
        "uid": ep.uid,
        "run_dir": ep.run_dir,
        "suite": ep.suite,
        "task": ep.task_name,
        "env": ep.env,
        "success": ep.success,
        "done": ep.done,
        "end_reason": ep.end_reason,
        "end_label": end_label,
        "num_turns": len(ep.turns),
        "num_chunks": ep.num_chunks,
        "executed_steps": ep.executed_steps,
        "think_tokens": think_total,
        "answer_tokens": answer_total,
        "response_tokens": resp_total,
        "cum_response_tokens": last_cum_resp,
        "cum_generated_tokens": last_cum_gen,
        "cum_obs_tokens": last_cum_obs,
        "peak_context_tokens": peak_ctx,
        "response_budget": budget,
        "budget_util": (last_cum_resp / budget) if (last_cum_resp is not None and budget) else None,
        "gen_seconds": round(total_gen_s, 3) if total_gen_s is not None else None,
        "env_seconds": round(total_env_s, 3) if total_env_s is not None else None,
        "adj_think_cos_mean": round(sum(adj_cosines) / len(adj_cosines), 4) if adj_cosines else None,
        "adj_think_3gram_jaccard_mean": round(sum(adj_jaccards) / len(adj_jaccards), 4) if adj_jaccards else None,
        "max_reached_streak": max(reached_streaks, default=0),
        "max_same_dir_streak": max(same_dir_streaks, default=0),
    }


def _estimate_chunk_turn_savings(streaks: Sequence[int], max_chunk: int) -> int:
    """Turns saved if each mergeable streak of length L is packed into ceil(L / max_chunk) multi-waypoint chunks."""
    saved = 0
    for length in streaks:
        if length > 1:
            saved += length - math.ceil(length / max_chunk)
    return saved


def analyze_group(
    episodes: Sequence[EpisodeData],
    *,
    same_dir_cos: float,
) -> dict[str, Any]:
    """Computes full 4-group diagnostics over a collection of episodes."""
    ep_n = len(episodes)
    success_n = sum(ep.success for ep in episodes)
    end_counts = collections.Counter(
        ("env_success" if ep.success else "env_fail") if ep.end_reason == "env" else ep.end_reason
        for ep in episodes
    )
    failed_n = ep_n - success_n
    budget_fail_n = end_counts.get("budget", 0)

    all_turns = [t for ep in episodes for t in ep.turns]
    token_sources = collections.Counter(t.token_source for t in all_turns)
    latency_sources = collections.Counter(t.gen_seconds_source or "missing" for t in all_turns)

    # ---- Group 1: Context & Token Breakdown ----
    ep_think = [sum(t.think_tokens for t in ep.turns) for ep in episodes]
    ep_answer = [sum(t.answer_tokens for t in ep.turns) for ep in episodes]
    ep_resp = [sum(t.response_tokens for t in ep.turns) for ep in episodes]
    ep_cum_resp = [
        val
        for ep in episodes
        if (val := next((t.cum_response_tokens for t in reversed(ep.turns) if t.cum_response_tokens is not None), None))
        is not None
    ]
    ep_cum_obs = [
        val
        for ep in episodes
        if (val := next((t.cum_obs_tokens for t in reversed(ep.turns) if t.cum_obs_tokens is not None), None))
        is not None
    ]
    ep_peak_ctx = [
        max(vals)
        for ep in episodes
        if (vals := [t.prompt_tokens + t.response_tokens for t in ep.turns if t.prompt_tokens is not None])
    ]
    ep_budget_utils = [
        val / budget
        for ep in episodes
        if (val := next((t.cum_response_tokens for t in reversed(ep.turns) if t.cum_response_tokens is not None), None))
        is not None
        and (budget := next((t.response_budget for t in reversed(ep.turns) if t.response_budget is not None), None))
    ]

    turn_think = [t.think_tokens for t in all_turns]
    turn_answer = [t.answer_tokens for t in all_turns]
    turn_resp = [t.response_tokens for t in all_turns]
    turn_obs_deltas: list[int] = []
    for ep in episodes:
        prev_obs = 0
        for t in ep.turns:
            if t.cum_obs_tokens is not None:
                delta = t.cum_obs_tokens - prev_obs
                if delta > 0:
                    turn_obs_deltas.append(delta)
                prev_obs = t.cum_obs_tokens

    total_resp_tokens = sum(turn_resp)
    total_think_tokens = sum(turn_think)
    total_obs_tokens = sum(ep_cum_obs)
    total_cum_resp_tokens = sum(ep_cum_resp)

    by_turn_bucket: dict[str, Any] = {}
    for label, lo, hi in TURN_BUCKETS:
        bucket_turns = [t for t in all_turns if t.turn_idx >= lo and (hi is None or t.turn_idx <= hi)]
        by_turn_bucket[label] = {
            "turns": len(bucket_turns),
            "think_tokens": summarize_dist([t.think_tokens for t in bucket_turns], digits=1),
            "response_tokens": summarize_dist([t.response_tokens for t in bucket_turns], digits=1),
        }

    unfinished_think_turns = sum(1 for t in all_turns if not t.has_think_end and t.think_tokens > 0)
    soft_think_prompted_turns = sum(1 for t in all_turns if t.soft_think_prompted)
    forced_think_close_turns = sum(1 for t in all_turns if t.forced_think_close)
    mid_think_hinted_turns = sum(1 for t in all_turns if t.mid_think_hinted)
    phys_feedback_turns = sum(1 for t in all_turns if t.phys_feedback_triggered)

    context_metrics = {
        "token_sources": dict(token_sources),
        "episode_think_tokens": summarize_dist(ep_think, digits=1),
        "episode_answer_tokens": summarize_dist(ep_answer, digits=1),
        "episode_generated_tokens": summarize_dist(ep_resp, digits=1),
        "episode_cum_obs_tokens": summarize_dist(ep_cum_obs, digits=1),
        "episode_cum_response_tokens": summarize_dist(ep_cum_resp, digits=1),
        "episode_peak_context_tokens": summarize_dist(ep_peak_ctx, digits=1),
        "turn_think_tokens": summarize_dist(turn_think, digits=1),
        "turn_answer_tokens": summarize_dist(turn_answer, digits=1),
        "turn_response_tokens": summarize_dist(turn_resp, digits=1),
        "turn_obs_tokens_delta": summarize_dist(turn_obs_deltas, digits=1),
        "think_share_of_generated_pct": (
            round(100.0 * total_think_tokens / total_resp_tokens, 2) if total_resp_tokens else None
        ),
        "think_share_of_cum_response_pct": (
            round(100.0 * total_think_tokens / total_cum_resp_tokens, 2) if total_cum_resp_tokens else None
        ),
        "obs_share_of_cum_response_pct": (
            round(100.0 * total_obs_tokens / total_cum_resp_tokens, 2) if total_cum_resp_tokens else None
        ),
        "budget_util": summarize_dist([u * 100.0 for u in ep_budget_utils], digits=2),
        "episodes_over_50pct_budget": sum(1 for u in ep_budget_utils if u >= 0.5),
        "episodes_over_80pct_budget": sum(1 for u in ep_budget_utils if u >= 0.8),
        "episodes_over_95pct_budget": sum(1 for u in ep_budget_utils if u >= 0.95),
        "unfinished_think_turns": unfinished_think_turns,
        "unfinished_think_turn_pct": (
            round(100.0 * unfinished_think_turns / len(all_turns), 2) if all_turns else None
        ),
        "soft_think_prompted_turns": soft_think_prompted_turns,
        "soft_think_prompted_turn_pct": (
            round(100.0 * soft_think_prompted_turns / len(all_turns), 2) if all_turns else None
        ),
        "forced_think_close_turns": forced_think_close_turns,
        "forced_think_close_turn_pct": (
            round(100.0 * forced_think_close_turns / len(all_turns), 2) if all_turns else None
        ),
        "mid_think_hinted_turns": mid_think_hinted_turns,
        "mid_think_hinted_turn_pct": (
            round(100.0 * mid_think_hinted_turns / len(all_turns), 2) if all_turns else None
        ),
        "phys_feedback_turns": phys_feedback_turns,
        "phys_feedback_turn_pct": (
            round(100.0 * phys_feedback_turns / len(all_turns), 2) if all_turns else None
        ),
        "by_turn_bucket": by_turn_bucket,
    }

    # ---- Group 2: CoT Redundancy & Adjacent Similarity ----
    adj_cos: list[float] = []
    adj_jac3: list[float] = []
    adj_cos_same_cat: list[float] = []
    adj_cos_diff_cat: list[float] = []
    think_by_cat: dict[str, list[int]] = collections.defaultdict(list)
    total_executed = sum(ep.executed_steps for ep in episodes)
    total_cm_moved = 0.0

    for ep in episodes:
        prev_words: list[str] | None = None
        prev_cat: str | None = None
        for t in ep.turns:
            cat = t.geometry.category if t.geometry else "no_action"
            think_by_cat[cat].append(t.think_tokens)
            if t.geometry is not None:
                total_cm_moved += t.geometry.translation_cm
            words = tokenize_words(t.think_text)
            if prev_words is not None and words:
                if (cos := cosine_bow_similarity(prev_words, words)) is not None:
                    adj_cos.append(cos)
                    if prev_cat == cat:
                        adj_cos_same_cat.append(cos)
                    else:
                        adj_cos_diff_cat.append(cos)
                if (jac := ngram_jaccard(prev_words, words, n=3)) is not None:
                    adj_jac3.append(jac)
            prev_words = words if words else None
            prev_cat = cat

    cot_redundancy = {
        "adjacent_think_bow_cosine": summarize_dist(adj_cos, digits=4),
        "adjacent_think_3gram_jaccard": summarize_dist(adj_jac3, digits=4),
        "adjacent_cos_ge_0_7_pct": (
            round(100.0 * sum(1 for c in adj_cos if c >= 0.7) / len(adj_cos), 2) if adj_cos else None
        ),
        "adjacent_cos_ge_0_8_pct": (
            round(100.0 * sum(1 for c in adj_cos if c >= 0.8) / len(adj_cos), 2) if adj_cos else None
        ),
        "adjacent_cos_same_action_cat": summarize_dist(adj_cos_same_cat, digits=4),
        "adjacent_cos_diff_action_cat": summarize_dist(adj_cos_diff_cat, digits=4),
        "think_tokens_by_action_category": {
            cat: {
                **summarize_dist(vals, digits=1),
                "share_of_all_think_pct": (
                    round(100.0 * sum(vals) / total_think_tokens, 2) if total_think_tokens else None
                ),
            }
            for cat, vals in sorted(think_by_cat.items())
        },
        "think_tokens_per_executed_step": (
            round(total_think_tokens / total_executed, 2) if total_executed else None
        ),
        "think_tokens_per_cm_moved": (
            round(total_think_tokens / total_cm_moved, 2) if total_cm_moved > 1e-6 else None
        ),
    }

    # ---- Group 3: Action Chunk Granularity & Merge Potential ----
    ep_chunks = [ep.num_chunks for ep in episodes]
    ep_steps = [ep.executed_steps for ep in episodes]
    action_turns = [t for t in all_turns if t.action is not None]
    outcome_counts = collections.Counter(t.outcome or "unknown" for t in action_turns)
    category_counts = collections.Counter(t.geometry.category if t.geometry else "unknown" for t in action_turns)
    steps_per_chunk = [t.executed_steps for t in action_turns]
    trans_cm = [t.geometry.translation_cm for t in action_turns if t.geometry is not None]
    rot_rad = [t.geometry.rotation_rad for t in action_turns if t.geometry is not None]

    reached_streaks: list[int] = []
    same_dir_streaks: list[int] = []
    arm_grip_arm_patterns = 0

    for ep in episodes:
        cur_reached = 0
        cur_same_dir = 0
        prev_dir: tuple[float, ...] | None = None
        prev_reached_arm = False
        cats_outcomes: list[tuple[str, str | None]] = []

        for t in ep.turns:
            if t.action is None:
                continue
            cat = t.geometry.category if t.geometry else "unknown"
            cats_outcomes.append((cat, t.outcome))

            if t.outcome == "reached":
                cur_reached += 1
            else:
                if cur_reached > 0:
                    reached_streaks.append(cur_reached)
                    cur_reached = 0

            is_reached_arm = (
                t.outcome == "reached"
                and t.geometry is not None
                and cat in ("micro_move", "large_move")
                and t.geometry.direction_vec is not None
            )
            if is_reached_arm:
                cos = vec_cosine(prev_dir, t.geometry.direction_vec) if prev_reached_arm else None
                if cos is not None and cos >= same_dir_cos:
                    cur_same_dir += 1
                else:
                    if cur_same_dir > 0:
                        same_dir_streaks.append(cur_same_dir)
                    cur_same_dir = 1
                prev_dir = t.geometry.direction_vec
                prev_reached_arm = True
            else:
                if cur_same_dir > 0:
                    same_dir_streaks.append(cur_same_dir)
                    cur_same_dir = 0
                prev_dir = None
                prev_reached_arm = False

        if cur_reached > 0:
            reached_streaks.append(cur_reached)
        if cur_same_dir > 0:
            same_dir_streaks.append(cur_same_dir)

        for i in range(len(cats_outcomes) - 2):
            (c0, o0), (c1, o1), (c2, o2) = cats_outcomes[i], cats_outcomes[i + 1], cats_outcomes[i + 2]
            if (
                c0 in ("micro_move", "large_move")
                and c1 == "gripper_only"
                and c2 in ("micro_move", "large_move")
                and o0 == "reached"
                and o1 == "reached"
                and o2 == "reached"
            ):
                arm_grip_arm_patterns += 1

    total_action_turns = len(action_turns)
    chunk_savings_reached = {
        f"chunk_{k}": {
            "turns_saved": saved,
            "turn_reduction_pct": round(100.0 * saved / total_action_turns, 2) if total_action_turns else None,
        }
        for k in (2, 3, 4)
        for saved in (_estimate_chunk_turn_savings(reached_streaks, k),)
    }
    chunk_savings_same_dir = {
        f"chunk_{k}": {
            "turns_saved": saved,
            "turn_reduction_pct": round(100.0 * saved / total_action_turns, 2) if total_action_turns else None,
        }
        for k in (2, 3, 4)
        for saved in (_estimate_chunk_turn_savings(same_dir_streaks, k),)
    }

    action_chunk_metrics = {
        "episode_num_chunks": summarize_dist(ep_chunks, digits=2),
        "episode_executed_steps": summarize_dist(ep_steps, digits=1),
        "executed_steps_per_chunk": summarize_dist(steps_per_chunk, digits=2),
        "outcome_counts": dict(outcome_counts),
        "outcome_pct": {
            k: round(100.0 * v / total_action_turns, 2) for k, v in sorted(outcome_counts.items())
        }
        if total_action_turns
        else {},
        "action_category_counts": dict(category_counts),
        "action_category_pct": {
            k: round(100.0 * v / total_action_turns, 2) for k, v in sorted(category_counts.items())
        }
        if total_action_turns
        else {},
        "translation_cm_per_action": summarize_dist(trans_cm, digits=2),
        "rotation_rad_per_action": summarize_dist(rot_rad, digits=3),
        "reached_streak_lengths": summarize_dist(reached_streaks, digits=2),
        "same_dir_arm_streak_lengths": summarize_dist(same_dir_streaks, digits=2),
        "arm_gripper_arm_reached_triplets": arm_grip_arm_patterns,
        "upper_bound_savings_all_reached": chunk_savings_reached,
        "conservative_savings_same_dir_only": chunk_savings_same_dir,
    }

    # ---- Group 4: End-to-End Latency Breakdown ----
    turn_gen_s = [t.gen_seconds for t in all_turns if t.gen_seconds is not None]
    turn_env_s = [t.env_seconds for t in all_turns if t.env_seconds is not None]
    ep_gen_s = [sum(vals) for ep in episodes if (vals := [t.gen_seconds for t in ep.turns if t.gen_seconds is not None])]
    ep_env_s = [
        sum(vals) + (ep.open_seconds or 0.0)
        for ep in episodes
        if (vals := [t.env_seconds for t in ep.turns if t.env_seconds is not None]) or ep.open_seconds is not None
    ]
    effective_tps = [
        t.response_tokens / t.gen_seconds
        for t in all_turns
        if t.gen_seconds is not None and t.gen_seconds > 1e-3 and t.response_tokens > 0
    ]
    est_think_s = [
        t.gen_seconds * (t.think_tokens / t.response_tokens)
        for t in all_turns
        if t.gen_seconds is not None and t.response_tokens > 0
    ]
    est_answer_s = [
        t.gen_seconds * (t.answer_tokens / t.response_tokens)
        for t in all_turns
        if t.gen_seconds is not None and t.response_tokens > 0
    ]
    total_gen_s_sum = sum(turn_gen_s)
    total_env_s_sum = sum(ep_env_s)
    total_active_s = total_gen_s_sum + total_env_s_sum

    latency_metrics = {
        "latency_sources": dict(latency_sources),
        "turn_gen_seconds": summarize_dist(turn_gen_s, digits=3),
        "turn_env_seconds": summarize_dist(turn_env_s, digits=3),
        "turn_est_think_seconds": summarize_dist(est_think_s, digits=3),
        "turn_est_answer_seconds": summarize_dist(est_answer_s, digits=3),
        "turn_effective_tps": summarize_dist(effective_tps, digits=1),
        "episode_gen_seconds": summarize_dist(ep_gen_s, digits=2),
        "episode_env_seconds": summarize_dist(ep_env_s, digits=2),
        "gen_share_of_total_time_pct": (
            round(100.0 * total_gen_s_sum / total_active_s, 2) if total_active_s > 1e-6 else None
        ),
        "env_share_of_total_time_pct": (
            round(100.0 * total_env_s_sum / total_active_s, 2) if total_active_s > 1e-6 else None
        ),
    }

    return {
        "overview": {
            "episodes": ep_n,
            "success": success_n,
            "success_rate_pct": round(100.0 * success_n / ep_n, 2) if ep_n else None,
            "failed": failed_n,
            "end_reasons": dict(end_counts),
            "budget_share_of_failures_pct": (
                round(100.0 * budget_fail_n / failed_n, 2) if failed_n else 0.0
            ),
            "total_turns": len(all_turns),
            "total_action_turns": total_action_turns,
        },
        "context_tokens": context_metrics,
        "cot_redundancy": cot_redundancy,
        "action_chunk": action_chunk_metrics,
        "latency": latency_metrics,
    }


def analyze_runs(
    run_dirs: Sequence[str],
    *,
    tokenizer_path: str | None = None,
    think_end: str = DEFAULT_THINK_END,
    small_move_cm: float = 2.0,
    small_rot_rad: float = 0.1,
    same_dir_cos: float = 0.7,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Loads and analyzes one or more PEAR run directories into a unified summary + flat per-episode records."""
    counter = TokenCounter(tokenizer_path)
    episodes: list[EpisodeData] = []
    train_log_ends: collections.Counter = collections.Counter()
    vllm_samples: dict[str, list[float]] = {
        "cache_hit_pct": [],
        "gen_tps": [],
        "prompt_tps": [],
        "preempt_per_min": [],
    }

    for run_dir in run_dirs:
        run_eps, run_ends, run_vllm = load_run_episodes(
            run_dir,
            counter,
            think_end=think_end,
            small_move_cm=small_move_cm,
            small_rot_rad=small_rot_rad,
        )
        episodes.extend(run_eps)
        train_log_ends.update(run_ends)
        for key, vals in run_vllm.items():
            vllm_samples[key].extend(vals)

    success_eps = [ep for ep in episodes if ep.success]
    fail_eps = [ep for ep in episodes if not ep.success]

    by_suite: dict[str, Any] = {}
    suites = sorted({ep.suite for ep in episodes})
    for suite in suites:
        suite_eps = [ep for ep in episodes if ep.suite == suite]
        suite_analysis = analyze_group(suite_eps, same_dir_cos=same_dir_cos)
        by_suite[suite] = {
            "episodes": suite_analysis["overview"]["episodes"],
            "success_rate_pct": suite_analysis["overview"]["success_rate_pct"],
            "end_reasons": suite_analysis["overview"]["end_reasons"],
            "mean_num_chunks": suite_analysis["action_chunk"]["episode_num_chunks"]["mean"],
            "mean_ep_think_tokens": suite_analysis["context_tokens"]["episode_think_tokens"]["mean"],
            "mean_turn_think_tokens": suite_analysis["context_tokens"]["turn_think_tokens"]["mean"],
            "mean_ep_gen_seconds": suite_analysis["latency"]["episode_gen_seconds"]["mean"],
        }

    summary = {
        "run_dirs": [os.path.abspath(d) for d in run_dirs],
        "config": {
            "think_end": think_end,
            "small_move_cm": small_move_cm,
            "small_rot_rad": small_rot_rad,
            "same_dir_cos": same_dir_cos,
            "tokenizer": tokenizer_path,
        },
        "overall": analyze_group(episodes, same_dir_cos=same_dir_cos),
        "success_only": analyze_group(success_eps, same_dir_cos=same_dir_cos),
        "failure_only": analyze_group(fail_eps, same_dir_cos=same_dir_cos),
        "by_suite": by_suite,
        "train_log_end_reasons": dict(train_log_ends),
        "vllm_engine_metrics": {k: summarize_dist(v, digits=2) for k, v in vllm_samples.items()},
    }
    flat_records = [compute_episode_flat_record(ep, same_dir_cos=same_dir_cos) for ep in episodes]
    return summary, flat_records


def _fmt(val: Any, suffix: str = "") -> str:
    if val is None:
        return "n/a"
    return f"{val}{suffix}"


def _fmt_dist(dist: dict[str, Any], suffix: str = "") -> str:
    if not dist or not dist.get("n"):
        return "n/a"
    return (
        f"mean={dist['mean']}{suffix}, p50={dist['p50']}{suffix}, "
        f"p90={dist['p90']}{suffix}, p99={dist['p99']}{suffix}, max={dist['max']}{suffix}"
    )


def render_markdown(summary: dict[str, Any]) -> str:
    """Renders a concise Markdown diagnostic report."""
    ov = summary["overall"]["overview"]
    ct = summary["overall"]["context_tokens"]
    cr = summary["overall"]["cot_redundancy"]
    ac = summary["overall"]["action_chunk"]
    lt = summary["overall"]["latency"]

    suc_ct = summary["success_only"]["context_tokens"]
    fail_ct = summary["failure_only"]["context_tokens"]
    suc_ac = summary["success_only"]["action_chunk"]
    fail_ac = summary["failure_only"]["action_chunk"]

    lines = [
        "# PEAR Run Diagnostic Report",
        "",
        f"- **Runs**: `{', '.join(summary['run_dirs'])}`",
        f"- **Episodes**: {ov['episodes']} | **Success**: {ov['success']} ({_fmt(ov['success_rate_pct'], '%')}) | "
        f"**Turns**: {ov['total_turns']} (actions: {ov['total_action_turns']})",
        f"- **End Reasons (per-episode)**: `{ov['end_reasons']}` "
        f"(budget share of failures: {_fmt(ov['budget_share_of_failures_pct'], '%')})",
    ]
    if summary["train_log_end_reasons"]:
        lines.append(f"- **End Reasons (`train.log`)**: `{summary['train_log_end_reasons']}`")

    lines += [
        "",
        "## 1. Context & Token Breakdown (256K Bottleneck)",
        f"- **Token source**: `{ct['token_sources']}`",
        f"- **Think share**: {_fmt(ct['think_share_of_generated_pct'], '%')} of generated tokens | "
        f"{_fmt(ct['think_share_of_cum_response_pct'], '%')} of cumulative response | "
        f"Obs share: {_fmt(ct['obs_share_of_cum_response_pct'], '%')}",
        f"- **Turn think tokens**: {_fmt_dist(ct['turn_think_tokens'])}",
        f"- **Turn answer tokens**: {_fmt_dist(ct['turn_answer_tokens'])}",
        f"- **Turn obs tokens delta**: {_fmt_dist(ct['turn_obs_tokens_delta'])}",
        f"- **Episode think tokens (all)**: {_fmt_dist(ct['episode_think_tokens'])}",
        f"- **Episode think tokens (success)**: {_fmt_dist(suc_ct['episode_think_tokens'])}",
        f"- **Episode think tokens (failure)**: {_fmt_dist(fail_ct['episode_think_tokens'])}",
        f"- **Episode cum response tokens**: {_fmt_dist(ct['episode_cum_response_tokens'])}",
        f"- **Episode peak context tokens**: {_fmt_dist(ct['episode_peak_context_tokens'])}",
        f"- **Budget utilization (%)**: {_fmt_dist(ct['budget_util'], '%')} "
        f"(>=50%: {ct['episodes_over_50pct_budget']}, >=80%: {ct['episodes_over_80pct_budget']}, "
        f">=95%: {ct['episodes_over_95pct_budget']})",
        f"- **Unfinished `<think>` turns**: {ct['unfinished_think_turns']} ({_fmt(ct['unfinished_think_turn_pct'], '%')})",
    ]
    if (
        ct["soft_think_prompted_turns"]
        or ct["forced_think_close_turns"]
        or ct["mid_think_hinted_turns"]
        or ct["phys_feedback_turns"]
    ):
        lines.append(
            f"- **Thinking control triggers**: soft_wrapup={ct['soft_think_prompted_turns']} "
            f"({_fmt(ct['soft_think_prompted_turn_pct'], '%')}), "
            f"forced_close={ct['forced_think_close_turns']} "
            f"({_fmt(ct['forced_think_close_turn_pct'], '%')}), "
            f"mid_turn_hint={ct['mid_think_hinted_turns']} "
            f"({_fmt(ct['mid_think_hinted_turn_pct'], '%')}), "
            f"phys_feedback={ct['phys_feedback_turns']} "
            f"({_fmt(ct['phys_feedback_turn_pct'], '%')})"
        )
    lines += [
        "",
        "### Thinking Length by Turn Index",
        "| Turn Bucket | Turns | Think Tokens (mean / p50 / p90 / max) |",
        "| --- | ---: | --- |",
    ]
    for label, bucket in ct["by_turn_bucket"].items():
        d = bucket["think_tokens"]
        lines.append(
            f"| `{label}` | {bucket['turns']} | {_fmt(d['mean'])} / {_fmt(d['p50'])} / {_fmt(d['p90'])} / {_fmt(d['max'])} |"
        )

    lines += [
        "",
        "## 2. CoT Redundancy & Adjacent-Turn Similarity",
        f"- **Adjacent `<think>` BoW cosine**: {_fmt_dist(cr['adjacent_think_bow_cosine'])} "
        f"(>=0.7: {_fmt(cr['adjacent_cos_ge_0_7_pct'], '%')}, >=0.8: {_fmt(cr['adjacent_cos_ge_0_8_pct'], '%')})",
        f"- **Adjacent `<think>` 3-gram Jaccard**: {_fmt_dist(cr['adjacent_think_3gram_jaccard'])}",
        f"- **Adjacent cosine (same vs. diff action category)**: "
        f"same mean={_fmt(cr['adjacent_cos_same_action_cat']['mean'])} vs. "
        f"diff mean={_fmt(cr['adjacent_cos_diff_action_cat']['mean'])}",
        f"- **Reasoning efficiency**: {_fmt(cr['think_tokens_per_executed_step'])} think tok / native step | "
        f"{_fmt(cr['think_tokens_per_cm_moved'])} think tok / cm moved",
        "",
        "### Thinking Tokens by Action Category",
        "| Category | Turns | Think Share | Think Tokens (mean / p50 / p90) |",
        "| --- | ---: | ---: | --- |",
    ]
    for cat, stats in cr["think_tokens_by_action_category"].items():
        lines.append(
            f"| `{cat}` | {stats['n']} | {_fmt(stats['share_of_all_think_pct'], '%')} | "
            f"{_fmt(stats['mean'])} / {_fmt(stats['p50'])} / {_fmt(stats['p90'])} |"
        )

    lines += [
        "",
        "## 3. Action Chunk Granularity & Merge Potential",
        f"- **Chunks per episode (all)**: {_fmt_dist(ac['episode_num_chunks'])}",
        f"- **Chunks per episode (success vs. fail)**: "
        f"success mean={_fmt(suc_ac['episode_num_chunks']['mean'])}, "
        f"fail mean={_fmt(fail_ac['episode_num_chunks']['mean'])}",
        f"- **Executed native steps per chunk**: {_fmt_dist(ac['executed_steps_per_chunk'])}",
        f"- **Outcomes**: `{ac['outcome_counts']}` (`{ac['outcome_pct']}` %)",
        f"- **Action categories (%)**: `{ac['action_category_pct']}`",
        f"- **Translation per action (cm)**: {_fmt_dist(ac['translation_cm_per_action'], ' cm')}",
        f"- **Rotation per action (rad)**: {_fmt_dist(ac['rotation_rad_per_action'], ' rad')}",
        f"- **Consecutive `reached` streak length**: {_fmt_dist(ac['reached_streak_lengths'])}",
        f"- **Consecutive same-direction arm streak length**: {_fmt_dist(ac['same_dir_arm_streak_lengths'])}",
        f"- **`arm -> gripper -> arm` all-`reached` triplets**: {ac['arm_gripper_arm_reached_triplets']}",
        f"- **Turn reduction if packing consecutive `reached` (upper bound)**: "
        f"chunk-2={_fmt(ac['upper_bound_savings_all_reached']['chunk_2']['turn_reduction_pct'], '%')}, "
        f"chunk-3={_fmt(ac['upper_bound_savings_all_reached']['chunk_3']['turn_reduction_pct'], '%')}, "
        f"chunk-4={_fmt(ac['upper_bound_savings_all_reached']['chunk_4']['turn_reduction_pct'], '%')}",
        f"- **Turn reduction if packing same-direction arm moves only (conservative)**: "
        f"chunk-2={_fmt(ac['conservative_savings_same_dir_only']['chunk_2']['turn_reduction_pct'], '%')}, "
        f"chunk-3={_fmt(ac['conservative_savings_same_dir_only']['chunk_3']['turn_reduction_pct'], '%')}, "
        f"chunk-4={_fmt(ac['conservative_savings_same_dir_only']['chunk_4']['turn_reduction_pct'], '%')}",
        "",
        "## 4. End-to-End Latency Breakdown",
        f"- **Latency source**: `{lt['latency_sources']}`",
        f"- **Time share**: generation={_fmt(lt['gen_share_of_total_time_pct'], '%')} vs. "
        f"env/sim={_fmt(lt['env_share_of_total_time_pct'], '%')}",
        f"- **Turn generation time (s)**: {_fmt_dist(lt['turn_gen_seconds'], 's')}",
        f"- **Turn env execution time (s)**: {_fmt_dist(lt['turn_env_seconds'], 's')}",
        f"- **Turn est. thinking time (s)**: {_fmt_dist(lt['turn_est_think_seconds'], 's')}",
        f"- **Turn effective throughput (tok/s)**: {_fmt_dist(lt['turn_effective_tps'], ' tok/s')}",
        f"- **Episode generation time (s)**: {_fmt_dist(lt['episode_gen_seconds'], 's')}",
        f"- **Episode env execution time (s)**: {_fmt_dist(lt['episode_env_seconds'], 's')}",
    ]

    vllm = summary["vllm_engine_metrics"]
    if any(v["n"] for v in vllm.values()):
        lines += [
            f"- **vLLM prefix cache hit (%)**: {_fmt_dist(vllm['cache_hit_pct'], '%')}",
            f"- **vLLM cluster gen throughput (tok/s)**: {_fmt_dist(vllm['gen_tps'], ' tok/s')}",
            f"- **vLLM cluster prompt throughput (tok/s)**: {_fmt_dist(vllm['prompt_tps'], ' tok/s')}",
            f"- **vLLM preemptions (/min)**: {_fmt_dist(vllm['preempt_per_min'])}",
        ]

    if summary["by_suite"]:
        lines += [
            "",
            "## 5. Breakdown by Suite / Data Source",
            "| Suite | Episodes | SR | Mean Chunks | Mean Ep Think Tok | Mean Turn Think Tok | Mean Ep Gen (s) | End Reasons |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for suite, s in summary["by_suite"].items():
            lines.append(
                f"| `{suite}` | {s['episodes']} | {_fmt(s['success_rate_pct'], '%')} | "
                f"{_fmt(s['mean_num_chunks'])} | {_fmt(s['mean_ep_think_tokens'])} | "
                f"{_fmt(s['mean_turn_think_tokens'])} | {_fmt(s['mean_ep_gen_seconds'])} | `{s['end_reasons']}` |"
            )

    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "runs",
        nargs="+",
        help="One or more PEAR run directories (each containing sim/, val_dumps/, train.log, progress.log)",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional HuggingFace tokenizer path for exact token counts on legacy logs without token telemetry",
    )
    parser.add_argument("--think-end", default=DEFAULT_THINK_END, help="Thinking end marker (default: </think>)")
    parser.add_argument(
        "--small-move-cm", type=float, default=2.0, help="Translation threshold (cm) for micro_move classification"
    )
    parser.add_argument(
        "--small-rot-rad", type=float, default=0.1, help="Rotation threshold (rad) for micro_move classification"
    )
    parser.add_argument(
        "--same-dir-cos",
        type=float,
        default=0.7,
        help="Cosine similarity threshold for consecutive same-direction arm moves",
    )
    parser.add_argument("--json", dest="json_path", type=Path, default=None, help="Write structured JSON summary here")
    parser.add_argument("--md", dest="md_path", type=Path, default=None, help="Write Markdown report here")
    parser.add_argument(
        "--per-episode-jsonl",
        type=Path,
        default=None,
        help="Write one flat JSON record per episode here for plotting or pandas analysis",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    summary, flat_records = analyze_runs(
        args.runs,
        tokenizer_path=args.tokenizer,
        think_end=args.think_end,
        small_move_cm=args.small_move_cm,
        small_rot_rad=args.small_rot_rad,
        same_dir_cos=args.same_dir_cos,
    )
    report = render_markdown(summary)
    print(report)

    if args.json_path:
        args.json_path.parent.mkdir(parents=True, exist_ok=True)
        args.json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    if args.md_path:
        args.md_path.parent.mkdir(parents=True, exist_ok=True)
        args.md_path.write_text(report)
    if args.per_episode_jsonl:
        args.per_episode_jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.per_episode_jsonl.open("w") as handle:
            for rec in flat_records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
