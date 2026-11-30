from __future__ import annotations

import json
import subprocess
import sys
import tarfile
from pathlib import Path

import scripts.analyze_run as analyze_run


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def _make_arm_action(x: float = 0.0, y: float = 0.0, z: float = 0.0, width: float = 0.0) -> dict:
    return {"arm": {"x": x, "y": y, "z": z, "roll": 0.0, "pitch": 0.0, "yaw": 0.0}, "gripper": {"width": width}}


def test_action_geometry_categories_and_dual_arm() -> None:
    assert analyze_run.extract_action_geometry(_make_arm_action()).category == "zero_noop"
    assert analyze_run.extract_action_geometry(_make_arm_action(width=-1.0)).category == "gripper_only"
    assert analyze_run.extract_action_geometry(_make_arm_action(x=1.0, y=0.5)).category == "micro_move"
    assert analyze_run.extract_action_geometry(_make_arm_action(x=5.0)).category == "large_move"
    assert analyze_run.extract_action_geometry(_make_arm_action(x=3.0, width=-1.0)).category == "arm_and_gripper"

    dual = {
        "left_arm": {"x": 3.0, "y": 4.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "right_arm": {"x": 0.0, "y": 0.0, "z": 0.0, "roll": 0.0, "pitch": 0.0, "yaw": 0.0},
        "left_gripper": {"width": 0.0},
        "right_gripper": {"width": 0.0},
    }
    geom = analyze_run.extract_action_geometry(dual)
    assert geom is not None
    assert geom.category == "large_move"
    assert abs(geom.translation_cm - 5.0) < 1e-6


def test_analyze_runs_with_full_telemetry(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_telemetry"
    env_ok = {"suite": "libero_spatial", "task_id": 0, "trial_id": 0}
    env_budget = {"suite": "libero_10", "task_id": 2, "trial_id": 1}

    # Episode 1 (success): 4 chunks = large_move -> micro_move (same dir) -> gripper_only -> large_move
    uid1 = "ep_ok_001"
    _write_jsonl(
        run_dir / "sim" / "actions_100.jsonl",
        [
            {"time": 100.0, "seconds": 0.4, "uid": uid1, "env": env_ok, "steps_before": 0, "action": None, "outcome": None, "executed": 0, "done": False, "success": False, "state": {}},
            {"time": 103.5, "seconds": 0.5, "uid": uid1, "env": env_ok, "steps_before": 0, "action": _make_arm_action(x=4.0), "outcome": "reached", "executed": 12, "done": False, "success": False, "state": {}},
            {"time": 106.5, "seconds": 0.5, "uid": uid1, "env": env_ok, "steps_before": 12, "action": _make_arm_action(x=1.5), "outcome": "reached", "executed": 6, "done": False, "success": False, "state": {}},
            {"time": 109.0, "seconds": 0.3, "uid": uid1, "env": env_ok, "steps_before": 18, "action": _make_arm_action(width=-1.0), "outcome": "reached", "executed": 8, "done": False, "success": False, "state": {}},
            {"time": 112.0, "seconds": 0.4, "uid": uid1, "env": env_ok, "steps_before": 26, "action": _make_arm_action(z=6.0), "outcome": "done", "executed": 14, "done": True, "success": True, "state": {}},
            # Episode 2 (budget failure): 1 stopped action + 1 truncated turn
            {"time": 200.0, "seconds": 0.5, "uid": "ep_fail_002", "env": env_budget, "steps_before": 0, "action": None, "outcome": None, "executed": 0, "done": False, "success": False, "state": {}},
            {"time": 210.0, "seconds": 0.6, "uid": "ep_fail_002", "env": env_budget, "steps_before": 0, "action": _make_arm_action(x=1.0), "outcome": "stopped", "executed": 10, "done": False, "success": False, "state": {}},
        ],
    )
    _write_jsonl(
        run_dir / "sim" / "turns_100.jsonl",
        [
            {
                "time": 103.0, "uid": uid1, "env": env_ok, "turn": 0,
                "text": "<think>move arm forward toward red mug on table carefully</think>\n```json\n{}\n```",
                "gen_seconds": 2.5, "prompt_tokens": 1200, "response_tokens": 500, "think_tokens": 460,
                "answer_tokens": 40, "has_think_end": True, "cum_response_tokens": 500,
                "cum_generated_tokens": 500, "cum_obs_tokens": 0, "response_budget": 10000,
            },
            {
                "time": 106.0, "uid": uid1, "env": env_ok, "turn": 1,
                "text": "<think>move arm forward toward red mug on table slightly</think>\n```json\n{}\n```",
                "gen_seconds": 2.0, "prompt_tokens": 2250, "response_tokens": 400, "think_tokens": 360,
                "answer_tokens": 40, "has_think_end": True, "cum_response_tokens": 1450,
                "cum_generated_tokens": 900, "cum_obs_tokens": 550, "response_budget": 10000,
            },
            {
                "time": 108.7, "uid": uid1, "env": env_ok, "turn": 2,
                "text": "<think>now close the gripper firmly around mug handle</think>\n```json\n{}\n```",
                "gen_seconds": 1.5, "prompt_tokens": 3200, "response_tokens": 300, "think_tokens": 260,
                "answer_tokens": 40, "has_think_end": True, "cum_response_tokens": 2300,
                "cum_generated_tokens": 1200, "cum_obs_tokens": 1100, "response_budget": 10000,
            },
            {
                "time": 111.6, "uid": uid1, "env": env_ok, "turn": 3,
                "text": "<think>lift the mug straight up along z axis</think>\n```json\n{}\n```",
                "gen_seconds": 1.8, "prompt_tokens": 4050, "response_tokens": 350, "think_tokens": 310,
                "answer_tokens": 40, "has_think_end": True, "cum_response_tokens": 3200,
                "cum_generated_tokens": 1550, "cum_obs_tokens": 1650, "response_budget": 10000,
            },
            # Episode 2 turns (hits budget on turn 1 mid-thinking)
            {
                "time": 209.4, "uid": "ep_fail_002", "env": env_budget, "turn": 0,
                "text": "<think>checking scene layout and trying small move</think>\n```json\n{}\n```",
                "gen_seconds": 8.0, "prompt_tokens": 1200, "response_tokens": 4500, "think_tokens": 4460,
                "answer_tokens": 40, "has_think_end": True, "cum_response_tokens": 4500,
                "cum_generated_tokens": 4500, "cum_obs_tokens": 0, "response_budget": 10000,
            },
            {
                "time": 220.0, "uid": "ep_fail_002", "env": env_budget, "turn": 1,
                "text": "<think>still stuck analyzing scene layout forever without stopping",
                "gen_seconds": 10.0, "prompt_tokens": 6250, "response_tokens": 4950, "think_tokens": 4950,
                "answer_tokens": 0, "has_think_end": False, "cum_response_tokens": 10000,
                "cum_generated_tokens": 9450, "cum_obs_tokens": 550, "response_budget": 10000,
            },
        ],
    )
    _write_jsonl(
        run_dir / "val_dumps" / "eval_0.jsonl",
        [
            {
                "step": 0, "uid": "group_1", "data_source": "libero_spatial", "score": 1.0, "num_turns": 4,
                "extra_fields": {
                    "episode": {
                        "uid": uid1, "env": env_ok, "num_chunks": 4, "executed_steps": 40,
                        "done": True, "success": True, "end_reason": "env",
                    }
                },
            },
            {
                "step": 0, "uid": "group_2", "data_source": "libero_10", "score": 0.0, "num_turns": 2,
                "extra_fields": {
                    "episode": {
                        "uid": "ep_fail_002", "env": env_budget, "num_chunks": 1, "executed_steps": 10,
                        "done": False, "success": False, "end_reason": "budget",
                    }
                },
            },
        ],
    )
    (run_dir / "progress.log").write_text(
        "12:00:00 | engines 1/1 gen 1.2k tok/s prompt 3.5k tok/s run 4 wait 0 cachehit 92.5% preempt 0/min\n"
    )

    summary, flat = analyze_run.analyze_runs([str(run_dir)])
    ov = summary["overall"]["overview"]
    assert ov["episodes"] == 2
    assert ov["success"] == 1
    assert ov["end_reasons"] == {"env_success": 1, "budget": 1}
    assert ov["budget_share_of_failures_pct"] == 100.0

    ct = summary["overall"]["context_tokens"]
    assert ct["token_sources"] == {"logged": 6}
    assert ct["unfinished_think_turns"] == 1
    assert ct["episodes_over_95pct_budget"] == 1
    assert ct["turn_obs_tokens_delta"]["mean"] == 550.0

    ac = summary["overall"]["action_chunk"]
    assert ac["outcome_counts"] == {"reached": 3, "done": 1, "stopped": 1}
    assert ac["same_dir_arm_streak_lengths"]["max"] == 2
    assert ac["conservative_savings_same_dir_only"]["chunk_2"]["turns_saved"] == 1

    lt = summary["overall"]["latency"]
    assert lt["latency_sources"] == {"logged": 6}
    assert abs(lt["gen_share_of_total_time_pct"] - 88.97) < 0.05
    assert summary["vllm_engine_metrics"]["cache_hit_pct"]["mean"] == 92.5
    assert len(flat) == 2


def test_analyze_runs_legacy_logs_and_cli_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run_legacy"
    env_a = {"suite": "libero_goal", "task_id": 1, "trial_id": 0}
    uid = "legacy_uid_1"

    # Legacy logs: no token counts, no gen_seconds, no val_dumps yet, end_reason only in train.log
    _write_jsonl(
        run_dir / "sim" / "actions_1.jsonl",
        [
            {"time": 10.0, "seconds": 0.2, "uid": uid, "env": env_a, "steps_before": 0, "action": None, "outcome": None, "executed": 0, "done": False, "success": False, "state": {}},
            {"time": 13.0, "seconds": 0.5, "uid": uid, "env": env_a, "steps_before": 0, "action": _make_arm_action(x=3.0), "outcome": "reached", "executed": 10, "done": False, "success": False, "state": {}},
            {"time": 16.0, "seconds": 0.5, "uid": uid, "env": env_a, "steps_before": 10, "action": _make_arm_action(width=-1.0), "outcome": "reached", "executed": 5, "done": False, "success": False, "state": {}},
            {"time": 19.0, "seconds": 0.5, "uid": uid, "env": env_a, "steps_before": 15, "action": _make_arm_action(z=5.0), "outcome": "reached", "executed": 12, "done": False, "success": False, "state": {}},
        ],
    )
    _write_jsonl(
        run_dir / "sim" / "turns_1.jsonl",
        [
            {"time": 12.5, "uid": uid, "env": env_a, "turn": 0, "text": "<think>approach object</think>```json\n{}\n```"},
            {"time": 15.5, "uid": uid, "env": env_a, "turn": 1, "text": "<think>close gripper</think>```json\n{}\n```"},
            {"time": 18.5, "uid": uid, "env": env_a, "turn": 2, "text": "<think>lift object up</think>```json\n{}\n```"},
        ],
    )
    end_rec = {
        "env": env_a, "task": "libero_goal/task_1", "success": False, "done": False,
        "end_reason": "budget", "num_chunks": 3, "executed_steps": 27, "uid": "prompt_grp", "step": 0,
    }
    (run_dir / "train.log").write_text(f"WARNING EPISODE_END {end_rec!r}\n")

    out_json = tmp_path / "out" / "report.json"
    out_md = tmp_path / "out" / "report.md"
    out_eps = tmp_path / "out" / "episodes.jsonl"

    proc = subprocess.run(
        [
            sys.executable,
            "scripts/analyze_run.py",
            str(run_dir),
            "--json",
            str(out_json),
            "--md",
            str(out_md),
            "--per-episode-jsonl",
            str(out_eps),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "# PEAR Run Diagnostic Report" in proc.stdout
    payload = json.loads(out_json.read_text())
    assert payload["overall"]["overview"]["end_reasons"] == {"budget": 1}
    assert payload["overall"]["context_tokens"]["token_sources"] == {"estimated_chars": 3}
    assert payload["overall"]["latency"]["latency_sources"] == {"estimated_wall": 3}
    assert payload["overall"]["action_chunk"]["arm_gripper_arm_reached_triplets"] == 1
    assert out_md.is_file() and out_eps.is_file()


def test_analyze_runs_reads_exported_sim_logs_tarball(tmp_path: Path) -> None:
    run_dir = tmp_path / "exported_shard"
    stage_sim = tmp_path / "stage" / "sim"
    env_a = {"suite": "libero_object", "task_id": 0, "trial_id": 0}
    uid = "tar_uid_1"

    _write_jsonl(
        stage_sim / "actions_7.jsonl",
        [
            {"time": 1.0, "seconds": 0.1, "uid": uid, "env": env_a, "steps_before": 0, "action": None, "outcome": None, "executed": 0, "done": False, "success": False, "state": {}},
            {"time": 3.0, "seconds": 0.4, "uid": uid, "env": env_a, "steps_before": 0, "action": _make_arm_action(x=4.0), "outcome": "done", "executed": 15, "done": True, "success": True, "state": {}},
        ],
    )
    _write_jsonl(
        stage_sim / "turns_7.jsonl",
        [
            {
                "time": 2.6, "uid": uid, "env": env_a, "turn": 0,
                "text": "<think>move to target</think>\n```json\n{}\n```",
                "gen_seconds": 1.5, "prompt_tokens": 900, "response_tokens": 120,
                "think_tokens": 90, "answer_tokens": 30, "has_think_end": True,
                "cum_response_tokens": 120, "cum_generated_tokens": 120, "cum_obs_tokens": 0,
                "response_budget": 65536,
            }
        ],
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(run_dir / "sim_logs.tar.gz", "w:gz") as archive:
        archive.add(stage_sim, arcname="sim")

    summary, flat = analyze_run.analyze_runs([str(run_dir)])
    assert summary["overall"]["overview"]["episodes"] == 1
    assert summary["overall"]["overview"]["success"] == 1
    assert summary["overall"]["context_tokens"]["turn_think_tokens"]["mean"] == 90.0
    assert flat[0]["uid"] == uid
