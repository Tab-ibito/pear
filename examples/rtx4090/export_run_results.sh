#!/usr/bin/env bash
# Exports a PEAR evaluation run's summary, diagnostics, and full compressed artifacts via one or more channels.
# Designed for encapsulated multi-instance AutoDL runs where containers may exit immediately after evaluation.
#
# Usage:
#   bash examples/rtx4090/export_run_results.sh <run_dir> <run_name> [is_final: 0|1]
#
# Supported channels (enable any combination via environment variables):
#   1. Shared filesystem (AutoFS):  EXPORT_DIR=/root/autodl-fs/pear_results  (default; writes single .tar.gz when final)
#   2. HuggingFace private dataset: EXPORT_HF_REPO=<user/repo> HF_TOKEN=<token> [EXPORT_HF_SUBDIR=runs]
#   3. Git results repo/branch:     EXPORT_GIT_REPO=<https://token@github.com/user/repo.git> [EXPORT_GIT_BRANCH=eval-results]
#   4. HTTP/Presigned URL upload:   EXPORT_HTTP_URL=<https://...> [EXPORT_HTTP_METHOD=POST|PUT] [EXPORT_HTTP_HEADER='Authorization: Bearer ...']
#   5. Stdout report fallback:      EXPORT_STDOUT_SUMMARY=1 (default on final) [EXPORT_STDOUT_BASE64=0|1]
set -euo pipefail

RUN_DIR=${1:?run directory}
RUN_NAME=${2:?run name}
IS_FINAL=${3:-1}
ROOT=$(cd "$(dirname "$0")/../.." && pwd -P)

EXPORT_DIR=${EXPORT_DIR:-/root/autodl-fs/pear_results}
EXPORT_HF_REPO=${EXPORT_HF_REPO:-}
EXPORT_HF_SUBDIR=${EXPORT_HF_SUBDIR:-runs}
EXPORT_GIT_REPO=${EXPORT_GIT_REPO:-}
EXPORT_GIT_BRANCH=${EXPORT_GIT_BRANCH:-eval-results}
EXPORT_HTTP_URL=${EXPORT_HTTP_URL:-}
EXPORT_HTTP_METHOD=${EXPORT_HTTP_METHOD:-POST}
EXPORT_HTTP_HEADER=${EXPORT_HTTP_HEADER:-}
EXPORT_STDOUT_SUMMARY=${EXPORT_STDOUT_SUMMARY:-1}
EXPORT_STDOUT_BASE64=${EXPORT_STDOUT_BASE64:-0}
WORK_DIR=${WORK_DIR:-/root/autodl-tmp/pear_work}

if [ ! -d "$RUN_DIR" ]; then
  exit 0
fi

PY_BIN="${WORK_DIR}/envs/verl/bin/python"
if [ ! -x "$PY_BIN" ]; then
  PY_BIN=$(command -v python3)
fi

# Generate diagnostic report (report.md + report.json) on final export whenever eval records exist
if [ "$IS_FINAL" = "1" ] && compgen -G "$RUN_DIR/val_dumps/eval_*.jsonl" >/dev/null 2>&1; then
  "$PY_BIN" "$ROOT/scripts/analyze_run.py" "$RUN_DIR" \
    --md "$RUN_DIR/report.md" \
    --json "$RUN_DIR/report.json" >/dev/null 2>&1 || true
fi

# Pack a compact single-file bundle on final export (minimizes inode usage and speeds up uploads)
BUNDLE_PATH="$RUN_DIR/${RUN_NAME}_bundle.tar.gz"
if [ "$IS_FINAL" = "1" ]; then
  PACK_ITEMS=()
  for item in val_dumps sim report.md report.json progress.json progress.log train.log; do
    if [ -e "$RUN_DIR/$item" ]; then
      PACK_ITEMS+=("$item")
    fi
  done
  for m in "$RUN_DIR"/metrics_*.jsonl; do
    [ -e "$m" ] && PACK_ITEMS+=("$(basename "$m")")
  done
  if [ "${#PACK_ITEMS[@]}" -gt 0 ]; then
    tar -czf "$BUNDLE_PATH" -C "$RUN_DIR" "${PACK_ITEMS[@]}" 2>/dev/null || true
  fi
fi

# Channel 1: Shared filesystem (/root/autodl-fs or custom EXPORT_DIR)
export_shared_fs() {
  [ -n "$EXPORT_DIR" ] || return 0
  local parent
  parent=$(dirname "$EXPORT_DIR")
  [ -d "$parent" ] || return 0

  # Guard against inode exhaustion (e.g., AutoFS IFree=0)
  local free_inodes
  free_inodes=$(df -Pi "$parent" 2>/dev/null | awk 'NR==2 {print $4}')
  if [ -n "$free_inodes" ] && [ "$free_inodes" -lt 8 ] 2>/dev/null; then
    if [ "$IS_FINAL" = "1" ]; then
      echo "[export] WARN: $parent has only $free_inodes free inodes; skipping shared FS export" >&2
    fi
    return 0
  fi

  if [ "$IS_FINAL" = "1" ] && [ -f "$BUNDLE_PATH" ]; then
    mkdir -p "$EXPORT_DIR" 2>/dev/null || return 0
    cp -f "$BUNDLE_PATH" "$EXPORT_DIR/${RUN_NAME}_bundle.tar.gz" 2>/dev/null && \
      echo "[export] shared_fs: wrote $EXPORT_DIR/${RUN_NAME}_bundle.tar.gz" || true
  else
    local dst="$EXPORT_DIR/$RUN_NAME"
    mkdir -p "$dst/val_dumps" 2>/dev/null || return 0
    cp -f "$RUN_DIR"/val_dumps/eval_* "$dst/val_dumps/" 2>/dev/null || true
    cp -f "$RUN_DIR"/progress.json "$RUN_DIR"/progress.log "$dst/" 2>/dev/null || true
  fi
}

# Channel 2: HuggingFace private dataset upload (uses verl's huggingface_hub CLI)
export_hf_dataset() {
  [ "$IS_FINAL" = "1" ] || return 0
  [ -n "$EXPORT_HF_REPO" ] || return 0
  [ -f "$BUNDLE_PATH" ] || return 0

  local py_bin="${WORK_DIR}/envs/verl/bin/python"
  if [ ! -x "$py_bin" ]; then
    py_bin=$(command -v python3)
  fi
  echo "[export] hf_dataset: uploading to $EXPORT_HF_REPO/$EXPORT_HF_SUBDIR/$RUN_NAME ..."
  HF_HUB_OFFLINE=0 HF_HUB_DISABLE_XET=1 "$py_bin" - "$EXPORT_HF_REPO" "$EXPORT_HF_SUBDIR" "$RUN_NAME" "$RUN_DIR" "$BUNDLE_PATH" <<'PY' || true
import os, sys
from pathlib import Path
from huggingface_hub import HfApi

repo_id, subdir, run_name, run_dir, bundle = sys.argv[1:6]
api = HfApi(token=os.environ.get("HF_TOKEN"))
api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
uploads = [(Path(bundle), f"{subdir}/{run_name}/{Path(bundle).name}")]
for name in ("report.md", "report.json"):
    p = Path(run_dir) / name
    if p.is_file():
        uploads.append((p, f"{subdir}/{run_name}/{name}"))
for src, dst in uploads:
    api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=repo_id, repo_type="dataset")
print(f"[export] hf_dataset: uploaded {len(uploads)} file(s) to {repo_id}/{subdir}/{run_name}")
PY
}

# Channel 3: Git results repository / branch (lightweight summaries & diagnostics only)
export_git_results() {
  [ "$IS_FINAL" = "1" ] || return 0
  [ -n "$EXPORT_GIT_REPO" ] || return 0

  local tmp_repo
  tmp_repo=$(mktemp -d)
  # shellcheck disable=SC2064
  trap "rm -rf '$tmp_repo'" RETURN
  if git -c credential.helper= clone --depth 1 -b "$EXPORT_GIT_BRANCH" "$EXPORT_GIT_REPO" "$tmp_repo" 2>/dev/null; then
    :
  else
    git init -q "$tmp_repo"
    git -C "$tmp_repo" checkout -q -b "$EXPORT_GIT_BRANCH"
    git -C "$tmp_repo" remote add origin "$EXPORT_GIT_REPO"
  fi
  mkdir -p "$tmp_repo/results/$RUN_NAME"
  cp -f "$RUN_DIR"/report.md "$RUN_DIR"/report.json "$RUN_DIR"/val_dumps/eval_*_summary.json "$tmp_repo/results/$RUN_NAME/" 2>/dev/null || true
  git -C "$tmp_repo" config user.name "${EXPORT_GIT_USER:-pear-eval-bot}"
  git -C "$tmp_repo" config user.email "${EXPORT_GIT_EMAIL:-pear-eval-bot@users.noreply.github.com}"
  git -C "$tmp_repo" add "results/$RUN_NAME"
  if ! git -C "$tmp_repo" diff --cached --quiet; then
    git -C "$tmp_repo" commit -q -m "eval: add results for $RUN_NAME"
    git -C "$tmp_repo" push -q origin "$EXPORT_GIT_BRANCH" && \
      echo "[export] git: pushed summaries to $EXPORT_GIT_BRANCH/results/$RUN_NAME" || \
      echo "[export] WARN: git push failed" >&2
  fi
}

# Channel 4: HTTP POST/PUT upload (webhook, Flask receiver, or S3/OSS presigned URL)
export_http() {
  [ "$IS_FINAL" = "1" ] || return 0
  [ -n "$EXPORT_HTTP_URL" ] || return 0
  [ -f "$BUNDLE_PATH" ] || return 0

  local header_args=()
  [ -n "$EXPORT_HTTP_HEADER" ] && header_args=(-H "$EXPORT_HTTP_HEADER")
  if [ "$EXPORT_HTTP_METHOD" = "PUT" ]; then
    curl -fsS -X PUT "${header_args[@]}" --upload-file "$BUNDLE_PATH" "$EXPORT_HTTP_URL" >/dev/null && \
      echo "[export] http: PUT $BUNDLE_PATH -> $EXPORT_HTTP_URL" || \
      echo "[export] WARN: HTTP PUT failed" >&2
  else
    curl -fsS -X POST "${header_args[@]}" -F "run_name=$RUN_NAME" -F "file=@$BUNDLE_PATH" "$EXPORT_HTTP_URL" >/dev/null && \
      echo "[export] http: POST $BUNDLE_PATH -> $EXPORT_HTTP_URL" || \
      echo "[export] WARN: HTTP POST failed" >&2
  fi
}

# Channel 5: Self-contained stdout summary (guaranteed fallback for air-gapped encapsulated logs)
export_stdout() {
  [ "$IS_FINAL" = "1" ] || return 0
  if [ "$EXPORT_STDOUT_SUMMARY" = "1" ] && [ -f "$RUN_DIR/report.md" ]; then
    echo "=== PEAR_EVAL_REPORT_BEGIN ($RUN_NAME) ==="
    cat "$RUN_DIR/report.md"
    echo "=== PEAR_EVAL_REPORT_END ($RUN_NAME) ==="
  fi
  if [ "$EXPORT_STDOUT_BASE64" = "1" ] && [ -f "$RUN_DIR/report.json" ]; then
    echo "=== PEAR_EVAL_BASE64_BEGIN ($RUN_NAME:report.json.gz) ==="
    gzip -c "$RUN_DIR/report.json" | base64 -w 120
    echo "=== PEAR_EVAL_BASE64_END ($RUN_NAME:report.json.gz) ==="
  fi
}

export_shared_fs
export_hf_dataset
export_git_results
export_http
export_stdout
