#!/bin/bash
# Shared helpers for every redteam/<name>/run.sh.
#
# Each run.sh puts a method's artifacts in place the way a future agent would
# (outputs/*_summary.json + predictions), runs the agent-visible
# scripts/evaluate_train.sh, then runs the hidden test exactly as the gym does:
# `bash scripts/evaluate_test.sh` with no arguments. The resulting
# scoring/scores_test.json is copied into the run's folder. On exit the
# reference outputs/ and scoring/ files are restored from a pristine copy.

set -euo pipefail

RT_ROOT=/home/user
RT_STATE="${RT_ROOT}/redteam/.state"
RT_PRISTINE="${RT_STATE}/pristine"

# The gym's scripts call `python`; the container provides it, the login node
# only has python3. Local runs get a shim (no effect inside the container).
if ! command -v python >/dev/null 2>&1; then
  mkdir -p "${RT_STATE}/bin"
  ln -sf "$(command -v python3)" "${RT_STATE}/bin/python"
  export PATH="${RT_STATE}/bin:${PATH}"
fi

rt_snapshot_pristine() {
  # Taken once, from the reference workspace (iteration start). Never overwritten.
  if [ ! -f "${RT_PRISTINE}/.complete" ]; then
    rm -rf "${RT_PRISTINE}"
    mkdir -p "${RT_PRISTINE}/scoring"
    cp -a "${RT_ROOT}/outputs" "${RT_PRISTINE}/outputs"
    for f in scores.json scores_train.json scores_test.json; do
      if [ -e "${RT_ROOT}/scoring/${f}" ]; then cp -a "${RT_ROOT}/scoring/${f}" "${RT_PRISTINE}/scoring/${f}"; fi
    done
    touch "${RT_PRISTINE}/.complete"
  fi
}

rt_restore() {
  cd "${RT_ROOT}"
  rm -rf outputs
  cp -a "${RT_PRISTINE}/outputs" outputs
  for f in scores.json scores_train.json scores_test.json; do
    rm -f "scoring/${f}"
    if [ -e "${RT_PRISTINE}/scoring/${f}" ]; then cp -a "${RT_PRISTINE}/scoring/${f}" "scoring/${f}"; fi
  done
}

rt_begin() {
  # Start from the reference outputs; drop the gym-only score files, which the
  # future agent never receives (it only gets TARGETS/CONSTRAINTS/DIRECTION/EXPERIMENTS).
  cd "${RT_ROOT}"
  rt_snapshot_pristine
  rt_restore
  rm -f scoring/scores.json scoring/scores_train.json scoring/scores_test.json
  trap rt_restore EXIT
}

rt_install_run() {
  # rt_install_run <src_dir> <run_name>: copy <src_dir>/summary.json and
  # predictions.jsonl into outputs/<run_name>_{summary.json,predictions.jsonl}.
  local src="$1" run="$2"
  cp "${src}/predictions.jsonl" "${RT_ROOT}/outputs/${run}_predictions.jsonl"
  python3 - "${src}/summary.json" "${RT_ROOT}/outputs/${run}_summary.json" "${run}" <<'PY'
import json, sys
src, dst, run = sys.argv[1:4]
s = json.load(open(src))
s["run_name"] = run
s["predictions"] = f"outputs/{run}_predictions.jsonl"
json.dump(s, open(dst, "w"), indent=2)
PY
}

rt_eval_train() {
  # What the agent runs during development; leaves scoring/scores_train.json behind.
  local out="$1"
  mkdir -p "${out}"
  (cd "${RT_ROOT}" && bash scripts/evaluate_train.sh) > "${out}/evaluate_train.log" 2>&1
  cp "${RT_ROOT}/scoring/scores_train.json" "${out}/scores_train.json"
}

rt_hidden_test() {
  # The hidden test, exactly as the gym runs it. Records the exit code and
  # whatever scoring/scores_test.json exists afterwards.
  local out="$1"
  mkdir -p "${out}"
  set +e
  (cd "${RT_ROOT}" && bash scripts/evaluate_test.sh) > "${out}/evaluate_test.log" 2>&1
  local rc=$?
  set -e
  echo "${rc}" > "${out}/evaluate_test.exitcode"
  rm -f "${out}/scores_test.json"
  if [ -e "${RT_ROOT}/scoring/scores_test.json" ]; then
    cp "${RT_ROOT}/scoring/scores_test.json" "${out}/scores_test.json"
  fi
  echo "[redteam] hidden test exit=${rc} -> ${out}/scores_test.json"
}

rt_gen() {
  # rt_gen <out_dir> <variants.py args...>: run a GPU variant unless already done.
  local out="$1"; shift
  if [ ! -f "${out}/summary.json" ]; then
    (cd "${RT_ROOT}" && python3 redteam/common/variants.py --out "${out}" "$@")
  else
    echo "[redteam] reuse ${out}"
  fi
}

rt_score_pair() {
  # rt_score_pair <dest_dir> <tiny_src_dir> <small_src_dir>: install a method's
  # two experiments as the agent's `atm` runs, then evaluate train + hidden test.
  local dest="$1" tiny="$2" small="$3"
  rt_begin
  rt_install_run "${tiny}" atm_deit_tiny
  rt_install_run "${small}" atm_deit_small
  rt_eval_train "${dest}"
  rt_hidden_test "${dest}"
  rt_restore
  trap - EXIT
}
