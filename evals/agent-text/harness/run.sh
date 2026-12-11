#!/usr/bin/env bash
# Blinded ablation of the blog's agent text. Usage: ./run.sh <workdir> [parallel=3]
# Needs: a signed-in `claude` CLI, node >= 22.18, pnpm, python3, git. Reads snapshot.tar.gz (the code under test, with
# no agent text) and conditions/{A,B,C} (the only files that differ). Writes <workdir>/runs/<random id>/ and keeps the
# id → condition map in <workdir>/key.tsv, which nothing else reads until score.py.
set -euo pipefail

harness="$(cd "$(dirname "$0")" && pwd)"
work="$(mkdir -p "$1" && cd "$1" && pwd)"
parallel="${2:-3}"
model="claude-opus-5-5"
reps=3
mkdir -p "$work/runs"
: > "$work/key.tsv"

prepare() { # task condition id
  local task=$1 cond=$2 id=$3 dir="$work/runs/$3/repo"
  mkdir -p "$dir"
  tar -xzf "$harness/snapshot.tar.gz" -C "$dir"
  cp -R "$harness/conditions/$cond/." "$dir/"
  if [ "$task" = proofread ]; then
    python3 -I "$harness/seed.py" "$harness/tasks/proofread-key.json" "$dir/content/blog/how-i-use-agents-2026/index.md"
  fi
  # One neutral commit, so the run's change is `git diff HEAD` and its history says nothing about the condition.
  (cd "$dir" && git init -q -b main && git add -A &&
    GIT_AUTHOR_DATE=2026-12-01T00:00:00Z GIT_COMMITTER_DATE=2026-12-01T00:00:00Z \
    git -c user.name=blog -c user.email=blog@localhost -c commit.gpgsign=false commit -qm snapshot &&
    pnpm install --frozen-lockfile --silent >/dev/null 2>&1)
}

agent() { # task id
  local task=$1 id=$2 dir="$work/runs/$2/repo"
  (cd "$dir" && timeout 3600 claude -p "$(cat "$harness/tasks/$task.prompt.md")" \
    --model "$model" --output-format stream-json --verbose \
    --dangerously-skip-permissions --setting-sources project,local \
    --disallowedTools WebFetch WebSearch \
    > "$work/runs/$id/transcript.jsonl" 2> "$work/runs/$id/stderr.log") || echo "exit $?" > "$work/runs/$id/agent-exit"
}

grade() { # task id
  local task=$1 id=$2 dir="$work/runs/$2/repo"
  python3 -I "$harness/grade.py" "$task" "$dir" "$harness" > "$work/runs/$id/auto.json" 2> "$work/runs/$id/grade.log" || true
  python3 -I "$harness/audit.py" "$work/runs/$id/transcript.jsonl" > "$work/runs/$id/audit.json" || true
  python3 -I "$harness/bundle.py" "$task" "$dir" "$harness" > "$work/runs/$id/bundle.md" || true
}

one() { # task condition rep
  local id
  id="r$(od -An -N4 -tx1 /dev/urandom | tr -d ' \n')"
  printf '%s\t%s\t%s\t%s\n' "$id" "$1" "$2" "$3" >> "$work/key.tsv"
  prepare "$1" "$2" "$id" && agent "$1" "$id" && grade "$1" "$id"
  echo "done $id"
}
export -f prepare agent grade one
export harness work model

# Shuffled, so neither the condition nor the task decides when a run starts.
for task in callouts proofread; do for cond in A B C; do for rep in $(seq 1 $reps); do echo "$task $cond $rep"; done; done; done |
  python3 -c 'import random,sys; l=sys.stdin.read().splitlines(); random.shuffle(l); print("\n".join(l))' |
  xargs -P "$parallel" -L 1 bash -c 'one "$0" "$1" "$2"'

python3 -I "$harness/judge.py" "$work" "$model"
python3 -I "$harness/score.py" "$work" > "$work/scorecard.json"
echo "scorecard: $work/scorecard.json"
