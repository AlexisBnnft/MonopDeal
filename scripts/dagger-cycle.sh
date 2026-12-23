#!/usr/bin/env bash
# DAgger cycle helper: concat teacher demos (demos-fixed) + all DAgger rounds
# 1..N, retrain BC, export pretrained-init-dagger-rN.json.
# Usage: ./scripts/dagger-cycle.sh N [epochs]
set -e
N="${1:?round number required}"
EPOCHS="${2:-3}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/packages/ai/data"
OUT="$DATA/demos-dagger-combined-r$N"
mkdir -p "$OUT"
OBS=("$DATA/demos-fixed/obs.f32")
ACT=("$DATA/demos-fixed/actions.i32")
MSK=("$DATA/demos-fixed/masks.u8")
for r in $(seq 1 "$N"); do
  for s in 1 2; do
    d="$DATA/demos-dagger-r${r}-${s}"
    OBS+=("$d/obs.f32"); ACT+=("$d/actions.i32"); MSK+=("$d/masks.u8")
  done
done
cat "${OBS[@]}" > "$OUT/obs.f32"
cat "${ACT[@]}" > "$OUT/actions.i32"
cat "${MSK[@]}" > "$OUT/masks.u8"
python3 - "$N" "$OUT" "$DATA" <<'PY'
import json, sys, os
n = int(sys.argv[1]); out = sys.argv[2]; data = sys.argv[3]
parts = ['demos-fixed'] + [f'demos-dagger-r{r}-{s}' for r in range(1, n+1) for s in (1, 2)]
ms = [json.load(open(os.path.join(data, p, 'meta.json'))) for p in parts]
merged = {
  'format': 'monopdeal-demos-v1', 'createdAt': ms[0]['createdAt'],
  'command': f'concat demos-fixed + dagger r1..r{n}',
  'count': sum(m['count'] for m in ms), 'featureSize': 288, 'maxActions': 128,
  'files': ms[0]['files'], 'games': sum(m.get('games', 0) for m in ms),
  'playerCounts': {k: sum(m.get('playerCounts', {}).get(k, 0) for m in ms) for k in ['2', '4']},
  'teachers': {'heuristic': sum(m.get('teachers', {}).get('heuristic', m.get('labeled', 0)) for m in ms)},
  'mode': f'bc+dagger-r1..r{n}',
  'daggerLabeled': sum(m.get('labeled', 0) for m in ms[1:]),
}
json.dump(merged, open(os.path.join(out, 'meta.json'), 'w'), indent=2)
print('combined count:', merged['count'], '| games:', merged['games'], '| dagger labels:', merged['daggerLabeled'])
PY
cd "$ROOT/packages/python-rl"
.venv/bin/python scripts/pretrain.py --data "$OUT" --out "$DATA/pretrained-init-dagger-r$N.json" --checkpoint-id "bc-dagger-r$N" --epochs "$EPOCHS" 2>&1 | tail -4
