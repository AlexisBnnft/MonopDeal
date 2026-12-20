#!/usr/bin/env bash
# Bundle the headless stdio worker (docs/rl-architecture.md section 5) to
# packages/ai/dist/worker.mjs. Same esbuild pattern as scripts/train.sh.
#
# Usage:
#   ./scripts/build-worker.sh
#
# The bundle is spawned as one subprocess per training env:
#   node packages/ai/dist/worker.mjs   (JSON-lines on stdin/stdout)

set -e
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$ROOT_DIR"

DIST_DIR="packages/ai/dist"
mkdir -p "$DIST_DIR"

echo "[Build] Bundling worker with esbuild..."
npx esbuild packages/ai/src/worker/stdio.ts \
  --bundle --platform=node --format=esm \
  --outfile="$DIST_DIR/worker.mjs" \
  --external:esbuild \
  --target=node20 \
  --sourcemap 2>&1 | head -5

echo "[Build] Done -> $DIST_DIR/worker.mjs"
