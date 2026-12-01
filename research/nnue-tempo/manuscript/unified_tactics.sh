#!/usr/bin/env bash
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "${1:?pass completed NNUE scratch root}" && pwd)
routes="$here/../atlas/horizon/kings/routes"
export PYTHONPATH="$here:$routes:$routes/..:$routes/../..:$routes/../../..:$here/../circuits:$here/..:$root/pychess${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1

tables="$root/manuscript/expansion/tables"
mkdir -p "$tables"

fetch() {
  local url=$1 output=$2
  if [[ ! -s "$output" ]]; then
    curl -fLsS --retry 3 --retry-delay 10 "$url" -o "$output.part"
    mv "$output.part" "$output"
  fi
}

inputs() {
  local base="https://tablebase.lichess.ovh/tables/standard/3-4-5-wdl"
  for material in KRPvKN KBPvKN KNPvKN KQPvKN KBPvKR KNPvKR KQPvKR; do
    fetch "$base/$material.rtbw" "$tables/$material.rtbw"
  done
}

step=${2:-all}
case "$step" in
  inputs)
    inputs
    ;;
  circuits|releases|search)
    inputs
    python3 "$here/unified_tactics.py" "$root" "$here/results" "$step"
    ;;
  all)
    inputs
    python3 "$here/unified_tactics.py" "$root" "$here/results" circuits
    python3 "$here/unified_tactics.py" "$root" "$here/results" releases
    python3 "$here/unified_tactics.py" "$root" "$here/results" search
    ;;
  *)
    echo "Expected inputs, circuits, releases, search, or all." >&2
    exit 2
    ;;
esac
