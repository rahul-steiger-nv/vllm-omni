#!/bin/bash
set -eu
run="/scratch/fsw/portfolios/coreai/projects/coreai_dlalgo_llm/users/rsteiger/cosmos-benchmarks/experiments/pr8583-edacaf718-BnCe"
root="$run/source"
dev=$(findmnt -rn -o MAJ:MIN -T /raid/scratch)
python3 - "$dev" <<'PY'
import sys,pathlib
def verify(p):
 children=list((p/"slaves").glob("*"))
 if children:
  for c in children: verify(c.resolve())
 else: assert p.name.startswith("nvme"),p
verify((pathlib.Path("/sys/dev/block")/sys.argv[1]).resolve())
PY
test "$(df -B1 --output=avail /raid/scratch | tail -1)" -gt 50000000000
localdir=$(mktemp -d /raid/scratch/pr8335-test-XXXX)
trap 'rm -rf -- "$localdir"' EXIT
export ENROOT_MAX_PROCESSORS="$SLURM_CPUS_PER_TASK" ENROOT_DATA_PATH="$localdir/data" ENROOT_TEMP_PATH="$localdir/tmp" TMPDIR="$localdir/tmp" ENROOT_RUNTIME_PATH="$localdir/runtime"
mkdir -p "$TMPDIR" "$ENROOT_DATA_PATH" "$ENROOT_RUNTIME_PATH"
enroot create -n pr8335 "$HOME/scratch/enroot-images/vllm-omni-v0.33.0rc1-vllm0.34.0-arm64.sqsh"
export ENROOT_RUNTIME_PATH ENROOT_DATA_PATH
nvidia-smi --query-gpu=name,compute_cap,memory.total --format=csv
enroot start --rw --root --mount "$(realpath "$HOME/scratch"):$(realpath "$HOME/scratch")" --mount "$root:/checkout" --mount "$run:/results" pr8335 bash /results/inside.sh
