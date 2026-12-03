#!/usr/bin/env bash
# Build both versions, run validation + benchmarks, save all output to results.txt.
# Run from the repo root on Linux or WSL:   bash run_all.sh
set -u
cd "$(dirname "$0")"

{
echo "=== machine ==="
uname -srm
lscpu | grep -E "Model name|^CPU\(s\)|Thread\(s\) per core|Core\(s\) per socket"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,compute_cap --format=csv
fi

echo; echo "=== build c_version ==="
make -C c_version clean >/dev/null
make -C c_version 2>&1 || { echo "c_version build failed"; exit 1; }

echo; echo "=== c_version: validate ==="
c_version/validate 8 10000

echo; echo "=== c_version: OpenMP scaling, N=10000, 200 steps ==="
for t in $(printf '%s\n' 1 2 4 8 "$(nproc)" | sort -nu); do
    c_version/nbody "$t" 10000 200; echo
done

echo "=== c_version: OpenMP scaling, N=100000, 20 steps ==="
for t in 1 8; do
    c_version/nbody "$t" 100000 20; echo
done

if command -v nvcc >/dev/null 2>&1; then
    echo "=== build cuda_version ==="
    make -C cuda_version clean >/dev/null
    make -C cuda_version 2>&1 || { echo "cuda_version build failed (older nvcc? try: make -C cuda_version NVARCH=-arch=sm_XY)"; exit 1; }

    echo; echo "=== cuda_version: validate + benchmark, N=10000, 200 steps ==="
    cuda_version/nbody 10000 200 --validate

    echo; echo "=== cuda_version: threads in index order instead of tree order (checksum must match) ==="
    cuda_version/nbody 10000 200 --no-order

    echo; echo "=== cuda_version: N=100000, 20 steps ==="
    cuda_version/nbody 100000 20

    if command -v compute-sanitizer >/dev/null 2>&1; then
        echo; echo "=== compute-sanitizer memcheck (expect 0 errors) ==="
        compute-sanitizer --tool memcheck cuda_version/nbody 2000 5 2>&1 | tail -3
    fi
else
    echo "nvcc not found: skipping cuda_version (in WSL: sudo apt install nvidia-cuda-toolkit)"
fi
} 2>&1 | tee results.txt

echo
echo "Saved to results.txt"
