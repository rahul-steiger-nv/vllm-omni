set -eu
export CUDA_VISIBLE_DEVICES=0
cd /checkout
export PYTHONPATH=/checkout:/results PYTHONDONTWRITEBYTECODE=1 XDG_CACHE_HOME=/results/cache HF_HOME=/results/hf UV_CACHE_DIR=/results/cache/uv TRITON_CACHE_DIR=/results/cache/triton TORCHINDUCTOR_CACHE_DIR=/results/cache/inductor
for whl in /results/*whl; do PYTHONPATH="$PYTHONPATH:$whl"; done
export OMP_NUM_THREADS=1 VLLM_WORKER_MULTIPROC_METHOD=spawn
env -u UV_COMPILE_BYTECODE uv pip install --system --no-compile-bytecode flash-attn-4==4.0.0b33 pytest-mock imageio-ffmpeg
for v in bf16-dense bf16-mixed60; do
 python /results/generate_one.py "$v" >"/results/$v.log" 2>&1
done
