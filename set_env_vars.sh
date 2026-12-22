# PyTorch CUDA memory settings for a small (4 GB) GPU.
# Usage: source set_env_vars.sh   (before running a script)

export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export PYTORCH_NO_CUDA_MEMORY_CACHING=1
export MAX_CPU_MEMORY=16G  # If using CPU offloading