#!/usr/bin/env bash
# Start llama-server on the NVIDIA GPU from a pinned llama.cpp container image.
#
# Usage: scripts/serve.sh [profile] [extra llama-server args]
#
# A profile is a name from models.toml, such as qwen4-35b-a3b-low. It sets the model, GPU and
# CPU split, sampling and thinking, exactly as the test harness uses them.
#
# Settings (environment variables, which override the profile):
#   MODEL          GGUF filename inside models/
#   CHAT_TEMPLATE  Jinja filename inside templates/; empty = use the GGUF's own
#   PORT           port on 127.0.0.1 (default 8080)
#   CTX            context size in tokens (default 4096)
#   NGL            layers to put on the GPU (default 99 = all)
set -euo pipefail

DEFAULT_MODEL="deepseek-coder-1.3b-instruct.Q4_K_M.gguf"

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

profile_args=()
if [[ $# -gt 0 && "$1" != -* ]]; then
    mapfile -d '' -t profile < <(python3 "$repo_dir/harness/profiles.py" "$1")
    if (( ${#profile[@]} < 4 )); then
        exit 1  # profiles.py has already printed the reason
    fi
    MODEL="${MODEL:-${profile[0]}}"
    CHAT_TEMPLATE="${CHAT_TEMPLATE-${profile[1]}}"
    CTX="${CTX:-${profile[2]}}"
    NGL="${NGL:-${profile[3]}}"
    profile_args=("${profile[@]:4}")
    shift
fi

MODEL="${MODEL:-$DEFAULT_MODEL}"
PORT="${PORT:-8080}"
CTX="${CTX:-4096}"
NGL="${NGL:-99}"

# The default GGUF has no chat template of its own, so llama.cpp would fall back
# to ChatML, which this model was not trained on. This template is copied from
# deepseek-ai/deepseek-coder-1.3b-instruct (tokenizer_config.json).
if [[ "$MODEL" == "$DEFAULT_MODEL" ]]; then
    CHAT_TEMPLATE="${CHAT_TEMPLATE-deepseek-coder.jinja}"
else
    CHAT_TEMPLATE="${CHAT_TEMPLATE-}"
fi

models_dir="$repo_dir/models"
templates_dir="$repo_dir/templates"
# Pinned llama.cpp build b13559 (full-cuda). Changing it can change benchmark results.
IMAGE="$(<"$repo_dir/container-image.txt")"
if [[ ! -f "$models_dir/$MODEL" ]]; then
    echo "error: model not found: $models_dir/$MODEL" >&2
    exit 1
fi
if [[ -n "$CHAT_TEMPLATE" && ! -f "$templates_dir/$CHAT_TEMPLATE" ]]; then
    echo "error: chat template not found: $templates_dir/$CHAT_TEMPLATE" >&2
    exit 1
fi

args=(
    --model "/models/$MODEL"
    --host 0.0.0.0 --port 8080   # inside the container; published on 127.0.0.1 only
    --ctx-size "$CTX"
    --n-gpu-layers "$NGL"
    --device CUDA0               # exit with an error rather than fall back to the CPU
    --parallel 1                 # one request at a time, for comparable timings
)
[[ -n "$CHAT_TEMPLATE" ]] && args+=(--chat-template-file "/templates/$CHAT_TEMPLATE")

# SELinux blocks GPU access by default; label=disable lifts that for this container only.
exec podman run --rm --name local-deepseek \
    --device nvidia.com/gpu=all \
    --security-opt label=disable \
    --publish "127.0.0.1:$PORT:8080" \
    --volume "$models_dir:/models:ro" \
    --volume "$templates_dir:/templates:ro" \
    --entrypoint /app/llama-server \
    "$IMAGE" "${args[@]}" "${profile_args[@]}" "$@"
