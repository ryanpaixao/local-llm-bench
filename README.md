# local_deepseek

Run a quantized coding model locally with llama.cpp, and test the code it writes.
Built for a laptop with a 4 GB NVIDIA GPU.

## Requirements

- NVIDIA driver, Podman and `nvidia-container-toolkit`
- Python 3.11 or newer
- The GGUF files named in `models.toml`, placed in `models/`

## Run a model

    scripts/serve.sh qwen4-35b-a3b-low    # best results; needs about 20 GB of free RAM
    scripts/serve.sh qwen3.5-4b           # fast; fits entirely on the GPU

The names are profiles in `models.toml`, which holds the settings each model was tested with.
The server listens on http://localhost:8080. Other options are listed at the top of the script.

## Results

Measured in December 2026 on a System76 Gazelle 18: RTX 3050 Laptop (4 GB), i9-13900H, 32 GB RAM.
All models are Q4_K_M. Speed is generated tokens per second.

| Profile | Easy | Medium | Hard | Total | Speed |
|---|---|---|---|---|---|
| **Three attempts per task** | | | | | |
| `qwen4-35b-a3b-low` | 18/18 | 20/21 | 18/21 | **56/60** | 27 |
| `qwen3.5-9b-sampled` | 17/18 | 19/21 | 13/21 | **49/60** | 13 |
| **One attempt per task, temperature 0** | | | | | |
| `qwen3.5-9b` | 6/6 | 7/7 | 5/7 | **18/20** | 13 |
| `qwen3.5-4b` | 6/6 | 6/7 | 4/7 | **16/20** | 53 |
| `qwen4-35b-a3b` (thinking off) | 5/6 | 6/7 | 3/7 | **14/20** | 27 |
| `deepseek-coder-1.3b` | 2/6 | 5/7 | 2/7 | **9/20** | 162 |

With only 20 tasks, a gap of one or two in the single-attempt scores could be luck. Thinking made
Qwen3.5-4B worse: it often looped until it ran out of tokens.

## Where the models come from

- `deepseek-coder-1.3b-instruct.Q4_K_M.gguf`: [TheBloke/deepseek-coder-1.3b-instruct-GGUF](https://huggingface.co/TheBloke/deepseek-coder-1.3b-instruct-GGUF)
- `Qwen3.5-4B-Q4_K_M.gguf`: [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)
- `Qwen3.5-9B-Q4_K_M.gguf`: [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)
- `Qwen4-35B-A3B-UD-Q4_K_M-0000*-of-00002.gguf` (two parts, 33 GB): [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

## Test the models

    python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt

    .venv/bin/pytest                               # everything, all default models
    .venv/bin/pytest -m gpu --model qwen3.5-4b     # one model
    .venv/bin/pytest -m gpu -k speed               # tokens per second only
    .venv/bin/pytest -m "not gpu"                  # check the harness itself
    .venv/bin/pytest -m gpu --model qwen3.5-4b-thinking --attempts 3

A failed `test_codegen` test means the model's code was wrong. Each run saves the scores, speeds
and full answers, including any reasoning, to `results/`, which git ignores.

With `--attempts N`, a task passes only if every attempt does, and the summary shows the pass rate
over all attempts. Models at temperature 0 always get one attempt, since their answer never changes.

Generated code runs in a container with no network, a read-only filesystem, and limits on memory
and time. Tasks are in `harness/tasks.py`; models are in `models.toml`.

The `deepseek_inference*.py` scripts are version 1, which used Transformers.
