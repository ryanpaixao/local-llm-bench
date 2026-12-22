# local_deepseek

Run a quantized coding model locally with llama.cpp, and test the code it writes.
Built for a laptop with a 4 GB NVIDIA GPU.

## Requirements

- NVIDIA driver, Podman and `nvidia-container-toolkit`
- Python 3.11 or newer
- The GGUF files named in `models.toml`, placed in `models/`

## Run a model

    scripts/serve.sh
    MODEL=Qwen3.5-4B-Q4_K_M.gguf scripts/serve.sh

The server listens on http://localhost:8080. Other settings are listed at the top of the script.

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
