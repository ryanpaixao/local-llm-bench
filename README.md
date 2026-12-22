# local-llm-bench

Run coding models locally on a laptop GPU with only 4 GB of memory, and test the code they write.

A pytest harness asks each model to solve 20 Python tasks, runs every answer in a locked-down container, and measures speed. The best result: a 35-billion-parameter model solved 56 of 60 attempts at 27 tokens per second, on a GPU that can't hold even a 9-billion-parameter one.

![Qwen benchmark results]('/docs/images/qwen-benchmark-results.png')

## Why I built this

I wanted to learn how to run a language model on my own hardware instead of through a hosted service, and to find out what a 4 GB laptop GPU can realistically do. Getting a model to run turned out to be only half the question; the other half was whether its answers were any good. So version 2 measures that, the way I'd test any other software.

## Results

Measured in December 2026 on a System76 Gazelle 18: RTX 3050 Laptop (4 GB), i9-13900H, 32 GB RAM, Fedora 45.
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

What stood out:

- **The biggest model was the best fit for a small GPU.** Qwen4-35B-A3B is a mixture-of-experts model: only about 3B of its 35B parameters are used for each token. Keeping the expert weights in system RAM and the rest on the GPU made it twice as fast as the 9B model, which had to split its layers between GPU and CPU.
- **Thinking helped the large model and hurt the small one.** Qwen3.5-4B often reasoned in loops until it ran out of tokens.
- **Speed and quality pull in opposite directions.** DeepSeek Coder 1.3B was the fastest by far and the least accurate.
- **20 tasks is a small sample.** In the single-attempt scores, a gap of one or two could be luck.

## How it works

```
models.toml ──▶ scripts/serve.sh ──▶ llama-server (CUDA, in Podman)
                                        ▲
pytest harness ── 20 tasks ─────────────┘
      │
      └──▶ each answer runs in a sandbox container ──▶ pass / fail + reason
```

- **`models.toml`** holds a profile for each model: the GGUF file, how many layers go on the GPU, CPU threads, sampling settings and whether thinking is on. The serve script and the harness both read it, so what you run by hand is exactly what was tested.
- **`scripts/serve.sh`** starts llama.cpp's server from a pinned container image. It exits with an error if the GPU isn't available instead of quietly falling back to the much slower CPU.
- **The harness** sends each task to the model, pulls the code block out of the answer, and checks it with assertions such as `fibonacci(90) == 2880067194370816120`.
- **The sandbox** runs model-written code with no network, a read-only filesystem, no privileges, 256 MB of memory and a time limit. Only a report carrying a random token counts as a result, so code can't fake a pass by printing one.
- **The harness tests itself.** Every task must accept a known-good solution and reject a stub that does nothing, and the sandbox is checked against infinite loops, memory bombs, network access and attempts to exit early. These run without a GPU.

## Running it

You need an NVIDIA GPU and driver, Podman with `nvidia-container-toolkit`, and Python 3.11 or newer.

1. **Let Podman use the GPU** (once):

   ```sh
   sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
   podman pull "$(cat container-image.txt)"
   ```

   IMPORTANT!: The sandbox never pulls images itself, so the pinned image has to be downloaded first.

2. **Download the models** you want into `models/`:

   - `deepseek-coder-1.3b-instruct.Q4_K_M.gguf`: [TheBloke/deepseek-coder-1.3b-instruct-GGUF](https://huggingface.co/TheBloke/deepseek-coder-1.3b-instruct-GGUF)
   - `Qwen3.5-4B-Q4_K_M.gguf`: [unsloth/Qwen3.5-4B-GGUF](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF)
   - `Qwen3.5-9B-Q4_K_M.gguf`: [unsloth/Qwen3.5-9B-GGUF](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)
   - `Qwen4-35B-A3B-UD-Q4_K_M-0000*-of-00002.gguf` (two parts, 33 GB): [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)

3. **Run a model** and use it at http://localhost:8080:

   ```sh
   scripts/serve.sh qwen4-35b-a3b-low    # best results; needs about 20 GB of free RAM
   scripts/serve.sh qwen3.5-4b           # fast; fits entirely on the GPU
   ```

4. **Test the models:**

   ```sh
   python3 -m venv .venv
   .venv/bin/pip install -r requirements.txt

   .venv/bin/pytest -m "not gpu"                  # check the harness itself, no GPU needed
   .venv/bin/pytest                               # everything, all default models
   .venv/bin/pytest -m gpu --model qwen3.5-4b     # one model
   .venv/bin/pytest -m gpu -k speed               # tokens per second only
   .venv/bin/pytest -m gpu --model qwen3.5-4b-thinking --attempts 3
   ```

   A failed `test_codegen` test means the model's code was wrong. Each run saves scores, speeds and full answers, including any reasoning, to `results/`. With `--attempts N`, a task passes only if every attempt does. Models at temperature 0 get one attempt, since their answer never changes.

## Version 1

The `deepseek_inference*.py` scripts are my first attempt, from 2025. They used Hugging Face Transformers with 4-bit and 8-bit quantization and manual CPU offloading to squeeze DeepSeek Coder 6.7B onto the same GPU. Transformers is built for training and large GPUs, so most of the effort went into fighting memory limits, and I had no way to tell whether the answers were good. Version 2 switched to llama.cpp, which is designed for running models on small hardware, and added the test harness.

## What I'd do differently

- **Start with the tool built for the job.** I spent version 1 forcing a training library onto a 4 GB GPU. Researching the inference tools first would have saved most of that time.
- **Measure from the start.** Without tests, version 1 could only tell me whether a model ran, not whether it was useful.
- **Use more tasks.** 20 tasks is enough to see big differences but not small ones. More tasks, or tasks from a public benchmark, would make the close results meaningful.

## License

MIT
