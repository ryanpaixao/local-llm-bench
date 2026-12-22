"""Start llama-server through scripts/serve.sh and talk to it."""
import json
import os
import socket
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from harness.profiles import ROOT, load_models, template_options

CONTAINER = "local-deepseek"  # the name scripts/serve.sh uses


class Server:
    def __init__(self, name, log_path):
        self.name = name
        self.config = load_models()[name]
        self.log_path = Path(log_path)
        self.process = None

    def __enter__(self):
        if subprocess.run(["podman", "container", "exists", CONTAINER]).returncode == 0:
            raise RuntimeError(
                f"container '{CONTAINER}' already exists; stop that server before running the harness"
            )
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        # Only PORT may come from here: the profile must decide everything else.
        env = {k: v for k, v in os.environ.items() if k not in ("MODEL", "CHAT_TEMPLATE", "CTX", "NGL")}
        env["PORT"] = str(port)
        with open(self.log_path, "w") as log:
            self.process = subprocess.Popen(
                [ROOT / "scripts" / "serve.sh", self.name], env=env,
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            )
        try:
            self._wait_until_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def __exit__(self, *exc):
        self.stop()

    def stop(self):
        self.process.terminate()  # podman passes the signal on to the container
        try:
            self.process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()

    def _wait_until_ready(self, timeout=120):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("llama-server exited during startup:\n" + self._log_tail())
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=2):
                    return
            except OSError:  # not listening yet, or 503 while the model loads
                time.sleep(0.2)
        raise RuntimeError(f"llama-server not ready after {timeout}s:\n" + self._log_tail())

    def _log_tail(self):
        return "\n".join(self.log_path.read_text(errors="replace").splitlines()[-15:])

    def post(self, path, body, timeout=300):
        request = urllib.request.Request(
            self.url + path, json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"{path} returned {e.code}: {e.read().decode(errors='replace')}") from e

    def chat(self, prompt, seed=0):
        """Ask one question with the model's sampling settings and a fixed seed."""
        reply = self.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": prompt}],
            **self.config["sampling"],
            "seed": seed,
            "max_tokens": self.config["max_tokens"],
            "cache_prompt": False,
            "chat_template_kwargs": template_options(self.config),
        })
        choice = reply["choices"][0]
        return {
            "text": choice["message"].get("content") or "",
            "reasoning": choice["message"].get("reasoning_content") or "",
            "finish_reason": choice["finish_reason"],
            "tokens": reply["timings"]["predicted_n"],
        }

    def measure_speed(self, prompt_tokens=512, output_tokens=128):
        """Time one completion of a fixed size. Prompt caching is off."""
        filler = "def add(a, b):\n    return a + b\n\n" * prompt_tokens
        tokens = self.post("/tokenize", {"content": filler})["tokens"][:prompt_tokens]
        timings = self.post("/completion", {
            "prompt": tokens,
            "n_predict": output_tokens,
            "ignore_eos": True,
            "temperature": 0,
            "cache_prompt": False,
        })["timings"]
        return {
            "prompt_tokens": timings["prompt_n"],
            "prompt_tps": timings["prompt_per_second"],
            "output_tokens": timings["predicted_n"],
            "output_tps": timings["predicted_per_second"],
        }


def gpu_info():
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,temperature.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    name, driver, used, temperature = [v.strip() for v in out.splitlines()[0].split(",")]
    return {"gpu": name, "driver": driver, "memory_used_mib": round(float(used)), "temperature_c": float(temperature)}


def on_ac_power():
    """True or False, or None if unknown. Laptops slow the GPU down on battery."""
    for supply in Path("/sys/class/power_supply").glob("*"):
        try:
            if (supply / "type").read_text().strip() == "Mains":
                return (supply / "online").read_text().strip() == "1"
        except OSError:
            pass
    return None
