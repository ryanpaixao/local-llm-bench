"""Read models.toml, and turn a profile into settings for scripts/serve.sh."""
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_models():
    with open(ROOT / "models.toml", "rb") as f:
        return tomllib.load(f)


def template_options(config):
    """Chat template settings that control how much the model thinks."""
    options = {"enable_thinking": config["thinking"]}
    if "effort" in config:
        options["reasoning_effort"] = config["effort"]
    return options


def server_args(config):
    args = ["--threads", str(config["threads"]), *config.get("server_args", [])]
    for name, value in config["sampling"].items():
        flag = "temp" if name == "temperature" else name.replace("_", "-")
        args += [f"--{flag}", str(value)]
    return args + ["--chat-template-kwargs", json.dumps(template_options(config))]


def main():
    """Print file, template, ctx, gpu_layers and the server arguments, separated by NUL."""
    models = load_models()
    name = sys.argv[1]
    if name not in models:
        sys.exit(f"error: no profile '{name}' in models.toml; choose from: {', '.join(models)}")
    config = models[name]
    fields = [config["file"], config["template"], str(config["ctx"]), str(config["gpu_layers"])]
    sys.stdout.write("".join(field + "\0" for field in fields + server_args(config)))


if __name__ == "__main__":
    main()
