import json
import statistics
from datetime import datetime

import pytest

from harness.sandbox import IMAGE
from harness.profiles import ROOT, load_models
from harness.server import Server, gpu_info, on_ac_power

MODELS = load_models()
RESULTS = []


def pytest_addoption(parser):
    parser.addoption(
        "--model", action="append", choices=sorted(MODELS),
        help="model from models.toml to test; repeat for several (default: those with default = true)",
    )
    parser.addoption(
        "--attempts", type=int, default=1,
        help="tries per coding task, each with its own seed (always 1 for models at temperature 0)",
    )


def pytest_configure(config):
    if config.getoption("--attempts") < 1:
        raise pytest.UsageError("--attempts must be at least 1")


def pytest_generate_tests(metafunc):
    if "run" in metafunc.fixturenames:
        names = metafunc.config.getoption("--model") or [n for n, m in MODELS.items() if m["default"]]
        metafunc.parametrize("run", list(dict.fromkeys(names)), indirect=True, scope="session")


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(items):
    """Measure speed before the coding tasks heat up the GPU."""
    items.sort(key=lambda item: item.path.name != "test_speed.py")


class Run:
    """One model's server plus the results collected from it."""

    def __init__(self, server, attempts):
        self.server = server
        self.attempts = attempts if server.config["sampling"]["temperature"] > 0 else 1
        self.result = {
            "model": server.name,
            "config": server.config,
            "image": IMAGE,
            "started": datetime.now().astimezone().isoformat(timespec="seconds"),
            "attempts_per_task": self.attempts,
            "speed": None,
            "tasks": {},
        }


@pytest.fixture(scope="session")
def run(request, tmp_path_factory):
    """Only one model is loaded at a time; two would not fit in 4 GB of VRAM."""
    name = request.param
    with Server(name, tmp_path_factory.mktemp("server") / f"{name}.log") as server:
        current = Run(server, request.config.getoption("--attempts"))
        current.result["on_ac_power"] = on_ac_power()
        current.result.update(gpu_info())
        yield current
    result = current.result
    if result["speed"] or result["tasks"]:
        folder = ROOT / "results"
        folder.mkdir(exist_ok=True)
        path = folder / f"{datetime.now():%Y%m%d-%H%M%S}-{name}.json"
        path.write_text(json.dumps(result, indent=2) + "\n")
        RESULTS.append((path, result))


def pytest_terminal_summary(terminalreporter):
    if not RESULTS:
        return
    out = terminalreporter
    out.section("model results")
    levels = ("easy", "medium", "hard")
    out.write_line(f"{'model':<22}" + "".join(f"{h:>9}" for h in (*levels, "total", "out t/s", "in t/s", "VRAM MiB")))
    for path, r in RESULTS:
        cells = []
        for level in (*levels, None):
            tries = [a for t in r["tasks"].values() if level in (None, t["level"]) for a in t["attempts"]]
            cells.append(f"{sum(a['error'] is None for a in tries)}/{len(tries)}" if tries else "-")
        speed = r["speed"]
        for key in ("output_tps", "prompt_tps"):
            cells.append(f"{statistics.median(s[key] for s in speed):.1f}" if speed else "-")
        cells.append(str(r["memory_used_mib"]))
        out.write_line(f"{r['model']:<22}" + "".join(f"{c:>9}" for c in cells))
        if r["attempts_per_task"] > 1:
            out.write_line(f"  scores count attempts, {r['attempts_per_task']} per task")
        if r["on_ac_power"] is False:
            out.write_line("  warning: on battery, so speeds may be low")
        out.write_line(f"  saved to {path.relative_to(ROOT)}")
