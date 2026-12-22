"""Check the harness itself. No GPU or model needed: pytest -m "not gpu"."""
import json

import pytest

from harness.profiles import load_models, server_args
from harness.sandbox import extract_code, run_checks
from harness.tasks import TASKS


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.name)
def test_task_checks(task):
    """Checks must accept a known-good solution and reject one that does nothing."""
    assert run_checks(task.solution, task.checks, task.forbid) is None
    stub = f"class {task.name}:\n    def __init__(self, *a): pass\n    def get(self, *a): pass\n    put = get\n"
    assert run_checks(stub, task.checks, task.forbid) is not None


@pytest.mark.parametrize("code, reason", [
    ("def f(: pass", "does not load: SyntaxError"),
    ("raise SystemExit(0)", "does not load: SystemExit"),
    ("import os; os._exit(0)", "no result"),
    ("while True: pass", "no result"),
    ("x = bytearray(2 * 1024**3)", ""),
    ("open('/app/x', 'w')", "Read-only file system"),
    ("import socket; socket.create_connection(('1.1.1.1', 443), 2)", "Network is unreachable"),
    ("import csv", "forbidden 'csv'"),
])
def test_sandbox_reports_bad_code(code, reason):
    error = run_checks(code, ["True"], forbid=["csv"], timeout=3)
    assert error is not None and reason in error


def test_sandbox_ignores_printed_output():
    assert run_checks("print('x' * 10**6)\ndef f(): return 1", ["f() == 1"]) is None
    assert run_checks("def f(): return 1", ["f() == 2"]) == "check failed: f() == 2"


@pytest.mark.parametrize("text, expected", [
    ("Hi\n```python\ndef f():\n    pass\n```\nbye", "def f():\n    pass\n"),
    ("```\nf(1)\n```\n```py\ndef f(x): pass\n```", "def f(x): pass\n"),
    ("def f(): pass", "def f(): pass"),
    ("```python\ndef g(): pass\n```", None),
    ("```python\ndef f(): pass", None),
    ("I can't do that", None),
])
def test_extract_code(text, expected):
    assert extract_code(text, "f") == expected


@pytest.mark.parametrize("name", load_models())
def test_profile_becomes_server_args(name):
    config = load_models()[name]
    args = server_args(config)
    assert all(isinstance(a, str) for a in args)
    assert args[args.index("--temp") + 1] == str(config["sampling"]["temperature"])
    thinking = json.loads(args[args.index("--chat-template-kwargs") + 1])
    assert thinking["enable_thinking"] is config["thinking"]
    assert thinking.get("reasoning_effort") == config.get("effort")
