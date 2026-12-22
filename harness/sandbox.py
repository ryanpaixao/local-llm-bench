"""Run generated code in a locked-down container and evaluate checks against it."""
import json
import re
import secrets
import subprocess

from harness.profiles import ROOT

IMAGE = (ROOT / "container-image.txt").read_text().strip()

# Runs inside the container. The solution's own output is discarded; only the
# report written at the end, carrying a random token, counts as a result.
RUNNER = r'''
import ast, json, os, sys
job = json.load(sys.stdin)
report = os.fdopen(os.dup(1), "w")
null = os.open(os.devnull, os.O_RDWR)
for fd in (0, 1, 2):
    os.dup2(null, fd)

def finish(error=None):
    json.dump({"token": job["token"], "error": error}, report)
    report.flush()
    os._exit(0)

def describe(e):
    return f"{type(e).__name__}: {e}"[:300]

try:
    for node in ast.walk(ast.parse(job["code"])):
        used = []
        if isinstance(node, ast.Import):
            used = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            used = [(node.module or "").split(".")[0]]
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            used = [node.func.id]
        for name in used:
            if name in job["forbid"]:
                finish(f"uses forbidden '{name}'")
    space = {"__name__": "solution"}
    exec(compile(job["code"], "solution.py", "exec"), space)
except BaseException as e:
    finish("code does not load: " + describe(e))
for check in job["checks"]:
    try:
        ok = eval(check, space)
    except BaseException as e:
        finish(f"{check} raised {describe(e)}")
    if not ok:
        finish(f"check failed: {check}")
finish()
'''


def extract_code(text, name):
    """Return the first code block that defines `name`, or None."""
    defines = re.compile(rf"^\s*(?:async\s+)?(?:def|class)\s+{re.escape(name)}\b", re.M)
    blocks = re.findall(r"^[ \t]*```[^\n]*\n(.*?)^[ \t]*```", text, re.S | re.M)
    if not blocks and "```" not in text:
        blocks = [text]  # a plain answer with no code fences
    return next((b for b in blocks if defines.search(b)), None)


def run_checks(code, checks, forbid=(), timeout=10):
    """Return None if every check passes, otherwise a short reason."""
    token = secrets.token_hex(16)
    job = {"code": code, "checks": list(checks), "forbid": list(forbid), "token": token}
    result = subprocess.run(
        ["podman", "run", "--rm", "--interactive", "--pull", "never",
         "--network", "none", "--read-only", "--cap-drop", "ALL",
         "--security-opt", "no-new-privileges", "--user", "65534:65534",
         "--memory", "256m", "--pids-limit", "64", "--http-proxy=false",
         "--log-driver", "none", "--timeout", str(timeout + 10),
         "--entrypoint", "timeout", IMAGE,
         "--signal", "KILL", str(timeout), "python3", "-I", "-c", RUNNER],
        input=json.dumps(job), capture_output=True, text=True, timeout=timeout + 30,
    )
    if result.returncode in (125, 126, 127):
        raise RuntimeError("sandbox failed to start: " + result.stderr.strip())
    try:
        report = json.loads(result.stdout)
        if report["token"] == token:
            return report["error"]
    except (ValueError, KeyError, TypeError):
        pass
    return f"no result: crashed, ran out of memory, or took over {timeout}s (exit {result.returncode})"
