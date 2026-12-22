"""Ask the model for code, then run that code against each task's checks."""
import pytest

from harness.sandbox import extract_code, run_checks
from harness.tasks import TASKS

pytestmark = pytest.mark.gpu


def attempt(server, task, seed):
    reply = server.chat(task.full_prompt, seed)
    code = extract_code(reply["text"], task.name)
    if reply["finish_reason"] == "length":
        error = "answer was cut off at max_tokens"
    elif code is None:
        error = f"no code block defines {task.name}"
    else:
        error = run_checks(code, task.checks, task.forbid)
    return {"seed": seed, "error": error, **reply}


@pytest.mark.parametrize("task", TASKS, ids=lambda t: f"{t.level}-{t.name}")
def test_codegen(run, task):
    """Passes only if every attempt passes; the summary shows the pass rate."""
    attempts = [attempt(run.server, task, seed) for seed in range(run.attempts)]
    run.result["tasks"][task.name] = {"level": task.level, "attempts": attempts}
    errors = [f"seed {a['seed']}: {a['error']}" for a in attempts if a["error"]]
    if errors:
        passed = len(attempts) - len(errors)
        pytest.fail("\n".join([f"passed {passed} of {len(attempts)}", *errors]), pytrace=False)
