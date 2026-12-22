"""Ask the model for code, then run that code against each task's checks."""
import pytest

from harness.sandbox import extract_code, run_checks
from harness.tasks import TASKS

pytestmark = pytest.mark.gpu


@pytest.mark.parametrize("task", TASKS, ids=lambda t: f"{t.level}-{t.name}")
def test_codegen(run, task):
    reply = run.server.chat(task.full_prompt)
    code = extract_code(reply["text"], task.name)
    if reply["finish_reason"] == "length":
        error = "answer was cut off at max_tokens"
    elif code is None:
        error = f"no code block defines {task.name}"
    else:
        error = run_checks(code, task.checks, task.forbid)
    run.result["tasks"][task.name] = {"level": task.level, "error": error, **reply}
    if error:
        pytest.fail(error, pytrace=False)
