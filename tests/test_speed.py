"""Measure tokens per second with fixed prompt and output sizes."""
import pytest

pytestmark = pytest.mark.gpu

PROMPT_TOKENS = 512
OUTPUT_TOKENS = 128
RUNS = 5


def test_speed(run):
    run.server.measure_speed(PROMPT_TOKENS, OUTPUT_TOKENS)  # warm-up, not recorded
    samples = [run.server.measure_speed(PROMPT_TOKENS, OUTPUT_TOKENS) for _ in range(RUNS)]
    for s in samples:
        assert s["prompt_tokens"] == PROMPT_TOKENS, "prompt was cached or cut short"
        assert s["output_tokens"] == OUTPUT_TOKENS, "output was cut short"
    run.result["speed"] = samples
