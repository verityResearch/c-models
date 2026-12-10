"""Regression tests for parallel family-admission worker transport."""
import pytest

from tests import family_admission_parallel as parallel


def test_parse_worker_output_ignores_incidental_stdout():
    payload = (
        "verifier diagnostic\n"
        + parallel._RESULT_PREFIX
        + '{"complexity": 2, "row_count": 5}\n'
        + "cleanup note\n"
    )

    assert parallel._parse_worker_output(payload, 2) == {
        "complexity": 2,
        "row_count": 5,
    }


@pytest.mark.parametrize(
    "payload",
    [
        "diagnostic only\n",
        parallel._RESULT_PREFIX + "{}\n" + parallel._RESULT_PREFIX + "{}\n",
        parallel._RESULT_PREFIX + "not-json\n",
        parallel._RESULT_PREFIX + "[]\n",
        parallel._RESULT_PREFIX + '{"complexity": 3}\n',
    ],
)
def test_parse_worker_output_rejects_unbound_or_malformed_results(payload):
    with pytest.raises(AssertionError):
        parallel._parse_worker_output(payload, 2)
