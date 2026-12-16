from pathlib import Path

import pytest

from evaluate_camera_log import evaluate

SAMPLE = Path(__file__).resolve().parent / "examples" / "camera-scores.csv"


def test_camera_log_compares_paired_parts_with_frozen_and_local_cutoffs():
    result = evaluate(SAMPLE, "control")
    assert result["reference_cutoff"] == 0.30
    changed = result["camera_results"]["changed"]
    assert changed["test_at_reference_cutoff"]["false_rejects"] == 2
    assert changed["test_at_local_cutoff"]["false_rejects"] == 0
    paired = changed["matched_test_at_reference_cutoff"]
    assert paired["parts"] == 2
    assert paired["reference"]["false_rejects"] == 0
    assert paired["camera"]["false_rejects"] == 1


@pytest.mark.parametrize(
    ("line", "error"),
    [
        ("test,changed,cal-a,p3,1,0,0.2\n", "disjoint lots"),
        ("test,changed,test-a,p2,2,0,0.7\n", "same label"),
        ("test,changed,test-a,p1,1,0,0.7\n", "Duplicate camera view"),
    ],
)
def test_camera_log_checks_identity_and_split_integrity(tmp_path, line, error):
    path = tmp_path / "invalid.csv"
    path.write_text(SAMPLE.read_text() + line)
    with pytest.raises(ValueError, match=error):
        evaluate(path, "control")
