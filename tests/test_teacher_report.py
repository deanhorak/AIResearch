from ughm.experiments import phase3_teacher_report


def test_teacher_report_is_runnable():
    result = phase3_teacher_report(steps=1, device="cpu")
    assert result["steps"] == 1
