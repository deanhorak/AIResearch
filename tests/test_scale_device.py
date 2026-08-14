from ughm.experiments import phase7_scale_report


def test_scale_report_accepts_explicit_device():
    result = phase7_scale_report(sequence_length=8, device="cpu")
    assert {row["device"] for row in result.values()} == {"cpu"}
