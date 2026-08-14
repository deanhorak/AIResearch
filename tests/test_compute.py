from ughm.experiments import phase4_hardware_report


def test_conditional_compute_report_is_measurable():
    result = phase4_hardware_report(batch=1, chunks=8, width=8, blocks=1, device="cpu")
    assert result["full_latency_ms"] > 0
    assert 0 <= result["active_fraction"] <= 1
    assert result["layer_skip_latency_ms"] > 0
