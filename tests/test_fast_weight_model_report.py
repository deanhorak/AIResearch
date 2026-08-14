from ughm.experiments import phase5_model_report, phase5_continual_suite_report


def test_model_fast_weight_report_is_runnable():
    result = phase5_model_report(seed=1, device="cpu")
    assert result["reset_removed_episode"] == 1


def test_continual_fast_weight_suite_is_runnable():
    result = phase5_continual_suite_report(seed=1, device="cpu")
    assert set(result["tasks"]) == {"arbitrary_mapping", "temporary_grammar", "domain_shift"}
    assert "cross_episode_forgetting" in result
