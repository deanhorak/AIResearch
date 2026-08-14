from ughm.experiments import (phase1_state_training_report, phase2_report, phase3_controller_report, phase4_compute_report,
                               phase4_lm_report,
                               phase5_adaptation_report, phase6_compositional_report,
                               phase6_neural_report, phase6_structured_report)


def test_phase2_report_is_runnable():
    result = phase2_report(examples=2, length=128, capacity=4)
    assert "oracle" in result and result["oracle"]["utility_efficiency"] > 0


def test_phase3_controller_and_later_phase_reports_are_runnable():
    controller = phase3_controller_report(steps=1)
    assert controller["steps"] == 1
    assert 0 <= controller["final_action_accuracy"] <= 1
    assert 0 <= controller["heldout_useful_event_recall"] <= 1
    assert 0 <= phase4_compute_report()["active_fraction"] <= 1
    assert phase5_adaptation_report()["reset_loss"] >= 0
    assert phase6_structured_report()["train_exact_accuracy"] == 1


def test_phase1_horizon_and_phase4_lm_reports_are_runnable():
    horizon = phase1_state_training_report(steps=1, device="cpu")
    assert horizon["horizon_supervised"]["horizon_loss"] >= 0
    refinement = phase4_lm_report(steps=1, device="cpu")
    assert refinement["loss_ratio"] >= 0
    neural = phase6_neural_report(steps=2, device="cpu")
    assert neural["extrapolation_path_accuracy"] >= 0
    compositional = phase6_compositional_report(steps=2, device="cpu")
    assert compositional["relations"] == 4
