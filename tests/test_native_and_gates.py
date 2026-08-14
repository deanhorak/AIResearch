from ughm.gates import gate_g5, gate_g6, gate_g7, gate_g8
from ughm.native import native_status, reference_equivalence
from ughm.native import select_events_reference
from ughm.measurement import gpu_power_watts
import torch


def test_native_prerequisite_report_is_explicit():
    assert native_status()["reference_control_plane"]
    assert reference_equivalence()["matched"] == 1


def test_later_gate_contracts_are_conservative():
    assert gate_g5(0.15, 0.03, True, True, 0.25)["passed"]
    assert gate_g6(20, True, 1, True)["passed"]
    assert not gate_g7(3, 1, False)["passed"]
    assert gate_g7(3, 3, True, 2)["passed"]
    assert not gate_g8(True, 1.1, 0, True)["passed"]


def test_power_sampler_is_best_effort():
    assert gpu_power_watts() is None or gpu_power_watts() >= 0


def test_native_control_reference_uses_stable_priority_order():
    utility = torch.tensor([[0.8, 0.1, 0.1, 0.1]])
    uncertainty = torch.tensor([[0.1, 0.8, 0.1, 0.1]])
    failure = torch.tensor([[0.1, 0.1, 0.8, 0.1]])
    write = torch.tensor([[0.1, 0.1, 0.1, 0.8]])
    kind, active, score = select_events_reference(
        utility, uncertainty, failure, write, threshold=0.72)
    assert kind.tolist() == [[0, 1, 2, 3]]
    assert active.tolist() == [[1, 1, 1, 1]]
    assert torch.allclose(score, torch.tensor([[0.8, 0.8, 0.8, 0.8]]))
