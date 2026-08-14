from ughm.gates import gate_g0, gate_g2


def test_g0_requires_real_three_seed_measurement():
    assert gate_g0({"transformer": 1.0, "hybrid": 1.01}, 0.04, 3)["passed"]
    assert not gate_g0({"transformer": 1.0, "hybrid": 1.01}, 0.04, 1)["passed"]


def test_g2_accepts_either_form_of_oracle_headroom():
    assert gate_g2(15.0, 0.0)["passed"]
    assert gate_g2(0.0, 0.35)["passed"]
    assert not gate_g2(14.9, 0.349)["passed"]
