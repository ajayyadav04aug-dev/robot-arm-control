import numpy as np
import pytest
from arm.robot import Model, task, TAU_MAX
from arm.controllers import PID, LQR, MPC, NeuralNet
from arm.experiments import simulate

def test_mass_matrix_is_symmetric_positive_definite():
    M, _ = Model().mass_and_bias(np.array([.3, -.5, 1.2, .2, -1.5, .1]), np.zeros(6))
    assert np.allclose(M, M.T) and np.linalg.eigvalsh(M).min() > 0

def test_inverse_kinematics_reaches_target():
    m = Model()
    target = np.array([0.5, -0.2, 0.12])
    q = m.ik(target, [0, -0.4, 1.6, 0.4, -1.57, 0])
    assert np.linalg.norm(m.tool(q) - target) < 1e-4

def test_mpc_equals_lqr_when_no_limit_is_active():
    a, _ = simulate(LQR(), payload=0.5)
    b, _ = simulate(MPC(), payload=0.5)
    assert b["rms_mm"] == pytest.approx(a["rms_mm"], rel=0.02)

def test_mpc_commands_stay_within_motor_limits():
    stats, _ = simulate(MPC(), payload=4.0, speed=6.0)
    assert stats["saturated_pct"] == 0

@pytest.mark.parametrize("cls", [PID, LQR, MPC, NeuralNet])
def test_places_part_within_2mm_in_normal_conditions(cls):
    stats, _ = simulate(cls(), payload=0.5)
    assert stats["place_mm"] < 2
