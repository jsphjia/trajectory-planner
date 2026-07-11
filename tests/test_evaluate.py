import torch

from trajectory_planner.evaluate import TIMESTEP_SECONDS, constant_velocity_predict


def test_constant_velocity_uses_seconds_not_raw_steps():
    past = torch.zeros(1, 5, 5)
    past[0, -1, 0] = 10.0  # x
    past[0, -1, 1] = 20.0  # y
    past[0, -1, 2] = 1.0  # vx (m/s)
    past[0, -1, 3] = -2.0  # vy (m/s)

    pred = constant_velocity_predict(past, future_steps=3)

    dt = torch.tensor([1, 2, 3]) * TIMESTEP_SECONDS
    expected = torch.stack([10.0 + dt, 20.0 - 2 * dt], dim=-1)
    assert torch.allclose(pred[0], expected, atol=1e-5)
