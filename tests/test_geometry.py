import numpy as np
import torch

from trajectory_planner.data.dataset import _rotation_matrix, _wrap_angle
from trajectory_planner.geometry import recenter_window, rotation_matrix, uncenter_point, wrap_angle


def test_rotation_matrix_matches_numpy_convention():
    thetas = [0.0, 0.3, -1.2, np.pi / 2, np.pi - 0.01]
    for theta in thetas:
        np_r = _rotation_matrix(theta)
        torch_r = rotation_matrix(torch.tensor([theta]))[0].numpy()
        assert np.allclose(np_r, torch_r, atol=1e-5)


def test_wrap_angle_matches_numpy():
    angles = torch.tensor([0.0, 3.0, -3.0, 10.0, -10.0])
    torch_out = wrap_angle(angles).numpy()
    np_out = _wrap_angle(angles.numpy())
    assert np.allclose(torch_out, np_out, atol=1e-5)


def test_recenter_window_is_consistent_with_manual_transform():
    """Build a window in frame A, recenter to a new frame B defined by one of
    its own rows, and check the result matches a from-scratch manual
    transform of the original world-ish coordinates.
    """
    torch.manual_seed(0)
    window = torch.randn(2, 5, 5)  # (B=2, T=5, [x,y,vx,vy,heading])

    new_origin = window[:, -1, :2].clone()
    new_theta = window[:, -1, 4].clone()

    recentered = recenter_window(window, new_origin, new_theta)

    # The row that defined the new frame should now sit at the origin with heading 0.
    assert torch.allclose(recentered[:, -1, :2], torch.zeros(2, 2), atol=1e-5)
    assert torch.allclose(recentered[:, -1, 4], torch.zeros(2), atol=1e-5)

    # Manual check for one row against numpy reference implementation.
    for b in range(2):
        rot = _rotation_matrix(float(new_theta[b]))
        expected_pos = rot @ (window[b, 0, :2].numpy() - new_origin[b].numpy())
        assert np.allclose(recentered[b, 0, :2].numpy(), expected_pos, atol=1e-5)


def test_recenter_window_round_trip_is_identity():
    """Recentering onto the window's own last frame, when it's already in
    that frame (origin=0, theta=0), should be a no-op."""
    torch.manual_seed(1)
    window = torch.randn(3, 4, 5)
    window[:, -1, :2] = 0.0
    window[:, -1, 4] = 0.0

    zero_origin = torch.zeros(3, 2)
    zero_theta = torch.zeros(3)
    recentered = recenter_window(window, zero_origin, zero_theta)
    assert torch.allclose(recentered, window, atol=1e-5)


def test_uncenter_point_is_the_exact_inverse_of_recenter_window():
    torch.manual_seed(2)
    window = torch.randn(4, 6, 5)
    origin = torch.randn(4, 2) * 20
    theta = torch.rand(4) * 2 * torch.pi - torch.pi

    recentered = recenter_window(window, origin, theta)
    # Pick one timestep and invert it back -- should recover the original point exactly.
    restored = uncenter_point(recentered[:, 2, :], origin, theta)
    assert torch.allclose(restored, window[:, 2, :], atol=1e-4)

