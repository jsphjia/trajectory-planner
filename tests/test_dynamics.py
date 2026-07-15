import torch

from trajectory_planner.data.collate import Batch
from trajectory_planner.data.dataset import NUM_FUTURE, NUM_OBS
from trajectory_planner.models.dynamics import DynamicsModel, decode_heading
from trajectory_planner.train_dynamics import unrolled_rollout_loss


def _make_model():
    torch.manual_seed(0)
    return DynamicsModel(input_dim=5, d_model=16, nhead=2, num_layers=1, max_len=NUM_OBS)


def test_output_shape_and_no_nans():
    model = _make_model().eval()
    b, n = 3, 4
    past = torch.randn(b, NUM_OBS, 5)
    neighbor_past = torch.randn(b, n, NUM_OBS, 5)
    neighbor_mask = torch.ones(b, n, NUM_OBS, dtype=torch.bool)

    out = model(past, neighbor_past, neighbor_mask)
    assert out.shape == (b, 6)
    assert not torch.isnan(out).any()


def test_handles_zero_neighbors():
    model = _make_model().eval()
    past = torch.randn(2, NUM_OBS, 5)
    neighbor_past = torch.zeros(2, 0, NUM_OBS, 5)
    neighbor_mask = torch.zeros(2, 0, NUM_OBS, dtype=torch.bool)

    out = model(past, neighbor_past, neighbor_mask)
    assert out.shape == (2, 6)
    assert not torch.isnan(out).any()


def test_use_map_output_shape_and_no_nans():
    torch.manual_seed(0)
    model = DynamicsModel(
        input_dim=5, d_model=16, nhead=2, num_layers=1, max_len=NUM_OBS, use_map=True
    ).eval()
    b, n, m = 3, 4, 2
    past = torch.randn(b, NUM_OBS, 5)
    neighbor_past = torch.randn(b, n, NUM_OBS, 5)
    neighbor_mask = torch.ones(b, n, NUM_OBS, dtype=torch.bool)
    map_polylines = torch.randn(b, m, 10, 2)
    map_point_mask = torch.ones(b, m, 10, dtype=torch.bool)

    out = model(past, neighbor_past, neighbor_mask, map_polylines, map_point_mask)
    assert out.shape == (b, 6)
    assert not torch.isnan(out).any()


def test_use_map_handles_zero_map_segments():
    torch.manual_seed(0)
    model = DynamicsModel(
        input_dim=5, d_model=16, nhead=2, num_layers=1, max_len=NUM_OBS, use_map=True
    ).eval()
    past = torch.randn(2, NUM_OBS, 5)
    neighbor_past = torch.zeros(2, 0, NUM_OBS, 5)
    neighbor_mask = torch.zeros(2, 0, NUM_OBS, dtype=torch.bool)
    map_polylines = torch.zeros(2, 0, 10, 2)
    map_point_mask = torch.zeros(2, 0, 10, dtype=torch.bool)

    out = model(past, neighbor_past, neighbor_mask, map_polylines, map_point_mask)
    assert out.shape == (2, 6)
    assert not torch.isnan(out).any()


def test_decode_heading_recovers_known_angle():
    theta = torch.tensor([0.0, torch.pi / 2, -torch.pi / 4])
    fake_out = torch.zeros(3, 6)
    fake_out[:, 4] = torch.sin(theta)
    fake_out[:, 5] = torch.cos(theta)
    recovered = decode_heading(fake_out)
    assert torch.allclose(recovered, theta, atol=1e-5)


def _dummy_batch(b: int, n: int) -> Batch:
    return Batch(
        scenario_ids=[str(i) for i in range(b)],
        past=torch.randn(b, NUM_OBS, 5),
        future=torch.randn(b, NUM_FUTURE, 2),
        neighbor_past=torch.randn(b, n, NUM_OBS, 5),
        neighbor_mask=torch.ones(b, n, NUM_OBS, dtype=torch.bool),
        origin=torch.zeros(b, 2),
        theta=torch.zeros(b),
        future_full=torch.randn(b, NUM_FUTURE, 5),
        neighbor_future=torch.randn(b, n, NUM_FUTURE, 5),
        neighbor_future_mask=torch.ones(b, n, NUM_FUTURE, dtype=torch.bool),
        map_polylines=torch.zeros(b, 0, 10, 2),
        map_point_mask=torch.zeros(b, 0, 10, dtype=torch.bool),
        lane_centerlines=[[] for _ in range(b)],
    )


def test_unrolled_loss_is_finite_and_differentiable():
    model = _make_model()
    batch = _dummy_batch(b=2, n=3)

    loss = unrolled_rollout_loss(model, batch, horizon=5)
    assert torch.isfinite(loss)

    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_unrolled_loss_handles_zero_neighbors():
    model = _make_model()
    batch = _dummy_batch(b=2, n=0)
    loss = unrolled_rollout_loss(model, batch, horizon=3)
    assert torch.isfinite(loss)


def test_unrolled_loss_near_zero_when_model_predicts_ground_truth_exactly():
    """A stub that always outputs the exact ground-truth next step (in
    whatever frame it's queried in) should drive unrolled_rollout_loss to
    ~zero -- exercising the real loss function end-to-end, not a reimplementation.

    The stub tracks its own copy of the sliding window, incrementing a step
    counter each call. Since it always predicts perfectly, its window stays
    in lockstep with unrolled_rollout_loss's internal window (both start from
    the same batch.past and evolve via the same deterministic update rule).
    """
    from trajectory_planner.geometry import recenter_window, uncenter_point

    batch = _dummy_batch(b=2, n=0)

    class PerfectStub(torch.nn.Module):
        def __init__(self, future_full: torch.Tensor, initial_window: torch.Tensor):
            super().__init__()
            self.future_full = future_full
            self.window = initial_window.clone()
            self.step = 0
            self.dummy = torch.nn.Parameter(torch.zeros(1))  # so it's a valid nn.Module

        def forward(self, past, neighbor_past, neighbor_mask):
            origin_h = self.window[:, -1, :2]
            theta_h = self.window[:, -1, 4]
            target = recenter_window(
                self.future_full[:, self.step : self.step + 1, :], origin_h, theta_h
            ).squeeze(1)
            heading = target[:, 4]
            pred = torch.cat(
                [target[:, :4], torch.sin(heading).unsqueeze(-1), torch.cos(heading).unsqueeze(-1)],
                dim=-1,
            )
            pred_point = torch.cat([pred[:, :4], heading.unsqueeze(-1)], dim=-1)
            self.window = torch.cat(
                [self.window[:, 1:, :], uncenter_point(pred_point, origin_h, theta_h).unsqueeze(1)], dim=1
            )
            self.step += 1
            return pred

    model = PerfectStub(batch.future_full, batch.past)
    loss = unrolled_rollout_loss(model, batch, horizon=4)
    assert loss.item() < 1e-6
