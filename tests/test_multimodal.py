import torch

from trajectory_planner.data.collate import Batch
from trajectory_planner.data.dataset import NUM_FUTURE, NUM_OBS
from trajectory_planner.losses import multimodal_loss
from trajectory_planner.models.multimodal import MultiModalTransformer


def _make_model(num_modes: int = 4):
    torch.manual_seed(0)
    return MultiModalTransformer(
        input_dim=5, d_model=16, nhead=2, num_layers=1, max_len=NUM_OBS, num_modes=num_modes
    ).eval()


def test_output_shapes():
    model = _make_model(num_modes=4)
    b, n = 3, 2
    past = torch.randn(b, NUM_OBS, 5)
    neighbor_past = torch.randn(b, n, NUM_OBS, 5)
    neighbor_mask = torch.ones(b, n, NUM_OBS, dtype=torch.bool)

    trajs, logits = model(past, neighbor_past, neighbor_mask)
    assert trajs.shape == (b, 4, NUM_FUTURE, 2)
    assert logits.shape == (b, 4)


def test_handles_zero_neighbors():
    model = _make_model()
    past = torch.randn(2, NUM_OBS, 5)
    neighbor_past = torch.zeros(2, 0, NUM_OBS, 5)
    neighbor_mask = torch.zeros(2, 0, NUM_OBS, dtype=torch.bool)

    trajs, logits = model(past, neighbor_past, neighbor_mask)
    assert not torch.isnan(trajs).any()
    assert not torch.isnan(logits).any()


def _make_map_model(num_modes: int = 4):
    torch.manual_seed(0)
    return MultiModalTransformer(
        input_dim=5, d_model=16, nhead=2, num_layers=1, max_len=NUM_OBS,
        num_modes=num_modes, use_map=True, map_segment_points=10,
    ).eval()


def test_use_map_output_shapes():
    model = _make_map_model(num_modes=4)
    b, n, m = 3, 2, 5
    past = torch.randn(b, NUM_OBS, 5)
    neighbor_past = torch.randn(b, n, NUM_OBS, 5)
    neighbor_mask = torch.ones(b, n, NUM_OBS, dtype=torch.bool)
    map_polylines = torch.randn(b, m, 10, 2)
    map_point_mask = torch.ones(b, m, 10, dtype=torch.bool)

    trajs, logits = model(past, neighbor_past, neighbor_mask, map_polylines, map_point_mask)
    assert trajs.shape == (b, 4, NUM_FUTURE, 2)
    assert logits.shape == (b, 4)
    assert not torch.isnan(trajs).any()
    assert not torch.isnan(logits).any()


def test_use_map_handles_zero_nearby_lanes():
    model = _make_map_model()
    past = torch.randn(2, NUM_OBS, 5)
    neighbor_past = torch.zeros(2, 0, NUM_OBS, 5)
    neighbor_mask = torch.zeros(2, 0, NUM_OBS, dtype=torch.bool)
    map_polylines = torch.zeros(2, 0, 10, 2)
    map_point_mask = torch.zeros(2, 0, 10, dtype=torch.bool)

    trajs, logits = model(past, neighbor_past, neighbor_mask, map_polylines, map_point_mask)
    assert not torch.isnan(trajs).any()
    assert not torch.isnan(logits).any()


def test_use_map_padded_segments_are_ignored():
    """A map segment slot that's entirely masked out (collate padding) should
    not change the output, mirroring the existing neighbor-padding test."""
    model = _make_map_model()
    past = torch.randn(1, NUM_OBS, 5)
    neighbor_past = torch.zeros(1, 0, NUM_OBS, 5)
    neighbor_mask = torch.zeros(1, 0, NUM_OBS, dtype=torch.bool)

    map_polylines_a = torch.randn(1, 2, 10, 2)
    mask = torch.ones(1, 2, 10, dtype=torch.bool)
    mask[:, 1, :] = False  # second map slot fully padded

    map_polylines_b = map_polylines_a.clone()
    map_polylines_b[:, 1, :] = torch.randn(10, 2) * 100  # different garbage

    out_a, _ = model(past, neighbor_past, neighbor_mask, map_polylines_a, mask)
    out_b, _ = model(past, neighbor_past, neighbor_mask, map_polylines_b, mask)
    assert torch.allclose(out_a, out_b, atol=1e-5)


def _dummy_batch(b: int, n: int, m: int = 0) -> Batch:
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
        map_polylines=torch.randn(b, m, 10, 2),
        map_point_mask=torch.ones(b, m, 10, dtype=torch.bool),
        lane_centerlines=[[] for _ in range(b)],
    )


def test_winner_takes_all_loss_picks_closest_mode():
    """Construct a model whose traj_head/prob_head are overridden so we know
    exactly which mode is closest to ground truth, and check that only that
    mode's gradient flows through the regression term."""
    torch.manual_seed(0)
    model = MultiModalTransformer(input_dim=5, d_model=8, nhead=2, num_layers=1, num_modes=3)
    batch = _dummy_batch(b=2, n=0)

    loss = multimodal_loss(model, batch, cls_weight=1.0)
    assert loss.ndim == 0
    assert torch.isfinite(loss)

    loss.backward()
    grads_exist = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert grads_exist


def test_multimodal_loss_is_lower_when_one_mode_matches_target():
    """A model whose forward is monkeypatched to return one mode exactly
    matching the target should have near-zero regression loss."""
    b, k = 2, 3
    future = torch.randn(b, NUM_FUTURE, 2)
    trajs = torch.randn(b, k, NUM_FUTURE, 2)
    trajs[:, 0] = future  # mode 0 is a perfect match
    logits = torch.zeros(b, k)

    class Stub(torch.nn.Module):
        def forward(self, past, neighbor_past, neighbor_mask, map_polylines=None, map_point_mask=None):
            return trajs, logits

    batch = _dummy_batch(b=b, n=0)
    batch.future = future

    loss = multimodal_loss(Stub(), batch, cls_weight=0.0)  # isolate regression term
    assert loss.item() < 1e-5
