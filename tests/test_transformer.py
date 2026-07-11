import torch

from trajectory_planner.data.dataset import NUM_FUTURE, NUM_OBS
from trajectory_planner.models.transformer import TransformerPredictor


def _make_model():
    torch.manual_seed(0)
    return TransformerPredictor(
        input_dim=5, d_model=16, nhead=2, num_layers=1, max_len=NUM_OBS
    ).eval()


def test_output_shape():
    model = _make_model()
    b, n = 3, 4
    past = torch.randn(b, NUM_OBS, 5)
    neighbor_past = torch.randn(b, n, NUM_OBS, 5)
    neighbor_mask = torch.ones(b, n, NUM_OBS, dtype=torch.bool)

    out = model(past, neighbor_past, neighbor_mask)
    assert out.shape == (b, NUM_FUTURE, 2)


def test_handles_zero_neighbors():
    model = _make_model()
    b = 2
    past = torch.randn(b, NUM_OBS, 5)
    neighbor_past = torch.zeros(b, 0, NUM_OBS, 5)
    neighbor_mask = torch.zeros(b, 0, NUM_OBS, dtype=torch.bool)

    out = model(past, neighbor_past, neighbor_mask)
    assert out.shape == (b, NUM_FUTURE, 2)
    assert not torch.isnan(out).any()


def test_padded_neighbor_slots_are_ignored():
    """A neighbor slot that's entirely masked out (collate padding) should not
    change the output, no matter what garbage values live in that slot."""
    model = _make_model()
    past = torch.randn(1, NUM_OBS, 5)

    neighbor_past_a = torch.randn(1, 2, NUM_OBS, 5)
    mask = torch.ones(1, 2, NUM_OBS, dtype=torch.bool)
    mask[:, 1, :] = False  # second neighbor slot fully padded

    neighbor_past_b = neighbor_past_a.clone()
    neighbor_past_b[:, 1, :] = torch.randn(NUM_OBS, 5) * 100  # different garbage

    out_a = model(past, neighbor_past_a, mask)
    out_b = model(past, neighbor_past_b, mask)
    assert torch.allclose(out_a, out_b, atol=1e-5)


def test_nan_gradients_do_not_appear_with_all_neighbors_masked():
    model = _make_model()
    past = torch.randn(1, NUM_OBS, 5)
    neighbor_past = torch.randn(1, 3, NUM_OBS, 5)
    neighbor_mask = torch.zeros(1, 3, NUM_OBS, dtype=torch.bool)  # scenario has 0 real neighbors

    out = model(past, neighbor_past, neighbor_mask)
    assert not torch.isnan(out).any()
    out.sum().backward()
    for p in model.parameters():
        assert p.grad is None or not torch.isnan(p.grad).any()
