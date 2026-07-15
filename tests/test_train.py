import torch
from torch.utils.data import DataLoader

from trajectory_planner.data.collate import Batch
from trajectory_planner.data.dataset import NUM_FUTURE, NUM_OBS
from trajectory_planner.train import run_epoch


def _dummy_loader(num_batches: int = 3, batch_size: int = 4):
    batches = [
        Batch(
            scenario_ids=[str(i) for i in range(batch_size)],
            past=torch.randn(batch_size, NUM_OBS, 5),
            future=torch.randn(batch_size, NUM_FUTURE, 2),
            neighbor_past=torch.zeros(batch_size, 0, NUM_OBS, 5),
            neighbor_mask=torch.zeros(batch_size, 0, NUM_OBS, dtype=torch.bool),
            origin=torch.zeros(batch_size, 2),
            theta=torch.zeros(batch_size),
            future_full=torch.randn(batch_size, NUM_FUTURE, 5),
            neighbor_future=torch.zeros(batch_size, 0, NUM_FUTURE, 5),
            neighbor_future_mask=torch.zeros(batch_size, 0, NUM_FUTURE, dtype=torch.bool),
            map_polylines=torch.zeros(batch_size, 0, 10, 2),
            map_point_mask=torch.zeros(batch_size, 0, 10, dtype=torch.bool),
            lane_centerlines=[[] for _ in range(batch_size)],
        )
        for _ in range(num_batches)
    ]
    return batches  # a plain list is iterable like a DataLoader for run_epoch's purposes


class _LinearModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(NUM_OBS * 5, NUM_FUTURE * 2)

    def forward(self, past, neighbor_past=None, neighbor_mask=None):
        out = self.net(past.flatten(1))
        return out.view(-1, NUM_FUTURE, 2)


def _compute_loss(model, batch):
    pred = model(batch.past, batch.neighbor_past, batch.neighbor_mask)
    return torch.nn.functional.smooth_l1_loss(pred, batch.future)


def test_run_epoch_with_grad_clip_and_scheduler():
    model = _LinearModel()
    loader = _dummy_loader()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=1e-3, total_steps=len(loader), pct_start=0.1
    )

    loss = run_epoch(
        model, loader, torch.device("cpu"), _compute_loss, optimizer, scheduler, grad_clip=1.0
    )
    assert torch.isfinite(torch.tensor(loss))
    # scheduler should have advanced past its initial LR after stepping every batch
    assert scheduler.last_epoch == len(loader)


def test_run_epoch_without_optimizer_does_not_update_weights():
    model = _LinearModel()
    loader = _dummy_loader()
    before = model.net.weight.clone()

    run_epoch(model, loader, torch.device("cpu"), _compute_loss)  # eval mode, no optimizer

    assert torch.equal(before, model.net.weight)
