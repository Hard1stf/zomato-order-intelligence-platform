"""Train a CPU multilayer perceptron for cancellation risk."""

from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.cancel_models import INPUTS
from src.features import RANDOM_STATE

WEIGHTS = Path("models/cancel_mlp.pt")
MAX_EPOCHS = 60
PATIENCE = 8


class CancellationMLP(nn.Module):
    """Return one unbounded logit per order."""

    def __init__(self, width):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Linear(width, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Linear(32, 1),
        )
        for layer in self.layers:
            if isinstance(layer, nn.Linear):
                nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.layers(x).squeeze(-1)


def dense_inputs(transformer, orders):
    """Use the fitted classifier transformations without fitting them again."""
    values = transformer.transform(orders[INPUTS])
    if hasattr(values, "toarray"):
        values = values.toarray()
    x = torch.tensor(np.array(values, dtype=np.float32, copy=True))
    assert x.ndim == 2 and x.shape[0] == len(orders) and torch.isfinite(x).all()
    return x


@torch.no_grad()
def predict_logits(model, x):
    """Use the stored batch-normalization statistics during evaluation."""
    model.eval()
    logits = model(x)
    assert logits.shape == (len(x),) and torch.isfinite(logits).all()
    return logits


def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total = 0.0
    for batch_x, batch_y in loader:
        optimizer.zero_grad()
        logits = model(batch_x)
        loss = criterion(logits, batch_y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(batch_y)
    return total / len(loader.dataset)


def fit_challenger(x, y, x_val, y_val):
    """Choose a checkpoint using only validation average precision."""
    width = x.shape[1]
    model = CancellationMLP(width)
    # Linear weights and biases, then the scale and shift of each BatchNorm.
    manual = (width + 1) * 64 + (64 + 1) * 32 + (32 + 1) + 2 * (64 + 32)
    counted = sum(p.numel() for p in model.parameters())
    print(f"Input features {width} | Formula {manual:,} | PyTorch {counted:,}")
    assert manual == counted

    negatives, positives = np.bincount(y, minlength=2)
    assert positives > 0 and negatives > 0
    weight = float(negatives / positives)
    print(f"Fit counts {negatives:,} negative and {positives:,} positive | Weight {weight:.6f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([weight], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2, threshold=0.0
    )
    dataset = TensorDataset(x, torch.tensor(y.copy(), dtype=torch.float32))
    loader = DataLoader(
        dataset, batch_size=256, shuffle=True,
        generator=torch.Generator().manual_seed(RANDOM_STATE),
    )
    best_ap = -1.0
    best_epoch = 0
    history = []
    WEIGHTS.parent.mkdir(exist_ok=True, parents=True)
    print("Epoch | Training loss | Validation PR-AUC | Learning rate")
    for epoch in range(1, MAX_EPOCHS + 1):
        # Record the rate used for this epoch before scheduling the next one.
        rate = optimizer.param_groups[0]["lr"]
        loss = train_epoch(model, loader, criterion, optimizer)
        val_logits = predict_logits(model, x_val)
        val_ap = average_precision_score(y_val, torch.sigmoid(val_logits).numpy())
        assert np.isfinite([loss, val_ap]).all()
        history.append((epoch, loss, val_ap, rate))
        print(f"{epoch:5d} | {loss:.8f} | {val_ap:.8f} | {rate:.9f}")
        if val_ap > best_ap:
            best_ap = val_ap
            best_epoch = epoch
            best_logits = val_logits.clone()
            torch.save(model.state_dict(), WEIGHTS)
        scheduler.step(val_ap)
        if epoch - best_epoch >= PATIENCE:
            break

    reason = "early stopping" if epoch - best_epoch >= PATIENCE else "epoch limit"
    print(f"Best epoch {best_epoch} | Validation PR-AUC {best_ap:.8f} | {reason} at epoch {epoch}")
    restored = CancellationMLP(width)
    restored.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    reloaded = predict_logits(restored, x_val)
    difference = (best_logits - reloaded).abs().max().item()
    assert difference <= 1e-6
    assert WEIGHTS.stat().st_size < 25_000_000
    print(f"Checkpoint {WEIGHTS.stat().st_size:,} bytes | Max validation logit error {difference:.3e} | PASSED")
    details = dict(width=width, manual=manual, counted=counted, weight=weight,
                   negatives=int(negatives), positives=int(positives), history=history,
                   best_epoch=best_epoch, reason=reason, difference=difference)
    return restored, torch.sigmoid(reloaded).numpy(), details
