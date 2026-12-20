"""Write the comparison using the measured training history and test scores."""

from pathlib import Path

from src.neural import MAX_EPOCHS, PATIENCE, WEIGHTS


def recommendation(rows):
    """Compare two prespecified policies, keeping the incumbent on a cost tie."""
    incumbent, challenger = rows
    cheaper = min(rows, key=lambda row: row["cost"])
    leader = max(rows, key=lambda row: row["ap"])
    gap = abs(incumbent["cost"] - challenger["cost"])
    return (
        f"Serve {cheaper['name']} under the stated costs. The absolute cost difference is "
        f"INR {gap:,.2f} per 1,000 orders. {leader['name']} has the higher PR-AUC "
        f"({leader['ap']:.4f}). At the chosen threshold, {cheaper['name']} catches "
        f"{cheaper['recall']:.1%} of cancellations and {cheaper['precision']:.1%} of flags "
        "are correct. XGBoost has an interpretability advantage because the existing SHAP "
        "analysis explains individual scores. The network would need equivalent explanations. "
        "Monitor missed cancellations and false alarms before changing the call policy."
    )


def write_report(run, rows, n_test):
    width = run["width"]
    history = run["history"]
    lines = [
        "# Part B: Neural Network Challenger", "",
        "## Data and preprocessing", "",
        f"The stratified split (seed 42) used {run['negatives'] + run['positives']:,} orders "
        f"to train the network and {run['val_size']:,} for validation. Both models scored "
        f"the same {n_test:,} held-out orders in the same order.", "",
        "The network reuses the saved classifier's feature builder and fitted preprocessor. "
        "The dense inputs use float32. These transformations include feature statistics from "
        "the full training pool, including the validation rows. Validation therefore measures "
        "the network conditional on fixed transformations. Test rows contributed no fit statistics.", "",
        "## Architecture and parameter count", "",
        f"{width} inputs feed hidden layers of 64 and 32 units. Each hidden linear layer uses "
        "batch normalization before ReLU. The final linear layer returns one logit. "
        "All linear weights use Kaiming normal initialization with zero biases.", "",
        f"- Linear weights and biases = ({width} + 1) × 64 + (64 + 1) × 32 + (32 + 1).",
        "- Batch normalization adds 2 × (64 + 32) trainable scales and shifts. "
        "Running statistics are buffers.",
        f"- Formula total = {run['manual']:,}. PyTorch total = {run['counted']:,}. Equality passed.", "",
        "## Optimization and checkpoint", "",
        f"Weighted BCEWithLogitsLoss uses {run['negatives']:,} / {run['positives']:,} "
        f"= {run['weight']:.6f} for cancellations. Adam trains on shuffled batches of 256. "
        "ReduceLROnPlateau halves the rate after three consecutive epochs without improvement. "
        f"Early stopping uses patience {PATIENCE} and a limit of {MAX_EPOCHS} epochs. "
        "Validation uses evaluation mode with gradients disabled. PR-AUC means average precision.", "",
        "| Epoch | Training loss | Validation PR-AUC | Learning rate used | Checkpoint |",
        "|---:|---:|---:|---:|---|",
    ]
    for epoch, loss, ap, lr in history:
        marker = "Best" if epoch == run["best_epoch"] else ""
        lines.append(f"| {epoch} | {loss:.8f} | {ap:.8f} | {lr:.9f} | {marker} |")
    lines.extend([
        "", f"Training ended at epoch {len(history)} ({run['reason']}). "
        f"The best weights from epoch {run['best_epoch']} were saved in `models/cancel_mlp.pt` "
        f"({WEIGHTS.stat().st_size:,} bytes). A fresh network reproduced the validation logits "
        f"with maximum absolute error {run['difference']:.3e}, within 1e-6.", "",
        "## Operating thresholds", "",
        "Each model minimizes (120 × FN + 15 × FP) × 1,000 / N across 91 thresholds "
        "from 0.05 to 0.95 in steps of 0.01. Ties favour lower thresholds. The classifier "
        "keeps its saved out-of-fold threshold. The network uses the best checkpoint's "
        f"validation scores, with minimum validation cost INR {run['val_cost']:,.2f} per 1,000. "
        "Sharing validation data for stopping and threshold selection may make that cost optimistic. "
        "Both thresholds were fixed before test evaluation.", "",
        "## Held-out comparison", "",
        "| Model | Threshold | PR-AUC | Recall | Precision | FN | FP | INR per 1,000 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    print(f"Same {n_test:,} test orders")
    print(lines[-2])
    for r in rows:
        line = (f"| {r['name']} | {r['threshold']:.2f} | {r['ap']:.6f} | {r['recall']:.6f} "
                f"| {r['precision']:.6f} | {r['fn']:,} | {r['fp']:,} | {r['cost']:,.2f} |")
        print(line)
        lines.append(line)
    advice = recommendation(rows)
    assert len(advice.split()) <= 150
    lines.extend(["", "## Serving recommendation", "", advice])
    path = Path("reports/partB_neural_challenger.md")
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(advice)
    print(f"Neural challenger checks passed. Report written to {path.as_posix()}")
