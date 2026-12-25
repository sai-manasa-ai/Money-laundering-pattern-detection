from pathlib import Path
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, average_precision_score,
    classification_report, confusion_matrix
)

from temporal_gnn import TemporalGNN


# ---------------- Configuration ----------------
BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "processed" / "elliptic_temporal_graph.pt"
MODEL_PATH = BASE / "models" / "temporal_gnn.pth"
RESULTS_DIR = BASE / "models" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
TRAIN_END = 34
VAL_END = 41
EPOCHS = 30
PATIENCE = 6
HIDDEN_DIM = 128
LR = 0.001
WEIGHT_DECAY = 5e-4

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# ---------------- Load data ----------------
data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
times = data.time_step.long()
labels = data.y.long()

# Append normalized time as an additional feature
time_feature = (times.float() / times.max()).unsqueeze(1)
x = torch.cat([data.x.float(), time_feature], dim=1)

# Chronological masks; only known labels are scored/trained
train_mask = (times <= TRAIN_END) & (labels >= 0)
val_mask = (times > TRAIN_END) & (times <= VAL_END) & (labels >= 0)
test_mask = (times > VAL_END) & (labels >= 0)

if train_mask.sum() == 0 or val_mask.sum() == 0 or test_mask.sum() == 0:
    raise RuntimeError("A chronological split has no labelled transactions.")

# Only use edges whose two endpoints are available by each cutoff
src, dst = data.edge_index
train_edge_mask = (times[src] <= TRAIN_END) & (times[dst] <= TRAIN_END)
val_edge_mask = (times[src] <= VAL_END) & (times[dst] <= VAL_END)
test_edge_mask = (times[src] <= times.max()) & (times[dst] <= times.max())

train_edges = data.edge_index[:, train_edge_mask].to(device)
val_edges = data.edge_index[:, val_edge_mask].to(device)
test_edges = data.edge_index[:, test_edge_mask].to(device)

x = x.to(device)
labels = labels.to(device)
train_mask = train_mask.to(device)
val_mask = val_mask.to(device)
test_mask = test_mask.to(device)

print("Transactions:", data.num_nodes)
print("Input features including time:", x.shape[1])
print("Training labelled nodes:", int(train_mask.sum()))
print("Validation labelled nodes:", int(val_mask.sum()))
print("Test labelled nodes:", int(test_mask.sum()))
print("Edges by cutoff:", train_edges.shape[1], val_edges.shape[1],
      test_edges.shape[1])

# Balance the classes using the training period only
train_labels = labels[train_mask]
counts = torch.bincount(train_labels, minlength=2).float()
if torch.any(counts == 0):
    raise RuntimeError(
        f"Training period must contain both classes; counts={counts.tolist()}"
    )
class_weights = counts.sum() / (2 * counts)
class_weights = class_weights.to(device)

model = TemporalGNN(
    input_dim=x.shape[1],
    hidden_dim=HIDDEN_DIM
).to(device)

optimizer = torch.optim.Adam(
    model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
)

def evaluate(mask, edges):
    model.eval()
    with torch.no_grad():
        logits = model(x, edges)
        probs = torch.softmax(logits[mask], dim=1)[:, 1]
        pred = (probs >= 0.5).long()
        truth = labels[mask]
        truth_np = truth.cpu().numpy()
        pred_np = pred.cpu().numpy()
        probs_np = probs.cpu().numpy()

        result = {
            "accuracy": accuracy_score(truth_np, pred_np),
            "precision": precision_score(
                truth_np, pred_np, zero_division=0
            ),
            "recall": recall_score(
                truth_np, pred_np, zero_division=0
            ),
            "f1": f1_score(truth_np, pred_np, zero_division=0),
            "roc_auc": (
                roc_auc_score(truth_np, probs_np)
                if len(np.unique(truth_np)) == 2 else float("nan")
            ),
            "pr_auc": (
                average_precision_score(truth_np, probs_np)
                if len(np.unique(truth_np)) == 2 else float("nan")
            ),
            "truth": truth_np,
            "pred": pred_np,
        }
    return result


# ---------------- Training ----------------
best_val_f1 = -1.0
best_state = None
epochs_without_improvement = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()

    logits = model(x, train_edges)
    loss = F.cross_entropy(
        logits[train_mask],
        labels[train_mask],
        weight=class_weights
    )
    loss.backward()
    optimizer.step()

    val_result = evaluate(val_mask, val_edges)
    print(
        f"Epoch {epoch:02d}/{EPOCHS} | "
        f"loss={loss.item():.4f} | "
        f"val F1={val_result['f1']:.4f} | "
        f"val PR-AUC={val_result['pr_auc']:.4f}"
    )

    if val_result["f1"] > best_val_f1:
        best_val_f1 = val_result["f1"]
        best_state = copy.deepcopy(model.state_dict())
        epochs_without_improvement = 0
    else:
        epochs_without_improvement += 1

    if epochs_without_improvement >= PATIENCE:
        print("Early stopping.")
        break

if best_state is None:
    raise RuntimeError("Training did not produce a saved model.")

model.load_state_dict(best_state)
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "input_dim": x.shape[1],
        "hidden_dim": HIDDEN_DIM,
        "train_end": TRAIN_END,
        "val_end": VAL_END,
        "seed": SEED,
    },
    MODEL_PATH
)
print("\nSaved Temporal GNN to:", MODEL_PATH)

# ---------------- Final test evaluation ----------------
test_result = evaluate(test_mask, test_edges)

print("\nChronological test results (time steps 42–49)")
for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
    print(f"{metric}: {test_result[metric]:.4f}")

print("\nClassification report:")
print(classification_report(
    test_result["truth"],
    test_result["pred"],
    labels=[0, 1],
    target_names=["licit", "illicit"],
    zero_division=0
))

cm = confusion_matrix(test_result["truth"], test_result["pred"], labels=[0, 1])
print("Confusion matrix (rows=true, columns=predicted):")
print(cm)

metrics_path = RESULTS_DIR / "temporal_gnn_metrics.txt"
with open(metrics_path, "w", encoding="utf-8") as f:
    f.write("Temporal GNN — chronological evaluation\n")
    f.write("Train time steps: 1–34\nValidation time steps: 35–41\n")
    f.write("Test time steps: 42–49\n\n")
    for metric in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"):
        f.write(f"{metric}: {test_result[metric]:.6f}\n")
    f.write("\nClassification report:\n")
    f.write(classification_report(
        test_result["truth"],
        test_result["pred"],
        labels=[0, 1],
        target_names=["licit", "illicit"],
        zero_division=0
    ))
    f.write("\nConfusion matrix:\n")
    f.write(str(cm))

print("\nMetrics saved to:", metrics_path)
