
from pathlib import Path
import copy
import random

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score,
    classification_report, confusion_matrix,
)
from mf_mag_net import MF_MAGNet

BASE = Path(__file__).resolve().parent.parent
DATA_PATH = BASE / "data" / "processed" / "elliptic_temporal_graph.pt"
MODEL_PATH = BASE / "models" / "mf_mag_net_causal.pth"
RESULTS_DIR = BASE / "models" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
METRICS_PATH = RESULTS_DIR / "mf_mag_net_causal_metrics.txt"

SEED = 42
TRAIN_END = 34
VAL_END = 41
EPOCHS = 30
PATIENCE = 6
HIDDEN_DIM = 64
LEARNING_RATE = 0.001
WEIGHT_DECAY = 5e-4
THRESHOLD = 0.5

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)

# --------------------------------------------------
# Load data
# --------------------------------------------------
data = torch.load(DATA_PATH, map_location="cpu", weights_only=False)
x = data.x.float()
labels = data.y.long()
times = data.time_step.long()
edge_index_cpu = data.edge_index.long()

num_nodes = x.size(0)
src_cpu, dst_cpu = edge_index_cpu
max_step = int(times.max())

train_mask_cpu = (times <= TRAIN_END) & (labels >= 0)
val_mask_cpu = (
    (times > TRAIN_END) & (times <= VAL_END) & (labels >= 0)
)
test_mask_cpu = (times > VAL_END) & (labels >= 0)

if not train_mask_cpu.any() or not val_mask_cpu.any() or not test_mask_cpu.any():
    raise RuntimeError("A chronological split contains no labelled nodes.")

print("Transactions:", num_nodes)
print("Edges:", edge_index_cpu.size(1))
print("Time steps:", int(times.min()), "to", max_step)
print("Training labels:", int(train_mask_cpu.sum()))
print("Validation labels:", int(val_mask_cpu.sum()))
print("Test labels:", int(test_mask_cpu.sum()))

# --------------------------------------------------
# Recompute raw time-aware structural features.
# Each node's features use only edges available by
# that node's own time step.
# --------------------------------------------------
motif_raw = torch.zeros((num_nodes, 4), dtype=torch.float32)

for step in range(1, max_step + 1):
    edge_mask = (
        (times[src_cpu] <= step) &
        (times[dst_cpu] <= step)
    )
    s = src_cpu[edge_mask]
    d = dst_cpu[edge_mask]

    indeg = torch.bincount(d, minlength=num_nodes).float()
    outdeg = torch.bincount(s, minlength=num_nodes).float()

    incoming_2hop = torch.zeros(num_nodes)
    outgoing_2hop = torch.zeros(num_nodes)
    incoming_2hop.index_add_(0, d, indeg[s])
    outgoing_2hop.index_add_(0, s, outdeg[d])

    node_mask = times == step
    motif_raw[node_mask] = torch.stack([
        torch.log1p(indeg[node_mask]),
        torch.log1p(outdeg[node_mask]),
        torch.log1p(incoming_2hop[node_mask]),
        torch.log1p(outgoing_2hop[node_mask]),
    ], dim=1)

    print(f"Structural features: time {step}/{max_step}")

# Fit normalization on training-period labelled nodes only.
motif_mean = motif_raw[train_mask_cpu].mean(dim=0, keepdim=True)
motif_std = motif_raw[train_mask_cpu].std(
    dim=0, unbiased=False, keepdim=True
).clamp_min(1e-6)
motif_features = (motif_raw - motif_mean) / motif_std

time_feature = (times.float() / max_step).unsqueeze(1)

# Move feature/label tensors to device.
x = x.to(device)
labels = labels.to(device)
times = times.to(device)
time_feature = time_feature.to(device)
motif_features = motif_features.to(device)

train_mask = train_mask_cpu.to(device)

def edges_at(cutoff):
    # Edges are selected on CPU using the original timestamps.
    mask = (
        (times.cpu()[src_cpu] <= cutoff) &
        (times.cpu()[dst_cpu] <= cutoff)
    )
    return edge_index_cpu[:, mask].to(device)

train_edges = edges_at(TRAIN_END)
print("Training graph edges:", train_edges.size(1))

# --------------------------------------------------
# Model and training setup
# --------------------------------------------------
model = MF_MAGNet(
    input_dim=x.size(1),
    motif_dim=motif_features.size(1),
    hidden_dim=HIDDEN_DIM,
    num_classes=2,
).to(device)

train_labels = labels[train_mask]
counts = torch.bincount(train_labels, minlength=2).float()
if torch.any(counts == 0):
    raise RuntimeError(f"Both classes must occur in training: {counts.tolist()}")

class_weights = (counts.sum() / (2 * counts)).to(device)
optimizer = torch.optim.Adam(
    model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
)

def predict_at(step):
    model.eval()
    edges = edges_at(step)
    with torch.no_grad():
        logits = model(x, edges, time_feature, motif_features)
    return logits

def collect_predictions(start_step, end_step):
    truths, probabilities = [], []

    for step in range(start_step, end_step + 1):
        mask = (times == step) & (labels >= 0)
        if not mask.any():
            continue

        logits = predict_at(step)[mask]
        probs = torch.softmax(logits, dim=1)[:, 1]

        truths.extend(labels[mask].cpu().tolist())
        probabilities.extend(probs.cpu().tolist())

    return np.asarray(truths), np.asarray(probabilities)

def calculate_metrics(y_true, y_prob):
    y_pred = (y_prob >= THRESHOLD).astype(int)
    result = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "pr_auc": average_precision_score(y_true, y_prob),
    }
    result["roc_auc"] = (
        roc_auc_score(y_true, y_prob)
        if len(np.unique(y_true)) == 2 else float("nan")
    )
    return result, y_pred

# --------------------------------------------------
# Train; validate each time step with its own graph.
# The training graph uses the full training-period
# snapshot (steps <= 34).
# --------------------------------------------------
best_val_f1 = -1.0
best_state = None
wait = 0

for epoch in range(1, EPOCHS + 1):
    model.train()
    optimizer.zero_grad()

    logits = model(x, train_edges, time_feature, motif_features)
    loss = F.cross_entropy(
        logits[train_mask], labels[train_mask], weight=class_weights
    )
    loss.backward()
    optimizer.step()

    val_true, val_prob = collect_predictions(TRAIN_END + 1, VAL_END)
    if len(val_true) == 0 or len(np.unique(val_true)) < 2:
        raise RuntimeError("Validation requires labelled examples from both classes.")

    val_metrics, _ = calculate_metrics(val_true, val_prob)

    print(
        f"Epoch {epoch:02d}/{EPOCHS} | loss={loss.item():.4f} | "
        f"val F1={val_metrics['f1']:.4f} | "
        f"val PR-AUC={val_metrics['pr_auc']:.4f}"
    )

    if val_metrics["f1"] > best_val_f1:
        best_val_f1 = val_metrics["f1"]
        best_state = copy.deepcopy(model.state_dict())
        wait = 0
    else:
        wait += 1

    if wait >= PATIENCE:
        print("Early stopping.")
        break

if best_state is None:
    raise RuntimeError("No best model state was saved.")

model.load_state_dict(best_state)

torch.save({
    "model_state_dict": model.state_dict(),
    "input_dim": x.size(1),
    "motif_dim": motif_features.size(1),
    "hidden_dim": HIDDEN_DIM,
    "train_end": TRAIN_END,
    "val_end": VAL_END,
    "seed": SEED,
    "threshold": THRESHOLD,
    "motif_mean": motif_mean,
    "motif_std": motif_std,
}, MODEL_PATH)

print("Saved corrected model:", MODEL_PATH)

# --------------------------------------------------
# Final chronological test: each step uses its own
# graph snapshot; no test labels are used for tuning.
# --------------------------------------------------
test_true, test_prob = collect_predictions(VAL_END + 1, max_step)

if len(test_true) == 0 or len(np.unique(test_true)) < 2:
    raise RuntimeError("Test requires labelled examples from both classes.")

test_metrics, test_pred = calculate_metrics(test_true, test_prob)

print("\nMF-MAGNet time-aware test results (steps 42-49)")
for name, value in test_metrics.items():
    print(f"{name}: {value:.4f}")

report = classification_report(
    test_true, test_pred, labels=[0, 1],
    target_names=["licit", "illicit"], zero_division=0
)
cm = confusion_matrix(test_true, test_pred, labels=[0, 1])

print("\nClassification report:\n", report)
print("Confusion matrix (rows=true, columns=predicted):\n", cm)

with open(METRICS_PATH, "w", encoding="utf-8") as f:
    f.write("MF-MAGNet time-aware evaluation\n")
    f.write("Training steps: 1-34\nValidation steps: 35-41\nTest steps: 42-49\n")
    f.write("Motif features: log degree and two-hop path-count proxies.\n")
    f.write("Motif normalization fitted on training-period labelled nodes only.\n")
    f.write("Training uses a graph snapshot through step 34; validation/test use per-step snapshots.\n\n")
    for name, value in test_metrics.items():
        f.write(f"{name}: {value:.6f}\n")
    f.write("\nClassification report:\n" + report)
    f.write("\nConfusion matrix:\n" + str(cm) + "\n")

print("Saved metrics:", METRICS_PATH)
