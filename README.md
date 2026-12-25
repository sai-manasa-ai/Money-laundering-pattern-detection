# Money Laundering Pattern Detection (Temporal GNN & MF-MAGNet)

Chronological graph-based money laundering detection on the **Elliptic Bitcoin Transaction Dataset**, comparing a **Temporal GNN** baseline against a motif-aware **MF-MAGNet** causal pipeline.

## Repository Structure

```text
Money-laundering-pattern-detection/
├── README.md
├── .gitignore
├── src/
│   ├── mf_mag_net.py
│   ├── train_mf_mag_net_causal.py
│   ├── temporal_gnn.py
│   └── train_temporal.py
├── jupyternotebook/
├── models/
│   ├── mf_mag_net_causal.pth
│   ├── temporal_gnn.pth
│   └── results/
│       └── temporal_gnn_metrics.txt
└── results/
    ├── mf_mag_net_causal_metrics.txt
    ├── mf_mag_net_causal_confusion_metrics.png
    └── mf_mag_net_causal_roc_curve.png
