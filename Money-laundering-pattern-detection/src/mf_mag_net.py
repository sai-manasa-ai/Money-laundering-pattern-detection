import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class MF_MAGNet(nn.Module):
    """
    MF-MAGNet:
    Money-Flow Encoder + Temporal Encoder + Motif Encoder
    followed by attention, gated fusion, and classification.
    """

    def __init__(self, input_dim=165, motif_dim=4, hidden_dim=64,
                 num_classes=2, dropout=0.3):
        super().__init__()

        # 1. Money-flow / graph-neighborhood encoder
        self.flow_conv1 = SAGEConv(input_dim, hidden_dim)
        self.flow_conv2 = SAGEConv(hidden_dim, hidden_dim)

        # 2. Temporal encoder: transaction features + time step
        self.temporal_encoder = nn.Sequential(
            nn.Linear(input_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # 3. Local structural / motif-feature encoder
        self.motif_encoder = nn.Sequential(
            nn.Linear(motif_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        # Attention over the three encoder representations
        self.attention = nn.Sequential(
            nn.Linear(hidden_dim, 1)
        )

        # Gated fusion of the three representations
        self.gate = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim * 3),
            nn.Sigmoid()
        )
        self.fusion = nn.Sequential(
            nn.Linear(hidden_dim * 3, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.dropout = dropout

    def forward(self, x, edge_index, time_feature, motif_features):
        flow = F.relu(self.flow_conv1(x, edge_index))
        flow = F.dropout(flow, p=self.dropout, training=self.training)
        flow = F.relu(self.flow_conv2(flow, edge_index))

        temporal_input = torch.cat([x, time_feature], dim=1)
        temporal = self.temporal_encoder(temporal_input)

        motif = self.motif_encoder(motif_features)

        # One attention score per encoder, normalized per transaction
        representations = torch.stack(
            [flow, temporal, motif], dim=1
        )  # [nodes, 3, hidden_dim]

        scores = self.attention(representations).squeeze(-1)
        weights = torch.softmax(scores, dim=1)
        attended = representations * weights.unsqueeze(-1)

        combined = torch.cat(
            [attended[:, 0], attended[:, 1], attended[:, 2]], dim=1
        )

        gates = self.gate(combined)
        fused = self.fusion(combined * gates)

        return self.classifier(fused)
