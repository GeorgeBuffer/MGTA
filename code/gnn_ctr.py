import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv, GCNConv


class MultiLayerPerceptron(nn.Module):
    def __init__(self, input_dim, output_dim):
        super(MultiLayerPerceptron, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, input_dim // 2),
            nn.ReLU(),
            nn.Linear(input_dim // 2, output_dim)
        )
        self._init_weight()

    def forward(self, x):
        return self.mlp(x)

    def _init_weight(self):
        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)


class GNN_CTR(nn.Module):

    def __init__(
            self,
            num_users: int,
            num_items: int,
            in_dim: int = 32,
            hidden_dim: int = 64,
            out_dim: int = 64,
            num_layers: int = 2,
            heads: int = 4,
            dropout: float = 0.2,
            concat: bool = True,
            use_batch_norm: bool = False,
            predictor: str = "mlp",  # "dot" or "mlp"
    ):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.num_nodes = num_users + num_items
        self.dropout = dropout
        self.concat = concat
        self.heads = heads
        self.num_layers = num_layers
        self.predictor = predictor
        self.use_batch_norm = use_batch_norm

        # embedding
        self.node_emb = nn.Embedding(self.num_nodes, in_dim)
        nn.init.xavier_uniform_(self.node_emb.weight)

        # GNN
        self.gnn_encoders = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        in_channels = in_dim

        out_channels = hidden_dim
        for layer in range(self.num_layers):
            self.gnn_encoders.append(GCNConv(in_channels=in_channels, out_channels=out_channels))

            if self.use_batch_norm:
                self.batch_norms.append(nn.BatchNorm1d(out_channels))
            is_last = (layer == self.num_layers - 1)
            in_channels = out_channels
            if is_last:
                out_channels = out_dim
            else:
                out_channels = hidden_dim

        # for layer in range(self.num_layers):
        #     is_last = (layer == self.num_layers - 1)
        #
        #     if is_last:
        #         layer_heads = 1
        #         out_channels = out_dim
        #         concat = False
        #     else:
        #         layer_heads = self.heads
        #         out_channels = hidden_dim
        #         concat = True
        #
        #     # GATConv(in_channels, out_channels, heads, concat, dropout)
        #     self.gnn_encoders.append(GATConv(in_channels=in_channels, out_channels=out_channels,
        #                                    heads=layer_heads, concat=concat, dropout=self.dropout))
        #
        #     out_dim_layer = out_channels * layer_heads if concat else out_channels
        #
        #     # BatchNorm per-layer
        #     if self.use_batch_norm:
        #         self.batch_norms.append(nn.BatchNorm1d(out_dim_layer))
        #
        #     # update in_channels for next layer
        #     in_channels = out_dim_layer

        # CTR
        if predictor == "mlp":
            self.fc = MultiLayerPerceptron(out_dim * 2, 1)
        else:
            self.fc = None

    def compute_emb(self, edge_index):
        x = self.node_emb.weight  # (num_nodes, in_dim)

        for idx, conv in enumerate(self.gnn_encoders):
            x = conv(x, edge_index)

            if self.use_batch_norm:
                x = self.batch_norms[idx](x)

            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return x

    def forward(self,
                edge_index: torch.LongTensor,
                edge_label_index: torch.LongTensor):

        x = self.compute_emb(edge_index)

        user_emb = x[edge_label_index[0]]
        item_emb = x[edge_label_index[1]]
        if self.predictor == "mlp":
            logits = self.fc(torch.cat([user_emb, item_emb], dim=1))
        else:
            logits = (user_emb * item_emb).sum(dim=-1)
        return logits.squeeze()
