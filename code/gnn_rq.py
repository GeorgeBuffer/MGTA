import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import Tensor
from torch_geometric.nn import GATConv, GCNConv
from torch_geometric.utils import negative_sampling, dropout_edge

EPS = 1e-15


def kmeans(
        samples,
        num_clusters,
        num_iters=10,
):
    B, dim, dtype, device = samples.shape[0], samples.shape[-1], samples.dtype, samples.device
    x = samples.cpu().detach().numpy()

    cluster = KMeans(n_clusters=num_clusters, max_iter=num_iters).fit(x)

    centers = cluster.cluster_centers_
    tensor_centers = torch.from_numpy(centers).to(device)

    return tensor_centers


@torch.no_grad()
def sinkhorn_algorithm(distances, epsilon, sinkhorn_iterations):
    Q = torch.exp(- distances / epsilon)

    B = Q.shape[0]  # number of samples to assign
    K = Q.shape[1]  # how many centroids per block (usually set to 256)

    # make the matrix sums to 1
    sum_Q = Q.sum(-1, keepdim=True).sum(-2, keepdim=True)
    Q /= sum_Q
    # print(Q.sum())
    for it in range(sinkhorn_iterations):
        # normalize each column: total weight per sample must be 1/B
        Q /= torch.sum(Q, dim=1, keepdim=True)
        Q /= B

        # normalize each row: total weight per prototype must be 1/K
        Q /= torch.sum(Q, dim=0, keepdim=True)
        Q /= K

    Q *= B  # the colomns must sum to 1 so that Q is an assignment
    return Q


def orthogonal_loss(codebook: torch.Tensor):
    """
    codebook: Tensor of shape [N, D]
    """
    C = F.normalize(codebook, dim=-1)  # [N, D]

    gram = C @ C.t()  # [N, N]

    I = torch.eye(gram.size(0), device=gram.device, dtype=gram.dtype)

    loss = ((gram - I) ** 2).mean()

    return loss


def info_nce_inbatch(anchors, targets, tau: float = 0.2):
    """
    In-batch InfoNCE: anchors[b,d] vs targets[b,d]
    label = arange(b)；logits = (a @ t^T) / tau
    """
    a = F.normalize(anchors, dim=-1)
    t = F.normalize(targets, dim=-1)
    logits = (a @ t.t()) / tau  # [B,B]
    labels = torch.arange(a.size(0), device=a.device)
    loss1 = F.cross_entropy(logits, labels)
    loss2 = F.cross_entropy(logits.t(), labels)
    return (loss1 + loss2) / 2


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


class TopoDecoder(torch.nn.Module):

    def __init__(self, embedding_dim, output_dim=None):
        super().__init__()
        if output_dim is not None:
            self.proj_z = True
            self.lin = nn.Linear(embedding_dim, output_dim)

    def forward(self, z: Tensor, edge_index: Tensor, sigmoid: bool = True) -> Tensor:
        z = self.lin(z) if self.proj_z else z
        value = (z[edge_index[0]] * z[edge_index[1]]).sum(dim=1)
        return torch.sigmoid(value) if sigmoid else value

    def forward_all(self, z: Tensor, sigmoid: bool = True) -> Tensor:
        z = self.lin(z) if self.proj_z else z
        adj = torch.matmul(z, z.t())
        return torch.sigmoid(adj) if sigmoid else adj


class VectorQuantizer(nn.Module):

    def __init__(self,
                 num_codebook: int,
                 embedding_dim: int,
                 commitment_beta: float = 0.25,
                 ortho_beta: float = 0.25,
                 kmeans_init: bool = True,
                 kmeans_iters: int = 10,
                 sk_epsilon: float = 0.003,
                 sk_iters: int = 100):
        super().__init__()
        self.num_codebook = num_codebook
        self.embedding_dim = embedding_dim
        self.commitment_beta = commitment_beta
        self.ortho_beta = ortho_beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_epsilon = sk_epsilon
        self.sk_iters = sk_iters

        self.embedding = nn.Embedding(self.num_codebook, self.embedding_dim)
        if not kmeans_init:
            self.initted = True
            self.embedding.weight.data.uniform_(-1.0 / self.num_codebook, 1.0 / self.num_codebook)
        else:
            self.initted = False
            self.embedding.weight.data.zero_()

    def get_codebook(self):
        return self.embedding.weight

    def init_emb(self, data):

        centers = kmeans(
            data,
            self.num_codebook,
            self.kmeans_iters,
        )

        self.embedding.weight.data.copy_(centers)
        self.initted = True

    @staticmethod
    def center_distance_for_constraint(distances):
        # distances: B, K
        max_distance = distances.max()
        min_distance = distances.min()

        middle = (max_distance + min_distance) / 2
        amplitude = max_distance - middle + 1e-5
        assert amplitude > 0
        centered_distances = (distances - middle) / amplitude
        return centered_distances

    def forward(self, x, use_sk=True):
        # Flatten input
        latent = x.view(-1, self.embedding_dim)

        if not self.initted and self.training:
            self.init_emb(latent)

        # Calculate the L2 Norm between latent and Embedded weights
        d = torch.sum(latent ** 2, dim=1, keepdim=True) + \
            torch.sum(self.embedding.weight ** 2, dim=1, keepdim=True).t() - \
            2 * torch.matmul(latent, self.embedding.weight.t())
        if not use_sk or self.sk_epsilon <= 0:
            indices = torch.argmin(d, dim=-1)
        else:
            d = self.center_distance_for_constraint(d)
            d = d.double()
            Q = sinkhorn_algorithm(d, self.sk_epsilon, self.sk_iters)

            if torch.isnan(Q).any() or torch.isinf(Q).any():
                print(f"Sinkhorn Algorithm returns nan/inf values.")
            indices = torch.argmax(Q, dim=-1)

        # indices = torch.argmin(d, dim=-1)

        x_q = self.embedding(indices).view(x.shape)

        # compute loss for embedding
        commitment_loss = F.mse_loss(x_q.detach(), x)
        codebook_loss = F.mse_loss(x_q, x.detach())
        ortho_loss = orthogonal_loss(self.embedding.weight)
        loss = codebook_loss + self.commitment_beta * commitment_loss + self.ortho_beta * ortho_loss

        # preserve gradients
        x_q = x + (x_q - x).detach()

        indices = indices.view(x.shape[:-1])

        return x_q, loss, indices


class ResidualVectorQuantizer(nn.Module):

    def __init__(self, num_codebook, embedding_dim, num_residual, commitment_beta=0.25,
                 kmeans_init=True, kmeans_iters=100, sk_iters=100, ):
        super().__init__()
        self.commitment_beta = commitment_beta
        self.kmeans_init = kmeans_init
        self.kmeans_iters = kmeans_iters
        self.sk_iters = sk_iters
        self.vq_layers = nn.ModuleList([VectorQuantizer(num_codebook, embedding_dim,
                                                        commitment_beta=self.commitment_beta,
                                                        kmeans_init=self.kmeans_init,
                                                        kmeans_iters=self.kmeans_iters) for _ in range(num_residual)])

    def get_codebook(self):
        all_codebook = []
        for quantizer in self.vq_layers:
            codebook = quantizer.get_codebook()
            all_codebook.append(codebook)
        return torch.stack(all_codebook)

    def forward(self, x, use_sk=True):
        all_losses = []
        all_indices = []

        x_q = 0
        residual = x
        for quantizer in self.vq_layers:
            x_res, loss, indices = quantizer(residual, use_sk=use_sk)
            residual = residual - x_res
            x_q = x_q + x_res

            all_losses.append(loss)
            all_indices.append(indices)

        mean_losses = torch.stack(all_losses).mean()
        all_indices = torch.stack(all_indices, dim=-1)

        return x_q, mean_losses, all_indices


class RQGNN(nn.Module):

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
            predictor: str = "mlp",

            num_codebook: int = 64,
            num_residual_per_layer: int = 3,
            beta: float = 0.25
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
        self.num_codebook = num_codebook
        self.beta = beta

        self.node_emb = nn.Embedding(self.num_nodes, in_dim)
        # nn.init.xavier_uniform_(self.node_emb.weight)

        self.gnn_encoders = nn.ModuleList()
        self.rqs = nn.ModuleList()
        self.topo_decoders = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        in_channels = in_dim
        out_channels = hidden_dim
        for layer in range(self.num_layers):
            self.gnn_encoders.append(GCNConv(in_channels=in_channels, out_channels=out_channels))
            self.rqs.append(ResidualVectorQuantizer(num_codebook, out_channels, num_residual_per_layer))
            self.topo_decoders.append(TopoDecoder(out_channels, out_channels))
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
        #     self.gnn_encoders.append(GATConv(in_channels=in_channels, out_channels=out_channels,
        #                                    heads=layer_heads, concat=concat, dropout=dropout))
        #
        #     out_dim_layer = out_channels * layer_heads if concat else out_channels
        #
        #     self.rqs.append(ResidualVectorQuantizer(num_codebook, out_dim_layer, num_residual_per_layer))
        #     self.topo_decoders.append(TopoDecoder(out_dim_layer, out_dim_layer))
        #
        #     if self.use_batch_norm:
        #         self.batch_norms.append(nn.BatchNorm1d(out_dim_layer))
        #
        #     in_channels = out_dim_layer

        if predictor == "mlp":
            self.fc = MultiLayerPerceptron(out_dim * 2, 1)

    def get_codebook(self):
        all_codebook = []
        for rq in self.rqs:
            codebook = rq.get_codebook()
            all_codebook.append(codebook)
        return torch.stack(all_codebook)

    def get_codebook_usage(self, indices):
        usage = ''
        for layer, r_indices in enumerate(indices):
            usage += f'\nLayer {layer}: '
            r_indices = r_indices.t()
            for r_codebook in r_indices:
                unique_codes = torch.unique(r_codebook).numel()
                usage += f'{unique_codes} / {self.num_codebook}   '
        return usage

    def get_embedding(self, edge_index):
        x = self.node_emb.weight

        for i in range(self.num_layers):
            x = self.gnn_encoders[i](x, edge_index)

            if self.use_batch_norm:
                x = self.batch_norms[i](x)

            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x

    def get_indices(self, edge_index):
        x = self.node_emb.weight
        all_indices = []
        for i in range(self.num_layers):
            x = self.gnn_encoders[i](x, edge_index)
            _, _, indices = self.rqs[i](x)
            all_indices.append(indices)
        return all_indices

    def forward(self,
                edge_index: torch.LongTensor,
                # neg_edge_index: torch.LongTensor,
                edge_label_index: torch.LongTensor,
                drop_edge_rate: float = 0.5):

        if self.training:
            neg_edge_index = negative_sampling(edge_index)
            drop_edge_index, _ = dropout_edge(edge_index,
                                              p=drop_edge_rate,
                                              force_undirected=False,
                                              training=self.training)
            x_drop = self.get_embedding(drop_edge_index)

        x = self.node_emb.weight

        loss = 0.
        all_indices = []
        for i in range(self.num_layers):
            x = self.gnn_encoders[i](x, edge_index)
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            x_q, rq_loss, indices = self.rqs[i](x)
            all_indices.append(indices)
            if self.training:
                pos_loss = -torch.log(self.topo_decoders[i](x_q, edge_index, sigmoid=True) + EPS).mean()
                neg_loss = -torch.log(1 - self.topo_decoders[i](x_q, neg_edge_index, sigmoid=True) + EPS).mean()
                loss += self.beta * (pos_loss + neg_loss) + rq_loss

            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        user_emb = x[edge_label_index[0]]
        item_emb = x[edge_label_index[1]]

        if self.training:
            user_emb_drop = x_drop[edge_label_index[0]]
            item_emb_drop = x_drop[edge_label_index[1]]
            emb = torch.cat([user_emb, item_emb], dim=0)
            drop_emb = torch.cat([user_emb_drop, item_emb_drop], dim=0)
            loss += 0.1 * info_nce_inbatch(drop_emb, emb)

        if self.predictor == "mlp":
            logits = self.fc(torch.cat([user_emb, item_emb], dim=-1))
        else:
            logits = (user_emb * item_emb).sum(dim=-1)

        logits = torch.sigmoid(logits).squeeze()

        return logits, loss, all_indices


class RQGNN_NOREC(nn.Module):

    def __init__(
            self,
            num_nodes: int,
            in_dim: int = 32,
            hidden_dim: int = 64,
            out_dim: int = 64,
            num_layers: int = 2,
            heads: int = 4,
            dropout: float = 0.2,
            concat: bool = True,
            use_batch_norm: bool = False,
            predictor: str = "mlp",

            num_codebook: int = 64,
            num_residual_per_layer: int = 3,
            beta: float = 0.25
    ):
        super().__init__()

        self.num_nodes = num_nodes
        self.dropout = dropout
        self.concat = concat
        self.heads = heads
        self.num_layers = num_layers
        self.predictor = predictor
        self.use_batch_norm = use_batch_norm
        self.num_codebook = num_codebook
        self.beta = beta

        self.node_emb = nn.Embedding(self.num_nodes, in_dim)
        nn.init.xavier_uniform_(self.node_emb.weight)

        self.gnn_encoders = nn.ModuleList()
        self.rqs = nn.ModuleList()
        self.topo_decoders = nn.ModuleList()
        self.batch_norms = nn.ModuleList() if use_batch_norm else None

        in_channels = in_dim
        out_channels = hidden_dim
        for layer in range(self.num_layers):
            self.gnn_encoders.append(GCNConv(in_channels=in_channels, out_channels=out_channels))
            self.rqs.append(ResidualVectorQuantizer(num_codebook, out_channels, num_residual_per_layer))
            self.topo_decoders.append(TopoDecoder(out_channels, out_channels))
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
        #     self.gnn_encoders.append(GATConv(in_channels=in_channels, out_channels=out_channels,
        #                                    heads=layer_heads, concat=concat, dropout=dropout))
        #
        #     out_dim_layer = out_channels * layer_heads if concat else out_channels
        #
        #     self.rqs.append(ResidualVectorQuantizer(num_codebook, out_dim_layer, num_residual_per_layer))
        #     self.topo_decoders.append(TopoDecoder(out_dim_layer, out_dim_layer))
        #
        #     if self.use_batch_norm:
        #         self.batch_norms.append(nn.BatchNorm1d(out_dim_layer))
        #
        #     in_channels = out_dim_layer

        if predictor == "mlp":
            self.fc = MultiLayerPerceptron(out_dim * 2, 1)

    def get_codebook(self):
        all_codebook = []
        for rq in self.rqs:
            codebook = rq.get_codebook()
            all_codebook.append(codebook)
        return torch.stack(all_codebook)

    def get_codebook_usage(self, indices):
        usage = ''
        for layer, r_indices in enumerate(indices):
            usage += f'\nLayer {layer}: '
            r_indices = r_indices.t()
            for r_codebook in r_indices:
                unique_codes = torch.unique(r_codebook).numel()
                usage += f'{unique_codes} / {self.num_codebook}   '
        return usage

    def get_embedding(self, edge_index):
        x = self.node_emb.weight

        for i in range(self.num_layers):
            x = self.gnn_encoders[i](x, edge_index)

            if self.use_batch_norm:
                x = self.batch_norms[i](x)

            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        return x

    def get_indices(self, edge_index):
        x = self.node_emb.weight
        all_indices = []
        for i in range(self.num_layers):
            x = self.gnn_encoders[i](x, edge_index)
            _, _, indices = self.rqs[i](x)
            all_indices.append(indices)
        return all_indices

    def forward(self,
                edge_index: torch.LongTensor,
                # neg_edge_index: torch.LongTensor,
                nodes: torch.LongTensor,
                drop_edge_rate: float = 0.5):

        if self.training:
            neg_edge_index = negative_sampling(edge_index)
            drop_edge_index, _ = dropout_edge(edge_index,
                                              p=drop_edge_rate,
                                              force_undirected=False,
                                              training=self.training)
            x_drop = self.get_embedding(drop_edge_index)

        x = self.node_emb.weight

        loss = 0.
        all_indices = []
        for i in range(self.num_layers):
            x = self.gnn_encoders[i](x, edge_index)
            if self.use_batch_norm:
                x = self.batch_norms[i](x)
            x_q, rq_loss, indices = self.rqs[i](x)
            all_indices.append(indices)
            if self.training:
                pos_loss = -torch.log(self.topo_decoders[i](x_q, edge_index, sigmoid=True) + EPS).mean()
                neg_loss = -torch.log(1 - self.topo_decoders[i](x_q, neg_edge_index, sigmoid=True) + EPS).mean()
                loss += self.beta * (pos_loss + neg_loss) + rq_loss

            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)



        if self.training:
            node_emb_drop = x_drop[nodes]
            emb = x[nodes]
            loss += info_nce_inbatch(node_emb_drop, emb)

        return loss, all_indices