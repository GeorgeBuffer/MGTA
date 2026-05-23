import torch
from sklearn.cluster import KMeans
from torch import nn
import torch.nn.functional as F

from RQVAE import RQVAE
from evaluate import evaluate_gnn
from utils import get_logger

logger = get_logger(__name__)


def codebook_loss(x, x_recon, prob, binary, lambda_sparse):
    loss_recon = F.mse_loss(x, x_recon)
    t = prob - binary.detach()
    # l2_reg = torch.square(t).mean()
    l1_reg = torch.abs(t).mean()
    loss = loss_recon + lambda_sparse * l1_reg
    return loss


def update_prompts(node_prompts, indices):
    for node in range(len(node_prompts)):
        # labels = ' '.join(f'[{c}_{x}]' for c, x in enumerate(indices[node].tolist()))
        # node_prompts[node] = f"{labels} {node_prompts[node]}"

        labels = ''
        for layer in range(len(indices)):
            labels += ' '.join(f'[{layer}_{i}_{d}]' for i, d in enumerate(indices[layer][node].tolist())) + ' '
        node_prompts[node] = f"{labels} {node_prompts[node]}"
    return node_prompts

def load_gnn(cfg, tokenizer, dataloader):
    init_tokenizer_len = len(tokenizer)
    logger.info(f"Original vocab size: {init_tokenizer_len}")

    model = torch.load(cfg['gnn_path'], weights_only=False)
    edge_index = dataloader.edge_index
    loss_func = nn.BCELoss()
    if cfg['cuda']:
        model = model.cuda()
        edge_index = edge_index.cuda()

    model.eval()

    train_auc, train_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.train_data, loss_func,
                                                  'Train')
    valid_auc, valid_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.valid_data, loss_func,
                                                  'Valid')
    test_auc, test_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.test_data, loss_func,
                                               'Test')

    # node_emb = model.get_embedding(edge_index)
    # tokenizer, indices = RQ_VAE(cfg, node_emb, tokenizer)

    indices = model.get_indices(edge_index)
    logger.info(f"codebook usage：{model.get_codebook_usage(indices)}")
    new_tokens = []
    for layer in range(len(indices)):
        for i in range(indices[layer].shape[1]):
            new_tokens += [f'[{layer}_{i}_{d}]' for d in range(64)]
    tokenizer.add_special_tokens({'additional_special_tokens': new_tokens})
    dataloader.node_prompts = update_prompts(dataloader.node_prompts, indices)
    logger.info(f"Updated vocab size: {len(tokenizer)}")
    return tokenizer, dataloader

def load_gnn_emb(cfg, tokenizer, dataloader):
    init_tokenizer_len = len(tokenizer)
    logger.info(f"Original vocab size: {init_tokenizer_len}")

    model = torch.load(cfg['gnn_path'], weights_only=False)
    edge_index = dataloader.edge_index
    loss_func = nn.BCELoss()
    if cfg['cuda']:
        model = model.cuda()
        edge_index = edge_index.cuda()

    train_auc, train_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.train_data, loss_func,
                                                  'Train')
    valid_auc, valid_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.valid_data, loss_func,
                                                  'Valid')
    test_auc, test_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.test_data, loss_func,
                                               'Test')

    node_emb = model.get_embedding(edge_index)
    return node_emb

def RQ_VAE(cfg, data, tokenizer):
    data = data.detach().clone()
    n_cluster = 64
    n_cluster_per_node = 3

    codebook_model = RQVAE(in_dim=data.shape[1],
                           num_emb_list=[n_cluster] * n_cluster_per_node,
                           e_dim=64,
                           layers=[64, 32],
                           dropout_prob=0.0,
                           bn=False,
                           loss_type="mse",
                           quant_loss_weight=1.0,
                           beta=0.3,
                           kmeans_init=False,
                           kmeans_iters=100,
                           sk_epsilons=[0.01, 0.01, 0.01],
                           sk_iters=100, )
    if cfg['cuda']:
        codebook_model = codebook_model.cuda()
    optimizer = torch.optim.Adam(codebook_model.parameters(), lr=cfg['codebook_lr'])
    batch_size = cfg['codebook_batch_size']

    for epoch in range(1, cfg['codebook_epochs'] + 1):
        start = 0
        batch_idx = 0
        codebook_model.train()
        while start < len(data):
            end = min(len(data), start + batch_size)
            optimizer.zero_grad()
            x = data[start:end]
            recon, rq_loss, indices = codebook_model(x)
            loss, loss_recon = codebook_model.compute_loss(recon, rq_loss, x)
            loss.backward()
            optimizer.step()
            batch_idx += 1
            start += batch_size

        codebook_model.eval()
        with torch.no_grad():
            Recon, RQ_Loss, Indices = codebook_model(data)
            Loss, Recon_Loss = codebook_model.compute_loss(Recon, RQ_Loss, data)
        logger.info(f"Epoch {epoch}, Loss: {Loss:.4f}, Recon Loss: {Recon_Loss:.4f}")
        logger.info(f"codebook usage：{codebook_model.get_codebook_usage(Indices.T)}")

        torch.save(codebook_model, cfg['codebook_out_model'])

    codebook_model.eval()
    with torch.no_grad():
        Recon, RQ_Loss, Indices = codebook_model(data)
        Loss, Recon_Loss = codebook_model.compute_loss(Recon, RQ_Loss, data)

    logger.info(f"Loss: {Loss:.4f}    Recon Loss: {Recon_Loss:.4f}")
    logger.info(f"codebook usage：{codebook_model.get_codebook_usage(Indices.T)}")

    new_tokens = []
    for c in range(n_cluster_per_node):
        new_tokens += [f'[{c}_{i}]' for i in range(n_cluster)]
    tokenizer.add_special_tokens({'additional_special_tokens': new_tokens})

    logger.info(f"shape: {Indices.shape}")

    return tokenizer, Indices


def K_means(cfg, data, tokenizer, n_clusters=64):
    # [node_size, emb_dim]
    data_np = data.detach().cpu().numpy()

    kmeans = KMeans(n_clusters=n_clusters, init="random", n_init=10, random_state=42)
    kmeans.fit(data_np)
    res = kmeans.predict(data_np)
    IE_labels = {}
    for i in range(len(res)):
        IE_labels[i] = [res[i]]
    new_tokens = [f'IE_{i}' for i in range(n_clusters)]
    # tokenizer.add_tokens(new_tokens)
    """extend special_token"""
    tokenizer.add_special_tokens({'additional_special_tokens': new_tokens})

    return tokenizer, IE_labels
