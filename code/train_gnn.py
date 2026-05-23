import torch
from torch import nn
from torch.utils.data import DataLoader

from torch_geometric.loader import NeighborLoader

from tqdm import tqdm

from gnn_rq import RQGNN
from evaluate import evaluate_gnn, evaluate_gnn_only
from gnn_ctr import GNN_CTR
from dataset import GNNDataset
from utils import get_logger

logger = get_logger(__name__)


def sample_batch_subgraph(graph_data, nodes, num_layers):
    loader = NeighborLoader(
        graph_data,
        input_nodes=nodes,
        num_neighbors=[96, 64, 32] * num_layers,
        batch_size=nodes.numel(),
        shuffle=False,
        num_workers=0
    )
    sampled_data = next(iter(loader))
    return sampled_data.n_id[sampled_data.edge_index]

def train_gnn_only(cfg, dataloader):

    logger.info("================== training GNN ====================")
    train_dataset = GNNDataset(dataloader.train_data)
    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True)

    edge_index = dataloader.edge_index

    # model = LightGCN(dataloader.num_nodes, cfg['out_dim'], cfg['n_layers'])

    model = GNN_CTR(dataloader.num_users, dataloader.num_items, cfg['in_dim'], cfg['hidden_dim'], cfg['out_dim'], cfg['n_layers'], cfg['heads'], cfg['dropout'])

    if cfg['cuda']:
        model = model.cuda()
        edge_index = edge_index.cuda()

    # optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])

    loss_func = nn.BCELoss()

    best_auc = 0.
    best_epoch = 0
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            user_ids, item_ids, labels = batch
            labels = labels.float()
            if cfg['cuda']:
                user_ids = user_ids.cuda()
                item_ids = item_ids.cuda()
                labels = labels.cuda()
            optimizer.zero_grad()
            logits = model(edge_index, torch.stack([user_ids, item_ids]))
            logits = torch.sigmoid(logits)
            loss = loss_func(logits, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, foreach=False)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'Log Loss': loss.item()})
        total_loss /= len(train_loader)
        train_info = '【GNN】---Epoch %.2d    train loss: %.4f'
        logger.info(train_info, epoch, total_loss)

        """eval"""
        model.eval()
        train_auc, train_log_loss = evaluate_gnn_only(cfg['cuda'], model, edge_index, dataloader.train_data, loss_func, 'Train')
        valid_auc, valid_log_loss = evaluate_gnn_only(cfg['cuda'], model, edge_index, dataloader.valid_data, loss_func, 'Valid')
        test_auc, test_log_loss = evaluate_gnn_only(cfg['cuda'], model, edge_index, dataloader.test_data, loss_func, 'Test')

        if valid_auc >= best_auc:
            best_auc = valid_auc
            best_epoch = epoch
            torch.save(model, cfg['out_model'])
        logger.info(f"Bset AUC Epoch: {best_epoch}")

def train_gnn_rq(cfg, dataloader):

    logger.info("================== training GNN RQ ====================")
    train_dataset = GNNDataset(dataloader.train_data)
    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True)

    edge_index = dataloader.edge_index.contiguous()

    model = RQGNN(
        dataloader.num_users, dataloader.num_items, in_dim=cfg['in_dim'], hidden_dim=cfg['hidden_dim'],
        out_dim=cfg['out_dim'], heads=cfg['heads'], num_layers=cfg['n_layers'], dropout=cfg['dropout'], num_codebook=64, num_residual_per_layer=2,
    )

    loss_func = nn.BCELoss()

    if cfg['cuda']:
        model = model.cuda()
        edge_index = edge_index.cuda()

    # optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'])

    best_auc = 0.
    best_epoch = 0
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        total_loss = 0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            user_ids, item_ids, labels = batch
            labels = labels.float()
            if cfg['cuda']:
                user_ids = user_ids.cuda()
                item_ids = item_ids.cuda()
                labels = labels.cuda()
            optimizer.zero_grad()
            logits, rq_loss, indices = model(edge_index, torch.stack([user_ids, item_ids]))
            log_loss = loss_func(logits, labels)
            loss = log_loss + rq_loss
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, foreach=False)
            optimizer.step()
            total_loss += loss.item()
            pbar.set_postfix({'log': log_loss.item(), 'rq': rq_loss.item()})
        total_loss /= len(train_loader)
        train_info = '【GNN】---Epoch %.2d    train loss: %.4f'
        logger.info(train_info, epoch, total_loss)

        """eval"""
        model.eval()
        indices = model.get_indices(edge_index)
        logger.info(f"codebook usage：{model.get_codebook_usage(indices)}")
        train_auc, train_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.train_data, loss_func, 'Train')
        valid_auc, valid_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.valid_data, loss_func, 'Valid')
        test_auc, test_log_loss = evaluate_gnn(cfg['cuda'], model, edge_index, dataloader.test_data, loss_func, 'Test')

        if valid_auc >= best_auc:
            best_auc = valid_auc
            best_epoch = epoch
            torch.save(model, cfg['out_model'])
        logger.info(f"Bset AUC Epoch: {best_epoch}")