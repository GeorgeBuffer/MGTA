import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from utils import get_logger

logger = get_logger(__name__)


def evaluate_gnn_only(cuda, model, edge_index, data, loss_func, data_type='Train'):
    user_ids = torch.from_numpy(data[:, 0])
    item_ids = torch.from_numpy(data[:, 1])
    labels = torch.from_numpy(data[:, 2]).float()
    if cuda:
        user_ids = user_ids.cuda()
        item_ids = item_ids.cuda()
        labels = labels.cuda()
    with torch.no_grad():
        logits = model(edge_index, torch.stack([user_ids, item_ids]))
        logits = torch.sigmoid(logits)
        log_loss = loss_func(logits, labels)

    if cuda:
        logits = logits.cpu()
        labels = labels.cpu()
    logits = logits.numpy().tolist()
    labels = labels.numpy().tolist()
    logits = np.array(logits)
    labels = np.array(labels)
    auc = roc_auc_score(y_true=labels, y_score=logits)
    ctr_info = f'【{data_type}】 AUC: %.4f    Log Loss: %.4f'
    logger.info(ctr_info, auc, log_loss)
    return auc, log_loss

def evaluate_gnn(cuda, model, edge_index, data, loss_func, data_type='Train'):
    user_ids = torch.from_numpy(data[:, 0])
    item_ids = torch.from_numpy(data[:, 1])
    labels = torch.from_numpy(data[:, 2]).float()
    if cuda:
        user_ids = user_ids.cuda()
        item_ids = item_ids.cuda()
        labels = labels.cuda()
    with torch.no_grad():
        logits, _, indices = model(edge_index, torch.stack([user_ids, item_ids]))
        log_loss = loss_func(logits, labels)

    if cuda:
        logits = logits.cpu()
        labels = labels.cpu()
    logits = logits.numpy().tolist()
    labels = labels.numpy().tolist()
    logits = np.array(logits)
    labels = np.array(labels)
    auc = roc_auc_score(y_true=labels, y_score=logits)
    ctr_info = f'【{data_type}】 AUC: %.4f    Log Loss: %.4f'
    logger.info(ctr_info, auc, log_loss)
    return auc, log_loss

def evaluate_plm(cfg, model, node_emb, data, loss_func, data_type='Train'):
    user_ids = torch.from_numpy(data[:, 0])
    item_ids = torch.from_numpy(data[:, 1])
    labels = torch.from_numpy(data[:, 2]).float()

    user_emb = node_emb[user_ids]
    item_emb = node_emb[item_ids]

    batch_size = cfg['eval_batch_size']
    logits = []
    log_loss = 0.
    count = 0
    for i in range(0, user_emb.size(0), batch_size):
        user = user_emb[i:i + batch_size]
        item = item_emb[i:i + batch_size]
        batch_labels = labels[i:i + batch_size]
        if cfg['cuda']:
            user = user.cuda()
            item = item.cuda()
            batch_labels = batch_labels.cuda()
        with torch.no_grad():
            batch_logits = model.module.compute_logits(user, item)
            loss = loss_func(batch_logits, batch_labels)
        logits.append(batch_logits.cpu().numpy())
        log_loss += loss.item()
        count += 1

    log_loss /= count
    logits = np.concatenate(logits)
    labels = labels.cpu().numpy()
    auc = roc_auc_score(y_true=labels, y_score=logits)
    plm_info = f'【{data_type}】 AUC: %.4f    Log Loss: %.4f'
    logger.info(plm_info, auc, log_loss)
    return auc, log_loss