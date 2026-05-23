import torch
import torch.nn as nn
from tqdm import tqdm

from torch.utils.data import DataLoader
from transformers import BertTokenizerFast, get_linear_schedule_with_warmup

from load_gnn import load_gnn
from dataset import DualTowerDataset
from evaluate import evaluate_plm
from plm import DualTowerPLM
from utils import get_logger

logger = get_logger(__name__)

def get_bert_input(tokenizer, node_prompts, max_len=64):
    return tokenizer(
        node_prompts,
        add_special_tokens=True,
        max_length=max_len,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

def get_bert_out_emb(cfg, node_input, model):
    if cfg['cuda']:
        node_input = {key: node_input[key].cuda() for key in node_input.keys()}
    num_nodes = node_input['input_ids'].size(0)
    batch_size = cfg['batch_size']
    node_emb = []
    for i in range(0, num_nodes, batch_size):
        input_ids = node_input['input_ids'][i:i + batch_size]
        attention_mask = node_input['attention_mask'][i:i + batch_size]
        with torch.no_grad():
            batch_node_emb = model.module.bert_out_cls_emb(input_ids, attention_mask)
        node_emb.append(batch_node_emb.cpu())

    node_emb = torch.cat(node_emb, dim=0)
    return node_emb

def train_plm(cfg, dataloader):
    logger.info("================== training PLM ====================")

    tokenizer = BertTokenizerFast.from_pretrained(cfg['plm_path'])
    if cfg['extend_vocab']:
        tokenizer, data_loader = load_gnn(cfg, tokenizer, dataloader)

    max_len = cfg['max_len']
    node_input = get_bert_input(tokenizer, dataloader.node_prompts, max_len)

    train_dataset = DualTowerDataset(dataloader.train_data, node_input)
    train_loader = DataLoader(train_dataset, batch_size=cfg['batch_size'], shuffle=True)

    loss_func = nn.BCELoss()

    model = DualTowerPLM(cfg, len(tokenizer), cfg['extend_vocab'])
    if cfg['cuda']:
        model.cuda()

    plm_optimizer = updateOptimizer(cfg, model)

    total_steps = len(train_loader) * cfg['epochs']
    warmup_steps = int(total_steps * 0.05)
    scheduler = get_linear_schedule_with_warmup(
        plm_optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    model = nn.DataParallel(model)
    model.eval()

    node_emb = get_bert_out_emb(cfg, node_input, model)
    train_auc, train_log_loss = evaluate_plm(cfg, model, node_emb, dataloader.train_data, loss_func, 'Origin Train')
    valid_auc, valid_log_loss = evaluate_plm(cfg, model, node_emb, dataloader.valid_data, loss_func, 'Origin Valid')
    test_auc, test_log_loss = evaluate_plm(cfg, model, node_emb, dataloader.test_data, loss_func, 'Origin Test')

    best_metric = 0.0
    best_epoch = 0
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        train_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch}")
        for batch in pbar:
            user_ids = batch[0]
            item_ids = batch[1]
            user_inputs = batch[2]
            item_inputs = batch[3]
            labels = batch[4].float()
            if cfg['cuda']:
                user_inputs = {
                    key: user_inputs[key].cuda()
                    for key in user_inputs.keys()
                }
                item_inputs = {
                    key: item_inputs[key].cuda()
                    for key in item_inputs.keys()
                }
                labels = labels.cuda()
            plm_optimizer.zero_grad()
            logits = model(user_ids, item_ids, user_inputs, item_inputs)
            loss = loss_func(logits, labels)
            train_loss += loss.item()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, foreach=False)
            plm_optimizer.step()
            scheduler.step()
            pbar.set_postfix({'loss': loss.item()})

        train_loss /= len(train_loader)
        train_info = '【PLM】---Epoch %.2d    train loss: %.4f'
        logger.info(train_info, epoch, train_loss)

        model.eval()
        node_emb = get_bert_out_emb(cfg, node_input, model)
        train_auc, train_log_loss = evaluate_plm(cfg, model, node_emb, dataloader.train_data, loss_func, 'Train')
        valid_auc, valid_log_loss = evaluate_plm(cfg, model, node_emb, dataloader.valid_data, loss_func, 'Valid')
        test_auc, test_log_loss = evaluate_plm(cfg, model, node_emb, dataloader.test_data, loss_func, 'Test')

        if test_auc - test_log_loss >= best_metric:
            best_metric = test_auc - test_log_loss
            best_epoch = epoch
            torch.save(model.module.state_dict(), cfg['out_model'])
        logger.info(f"Bset AUC Epoch: {best_epoch}")

def updateOptimizer(cfg, model):
    bert = model.bert

    for param in bert.parameters():
        param.requires_grad = False

    for layer_idx in range(8, 12):
        for param in bert.encoder.layer[layer_idx].parameters():
            param.requires_grad = True

    for param in bert.pooler.parameters():
        param.requires_grad = True

    embedding_layer = bert.get_input_embeddings()
    embedding_layer.weight.requires_grad = True

    bert_unfreeze_params = []
    for layer_idx in range(8, 12):
        for p in bert.encoder.layer[layer_idx].parameters():
            if p.requires_grad:
                bert_unfreeze_params.append(p)

    param_groups = [
        {
            "params": embedding_layer.parameters(),
            "lr": 5e-4
        },
        {
            "params": bert_unfreeze_params,
            "lr": 3e-5
        },
        {
            "params": model.interaction_layer.parameters(),
            "lr": 1e-3
        }
    ]
    optimizer = torch.optim.AdamW(param_groups, eps=1e-8, weight_decay=cfg['weight_decay'])
    return optimizer
