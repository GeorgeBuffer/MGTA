import torch
import torch.nn as nn
from transformers import BertModel, RobertaModel


class DualTowerPLM(nn.Module):
    def __init__(self, cfg, new_vocab_size, extend=True):
        super(DualTowerPLM, self).__init__()
        self.bert = BertModel.from_pretrained(cfg['plm_path'])
        embedding_dim = self.bert.config.hidden_size
        hidden_dim = cfg['hidden_dim']
        dropout_rate = cfg['dropout']
        self.interaction_layer = nn.Sequential(
            nn.Linear(embedding_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim // 2, 1),
            nn.Sigmoid()
        )

        if extend:
            self.resize_token(new_vocab_size)

    def resize_token(self, new_token_len):
        original_vocab_size = self.bert.config.vocab_size
        self.bert.resize_token_embeddings(new_token_len)
        embedding_layer = self.bert.get_input_embeddings()
        init_range = 0.02
        with torch.no_grad():
            nn.init.uniform_(embedding_layer.weight[original_vocab_size:], -init_range, init_range)

        embedding_layer.weight.requires_grad = True

        def scale_old_token_grad(grad):
            grad = grad.clone()
            grad[:original_vocab_size] = 0
            return grad

        embedding_layer.weight.register_hook(scale_old_token_grad)
        self.bert.embeddings.word_embeddings = embedding_layer

    def bert_out_cls_emb(self, input_ids, attention_mask):
        output = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        return output.last_hidden_state[:, 0, :]

    def compute_logits(self, user_emb, item_emb):
        return self.interaction_layer(torch.cat([user_emb, item_emb], dim=1)).squeeze()

    def forward(
            self,
            user_ids,
            item_ids,
            user_input,
            item_input,
    ):
        input_ids = torch.cat([user_input['input_ids'], item_input['input_ids']], dim=0)
        attention_mask = torch.cat([user_input['attention_mask'], item_input['attention_mask']], dim=0)
        emb = self.bert_out_cls_emb(input_ids, attention_mask)
        user_emb = emb[:len(user_ids)]
        item_emb = emb[len(user_ids):]
        logits = self.compute_logits(user_emb, item_emb)

        return logits
