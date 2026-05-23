from torch.utils.data import Dataset

class GNNDataset(Dataset):

    def __init__(self, data):
        self.user_ids = data[:, 0]
        self.item_ids = data[:, 1]
        self.labels = data[:, 2]

    def __len__(self):
        return len(self.user_ids)

    def __getitem__(self, idx):
        return self.user_ids[idx], self.item_ids[idx], self.labels[idx]

class DualTowerDataset(Dataset):
    def __init__(self, data, node_input):
        self.user_ids = data[:, 0]
        self.item_ids = data[:, 1]
        self.labels = data[:, 2]
        self.node_input = node_input

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        user_id = self.user_ids[idx]
        item_id = self.item_ids[idx]
        label = self.labels[idx]
        user_input = {
            'input_ids': self.node_input['input_ids'][user_id],
            'attention_mask':self.node_input['attention_mask'][user_id],
        }
        item_input = {
            'input_ids': self.node_input['input_ids'][item_id],
            'attention_mask':self.node_input['attention_mask'][item_id],
        }

        return user_id, item_id, user_input, item_input, label


class SingleTowerDataset(Dataset):
    def __init__(self, tokenizer, data, node_prompts, max_len):
        self.user_ids = data[:, 0]
        self.item_ids = data[:, 1]
        self.labels = data[:, 2]
        self.tokenize(tokenizer, node_prompts, max_len)

    def tokenize(self, tokenizer, node_prompts, max_len):
        prompts = [f'{node_prompts[u]} {node_prompts[i]}' for u, i in zip(self.user_ids, self.item_ids)]
        data = tokenizer(
            prompts,
            add_special_tokens=True,
            max_length=max_len,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        self.input_ids = data['input_ids']
        self.attention_mask = data['attention_mask']

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        user_id = self.user_ids[idx]
        item_id = self.item_ids[idx]
        label = self.labels[idx]
        input_ids = self.input_ids[idx]
        attention_mask = self.attention_mask[idx]

        return user_id, item_id, input_ids, attention_mask, label