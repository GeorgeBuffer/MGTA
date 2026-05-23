import ast
import json
import os
import pickle
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from utils import get_logger

logger = get_logger(__name__)

class DataLoader:
    def __init__(self, cfg):
        self.dataset = cfg['dataset']
        self.load_dir = cfg['load_dir']
        self.load_data()
        self.build_graph()
        self.print_info()

    def load_data(self):
        self.user2id = pickle.load(open(os.path.join(self.load_dir, 'user2id.pkl'), 'rb'))
        self.item2id = pickle.load(open(os.path.join(self.load_dir, 'item2id.pkl'), 'rb'))
        self.node_prompts = pickle.load(open(os.path.join(self.load_dir, 'node_prompts.pkl'), 'rb'))
        self.num_users = len(self.user2id)
        self.num_items = len(self.item2id)
        self.num_nodes = self.num_users + self.num_items
        self.train_data = np.load(f'{self.load_dir}/train.npy')
        self.valid_data = np.load(f'{self.load_dir}/valid.npy')
        self.test_data = np.load(f'{self.load_dir}/test.npy')
        self.num_interactions = self.train_data.shape[0] + self.valid_data.shape[0] + self.test_data.shape[0]

    def build_graph(self):
        logger.info("Building graph...")

        # pos
        pos = self.train_data[self.train_data[:, 2] == 1]
        pos = pos[:, :2]
        rev = pos.copy()
        rev[:, 1] = pos[:, 0]
        rev[:, 0] = pos[:, 1]
        pos = np.concatenate((pos, rev), axis=0)

        self.edge_index = torch.tensor(pos).t()

    def print_info(self):
        logger.info(f'Dataset: {self.dataset}\n'
              f'num_users: {self.num_users}\n'
              f'num_items: {self.num_items}\n'
              f'num_nodes: {self.num_nodes}\n'
              f'num_interactions: {self.num_interactions}\n'
              f'train_interactions: {self.train_data.shape[0]}\n'
              f'valid_interactions: {self.valid_data.shape[0]}\n'
              f'test_interactions: {self.test_data.shape[0]}')


if __name__ == '__main__':
    pass
