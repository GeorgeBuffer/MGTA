from train_plm import train_plm
from utils import set_random_seed, set_torch, get_config, set_logging
from data_loader import DataLoader

if __name__ == '__main__':
    cfg = get_config('../config/MovieLens-1M/plm-gnn.yaml')
    set_random_seed(cfg['seed'])
    set_logging(cfg['log_path'])
    set_torch(cfg['model']['cuda'])

    dataloader = DataLoader(cfg['data'])
    train_plm(cfg['model'], dataloader)