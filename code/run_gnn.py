from utils import set_random_seed, set_torch, get_config, set_logging
from data_loader import DataLoader
from train_gnn import train_gnn_only, train_gnn_rq

if __name__ == '__main__':
    cfg_file = '../config/MovieLens-1M/gnn-rq.yaml'
    cfg = get_config(cfg_file)
    set_random_seed(cfg['seed'])
    set_logging(cfg['log_path'])
    set_torch(cfg['model']['cuda'])

    dataloader = DataLoader(cfg['data'])
    if 'only' in cfg_file:
        train_gnn_only(cfg['model'], dataloader)
    else:
        train_gnn_rq(cfg['model'], dataloader)


