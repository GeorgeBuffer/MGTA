import logging
import os
import random

import numpy as np
import torch
import yaml

def set_logging(log_path):
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    if logger.handlers:
        return

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_format = logging.Formatter(
        "[%(asctime)s] %(levelname)s: %(message)s"
    )
    console_handler.setFormatter(console_format)

    # ===== File Handler (实时落盘) =====
    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_format = logging.Formatter(
        "[%(asctime)s] %(levelname)s: %(message)s"
    )
    file_handler.setFormatter(file_format)

    # 添加 handler
    logger.addHandler(console_handler)
    logger.addHandler(file_handler)

    # 强制 file handler 自动 flush，确保中断前日志写入
    file_handler.flush = file_handler.stream.flush


def get_logger(name: str = None):
    return logging.getLogger(name)


def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def set_torch(cuda):
    if torch.cuda.is_available():
        logging.info(f"Available GPUs: {torch.cuda.device_count()}")
        for i in range(torch.cuda.device_count()):
            logging.info(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        if cuda:
            os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, range(torch.cuda.device_count())))
            torch.cuda.set_device(0)

def get_config(config_path):
    """加载 YAML 配置文件"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    return config
