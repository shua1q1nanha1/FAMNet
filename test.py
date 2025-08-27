import os
from datetime import datetime

import torch
from torch.backends import cudnn

from config import Config
from datasets import make_dataloader
from model import make_model
from processor import do_inference
from utils.logger import setup_logger


if __name__ == "__main__":
    cfg = Config()
    output_dir = cfg.LOG_DIR + "/test/" + (str(datetime.now().year) + "-" + str(datetime.now().month)
                                      + "-" + str(datetime.now().day) + "-" + str(datetime.now().hour) + "_" + str(
                datetime.now().minute))
    if not os.path.exists(output_dir):
        os.mkdir(output_dir)
    # log_dir = cfg.LOG_DIR
    logger = setup_logger('{}.test'.format(cfg.PROJECT_NAME), output_dir)
    os.environ['CUDA_VISIBLE_DEVICES'] = cfg.DEVICE_ID
    cudnn.benchmark = True

    train_loader, val_loader, num_query, num_classes = make_dataloader(cfg)
    model = make_model(cfg, num_classes)
    checkpoint = torch.load(cfg.TEST_WEIGHT)
    # model.load_state_dict(checkpoint)
    # model.load_param(cfg.TEST_WEIGHT)

    # Get current model's state_dict
    model_dict = model.state_dict()

    # Filter out unnecessary keys
    filtered_dict = {k: v for k, v in checkpoint.items() if k in model_dict}

    # Load the filtered state_dict
    model_dict.update(filtered_dict)
    model.load_state_dict(model_dict)

    do_inference(cfg,
                 model,
                 val_loader,
                 num_query, output_dir)
