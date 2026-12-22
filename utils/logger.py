"""训练控制台与文件双写。"""
import logging


def make_logger(path):
    """记录真实训练配置、设备和逐轮指标。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("unet")
    logger.setLevel(logging.INFO)
    for handler in (logging.StreamHandler(), logging.FileHandler(path, encoding="utf-8")):
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
    return logger
