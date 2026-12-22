"""统一的逐图 RGB 全参考评价。"""
import numpy as np
from skimage.metrics import structural_similarity


def paired_metrics(prediction, target, window):
    """接收两个形状相同的 [0,1] BCHW Tensor，返回每张图的指标。"""
    if prediction.shape != target.shape or prediction.ndim != 4:
        raise ValueError("metrics require matching BCHW tensors")
    left = prediction.detach().float().cpu().numpy()
    right = target.detach().float().cpu().numpy()
    for image, reference in zip(left, right):
        mse = np.square(image - reference).mean(dtype=np.float64)
        psnr = float(-10 * np.log10(mse)) if mse else float("inf")
        ssim = structural_similarity(image, reference, channel_axis=0, data_range=1.,
                                     win_size=window, gaussian_weights=True,
                                     sigma=1.5, use_sample_covariance=False)
        yield float(psnr), float(ssim)
