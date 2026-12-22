# 基于注意力机制改进 U-Net 的水下图像增强方法研究

本项目用 UIEB 配对图像训练三种 RGB 重建模型。本仓库包含模型、训练和测试代码、数据清单、权重、日志及实验图表。原始数据和课程报告未随仓库分发。使用自己的图片推理无需下载 UIEB。

## 实验结果

在相同的 88 张 UIEB 测试图上，深层双门模型的平均 PSNR 最高，相比 U-Net 提高 0.136 dB。两种门控的平均 SSIM 相差约 0.000037。双门在 58 张图上的 PSNR 提高，另有 30 张下降。以下两例分别展示改善与退步。

![黄绿色浑浊环境下的增强结果](results/final/visualization/enhancement_comparison_01.png)

![浅色沙地场景中的退步样例](results/final/visualization/enhancement_comparison_04.png)

[测试指标](results/final/final_metrics_comparison.csv) · [逐图差异](results/final/per_image_comparison.csv) · [验证集曲线](results/final/visualization/val_psnr_comparison.png) · [三轮测速](results/final/latency_comparison.csv)

## 获取项目

```bash
git clone https://github.com/yutianming357/image-improvment.git
cd image-improvment
```

六份 PyTorch 断点合计约 564 MB。网络较慢时请预留下载时间。

## 环境

本机复核使用 Windows、Python 3.12、RTX 5070 Laptop GPU 和 PyTorch 2.9.1+cu128。在独立的 Python 3.12 环境中，从项目根目录执行以下命令。

```powershell
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

正式训练和图表复现需要 CUDA。图表脚本使用 Windows 微软雅黑字体。单图推理支持 CPU。

## 模型与权重

| 变体名 | 跳跃连接 | 最佳权重（相对 checkpoints/） | 测试 PSNR / SSIM |
|---|---|---|---|
| unet_gpu | 四级直连 | unet_gpu/best_unet.pth | 20.268527 / 0.871821 |
| attention_unet | 四级加性空间门控 | attention_unet/best_attention_unet.pth | 20.315928 / 0.874789 |
| attention_unet_deep | 32×32、64×64 门控，浅层直连 | attention_unet_deep/best_attention_unet.pth | 20.404592 / 0.874752 |

三个模型均在第 76 轮获得最高验证 PSNR。加载器会核对同目录的末轮断点、最佳权重和相应 YAML，请保留这些文件。以下示例可在根目录保存为 demo.py，准备一张 input.png 后运行 `python demo.py`。

```python
from pathlib import Path
import torch
from scripts.test_attention_unet import load_best, VARIANTS
from scripts.inference_unet import enhance_image

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for variant in VARIANTS:
    model, config, winner = load_best(variant, device)
    image = enhance_image(model, Path("input.png"), config["image_size"])
    image.save(f"enhanced_{variant}.png")
    print(variant, winner["epoch"], image.size)
```

单图输出为 256×256 RGB。程序进行等比缩放与居中裁剪，画面边缘可能被裁去。输出文件使用固定名称，多次运行前请另存结果。

## 数据与划分

清单中的路径相对于 datasets/processed。将原图、参考图、挑战图分别直接放到下列子目录，保持文件名不变。保留嵌套目录时请在独立工作副本中重新建立清单。

```text
datasets/raw/UIEB/
  raw-890/
  reference-890/
  challenging-60/
datasets/processed/
  metadata.csv   train.csv   val.csv   test.csv   challenging.csv
```

路径不同才需在副本中重建清单。先保留提交版 CSV，依次运行下列命令。对照原清单逐行核对 image_name、input_hash、target_hash 和顺序，若不同，先排查文件版本与目录再比较指标。

```powershell
python -m data.prepare_dataset
python -m data.split_dataset
python -m data.check_dataset
```

原始输入和参考各 890 张，排除 7 对重复相关样本后为 707 / 88 / 88。59 张可用挑战图单列，不参与全参考评价。预处理与模型接口见 data/dataset.py。训练样本同步随机水平和垂直翻转，验证和测试采用确定性处理。

## 训练方法与复核

正式实验已训练完成。以下仅说明从零复现的方法。新建一个仅含源码、依赖清单、配置和已核对数据的实验副本，确保没有已有 checkpoints、logs 和 results 下的正式实验输出。在该副本中分别执行对应命令。

```powershell
python -m scripts.train_unet --config configs/train_unet_gpu.yaml
python -m scripts.train_attention_unet --config configs/train_attention_unet.yaml
python -m scripts.train_attention_unet --config configs/train_attention_unet_deep.yaml
```

三组使用随机种子 42、AMP、80 轮、批量 8、Adam、初始学习率 0.001、权重衰减 0.0001、L1 损失。ReduceLROnPlateau 跟踪验证损失。中断后可在同一实验命令后追加 `--resume` 和本次实验的末轮断点路径，例如基线使用 `--resume checkpoints/unet_gpu/last_unet.pth`。本次深层双门少一次更新，三组学习率轨迹不同。

## 结果与图表复现

- 每组的 logs/变体名/train_log.csv 和 train.log 记录训练过程。results/变体名/metrics/test_metrics.csv 保存逐图得分。
- results/final/ 下的 final_metrics_comparison.csv、per_image_comparison.csv 分别给出汇总和逐图差值。差值按未舍入数值计算。
- latency_comparison.csv 保留三轮耗时。final_latency_comparison.csv 中 historical 前缀列只作历史记录。第三轮波动较大，不能据此确定稳定速度排名。
- results/final/visualization/ 含 14 张 300 DPI 图表。
- 在仓库副本中确认数据可访问后执行 `python -m results.final.rebuild_figures`。程序加载三组权重、推理 88 张测试图并核对已有 CSV，写入 results/reproduced/。该目录下的 cases 已存在时会停止以保护已有结果。图表复现不会重训或重新测速。
- 历史测试、审计与数据准备程序会写入原定目录，另行运行时请使用独立副本。

## 论文与数据来源

[UIEB](https://arxiv.org/abs/1901.05495) · [U-Net](https://arxiv.org/abs/1505.04597) · [Attention U-Net](https://arxiv.org/abs/1804.03999)
