"""按独立配置训练四门或深层双门 Attention U-Net。"""
from models.attention_unet import AttentionUNet
from scripts.train_unet import main


if __name__ == "__main__":
    main(model_class=AttentionUNet, checkpoint_name="attention_unet")
