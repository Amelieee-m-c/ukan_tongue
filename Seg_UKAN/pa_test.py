import torch
from archs import UKAN  # 假設 archs.py 在同一目錄下

# 根據常見配置初始化模型 (依據 train.py 的預設參數)
# 需注意 input_size 參數可能會影響內部某些動態層的構建，建議填入訓練時的大小
model = UKAN(num_classes=1, input_channels=3, deep_supervision=False, img_size=256, input_size=256)

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"U-KAN 參數量: {total_params:,}")
