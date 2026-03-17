import torch
from detectron2.layers import DeformConv

# 设备配置
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"使用设备：{device}")

# 构造输入（匹配DeformConv v1要求）
batch_size = 2
in_channels = 4
out_channels = 8
height, width = 8, 8
kernel_size = 3

# 输入特征图 (N, C_in, H, W)
input_tensor = torch.randn(batch_size, in_channels, height, width).to(device)
# 偏移量 (N, 2*k*k, H, W) → 3×3卷积需要2*9=18个通道
offset = torch.randn(batch_size, 2 * kernel_size * kernel_size, height, width).to(device)

# 初始化可变形卷积（v1）
deform_conv = DeformConv(
    in_channels=in_channels,
    out_channels=out_channels,
    kernel_size=kernel_size,
    padding=1  # 3×3卷积padding=1保持尺寸不变
).to(device)

# 正确调用（仅input + offset）
output = deform_conv(input_tensor, offset)

# 验证输出尺寸
print(f"输入尺寸：{input_tensor.shape}")  # torch.Size([2, 4, 8, 8])
print(f"输出尺寸：{output.shape}")        # torch.Size([2, 8, 8, 8])