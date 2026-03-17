import torch
from detectron2.layers import ROIAlign

# 1. 基础检查
assert torch.cuda.is_available(), "先确保 PyTorch 能调用 GPU（否则无法验证 D2 的 GPU 版本）"
device = torch.device("cuda:0")
print(f"使用 GPU: {torch.cuda.get_device_name(0)}")

# 2. 构造测试数据并移到 GPU
input_feat = torch.randn(1, 32, 64, 64).to(device)  # 特征图
boxes = torch.tensor([[0, 0, 50, 50], [10, 10, 40, 40]]).to(device)  # ROI 框
box_indices = torch.tensor([0, 0]).to(device)  # 批次索引

# 3. 初始化 ROIAlign 并运行（GPU 算子核心测试）
roi_align = ROIAlign(
    output_size=(14, 14),
    spatial_scale=1.0,
    sampling_ratio=2
).to(device)

try:
    # 前向传播（GPU 上运行 Detectron2 核心算子）
    output = roi_align(input_feat, boxes, box_indices)
    print("✅ 算子在 GPU 上运行成功！这是 **GPU 版本** 的 Detectron2")
    print(f"输出形状: {output.shape}")
    print(f"输出设备: {output.device}（应为 cuda:0）")
except RuntimeError as e:
    if "not compiled with GPU support" in str(e):
        print("❌ 算子无法在 GPU 运行，这是 **CPU 版本** 的 Detectron2")
    else:
        print(f"❌ 测试出错（非版本问题）: {e}")