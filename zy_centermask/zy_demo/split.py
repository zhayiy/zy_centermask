import os
import random
import shutil
from pathlib import Path
from typing import Tuple, List


def split_image_mask_dataset(
        images_dir: str,
        masks_dir: str,
        output_root: str,
        train_ratio: float = 0.7,
        val_ratio: float = 0.2,
        test_ratio: float = 0.1,
        random_seed: int = 42,
        image_suffix: str = ".png",
        mask_suffix: str = ".png"
) -> None:
    """
    将images和masks文件夹中的对应图片随机划分为训练/验证/测试集
    支持两种使用方式：
    1. 生成划分后的文件列表（txt）
    2. 复制文件到对应子文件夹（train/val/test）

    Args:
        images_dir: 原始图片文件夹路径
        masks_dir: 原始掩码文件夹路径
        output_root: 输出根目录（会生成train/val/test子文件夹）
        train_ratio: 训练集比例
        val_ratio: 验证集比例
        test_ratio: 测试集比例
        random_seed: 随机种子（保证划分结果可复现）
        image_suffix: 图片文件后缀（如.jpg/.png）
        mask_suffix: 掩码文件后缀（如.png/.bmp）
    """
    # 1. 校验输入参数
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6, \
        "训练/验证/测试集比例之和必须为1"
    assert os.path.exists(images_dir), f"图片文件夹不存在: {images_dir}"
    assert os.path.exists(masks_dir), f"掩码文件夹不存在: {masks_dir}"

    # 2. 设置随机种子（保证划分结果可复现）
    random.seed(random_seed)

    # 3. 获取所有图片文件名（去后缀），并校验掩码文件是否存在
    image_paths = [f for f in os.listdir(images_dir) if f.endswith(image_suffix)]
    valid_base_names = []

    for img_file in image_paths:
        # 提取文件名（去后缀）
        base_name = os.path.splitext(img_file)[0]
        # 拼接掩码文件路径
        mask_file = base_name + mask_suffix
        mask_path = os.path.join(masks_dir, mask_file)

        # 校验掩码文件是否存在
        if os.path.exists(mask_path):
            valid_base_names.append(base_name)
        else:
            print(f"警告：{img_file} 对应的掩码文件 {mask_file} 不存在，跳过该文件")

    # 4. 随机打乱文件列表
    random.shuffle(valid_base_names)
    total_num = len(valid_base_names)
    print(f"有效文件总数：{total_num}")

    # 5. 计算各集合的数量
    train_num = int(total_num * train_ratio)
    val_num = int(total_num * val_ratio)
    test_num = total_num - train_num - val_num  # 避免浮点误差

    print(f"划分结果：训练集 {train_num} 张，验证集 {val_num} 张，测试集 {test_num} 张")

    # 6. 划分文件列表
    train_list = valid_base_names[:train_num]
    val_list = valid_base_names[train_num:train_num + val_num]
    test_list = valid_base_names[train_num + val_num:]

    # 7. 创建输出文件夹结构
    for split in ["train", "val", "test"]:
        for sub_dir in ["images", "masks"]:
            dir_path = os.path.join(output_root, split, sub_dir)
            Path(dir_path).mkdir(parents=True, exist_ok=True)

    # 8. 复制文件到对应文件夹
    def copy_files(file_list: List[str], split: str):
        """复制指定列表的文件到对应划分的文件夹"""
        for base_name in file_list:
            # 复制图片
            src_img = os.path.join(images_dir, base_name + image_suffix)
            dst_img = os.path.join(output_root, split, "images", base_name + image_suffix)
            shutil.copy2(src_img, dst_img)  # copy2保留文件元信息

            # 复制掩码
            src_mask = os.path.join(masks_dir, base_name + mask_suffix)
            dst_mask = os.path.join(output_root, split, "masks", base_name + mask_suffix)
            shutil.copy2(src_mask, dst_mask)

    # 执行复制
    print("开始复制文件...")
    copy_files(train_list, "train")
    copy_files(val_list, "val")
    copy_files(test_list, "test")

    # 9. 生成划分列表文件（方便后续查看/使用）
    def save_list(file_list: List[str], split: str):
        """保存划分列表到txt文件"""
        list_path = os.path.join(output_root, f"{split}_list.txt")
        with open(list_path, "w", encoding="utf-8") as f:
            for base_name in file_list:
                f.write(f"{base_name}\n")

    save_list(train_list, "train")
    save_list(val_list, "val")
    save_list(test_list, "test")

    print(f"数据集划分完成！输出目录：{output_root}")
    print("生成的文件：")
    print(f"  - 划分后的文件夹：{output_root}/train/ | val/ | test/")
    print(f"  - 划分列表文件：{output_root}/train_list.txt | val_list.txt | test_list.txt")


# ===================== 主程序 =====================
if __name__ == "__main__":
    # 配置参数（根据你的实际路径修改）
    IMAGES_DIR = "D:/new/Data/kaggle/cell1/images"  # 原始图片文件夹
    MASKS_DIR = "D:/new/Data/kaggle/cell1/masks"  # 原始掩码文件夹
    OUTPUT_ROOT = "D:/new/Data/kaggle/cell1/dataset"  # 输出根目录
    TRAIN_RATIO = 0.6  # 训练集比例
    VAL_RATIO = 0.2  # 验证集比例
    TEST_RATIO = 0.2  # 测试集比例
    RANDOM_SEED = 42  # 随机种子（固定以复现结果）

    # 执行划分
    split_image_mask_dataset(
        images_dir=IMAGES_DIR,
        masks_dir=MASKS_DIR,
        output_root=OUTPUT_ROOT,
        train_ratio=TRAIN_RATIO,
        val_ratio=VAL_RATIO,
        test_ratio=TEST_RATIO,
        random_seed=RANDOM_SEED,
        image_suffix=".png",  # 根据你的图片后缀修改
        mask_suffix=".png"  # 根据你的掩码后缀修改
    )