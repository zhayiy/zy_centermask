import json
import numpy as np
from PIL import Image
import cv2
from pycocotools import mask as mask_utils
import os
from pathlib import Path
from typing import List, Optional

def mask2coco(mask_path, image_path, output_json_path, image_id=1):
    """
    将神经元mask转换为COCO格式的JSON文件

    参数:
        mask_path: str, mask图像路径 (uint16格式)
        image_path: str, 原始图像路径 (用于获取图像宽高)
        output_json_path: str, 输出JSON文件路径
        image_id: int, 图像ID，默认为1
    """
    # 1. 初始化COCO格式的基本结构
    coco_dict = {
        "info": {},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "neuron",
                "supercategory": "cell"
            }
        ]
    }

    # 2. 读取原始图像和mask
    # 读取原始图像获取尺寸信息
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像文件: {image_path}")
    height, width = img.shape[:2]

    # 读取uint16格式的mask
    mask = cv2.imread(mask_path, cv2.IMREAD_ANYDEPTH)
    if mask is None:
        raise ValueError(f"无法读取mask文件: {mask_path}")
    if mask.dtype != np.uint16:
        mask = mask.astype(np.uint16)

    # 确保mask尺寸和原图一致
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    # 3. 添加图像信息到COCO
    image_info = {
        "id": image_id,
        "width": width,
        "height": height,
        "file_name": Path(image_path).name,
        "license": 0,
    }
    coco_dict["images"].append(image_info)

    # 4. 处理每个神经元的标注
    annotation_id = 1
    # 获取所有唯一的神经元编号（排除背景0）
    neuron_ids = np.unique(mask)
    neuron_ids = neuron_ids[neuron_ids != 0]

    for neuron_id in neuron_ids:
        # 创建单个神经元的二进制mask
        single_mask = (mask == neuron_id).astype(np.uint8)

        # 计算边界框 [x, y, width, height]
        contours, _ = cv2.findContours(single_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if len(contours) == 0:
            continue

        # 计算最小外接矩形
        x, y, w, h = cv2.boundingRect(contours[0])

        # 计算面积
        area = np.sum(single_mask)

        # 转换为COCO RLE格式
        rle = mask_utils.encode(np.asfortranarray(single_mask))
        rle['counts'] = rle['counts'].decode('utf-8')  # 转换为字符串

        # 创建标注信息
        annotation = {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": 1,  # 神经元类别ID
            "segmentation": rle,
            "area": float(area),
            "bbox": [float(x), float(y), float(w), float(h)],
            "iscrowd": 0,  # 0表示单个实例，1表示人群
            "neuron_id": int(neuron_id)  # 保留原始神经元编号
        }

        coco_dict["annotations"].append(annotation)
        annotation_id += 1

    # 5. 保存JSON文件
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(coco_dict, f, indent=2, ensure_ascii=False)

    print(f"转换完成！共处理 {len(neuron_ids)} 个神经元")
    print(f"COCO JSON文件已保存至: {output_json_path}")


def mask2coco_polygon(mask_path, image_path, output_json_path, image_id=1):
    """
    将神经元mask转换为COCO格式的JSON文件（多边形格式，更稳定）

    参数:
        mask_path: str, mask图像路径 (uint16格式)
        image_path: str, 原始图像路径 (用于获取图像宽高)
        output_json_path: str, 输出JSON文件路径
        image_id: int, 图像ID，默认为1
    """
    # 1. 初始化COCO格式的基本结构
    coco_dict = {
        "info": {},
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": 1,
                "name": "neuron",
                "supercategory": "cell"
            }
        ]
    }

    # 2. 读取原始图像和mask
    # 读取原始图像获取尺寸信息
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图像文件: {image_path}")
    height, width = img.shape[:2]

    # 读取uint16格式的mask
    mask = cv2.imread(mask_path, cv2.IMREAD_ANYDEPTH)
    if mask is None:
        raise ValueError(f"无法读取mask文件: {mask_path}")
    if mask.dtype != np.uint16:
        mask = mask.astype(np.uint16)

    # 确保mask尺寸和原图一致
    if mask.shape != (height, width):
        mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

    # 3. 添加图像信息到COCO
    image_info = {
        "id": image_id,
        "width": width,
        "height": height,
        "file_name": Path(image_path).name,
        "license": 0,
        "flickr_url": "",
        "coco_url": "",
        "date_captured": ""
    }
    coco_dict["images"].append(image_info)

    # 4. 处理每个神经元的标注（使用多边形格式）
    annotation_id = 1
    # 获取所有唯一的神经元编号（排除背景0）
    neuron_ids = np.unique(mask)
    neuron_ids = neuron_ids[neuron_ids != 0]

    for neuron_id in neuron_ids:
        # 创建单个神经元的二进制mask
        single_mask = (mask == neuron_id).astype(np.uint8)

        # 提取轮廓 - 使用更鲁棒的参数
        contours, hierarchy = cv2.findContours(
            single_mask.copy(),
            cv2.RETR_TREE,  # 检测所有轮廓，包括嵌套的
            cv2.CHAIN_APPROX_NONE  # 保留所有轮廓点，不压缩
        )

        if len(contours) == 0:
            continue

        # 收集所有轮廓点（处理多轮廓/嵌套轮廓）
        all_segments = []
        for cnt in contours:
            # 过滤过小的轮廓（去除噪点）
            if cv2.contourArea(cnt) < 1:
                continue

            # 转换为COCO格式：[x1,y1,x2,y2,x3,y3,...]
            cnt = cnt.reshape(-1).tolist()
            # 确保是偶数个点（x,y成对）
            if len(cnt) % 2 == 0 and len(cnt) >= 6:  # 至少3个点（6个数值）
                all_segments.append([float(p) for p in cnt])

        if not all_segments:
            continue

        # 计算边界框 [x, y, width, height]
        x, y, w, h = cv2.boundingRect(contours[0])

        # 计算面积（使用像素计数更准确）
        area = float(np.sum(single_mask))

        # 创建标注信息（多边形格式）
        annotation = {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": 1,
            "segmentation": all_segments,  # 多边形格式
            "area": area,
            "bbox": [float(x), float(y), float(w), float(h)],
            "iscrowd": 0,
            "neuron_id": int(neuron_id)
        }

        coco_dict["annotations"].append(annotation)
        annotation_id += 1

    # 5. 保存JSON文件
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(coco_dict, f, indent=2, ensure_ascii=False)

    print(f"转换完成！共处理 {len(neuron_ids)} 个神经元")
    print(f"有效标注数量: {annotation_id - 1}")
    print(f"COCO JSON文件已保存至: {output_json_path}")


def batch_mask2coco_polygon(
        images_dir: str,
        masks_dir: str,
        output_json_path: str,
        category_name: str = "neuron",
        category_supercategory: str = "cell",
        category_id: int = 1,
        start_image_id: int = 1,
        start_annotation_id: int = 1,
        min_contour_area: float = 1.0,
        image_suffixes: List[str] = [".png", ".jpg", ".jpeg", ".tiff", ".tif"],
        mask_suffixes: List[str] = [".tiff", ".tif", ".png"]
):
    """
    批量将文件夹中的images和对应masks转换为COCO格式的JSON文件（多边形格式）
    核心逻辑：
    1. 遍历images_dir下的所有图片，自动匹配masks_dir下同名的掩码文件
    2. 为每张图片分配唯一image_id，所有标注整合到一个JSON中
    3. 保留原有的轮廓提取、噪声过滤逻辑

    参数:
        images_dir: str, 原始图片文件夹路径（存放所有待处理图片）
        masks_dir: str, 掩码文件文件夹路径（存放与图片对应的掩码）
        output_json_path: str, 输出的COCO JSON文件路径
        category_name: str, 类别名称（默认"neuron"）
        category_supercategory: str, 父类别名称（默认"cell"）
        category_id: int, 类别ID（默认1）
        start_image_id: int, 图片ID起始值（默认1）
        start_annotation_id: int, 标注ID起始值（默认1）
        min_contour_area: float, 最小轮廓面积（过滤噪点，默认1.0像素）
        image_suffixes: List[str], 支持的图片后缀
        mask_suffixes: List[str], 支持的掩码后缀
    """
    # 1. 初始化COCO格式的基本结构
    coco_dict = {
        "info": {
            "description": "Batch converted neuron segmentation dataset",
            "version": "1.0",
            "year": 2026,
            "contributor": "Custom conversion script",
            "date_created": str(Path().cwd())
        },
        "licenses": [],
        "images": [],
        "annotations": [],
        "categories": [
            {
                "id": category_id,
                "name": category_name,
                "supercategory": category_supercategory
            }
        ]
    }

    # 2. 遍历images文件夹，获取所有有效图片文件
    image_files = []
    for file in os.listdir(images_dir):
        file_suffix = Path(file).suffix.lower()
        if file_suffix in image_suffixes:
            image_files.append(file)

    if not image_files:
        raise ValueError(f"在 {images_dir} 中未找到任何支持的图片文件（支持后缀：{image_suffixes}）")

    print(f"找到 {len(image_files)} 张待处理图片")

    # 3. 批量处理每张图片和对应的掩码
    current_image_id = start_image_id
    current_annotation_id = start_annotation_id
    processed_count = 0
    skipped_count = 0

    for image_file in sorted(image_files):
        # 拼接图片完整路径
        image_path = os.path.join(images_dir, image_file)
        # 提取图片文件名（去后缀），用于匹配掩码文件
        image_base_name = os.path.splitext(image_file)[0]

        # 寻找对应的掩码文件（匹配文件名+支持的后缀）
        mask_path = None
        for suffix in mask_suffixes:
            candidate_mask = os.path.join(masks_dir, f"{image_base_name}{suffix}")
            if os.path.exists(candidate_mask):
                mask_path = candidate_mask
                break

        if mask_path is None:
            print(f"警告：图片 {image_file} 未找到对应的掩码文件，跳过")
            skipped_count += 1
            continue

        # -------------------------- 处理单张图片 --------------------------
        try:
            # 读取原始图像获取尺寸信息
            img = cv2.imread(image_path)
            if img is None:
                print(f"警告：无法读取图片 {image_file}，跳过")
                skipped_count += 1
                continue
            height, width = img.shape[:2]

            # 读取uint16格式的mask（兼容其他格式）
            mask = cv2.imread(mask_path, cv2.IMREAD_ANYDEPTH)
            if mask is None:
                print(f"警告：无法读取掩码 {mask_path}，跳过")
                skipped_count += 1
                continue
            if mask.dtype != np.uint16:
                mask = mask.astype(np.uint16)

            # 确保mask尺寸和原图一致
            if mask.shape != (height, width):
                mask = cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST)

            # 添加图像信息到COCO
            image_info = {
                "id": current_image_id,
                "width": width,
                "height": height,
                "file_name": image_file,  # 仅保留文件名，便于后续索引
                "license": 0,
                "flickr_url": "",
                "coco_url": "",
                "date_captured": ""
            }
            coco_dict["images"].append(image_info)

            # 处理每个神经元的标注（使用多边形格式）
            # 获取所有唯一的神经元编号（排除背景0）
            neuron_ids = np.unique(mask)
            neuron_ids = neuron_ids[neuron_ids != 0]
            neuron_count = len(neuron_ids)

            for neuron_id in neuron_ids:
                # 创建单个神经元的二进制mask
                single_mask = (mask == neuron_id).astype(np.uint8)

                # 提取轮廓 - 使用更鲁棒的参数
                contours, hierarchy = cv2.findContours(
                    single_mask.copy(),
                    cv2.RETR_TREE,  # 检测所有轮廓，包括嵌套的
                    cv2.CHAIN_APPROX_NONE  # 保留所有轮廓点，不压缩
                )

                if len(contours) == 0:
                    continue

                # 收集所有轮廓点（处理多轮廓/嵌套轮廓）
                all_segments = []
                for cnt in contours:
                    # 过滤过小的轮廓（去除噪点）
                    if cv2.contourArea(cnt) < min_contour_area:
                        continue

                    # 转换为COCO格式：[x1,y1,x2,y2,x3,y3,...]
                    cnt = cnt.reshape(-1).tolist()
                    # 确保是偶数个点（x,y成对）且至少3个点（6个数值）
                    if len(cnt) % 2 == 0 and len(cnt) >= 6:
                        all_segments.append([float(p) for p in cnt])

                if not all_segments:
                    continue

                # 计算边界框 [x, y, width, height]
                x, y, w, h = cv2.boundingRect(contours[0])

                # 计算面积（使用像素计数更准确）
                area = float(np.sum(single_mask))

                # 创建标注信息（多边形格式）
                annotation = {
                    "id": current_annotation_id,
                    "image_id": current_image_id,
                    "category_id": category_id,
                    "segmentation": all_segments,  # 多边形格式
                    "area": area,
                    "bbox": [float(x), float(y), float(w), float(h)],
                    "iscrowd": 0,
                    "neuron_id": int(neuron_id)  # 保留原始神经元ID
                }

                coco_dict["annotations"].append(annotation)
                current_annotation_id += 1

            # 更新计数
            current_image_id += 1
            processed_count += 1
            print(
                f"已处理：{image_file} | 神经元数量：{neuron_count} | 有效标注：{current_annotation_id - start_annotation_id}")

        except Exception as e:
            print(f"错误：处理 {image_file} 时发生异常 - {str(e)}，跳过")
            skipped_count += 1
            continue

    # 4. 保存JSON文件
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)  # 确保输出目录存在
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(coco_dict, f, indent=2, ensure_ascii=False)

    # 5. 输出统计信息
    print("\n========== 批量转换完成 ==========")
    print(f"总图片数：{len(image_files)}")
    print(f"成功处理：{processed_count} 张")
    print(f"跳过/失败：{skipped_count} 张")
    print(f"总标注数：{len(coco_dict['annotations'])}")
    print(f"COCO JSON文件已保存至：{output_json_path}")

# -------------------------- 示例使用 --------------------------
if __name__ == "__main__":
    # 配置文件路径
    MASK_PATH = "F:/Data/NeurIPS22-CellSeg/test_labels/cell_00800_label.tiff"  # mask图像路径 (uint8/uint16)
    IMAGE_PATH = "F:/Data/NeurIPS22-CellSeg/test_images/cell_00800.png"  # 原始图像路径
    # OUTPUT_JSON = "neuron_coco_annotations.json"  # 输出JSON路径

    # 执行转换
    # mask2coco(
    #     mask_path=MASK_PATH,
    #     image_path=IMAGE_PATH,
    #     output_json_path=OUTPUT_JSON,
    #     image_id=1
    # )

    # mask2coco_polygon(
    #     mask_path=MASK_PATH,
    #     image_path=IMAGE_PATH,
    #     output_json_path=OUTPUT_JSON,
    #     image_id=1
    # )

    IMAGES_DIR = "D:/new/Data/kaggle/cell1/dataset/val/images"  # 图片文件夹
    MASKS_DIR = "D:/new/Data/kaggle/cell1/dataset/val/masks"  # 掩码文件夹
    OUTPUT_JSON = "D:/new/Data/kaggle/cell1/dataset/val.json"  # 输出JSON路径
    # 执行批量转换
    batch_mask2coco_polygon(
        images_dir=IMAGES_DIR,
        masks_dir=MASKS_DIR,
        output_json_path=OUTPUT_JSON,
        category_name="neuron",  # 类别名称
        min_contour_area=1.0,  # 过滤小于1像素的噪点
        image_suffixes=[".png", ".tiff"],  # 支持的图片后缀
        mask_suffixes=[".tiff", ".png"]  # 支持的掩码后缀
    )
