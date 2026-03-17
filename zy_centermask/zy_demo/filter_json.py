import json
import os
from pathlib import Path
from typing import Set, Dict, List


def filter_coco_json_by_images(
        original_coco_json: str,
        small_images_dir: str,
        output_coco_json: str,
        image_suffixes: List[str] = [".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp"]
):
    """
    从完整的COCO JSON文件中筛选出指定图片文件夹内图片的标注信息，生成新的JSON文件

    参数:
        original_coco_json: str, 原始完整的COCO JSON文件路径
        small_images_dir: str, 小批量图片文件夹路径
        output_coco_json: str, 输出筛选后的COCO JSON文件路径
        image_suffixes: List[str], 支持的图片后缀，用于匹配文件名
    """
    # 1. 读取原始COCO JSON文件
    print(f"正在读取原始COCO JSON文件: {original_coco_json}")
    try:
        with open(original_coco_json, 'r', encoding='utf-8') as f:
            coco_data = json.load(f)
    except FileNotFoundError:
        raise ValueError(f"原始JSON文件不存在: {original_coco_json}")
    except json.JSONDecodeError:
        raise ValueError(f"原始JSON文件格式错误，无法解析: {original_coco_json}")

    # 2. 获取small_images文件夹中的所有图片文件名（去后缀，兼容不同后缀匹配）
    print(f"正在扫描小批量图片文件夹: {small_images_dir}")
    if not os.path.exists(small_images_dir):
        raise ValueError(f"小批量图片文件夹不存在: {small_images_dir}")

    # 存储图片文件名（保留原始文件名，包括后缀，因为COCO的file_name通常带后缀）
    small_image_names: Set[str] = set()
    # 同时存储去后缀的名称，用于兼容不同后缀的情况
    small_image_basenames: Set[str] = set()

    for file in os.listdir(small_images_dir):
        file_path = os.path.join(small_images_dir, file)
        if os.path.isfile(file_path):
            file_suffix = Path(file).suffix.lower()
            if file_suffix in image_suffixes:
                small_image_names.add(file)  # 带后缀的完整文件名
                small_image_basenames.add(os.path.splitext(file)[0])  # 去后缀的名称

    if not small_image_names:
        raise ValueError(f"在 {small_images_dir} 中未找到任何支持的图片文件（支持后缀：{image_suffixes}）")
    print(f"找到小批量图片数量: {len(small_image_names)}")

    # 3. 筛选图片信息：保留small_images中的图片
    print("正在筛选图片信息...")
    filtered_images = []
    # 建立 image_id -> 图片信息 的映射，方便后续筛选标注
    image_id_map: Dict[int, dict] = {}

    for img_info in coco_data.get("images", []):
        file_name = img_info.get("file_name", "")
        # 匹配规则：优先匹配完整文件名，若匹配不到则匹配去后缀的名称
        if file_name in small_image_names:
            filtered_images.append(img_info)
            image_id_map[img_info["id"]] = img_info
        else:
            # 尝试匹配去后缀的名称（应对JSON中file_name和实际文件后缀不一致的情况）
            file_basename = os.path.splitext(file_name)[0]
            if file_basename in small_image_basenames:
                filtered_images.append(img_info)
                image_id_map[img_info["id"]] = img_info

    if not filtered_images:
        raise ValueError("未找到任何匹配的图片信息，请检查文件名是否一致")
    print(f"筛选出匹配的图片数量: {len(filtered_images)}")

    # 4. 筛选标注信息：只保留筛选后图片对应的标注
    print("正在筛选标注信息...")
    filtered_annotations = []
    for ann in coco_data.get("annotations", []):
        image_id = ann.get("image_id")
        if image_id in image_id_map:
            filtered_annotations.append(ann)

    print(f"筛选出匹配的标注数量: {len(filtered_annotations)}")

    # 5. 构建新的COCO JSON数据（保留原有公共信息）
    new_coco_data = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "images": filtered_images,
        "annotations": filtered_annotations,
        "categories": coco_data.get("categories", [])  # 保留所有类别信息
    }

    # 6. 保存新的JSON文件
    print(f"正在保存筛选后的COCO JSON文件: {output_coco_json}")
    # 确保输出目录存在
    os.makedirs(os.path.dirname(output_coco_json), exist_ok=True)
    with open(output_coco_json, 'w', encoding='utf-8') as f:
        json.dump(new_coco_data, f, indent=2, ensure_ascii=False)

    # 7. 输出统计信息
    print("\n========== 筛选完成 ==========")
    print(f"原始JSON - 图片数: {len(coco_data.get('images', []))} | 标注数: {len(coco_data.get('annotations', []))}")
    print(f"筛选后JSON - 图片数: {len(filtered_images)} | 标注数: {len(filtered_annotations)}")
    print(f"新JSON文件已保存至: {output_coco_json}")


# -------------------------- 示例使用 --------------------------
if __name__ == "__main__":
    # 配置文件路径（根据你的实际路径修改）
    ORIGINAL_COCO_JSON = "D:/new/Data/annotations/a_y_test.json"  # 原始完整JSON
    SMALL_IMAGES_DIR = "D:/new/Data/yellow/small_images/test"  # 小批量图片文件夹
    OUTPUT_COCO_JSON = ("D:/new/Data/annotations/a_y_test_small.json")  # 输出筛选后的JSON

    # 执行筛选
    filter_coco_json_by_images(
        original_coco_json=ORIGINAL_COCO_JSON,
        small_images_dir=SMALL_IMAGES_DIR,
        output_coco_json=OUTPUT_COCO_JSON,
        image_suffixes=[".png"]  # 根据你的图片后缀调整
    )