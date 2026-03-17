import os
import json
import cv2
import numpy as np
import random
from tqdm import tqdm

# ===================== 配置参数（根据需求修改） =====================
# 原始数据路径
RAW_IMAGE_DIR = r"D:/new/Data/channel_data/train"  # 原始图片文件夹
RAW_JSON_PATH = r"D:/new/Data/annotations/train.json"  # 原始COCO JSON文件

# 增强后数据保存路径
AUG_IMAGE_DIR = r"D:/new/Data/channel_data/augmented_train"  # 增强图片保存目录
AUG_JSON_PATH = r"D:/new/Data/annotations/train_aug.json"  # 增强后JSON保存路径

# 增强配置（True=开启，False=关闭；可调整概率/范围）
AUG_CONFIG = {
    "horizontal_flip": {"prob": 0.8},  # 随机水平翻转（概率50%）
    "vertical_flip": {"prob": 0.6},  # 随机垂直翻转（概率30%）
    "rotation": {"prob": 0.7, "angle_range": (-10, 10)},  # 随机旋转±15度（概率40%）
    "scale": {"prob": 0.4, "scale_range": (0.8, 1.2)},  # 随机缩放0.8-1.2倍（概率40%）
    "translate": {"prob": 0.5, "dx_range": (-0.05, 0.05), "dy_range": (-0.05, 0.05)}  # 随机平移（概率30%）
}

# 其他配置
MERGE_RAW_DATA = True  # 是否合并原始数据+增强数据（False=仅保存增强数据）
RANDOM_SEED = 42  # 随机种子（保证增强结果可复现）


# ===================== 核心增强函数 =====================
class COCODataAugmenter:
    def __init__(self, raw_image_dir, raw_json_path, aug_config, random_seed=42):
        self.raw_image_dir = raw_image_dir
        self.raw_json_path = raw_json_path
        self.aug_config = aug_config
        self.random_seed = random_seed
        random.seed(random_seed)
        np.random.seed(random_seed)

        # 加载原始COCO数据
        with open(raw_json_path, "r", encoding="utf-8") as f:
            self.coco_data = json.load(f)

        # 构建图片ID到图片信息的映射
        self.img_id_to_info = {img["id"]: img for img in self.coco_data["images"]}
        # 构建图片ID到标注的映射
        self.img_id_to_anns = {}
        for ann in self.coco_data["annotations"]:
            img_id = ann["image_id"]
            if img_id not in self.img_id_to_anns:
                self.img_id_to_anns[img_id] = []
            self.img_id_to_anns[img_id].append(ann)

        # 初始化增强后的数据容器
        self.aug_images = []
        self.aug_annotations = []
        # 记录最大ID（避免重复）
        self.max_img_id = max([img["id"] for img in self.coco_data["images"]]) if self.coco_data["images"] else 0
        self.max_ann_id = max([ann["id"] for ann in self.coco_data["annotations"]]) if self.coco_data[
            "annotations"] else 0

    def _load_image(self, img_path):
        """加载图片（BGR格式）"""
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"无法读取图片：{img_path}")
        return img

    def _augment_image(self, img):
        """对单张图片执行增强，返回增强后的图片+变换矩阵"""
        h, w = img.shape[:2]
        transform_matrix = np.eye(3)  # 初始变换矩阵（单位矩阵）

        # 1. 随机水平翻转
        if self.aug_config["horizontal_flip"]["prob"] > random.random():
            img = cv2.flip(img, 1)
            # 构建水平翻转变换矩阵
            flip_mat = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]])
            transform_matrix = flip_mat @ transform_matrix

        # 2. 随机垂直翻转
        if self.aug_config["vertical_flip"]["prob"] > random.random():
            img = cv2.flip(img, 0)
            # 构建垂直翻转变换矩阵
            flip_mat = np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]])
            transform_matrix = flip_mat @ transform_matrix

        # 3. 随机旋转
        if self.aug_config["rotation"]["prob"] > random.random():
            angle = random.uniform(*self.aug_config["rotation"]["angle_range"])
            # 旋转中心为图片中心
            rot_mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            # 转换为3x3矩阵
            rot_mat_3x3 = np.eye(3)
            rot_mat_3x3[:2, :] = rot_mat
            transform_matrix = rot_mat_3x3 @ transform_matrix
            # 执行旋转
            img = cv2.warpAffine(img, rot_mat, (w, h), flags=cv2.INTER_LINEAR)

        # 4. 随机缩放
        if self.aug_config["scale"]["prob"] > random.random():
            scale = random.uniform(*self.aug_config["scale"]["scale_range"])
            # 缩放中心为图片中心
            scale_mat = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
            scale_mat_3x3 = np.eye(3)
            scale_mat_3x3[:2, :] = scale_mat
            transform_matrix = scale_mat_3x3 @ transform_matrix
            # 执行缩放
            img = cv2.warpAffine(img, scale_mat, (w, h), flags=cv2.INTER_LINEAR)

        # 5. 随机平移
        if self.aug_config["translate"]["prob"] > random.random():
            dx = random.uniform(*self.aug_config["translate"]["dx_range"]) * w
            dy = random.uniform(*self.aug_config["translate"]["dy_range"]) * h
            trans_mat = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]])
            transform_matrix = trans_mat @ transform_matrix
            # 执行平移
            img = cv2.warpAffine(img, trans_mat[:2, :], (w, h), flags=cv2.INTER_LINEAR)

        return img, transform_matrix

    def _transform_annotation(self, ann, transform_matrix, img_w, img_h):
        """变换标注（bbox/segmentation）"""
        aug_ann = ann.copy()
        aug_ann["id"] = self.max_ann_id + 1
        self.max_ann_id += 1

        # 1. 变换bbox（COCO格式：x, y, w, h → 转换为四个顶点再变换）
        x, y, w, h = ann["bbox"]
        # bbox四个顶点：(x,y), (x+w,y), (x+w,y+h), (x,y+h)
        bbox_pts = np.array([
            [x, y], [x + w, y], [x + w, y + h], [x, y + h]
        ], dtype=np.float32)
        # 添加齐次坐标（便于矩阵变换）
        bbox_pts_homo = np.hstack([bbox_pts, np.ones((4, 1))])
        # 执行变换
        bbox_pts_aug = (transform_matrix @ bbox_pts_homo.T).T[:, :2]
        # 计算新的bbox（xmin, ymin, w, h）
        xmin = np.min(bbox_pts_aug[:, 0])
        ymin = np.min(bbox_pts_aug[:, 1])
        xmax = np.max(bbox_pts_aug[:, 0])
        ymax = np.max(bbox_pts_aug[:, 1])
        # 限制在图片范围内
        xmin = max(0, xmin)
        ymin = max(0, ymin)
        xmax = min(img_w, xmax)
        ymax = min(img_h, ymax)
        # 更新bbox
        aug_ann["bbox"] = [float(xmin), float(ymin), float(xmax - xmin), float(ymax - ymin)]

        # 2. 变换segmentation（仅处理polygon格式，忽略RLE）
        if "segmentation" in aug_ann and isinstance(aug_ann["segmentation"], list):
            aug_segs = []
            for seg in aug_ann["segmentation"]:
                # seg格式：[x1,y1,x2,y2,...xn,yn]
                seg_pts = np.array(seg).reshape(-1, 2).astype(np.float32)
                # 添加齐次坐标
                seg_pts_homo = np.hstack([seg_pts, np.ones((len(seg_pts), 1))])
                # 执行变换
                seg_pts_aug = (transform_matrix @ seg_pts_homo.T).T[:, :2]
                # 限制在图片范围内
                seg_pts_aug[:, 0] = np.clip(seg_pts_aug[:, 0], 0, img_w)
                seg_pts_aug[:, 1] = np.clip(seg_pts_aug[:, 1], 0, img_h)
                # 转换回列表格式
                aug_segs.append(seg_pts_aug.flatten().tolist())
            aug_ann["segmentation"] = aug_segs

        return aug_ann

    def augment(self, aug_image_dir, aug_json_path, merge_raw_data=True):
        """执行批量增强"""
        # 创建增强图片保存目录
        os.makedirs(aug_image_dir, exist_ok=True)

        # 1. 初始化增强后的数据（可选合并原始数据）
        if merge_raw_data:
            self.aug_images = self.coco_data["images"].copy()
            self.aug_annotations = self.coco_data["annotations"].copy()
        else:
            self.aug_images = []
            self.aug_annotations = []

        # 2. 遍历所有原始图片执行增强
        img_ids = list(self.img_id_to_info.keys())
        for img_id in tqdm(img_ids, desc="数据增强中"):
            img_info = self.img_id_to_info[img_id]
            img_path = os.path.join(self.raw_image_dir, img_info["file_name"])

            # 加载原始图片
            try:
                img = self._load_image(img_path)
            except Exception as e:
                print(f"⚠️ 跳过图片 {img_path}：{e}")
                continue
            h, w = img.shape[:2]

            # 执行图片增强
            aug_img, transform_mat = self._augment_image(img)

            # 3. 生成增强图片信息
            self.max_img_id += 1
            aug_img_name = f"{img_info['file_name'][:-4]}_aug_{self.max_img_id}.png"
            aug_img_path = os.path.join(aug_image_dir, aug_img_name)
            # 保存增强图片
            cv2.imwrite(aug_img_path, aug_img)

            # 构建增强图片的信息
            aug_img_info = {
                "id": self.max_img_id,
                "file_name": aug_img_name,
                "width": w,
                "height": h,
                "license": img_info.get("license", 0),
                "flickr_url": img_info.get("flickr_url", ""),
                "coco_url": img_info.get("coco_url", ""),
                "date_captured": img_info.get("date_captured", "")
            }
            self.aug_images.append(aug_img_info)

            # 4. 变换标注
            if img_id in self.img_id_to_anns:
                for ann in self.img_id_to_anns[img_id]:
                    aug_ann = self._transform_annotation(ann, transform_mat, w, h)
                    aug_ann["image_id"] = self.max_img_id  # 关联到增强后的图片ID
                    self.aug_annotations.append(aug_ann)

        # 5. 构建最终的COCO数据
        aug_coco_data = {
            "info": self.coco_data.get("info", {}),
            "licenses": self.coco_data.get("licenses", []),
            "categories": self.coco_data.get("categories", []),
            "images": self.aug_images,
            "annotations": self.aug_annotations
        }

        # 6. 保存增强后的JSON文件
        with open(aug_json_path, "w", encoding="utf-8") as f:
            json.dump(aug_coco_data, f, ensure_ascii=False, indent=2)

        print(f"\n✅ 数据增强完成！")
        print(
            f"📸 增强图片保存至：{aug_image_dir}（共{len(self.aug_images) - (len(self.coco_data['images']) if merge_raw_data else 0)}张）")
        print(f"📝 增强标注保存至：{aug_json_path}（图片数：{len(self.aug_images)}，标注数：{len(self.aug_annotations)}）")

# 多次增强配置
MULTI_AUG_CONFIG = {
    "aug_times_per_image": 3,  # 每张原始图片生成3张增强版本（可改5/10）
    "merge_raw_data": True,    # 是否合并原始数据+增强数据（训练建议True）
    "random_seed": 42          # 随机种子（保证增强结果可复现）
}

# 单张图片的增强策略（可调整概率/范围，适配神经元小目标）
SINGLE_AUG_CONFIG = {
    "horizontal_flip": {"prob": 0.6},          # 水平翻转（概率60%）
    "vertical_flip": {"prob": 0.2},            # 垂直翻转（概率20%，神经元少用）
    "rotation": {"prob": 0.5, "angle_range": (-10, 10)},  # 小角度旋转±10度
    "scale": {"prob": 0.5, "scale_range": (0.7, 1.3)},    # 缩放0.7-1.3倍
    "translate": {"prob": 0.4, "dx_range": (-0.08, 0.08), "dy_range": (-0.08, 0.08)},  # 小幅平移
    "random_crop": {"prob": 0.3, "crop_ratio": (0.85, 0.95)},  # 随机裁剪（保留85-95%区域）
    "brightness": {"prob": 0.3, "delta": (-15, 15)}  # 亮度调整（避免过暗/过亮）
}

# ===================== 多次增强核心类 =====================
class MultiCOCOAugmenter:
    def __init__(self, raw_img_dir, raw_json_path, multi_aug_cfg, single_aug_cfg):
        self.raw_img_dir = raw_img_dir
        self.raw_json_path = raw_json_path
        self.multi_aug_cfg = multi_aug_cfg
        self.single_aug_cfg = single_aug_cfg

        # 固定随机种子
        random.seed(multi_aug_cfg["random_seed"])
        np.random.seed(multi_aug_cfg["random_seed"])

        # 加载原始COCO数据
        with open(raw_json_path, "r", encoding="utf-8") as f:
            self.coco_data = json.load(f)

        # 构建映射表
        self.img_id2info = {img["id"]: img for img in self.coco_data["images"]}
        self.img_id2anns = {}
        for ann in self.coco_data["annotations"]:
            img_id = ann["image_id"]
            self.img_id2anns[img_id] = self.img_id2anns.get(img_id, []) + [ann]

        # 初始化ID计数器（避免重复）
        self.max_img_id = max([img["id"] for img in self.coco_data["images"]]) if self.coco_data["images"] else 0
        self.max_ann_id = max([ann["id"] for ann in self.coco_data["annotations"]]) if self.coco_data[
            "annotations"] else 0

        # 增强后数据容器
        self.final_images = []
        self.final_annotations = []
        # 合并原始数据（可选）
        if self.multi_aug_cfg["merge_raw_data"]:
            self.final_images = self.coco_data["images"].copy()
            self.final_annotations = self.coco_data["annotations"].copy()

    def _load_image(self, img_path):
        """加载图片，处理异常"""
        img = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"图片读取失败：{img_path}")
        return img

    def _single_image_augment(self, img):
        """单张图片的增强逻辑，返回增强图+变换矩阵"""
        h, w = img.shape[:2]
        transform_mat = np.eye(3)  # 初始变换矩阵（单位矩阵）
        aug_img = img.copy()

        # 1. 亮度调整（先执行，不影响坐标）
        if self.single_aug_cfg["brightness"]["prob"] > random.random():
            delta = random.uniform(*self.single_aug_cfg["brightness"]["delta"])
            aug_img = cv2.convertScaleAbs(aug_img, alpha=1, beta=delta)

        # 2. 随机裁剪（影响后续所有变换的尺寸）
        crop_mat = np.eye(3)
        if self.single_aug_cfg["random_crop"]["prob"] > random.random():
            crop_ratio = random.uniform(*self.single_aug_cfg["random_crop"]["crop_ratio"])
            new_h = int(h * crop_ratio)
            new_w = int(w * crop_ratio)
            # 随机选择裁剪起始点
            x1 = random.randint(0, w - new_w)
            y1 = random.randint(0, h - new_h)
            # 执行裁剪
            aug_img = aug_img[y1:y1 + new_h, x1:x1 + new_w]
            # 构建裁剪变换矩阵（反向映射：标注坐标→裁剪后坐标）
            crop_mat = np.array([[1, 0, -x1], [0, 1, -y1], [0, 0, 1]])
            transform_mat = crop_mat @ transform_mat
            h, w = new_h, new_w  # 更新尺寸

        # 3. 水平翻转
        if self.single_aug_cfg["horizontal_flip"]["prob"] > random.random():
            aug_img = cv2.flip(aug_img, 1)
            flip_mat = np.array([[-1, 0, w], [0, 1, 0], [0, 0, 1]])
            transform_mat = flip_mat @ transform_mat

        # 4. 垂直翻转
        if self.single_aug_cfg["vertical_flip"]["prob"] > random.random():
            aug_img = cv2.flip(aug_img, 0)
            flip_mat = np.array([[1, 0, 0], [0, -1, h], [0, 0, 1]])
            transform_mat = flip_mat @ transform_mat

        # 5. 随机旋转
        if self.single_aug_cfg["rotation"]["prob"] > random.random():
            angle = random.uniform(*self.single_aug_cfg["rotation"]["angle_range"])
            rot_mat = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1)
            rot_mat_3x3 = np.eye(3)
            rot_mat_3x3[:2, :] = rot_mat
            transform_mat = rot_mat_3x3 @ transform_mat
            aug_img = cv2.warpAffine(aug_img, rot_mat, (w, h), flags=cv2.INTER_LINEAR)

        # 6. 随机缩放
        if self.single_aug_cfg["scale"]["prob"] > random.random():
            scale = random.uniform(*self.single_aug_cfg["scale"]["scale_range"])
            scale_mat = cv2.getRotationMatrix2D((w / 2, h / 2), 0, scale)
            scale_mat_3x3 = np.eye(3)
            scale_mat_3x3[:2, :] = scale_mat
            transform_mat = scale_mat_3x3 @ transform_mat
            aug_img = cv2.warpAffine(aug_img, scale_mat, (w, h), flags=cv2.INTER_LINEAR)

        # 7. 随机平移
        if self.single_aug_cfg["translate"]["prob"] > random.random():
            dx = random.uniform(*self.single_aug_cfg["translate"]["dx_range"]) * w
            dy = random.uniform(*self.single_aug_cfg["translate"]["dy_range"]) * h
            trans_mat = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]])
            transform_mat = trans_mat @ transform_mat
            aug_img = cv2.warpAffine(aug_img, trans_mat[:2, :], (w, h), flags=cv2.INTER_LINEAR)

        return aug_img, transform_mat, h, w

    def _transform_annotation(self, ann, transform_mat, img_w, img_h):
        """变换标注（bbox/segmentation），适配增强后的图片"""
        new_ann = ann.copy()
        self.max_ann_id += 1
        new_ann["id"] = self.max_ann_id

        # 1. 变换bbox（COCO格式：x,y,w,h → 四点变换）
        x, y, bbox_w, bbox_h = ann["bbox"]
        # 转换为四个顶点
        bbox_pts = np.array([
            [x, y], [x + bbox_w, y], [x + bbox_w, y + bbox_h], [x, y + bbox_h]
        ], dtype=np.float32)
        # 齐次坐标变换
        bbox_pts_homo = np.hstack([bbox_pts, np.ones((4, 1))])
        bbox_pts_aug = (transform_mat @ bbox_pts_homo.T).T[:, :2]
        # 计算新bbox（限制在图片范围内）
        xmin = np.clip(np.min(bbox_pts_aug[:, 0]), 0, img_w)
        ymin = np.clip(np.min(bbox_pts_aug[:, 1]), 0, img_h)
        xmax = np.clip(np.max(bbox_pts_aug[:, 0]), 0, img_w)
        ymax = np.clip(np.max(bbox_pts_aug[:, 1]), 0, img_h)
        # 更新bbox
        new_ann["bbox"] = [float(xmin), float(ymin), float(xmax - xmin), float(ymax - ymin)]
        # 过滤无效bbox（宽/高为0）
        if new_ann["bbox"][2] <= 1 or new_ann["bbox"][3] <= 1:
            return None

        # 2. 变换segmentation（仅处理polygon格式）
        if "segmentation" in new_ann and isinstance(new_ann["segmentation"], list):
            new_segs = []
            for seg in new_ann["segmentation"]:
                seg_pts = np.array(seg).reshape(-1, 2).astype(np.float32)
                seg_pts_homo = np.hstack([seg_pts, np.ones((len(seg_pts), 1))])
                seg_pts_aug = (transform_mat @ seg_pts_homo.T).T[:, :2]
                # 裁剪到图片范围内
                seg_pts_aug[:, 0] = np.clip(seg_pts_aug[:, 0], 0, img_w)
                seg_pts_aug[:, 1] = np.clip(seg_pts_aug[:, 1], 0, img_h)
                new_segs.append(seg_pts_aug.flatten().tolist())
            new_ann["segmentation"] = new_segs

        return new_ann

    def run_multi_augment(self):
        """执行多次增强主逻辑"""
        # 创建增强图片目录
        os.makedirs(AUG_IMAGE_DIR, exist_ok=True)

        # 遍历所有原始图片
        raw_img_ids = list(self.img_id2info.keys())
        total_aug_count = 0

        for img_id in tqdm(raw_img_ids, desc="执行多次数据增强"):
            img_info = self.img_id2info[img_id]
            raw_img_path = os.path.join(self.raw_img_dir, img_info["file_name"])

            # 加载原始图片
            try:
                raw_img = self._load_image(raw_img_path)
            except Exception as e:
                print(f"\n⚠️ 跳过图片 {raw_img_path}：{str(e)}")
                continue

            # 对单张图片执行N次增强
            for aug_idx in range(self.multi_aug_cfg["aug_times_per_image"]):
                # 执行单次增强
                aug_img, transform_mat, aug_h, aug_w = self._single_image_augment(raw_img)

                # 生成增强图片名称和路径
                self.max_img_id += 1
                aug_img_name = f"aug_{aug_idx + 1}_{self.max_img_id}_{img_info['file_name']}"
                aug_img_path = os.path.join(AUG_IMAGE_DIR, aug_img_name)

                # 保存增强图片
                cv2.imwrite(aug_img_path, aug_img)

                # 构建增强图片信息
                aug_img_info = {
                    "id": self.max_img_id,
                    "file_name": aug_img_name,
                    "width": aug_w,
                    "height": aug_h,
                    "license": img_info.get("license", 0),
                    "date_captured": img_info.get("date_captured", "")
                }
                self.final_images.append(aug_img_info)

                # 变换标注
                if img_id in self.img_id2anns:
                    for ann in self.img_id2anns[img_id]:
                        new_ann = self._transform_annotation(ann, transform_mat, aug_w, aug_h)
                        if new_ann is not None:
                            new_ann["image_id"] = self.max_img_id
                            self.final_annotations.append(new_ann)

                total_aug_count += 1

        # 保存最终的COCO JSON文件
        final_coco_data = {
            "info": self.coco_data.get("info", {}),
            "licenses": self.coco_data.get("licenses", []),
            "categories": self.coco_data.get("categories", []),
            "images": self.final_images,
            "annotations": self.final_annotations
        }

        with open(AUG_JSON_PATH, "w", encoding="utf-8") as f:
            json.dump(final_coco_data, f, ensure_ascii=False, indent=2)

        # 输出统计信息
        print("\n" + "=" * 60)
        print(f"✅ 多次数据增强完成！")
        print(f"📊 统计信息：")
        print(f"   - 原始图片数：{len(raw_img_ids)}")
        print(f"   - 每张图片增强次数：{self.multi_aug_cfg['aug_times_per_image']}")
        print(f"   - 新增增强图片数：{total_aug_count}")
        print(f"   - 最终总图片数：{len(self.final_images)}")
        print(f"   - 最终总标注数：{len(self.final_annotations)}")
        print(f"💾 增强图片保存至：{AUG_IMAGE_DIR}")
        print(f"💾 增强标注保存至：{AUG_JSON_PATH}")

# ===================== 执行增强 =====================
if __name__ == "__main__":
    # 初始化增强器
    # augmenter = COCODataAugmenter(
    #     raw_image_dir=RAW_IMAGE_DIR,
    #     raw_json_path=RAW_JSON_PATH,
    #     aug_config=AUG_CONFIG,
    #     random_seed=RANDOM_SEED
    # )
    # # 执行增强
    # augmenter.augment(
    #     aug_image_dir=AUG_IMAGE_DIR,
    #     aug_json_path=AUG_JSON_PATH,
    #     merge_raw_data=MERGE_RAW_DATA
    # )

    augmenter = MultiCOCOAugmenter(
        raw_img_dir=RAW_IMAGE_DIR,
        raw_json_path=RAW_JSON_PATH,
        multi_aug_cfg=MULTI_AUG_CONFIG,
        single_aug_cfg=SINGLE_AUG_CONFIG
    )
    # 执行多次增强
    augmenter.run_multi_augment()