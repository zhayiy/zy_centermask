import os
import json
from typing import Dict, List, Tuple

import numpy as np
import torch
import pandas as pd

from detectron2.data import DatasetCatalog, MetadataCatalog, build_detection_test_loader
from detectron2.data.datasets import load_coco_json
from detectron2.checkpoint import DetectionCheckpointer
from detectron2.engine import DefaultTrainer
from detectron2.structures import Boxes, BitMasks
from detectron2.structures.boxes import pairwise_iou as box_pairwise_iou

from centermask.config import get_cfg

# pycocotools 用于把 COCO segmentation（poly/RLE）转 mask
from pycocotools import mask as maskUtils


# -----------------------------
# Dataset 注册（只用于 loader 读图，不依赖它产 GT instances）
# -----------------------------
def register_dataset_if_needed(dataset_name: str, json_path: str, image_root: str):
    if dataset_name in DatasetCatalog.list():
        return
    DatasetCatalog.register(dataset_name, lambda: load_coco_json(json_path, image_root, dataset_name))
    MetadataCatalog.get(dataset_name).set(thing_classes=["cell_2"])


# -----------------------------
# COCO GT 读取与自动类别映射（不改原文件）
# -----------------------------
def load_coco_gt_cache(json_path: str) -> Tuple[Dict[int, dict], Dict[int, List[dict]], Dict[str, int]]:
    """
    返回：
      images_by_id: image_id -> image_info(dict with file_name/height/width)
      anns_by_image: image_id -> list[ann]
      file_to_image_id: file_name -> image_id (用于 loader 没给 image_id 的 fallback)
    并做“自动类别映射”：后续评估时我们忽略类别，把所有 ann 当作同一类 cell。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        coco = json.load(f)

    images_by_id: Dict[int, dict] = {}
    file_to_image_id: Dict[str, int] = {}
    for im in coco.get("images", []):
        images_by_id[im["id"]] = im
        # file_name 可能有子目录，后面 fallback 会做 basename 对齐
        file_to_image_id[im["file_name"]] = im["id"]
        file_to_image_id[os.path.basename(im["file_name"])] = im["id"]

    anns_by_image: Dict[int, List[dict]] = {}
    for ann in coco.get("annotations", []):
        # 自动类别映射：不管 ann["category_id"] 是多少，都视为同一类
        img_id = ann["image_id"]
        anns_by_image.setdefault(img_id, []).append(ann)

    return images_by_id, anns_by_image, file_to_image_id


def coco_bbox_xywh_to_xyxy(bbox_xywh: List[float]) -> List[float]:
    x, y, w, h = bbox_xywh
    return [x, y, x + w, y + h]


def ann_to_mask(ann: dict, height: int, width: int) -> np.ndarray:
    """
    将 COCO annotation 的 segmentation 转成 HxW 的 uint8 mask（0/1）。
    支持 polygon 和 RLE（compressed/uncompressed）。
    """
    seg = ann.get("segmentation", None)
    if seg is None:
        return np.zeros((height, width), dtype=np.uint8)

    # RLE 格式（dict with counts/size）
    if isinstance(seg, dict) and "counts" in seg:
        rle = seg
        m = maskUtils.decode(rle)
        if m.ndim == 3:
            m = m[:, :, 0]
        return (m > 0).astype(np.uint8)

    # polygon 格式：list[list[float]]
    if isinstance(seg, list):
        rles = maskUtils.frPyObjects(seg, height, width)
        rle = maskUtils.merge(rles)
        m = maskUtils.decode(rle)
        if m.ndim == 3:
            m = m[:, :, 0]
        return (m > 0).astype(np.uint8)

    # 其他格式：当作空
    return np.zeros((height, width), dtype=np.uint8)


def build_gt_instances_for_image(
    image_id: int,
    images_by_id: Dict[int, dict],
    anns_by_image: Dict[int, List[dict]],
) -> Tuple[BitMasks, Boxes]:
    """
    返回该 image_id 的 GT masks 与 GT boxes（都在 CPU 上）。
    """
    im = images_by_id[image_id]
    h, w = int(im["height"]), int(im["width"])
    anns = anns_by_image.get(image_id, [])

    masks = []
    boxes = []
    for ann in anns:
        # 跳过 crowd
        if ann.get("iscrowd", 0) == 1:
            continue

        # bbox
        if "bbox" in ann:
            boxes.append(coco_bbox_xywh_to_xyxy(ann["bbox"]))

        # mask
        m = ann_to_mask(ann, h, w)
        masks.append(m)

    if len(masks) == 0:
        gt_masks = BitMasks(torch.zeros((0, h, w), dtype=torch.bool))
    else:
        mask_tensor = torch.from_numpy(np.stack(masks, axis=0)).to(torch.bool)  # [M,H,W]
        gt_masks = BitMasks(mask_tensor)

    if len(boxes) == 0:
        gt_boxes = Boxes(torch.zeros((0, 4), dtype=torch.float32))
    else:
        gt_boxes = Boxes(torch.tensor(boxes, dtype=torch.float32))

    return gt_masks, gt_boxes


# -----------------------------
# 预测 mask/bbox 的 IoU 与匹配
# -----------------------------
def masks_to_bitmasks(masks, h: int, w: int) -> BitMasks:
    if isinstance(masks, torch.Tensor):
        if masks.dtype != torch.bool:
            masks = masks > 0.5
        return BitMasks(masks)
    raise ValueError("Unsupported pred_masks format. Expect tensor NxHxW.")


def mask_iou_matrix(pred: BitMasks, gt: BitMasks) -> torch.Tensor:
    p = pred.tensor.flatten(1).to(torch.float32)  # [N, HW]
    g = gt.tensor.flatten(1).to(torch.float32)    # [M, HW]
    if p.numel() == 0 or g.numel() == 0:
        return torch.zeros((p.shape[0], g.shape[0]), dtype=torch.float32)
    inter = p @ g.t()
    area_p = p.sum(dim=1).unsqueeze(1)
    area_g = g.sum(dim=1).unsqueeze(0)
    union = area_p + area_g - inter
    iou = inter / torch.clamp(union, min=1.0)
    return iou


def greedy_match(iou_mat: torch.Tensor, iou_th: float) -> Tuple[int, int, int]:
    n_pred, n_gt = iou_mat.shape
    if n_pred == 0 and n_gt == 0:
        return 0, 0, 0
    if n_pred == 0:
        return 0, 0, n_gt
    if n_gt == 0:
        return 0, n_pred, 0

    iou = iou_mat.clone()
    matched_pred = torch.zeros(n_pred, dtype=torch.bool)
    matched_gt = torch.zeros(n_gt, dtype=torch.bool)
    tp = 0

    while True:
        max_val, flat_idx = torch.max(iou.view(-1), dim=0)
        if max_val.item() < iou_th:
            break
        pi = (flat_idx // n_gt).item()
        gi = (flat_idx % n_gt).item()
        if matched_pred[pi] or matched_gt[gi]:
            iou[pi, gi] = 0.0
            continue
        matched_pred[pi] = True
        matched_gt[gi] = True
        tp += 1
        iou[pi, :] = 0.0
        iou[:, gi] = 0.0

    fp = int((~matched_pred).sum().item())
    fn = int((~matched_gt).sum().item())
    return tp, fp, fn


def compute_prf(tp: int, fp: int, fn: int) -> Dict[str, float]:
    p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
    return {"TP": tp, "FP": fp, "FN": fn, "P": p, "R": r, "F1": f1}


# -----------------------------
# 主评估逻辑（不依赖 data["instances"]）
# -----------------------------
@torch.inference_mode()
def eval_fixed_f1(
    cfg,
    model,
    dataset_name: str,
    score_th: float,
    iou_th: float,
    eval_type: str,
    images_by_id: Dict[int, dict],
    anns_by_image: Dict[int, List[dict]],
    file_to_image_id: Dict[str, int],
) -> Dict[str, float]:
    loader = build_detection_test_loader(cfg, dataset_name)

    total_tp = total_fp = total_fn = 0
    n_images = 0

    for batch in loader:
        for data in batch:
            n_images += 1

            # 取 image_id（优先 data["image_id"]，没有则从 file_name 推断）
            if "image_id" in data:
                image_id = int(data["image_id"])
            else:
                fn = os.path.basename(data["file_name"])
                image_id = int(file_to_image_id[fn])

            # 构造 GT（不依赖 mapper）
            gt_masks, gt_boxes = build_gt_instances_for_image(image_id, images_by_id, anns_by_image)

            # 推理
            image = data["image"].to(model.device)
            inputs = [{"image": image, "height": data["height"], "width": data["width"]}]
            outputs = model(inputs)[0]
            inst = outputs["instances"].to("cpu")

            # score 过滤
            if inst.has("scores"):
                inst = inst[inst.scores >= score_th]

            if eval_type == "bbox":
                pred_boxes = inst.pred_boxes if inst.has("pred_boxes") else Boxes(torch.zeros((0, 4)))
                iou_mat = box_pairwise_iou(pred_boxes, gt_boxes) if (len(pred_boxes) and len(gt_boxes)) else torch.zeros((len(pred_boxes), len(gt_boxes)))
            elif eval_type == "segm":
                if inst.has("pred_masks"):
                    pred_masks = masks_to_bitmasks(inst.pred_masks, data["height"], data["width"])
                else:
                    pred_masks = BitMasks(torch.zeros((0, data["height"], data["width"]), dtype=torch.bool))
                iou_mat = mask_iou_matrix(pred_masks, gt_masks)
            else:
                raise ValueError("eval_type must be 'bbox' or 'segm'")

            tp, fp, fn = greedy_match(iou_mat, iou_th)
            total_tp += tp
            total_fp += fp
            total_fn += fn

    out = compute_prf(total_tp, total_fp, total_fn)
    out.update({"score_th": score_th, "iou_th": iou_th, "eval_type": eval_type, "n_images": n_images})
    return out


def main():
    # 1) 注册 dataset（只为了 loader 读图）
    register_dataset_if_needed(DATASET_NAME, JSON_PATH, IMAGE_ROOT)

    # 2) 读 GT（自动类别映射，不改原文件）
    images_by_id, anns_by_image, file_to_image_id = load_coco_gt_cache(JSON_PATH)

    # 3) 加载模型
    cfg = get_cfg()
    cfg.merge_from_file(CONFIG_PATH)
    cfg.MODEL.WEIGHTS = WEIGHTS_PATH
    cfg.MODEL.DEVICE = "cuda"

    model = DefaultTrainer.build_model(cfg)
    model.eval()
    DetectionCheckpointer(model).load(WEIGHTS_PATH)

    # 4) 批量算 F1
    rows = []
    for s_th in SCORE_THRESHOLDS:
        for i_th in IOU_THRESHOLDS:
            print(f"Evaluating {EVAL_TYPE} | score_th={s_th} | iou_th={i_th} ...")
            res = eval_fixed_f1(
                cfg, model,
                dataset_name=DATASET_NAME,
                score_th=s_th,
                iou_th=i_th,
                eval_type=EVAL_TYPE,
                images_by_id=images_by_id,
                anns_by_image=anns_by_image,
                file_to_image_id=file_to_image_id,
            )
            rows.append(res)
            print(res)

    df = pd.DataFrame(rows).sort_values(["iou_th", "score_th"])
    df.to_csv(OUT_CSV, index=False, encoding="utf-8-sig")
    print(f"\nSaved: {OUT_CSV}\n")
    print(df)


if __name__ == "__main__":
    # -----------------------------
    # 你需要改的参数
    # -----------------------------
    CONFIG_PATH = r"D:/new/centermask2-master/output_yellow_aug/V-19-eSE-FPN-6870-GN/config.yaml" # 4175
    WEIGHTS_PATH = r"D:/new/centermask2-master/output_yellow_aug/V-19-eSE-FPN-6870-GN/model_0003205.pth"

    # 不要用 "test" 这种容易冲突的名字
    DATASET_NAME = "yellow_test_f1"

    JSON_PATH = r"D:/new/Data/annotations/a_y_test.json"
    IMAGE_ROOT = r"D:/new/Data/yellow/yellow/test/images"

    # 评估类型：'segm' 或 'bbox'
    EVAL_TYPE = "segm"

    # 固定阈值（可写多个，批量输出）
    SCORE_THRESHOLDS = [0.4,0.45,0.5,0.55,0.6,0.65,0.7,0.75]    #,0.45,0.5,0.55,0.6,0.65,0.7,0.75
    IOU_THRESHOLDS = [0.5]

    # 输出
    OUT_CSV = "eSE-FPN-6870-3205-f1-results.xlsx"

    main()