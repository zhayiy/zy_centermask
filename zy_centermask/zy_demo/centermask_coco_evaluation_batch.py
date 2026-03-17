import os
import re
import math
import glob
import pandas as pd
import matplotlib.pyplot as plt

from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.data.datasets import load_coco_json
from detectron2.data import build_detection_test_loader
from detectron2.evaluation import inference_on_dataset
from detectron2.checkpoint import DetectionCheckpointer

from centermask.config import get_cfg
from centermask.evaluation.coco_evaluation import COCOEvaluator
from detectron2.engine import DefaultTrainer

# -------------------------
# 2) 数据集注册（只做一次）
# -------------------------
def register_dataset(json_ann, img_root,REGISTER_NAME,classes):
    if REGISTER_NAME in DatasetCatalog.list():
        return
    DatasetCatalog.register(REGISTER_NAME, lambda: load_coco_json(json_ann, img_root, REGISTER_NAME))
    MetadataCatalog.get(REGISTER_NAME).set(thing_classes=[f"{classes}"])  # 按你的类别改


# -------------------------
# 3) 找到所有 checkpoint 并排序
# -------------------------
def parse_iter_from_name(path: str):
    """
    model_0004999.pth -> 4999
    model_final.pth   -> +inf (放最后)
    """
    base = os.path.basename(path)
    if base == "model_final.pth":
        return float("inf")
    m = re.search(r"model_(\d+)\.pth", base)
    if m:
        return int(m.group(1))
    return None


def list_checkpoints(ckpt_dir: str):
    ckpts = glob.glob(os.path.join(ckpt_dir, "model_*.pth"))

    # 过滤掉奇怪命名
    ckpts2 = []
    for p in ckpts:
        it = parse_iter_from_name(p)
        if it is not None:
            ckpts2.append(p)

    ckpts2.sort(key=lambda p: parse_iter_from_name(p))
    return ckpts2


# -------------------------
# 4) 单个 checkpoint 的评估
# -------------------------
def eval_one_checkpoint(model, cfg, ckpt_path: str):
    # 加载权重
    DetectionCheckpointer(model).load(ckpt_path)

    evaluator = COCOEvaluator(REGISTER_NAME, output_dir=os.path.join(CKPT_DIR, "eval_cache"), distributed=False)
    loader = build_detection_test_loader(cfg, REGISTER_NAME)

    results = inference_on_dataset(model, loader, evaluator)
    # results 形如：{'bbox': {...}, 'segm': {...}} 或 OrderedDict([...])
    return results

# 画图：bbox 与 segm 分开画（更清晰）
def plot_group(df, save_dir,prefix: str, metrics=("AP", "AP50", "AP75")):
    plt.figure()
    for m in metrics:
        plt.plot(df["x"], df[f"{prefix}_{m}"], marker="o", linewidth=1)
    plt.xlabel("Iteration (or order)")
    plt.ylabel("COCO metric")
    plt.title(f"{prefix.upper()} metrics on {REGISTER_NAME}")
    plt.legend([f"{prefix}_{m}" for m in metrics])
    plt.grid(True)
    if metrics[0] == "AP":
        out_png = os.path.join(save_dir, f"{REGISTER_NAME}_{prefix}_AP.png")
    else:
        out_png = os.path.join(save_dir, f"{REGISTER_NAME}_{prefix}_APsize.png")
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    print(f"Saved plot: {out_png}")

# -------------------------
# 5) 主流程：批量评估 + 保存CSV + 画图
# -------------------------
def get_evaluation_metrics(CONFIG_PATH, CKPT_DIR, json_ann, img_root, REGISTER_NAME,final_iter, classes="neuron"):
    register_dataset(json_ann, img_root,REGISTER_NAME,classes)

    cfg = get_cfg()
    cfg.merge_from_file(CONFIG_PATH)
    cfg.MODEL.DEVICE = "cuda"  # 或 "cpu"
    # 注意：我们会每次 load 不同权重，所以这里只是占位
    # cfg.MODEL.WEIGHTS = os.path.join(CKPT_DIR, "model_final.pth")

    model = DefaultTrainer.build_model(cfg)
    model.eval()

    ckpts = list_checkpoints(CKPT_DIR)
    if not ckpts:
        raise FileNotFoundError(f"No checkpoints found in {CKPT_DIR}")

    rows = []
    for i, ckpt in enumerate(ckpts, 1):
        it = parse_iter_from_name(ckpt)
        tag = "final" if math.isinf(it) else str(it)
        print(f"\n[{i}/{len(ckpts)}] Evaluating: {os.path.basename(ckpt)}")
        res = eval_one_checkpoint(model, cfg, ckpt)
        # 兼容 OrderedDict/普通dict
        bbox = res.get("bbox", {})
        segm = res.get("segm", {})
        row = {
            "ckpt": os.path.basename(ckpt),"iter": int(final_iter) if math.isinf(it) else int(it),
            # bbox
            "bbox_AP":  bbox.get("AP",  float("nan")),"bbox_AP50": bbox.get("AP50", float("nan")),"bbox_AP75": bbox.get("AP75", float("nan")),
            "bbox_APs": bbox.get("APs", float("nan")),"bbox_APm": bbox.get("APm", float("nan")),"bbox_APl": bbox.get("APl", float("nan")),
            "bbox_AR1": bbox.get("AR1", float("nan")), "bbox_AR20": bbox.get("AR20", float("nan")),"bbox_AR100": bbox.get("AR100", float("nan")),
            "bbox_ARs": bbox.get("ARs", float("nan")), "bbox_ARm": bbox.get("ARm", float("nan")),"bbox_ARl": bbox.get("ARl", float("nan")),
            # segm
            "segm_AP":  segm.get("AP",  float("nan")),"segm_AP50": segm.get("AP50", float("nan")),"segm_AP75": segm.get("AP75", float("nan")),
            "segm_APs": segm.get("APs", float("nan")),"segm_APm": segm.get("APm", float("nan")),"segm_APl": segm.get("APl", float("nan")),
            "segm_AR1": bbox.get("AR1", float("nan")), "segm_AR20": bbox.get("AR20", float("nan")),"segm_AR100": bbox.get("AR100", float("nan")),
            "segm_ARs": bbox.get("ARs", float("nan")), "segm_ARm": bbox.get("ARm", float("nan")),"segm_ARl": bbox.get("ARl", float("nan")),
        }
        rows.append(row)
    df = pd.DataFrame(rows)
    # 迭代轴：iter（final 放最后），如果 iter 缺失就用序号
    df["x"] = df["iter"]
    if df["x"].isna().all():
        df["x"] = range(len(df))

    CUSTOM_DIR = "eval_results"
    save_dir = os.path.join(CKPT_DIR, CUSTOM_DIR)
    # 先创建目录（不存在则创建，多层目录也支持）
    os.makedirs(save_dir, exist_ok=True)
    out_csv = os.path.join(save_dir, f"eval_{REGISTER_NAME}.csv")
    df.to_csv(out_csv, index=False, encoding="utf-8-sig")
    print(f"\nSaved results to: {out_csv}")

    plot_group(df,save_dir,"bbox", metrics=("AP", "AP50", "AP75", "AR100"))
    plot_group(df,save_dir,"segm", metrics=("AP", "AP50", "AP75", "AR100"))

    # 你也可以画 small/medium
    plot_group(df,save_dir,"bbox", metrics=("APs", "APm", "ARs", "ARm"))
    plot_group(df,save_dir,"segm", metrics=("APs", "APm", "ARs", "ARm"))

    plt.show()


if __name__ == "__main__":
    color = "yellow"
    t = {"green": {"c": "g", "classes": "cell_1", "channel": 1, "mean": [0.7391, 34.1505, 3.0670]},
         "red": {"c": "r", "classes": "cell_3", "channel": 0, "mean": [45.1067, 0.2732, 0.1845]},
         "yellow": {"c": "y", "classes": "cell_2", "channel": 0, "mean": [10.7172, 5.0666, 0.3163]}}
    c = t[color]["c"]
    classes = t[color]["classes"]
    dataset_name = "yellow"
    final_iter = 9280  # 迭代的总次数
    CONFIG_PATH = rf"D:/new/centermask2-master/output_{dataset_name}_aug_new/V-34-eSE-FPN-{final_iter}-GN/config.yaml"
    CKPT_DIR = rf"D:/new/centermask2-master/output_{dataset_name}_aug_new/V-34-eSE-FPN-{final_iter}-GN"  # 放 model_*.pth 的目录
    # data_type = "train"
    # json_ann = rf"D:/new/Data/cytoDArk0/20x/256x256/split/{data_type}_coco.json"
    # img_root = rf"D:/new/Data/cytoDArk0/20x/256x256/split/{data_type}_images"
    REGISTER_NAME = f"test"  # e.g. cytodark0_val

    json_ann = f"D:/new/Data/annotations/a_{c}_test.json"
    img_root = f"D:/new/Data/{color}/{color}/{REGISTER_NAME}/images/"
    get_evaluation_metrics(CONFIG_PATH, CKPT_DIR, json_ann, img_root, REGISTER_NAME, final_iter,classes=f"{classes}")
