# -*- coding: utf-8 -*-
import cv2
from detectron2.engine import DefaultPredictor
from centermask.config import get_cfg
from detectron2.utils.visualizer import Visualizer
from detectron2.data import MetadataCatalog, DatasetCatalog
from detectron2.data.datasets import register_coco_instances, load_coco_json
from detectron2.evaluation import COCOEvaluator, inference_on_dataset
from detectron2.data import build_detection_test_loader
import os

color = "yellow"

t = {"green":{"c":"g","classes":"cell_1","channel":1,"mean":34.2956},
            "red":{"c":"r","classes":"cell_3","channel":0,"mean":45.7625},
            "yellow":{"c":"y","classes":"cell_2","channel":0,"mean":10.6235}}
c = t[color]["c"]
channel = t[color]["channel"]
mean = t[color]["mean"]
classes = t[color]["classes"]

CONFIG_PATH = f"D:/new/centermask2-master/output_{color}_channel/R-50-FPN-ms-3x/config.yaml"
MODEL_WEIGHTS = f"D:/new/centermask2-master/output_{color}_channel/R-50-FPN-ms-3x/model_final.pth"
INPUT_IMAGE_DIR = f"D:/new/Data/{color}/{color}/test/images/"  # 存放所有测试图片的文件夹
OUTPUT_RESULT_DIR = f"D:/new/Data/{color}/infer_results/"  # 推理结果保存的文件夹

json_test = f"E:/Data/annotations/a_{c}_test.json"
image_test = f"E:/Data/{color}/channel_{channel}_mean_{mean}"

#
## 创建保存文件夹
# if not os.path.exists(OUTPUT_RESULT_DIR):
#     os.makedirs(OUTPUT_RESULT_DIR)

# 加载配置
cfg = get_cfg()
cfg.merge_from_file(CONFIG_PATH)
cfg.MODEL.WEIGHTS = MODEL_WEIGHTS
cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
# cfg.MODEL.ROI_HEADS.IOU_THRESHOLDS = [0.5]  # ADD
# cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5  # ADD
#
# cfg.MODEL.FCOS.INFERENCE_TH_TEST = 0.3
# cfg.MODEL.FCOS.INFERENCE_TH_TRAIN = 0.3
# cfg.MODEL.FCOS.NMS_TH = 0.5

cfg.MODEL.DEVICE = "cuda"  # cpu/cuda
predictor = DefaultPredictor(cfg)

# 元数据配置
DatasetCatalog.register("test", lambda: load_coco_json(json_test,image_test,"test"))
metadata = MetadataCatalog.get(cfg.DATASETS.TEST[0]).set(thing_classes=[f"{classes}"])

# 遍历文件夹下所有图片
for img_name in os.listdir(INPUT_IMAGE_DIR):
    if img_name.endswith((".jpg", ".png", ".jpeg")):
        img_path = os.path.join(INPUT_IMAGE_DIR, img_name)
        im = cv2.imread(img_path)
        if im is None:
            continue
        # 执行推理
        outputs = predictor(im)
        # 可视化
        v = Visualizer(im[:, :, ::-1], metadata=metadata, scale=1.0)
        out = v.draw_instance_predictions(outputs["instances"].to("cpu"))
        # 保存结果
        save_path = os.path.join(OUTPUT_RESULT_DIR, img_name)
        cv2.imwrite(save_path, out.get_image()[:, :, ::-1])
        print(f"已完成推理: {img_name} -> {save_path}")

print("✅ 所有图片推理完成！")


# evaluator = COCOEvaluator("test", output_dir="output")
# val_loader = build_detection_test_loader(cfg, "test")
# print(inference_on_dataset(predictor.model, val_loader, evaluator))