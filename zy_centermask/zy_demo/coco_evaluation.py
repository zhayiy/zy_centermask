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

t = {"green":{"c":"g","classes":"cell_1","channel":1,"mean":[0.7391,34.1505,3.0670]},
            "red":{"c":"r","classes":"cell_3","channel":0,"mean":[45.1067,0.2732,0.1845]},
            "yellow":{"c":"y","classes":"cell_2","channel":0,"mean":[10.7172,5.0666,0.3163]}}
c = t[color]["c"]
channel = t[color]["channel"]
mean = t[color]["mean"]
classes = t[color]["classes"]

CONFIG_PATH = f"D:/new/centermask2-master/output_cytodark0/V-34-eSE-FPN-5650-res4/config.yaml"       # {color}
MODEL_WEIGHTS = f"D:/new/centermask2-master/output_cytodark0/V-34-eSE-FPN-5650-res4/model_final.pth"   #bifpn 9999 good   FPN 14999good

data = "train"

json_test = f"D:/new/Data/cytoDArk0/20x/256x256/split/{data}_coco.json"
image_test = f"D:/new/Data/cytoDArk0/20x/256x256/split/{data}_images"
# json_test = f"D:/new/Data/annotations/a_{c}_test.json"
# image_test = f"D:/new/Data/{color}/{color}/test/images/"

# json_train = f"D:/new/Data/annotations/a_{c}.json"
# image_train = f"D:/new/Data/{color}/{color}/trainval/images/"

# json_test = f"D:/new/Data/annotations/test.json"
# image_test = f"D:/new/Data/channel_data/test"

# json_test = f"D:/new/Data/annotations/train_aug.json"
# image_test = f"D:/new/Data/channel_data/augmented_train"

# 元数据配置
# DatasetCatalog.register("train", lambda: load_coco_json(json_train,image_train,"train"))
# metadata = MetadataCatalog.get("train").set(thing_classes=[f"{classes}"])     # {classes},cell,neuron

DatasetCatalog.register("test", lambda: load_coco_json(json_test,image_test,"test"))
metadata = MetadataCatalog.get("test").set(thing_classes=[f"neuron"])


# 加载配置
cfg = get_cfg()
cfg.merge_from_file(CONFIG_PATH)
cfg.MODEL.WEIGHTS = MODEL_WEIGHTS
# cfg.MODEL.ROI_HEADS.SCORE_THRESH_TEST = 0.3
# cfg.MODEL.ROI_HEADS.IOU_THRESHOLDS = [0.5]  # ADD
# cfg.MODEL.ROI_HEADS.NMS_THRESH_TEST = 0.5  # ADD
#
# cfg.MODEL.FCOS.INFERENCE_TH_TEST = 0.3
# cfg.MODEL.FCOS.INFERENCE_TH_TRAIN = 0.3
# cfg.MODEL.FCOS.NMS_TH = 0.5

cfg.MODEL.DEVICE = "cuda"  # cpu/cuda
predictor = DefaultPredictor(cfg)

evaluator = COCOEvaluator("test", output_dir="output")
val_loader = build_detection_test_loader(cfg, "test")
# evaluator = COCOEvaluator("train", output_dir="output")
# val_loader = build_detection_test_loader(cfg, "train")
print(inference_on_dataset(predictor.model, val_loader, evaluator))