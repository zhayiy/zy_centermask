# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
# Modified by Youngwan Lee (ETRI), 2020. All Rights Reserved.
import logging
import os
from collections import OrderedDict
import torch

import detectron2.utils.comm as comm
from detectron2.data import MetadataCatalog
from detectron2.engine import DefaultTrainer, default_argument_parser, default_setup, hooks, launch
from detectron2.evaluation import (
    # CityscapesInstanceEvaluator,
    # CityscapesSemSegEvaluator,
    # COCOEvaluator,
    COCOPanopticEvaluator,
    DatasetEvaluators,
    LVISEvaluator,
    PascalVOCDetectionEvaluator,
    SemSegEvaluator,
    verify_results,
)
from centermask.evaluation import (
    COCOEvaluator,
    CityscapesInstanceEvaluator,
    CityscapesSemSegEvaluator
)
from detectron2.modeling import GeneralizedRCNNWithTTA
from detectron2.checkpoint import DetectionCheckpointer
from centermask.config import get_cfg

################################## new add ################################
from detectron2.data.datasets import register_coco_instances, load_coco_json
from detectron2.data import MetadataCatalog, DatasetCatalog

class Trainer(DefaultTrainer):
    """
    This is the same Trainer except that we rewrite the
    `build_train_loader` method.
    """
    @classmethod
    def build_evaluator(cls, cfg, dataset_name, output_folder=None):
        """
        Create evaluator(s) for a given dataset.
        This uses the special metadata "evaluator_type" associated with each builtin dataset.
        For your own dataset, you can simply create an evaluator manually in your
        script and do not have to worry about the hacky if-else logic here.
        """
        if output_folder is None:
            output_folder = os.path.join(cfg.OUTPUT_DIR, "inference")
        evaluator_list = []
        evaluator_type = MetadataCatalog.get(dataset_name).evaluator_type
        if evaluator_type in ["sem_seg", "coco_panoptic_seg"]:
            evaluator_list.append(
                SemSegEvaluator(
                    dataset_name,
                    distributed=True,
                    output_dir=output_folder,
                )
            )
        if evaluator_type in ["coco", "coco_panoptic_seg"]:
            evaluator_list.append(COCOEvaluator(dataset_name, output_dir=output_folder))
        if evaluator_type == "coco_panoptic_seg":
            evaluator_list.append(COCOPanopticEvaluator(dataset_name, output_folder))
        if evaluator_type == "cityscapes_instance":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesInstanceEvaluator(dataset_name)
        if evaluator_type == "cityscapes_sem_seg":
            assert (
                torch.cuda.device_count() >= comm.get_rank()
            ), "CityscapesEvaluator currently do not work with multiple machines."
            return CityscapesSemSegEvaluator(dataset_name)
        elif evaluator_type == "pascal_voc":
            return PascalVOCDetectionEvaluator(dataset_name)
        elif evaluator_type == "lvis":
            return LVISEvaluator(dataset_name, output_dir=output_folder)
        if len(evaluator_list) == 0:
            raise NotImplementedError(
                "no Evaluator for the dataset {} with the type {}".format(
                    dataset_name, evaluator_type
                )
            )
        elif len(evaluator_list) == 1:
            return evaluator_list[0]
        return DatasetEvaluators(evaluator_list)

    @classmethod
    def test_with_TTA(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA
        # Only support some R-CNN models.
        logger.info("Running inference with test-time augmentation ...")
        model = GeneralizedRCNNWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res

    def test_with_TT(cls, cfg, model):
        logger = logging.getLogger("detectron2.trainer")
        # In the end of training, run an evaluation with TTA
        # Only support some R-CNN models.
        logger.info("Running inference with test-time augmentation ...")
        model = GeneralizedRCNNWithTTA(cfg, model)
        evaluators = [
            cls.build_evaluator(
                cfg, name, output_folder=os.path.join(cfg.OUTPUT_DIR, "inference_TTA")
            )
            for name in cfg.DATASETS.TEST
        ]
        res = cls.test(cfg, model, evaluators)
        res = OrderedDict({k + "_TTA": v for k, v in res.items()})
        return res



def setup(args,pixel_mean,std):
    """
    Create configs and perform basic setups.
    """
    cfg = get_cfg()
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.MODEL.PIXEL_MEAN = pixel_mean    # ADD  设置像素均值
    cfg.MODEL.PIXEL_STD = std  # ADD  设置像素均值
    cfg.freeze()
    default_setup(cfg, args)
    return cfg


def main(args,pixel_mean,std):
    cfg = setup(args,pixel_mean,std)

    if args.eval_only:
        model = Trainer.build_model(cfg)
        DetectionCheckpointer(model, save_dir=cfg.OUTPUT_DIR).resume_or_load(
            cfg.MODEL.WEIGHTS, resume=args.resume
        )
        res = Trainer.test(cfg, model)
        if cfg.TEST.AUG.ENABLED:
            res.update(Trainer.test_with_TTA(cfg, model))
        if comm.is_main_process():
            verify_results(cfg, res)
        return res

    """
    If you'd like to do anything fancier than the standard training logic,
    consider writing your own training loop or subclassing the trainer.
    """
    trainer = Trainer(cfg)
    trainer.resume_or_load(resume=args.resume)
    # output_folder = os.path.join(cfg.OUTPUT_DIR, "inference_new")
    # evaluator = COCOEvaluator("test", output_dir=output_folder)
    # # 注册验证钩子：每 5000 次迭代执行一次验证       #ADD  register hook cannot write tensorboard
    # trainer.register_hooks([
    #     hooks.EvalHook(
    #         40,  # 每5000次迭代验证一次
    #         lambda: trainer.test(cfg, trainer.model,evaluator)
    #     )
    # ])

    if cfg.TEST.AUG.ENABLED:
        trainer.register_hooks(
            [hooks.EvalHook(0, lambda: trainer.test_with_TTA(cfg, trainer.model))]
        )
    return trainer.train()


if __name__ == "__main__":

    color = "yellow"

    t = {"green":{"c":"g","classes":"cell_1","channel":1,"mean":[0.7391,34.1505,3.0670],"std":[]},
            "red":{"c":"r","classes":"cell_3","channel":0,"mean":[45.1067,0.2732,0.1845],"std":[]},
            "yellow":{"c":"y","classes":"cell_2","channel":0,"mean":[10.7172,5.0666,0.3163],"std":[15.8467,11.6419,1.366]}}
    c = t[color]["c"]
    channel = t[color]["channel"]
    mean = t[color]["mean"]
    std = t[color]["std"]
    classes = t[color]["classes"]

    # json_train = f"D:/new/Data/annotations/a_{c}.json"
    # json_test = f"D:/new/Data/annotations/a_{c}_test.json"
    # image_train = f"D:/new/Data/{color}/{color}/trainval/images"
    # image_test = f"D:/new/Data/{color}/{color}/test/images"

    json_train = f"D:/new/Data/annotations/newspilt_a_{c}_aug.json"
    json_test = f"D:/new/Data/annotations/a_{c}_test.json"
    image_train = f"D:/new/Data/{color}/yellow_aug/images_masks2"
    image_test = f"D:/new/Data/{color}/{color}/test/images"

    # json_train = f"D:/new/Data/annotations/train_aug.json"
    # json_test = f"D:/new/Data/annotations/test.json"
    # image_train = f"D:/new/Data/channel_data/augmented_train"
    # image_test = f"D:/new/Data/channel_data/test"
    # mean = [30.6716,30.6716,30.6716]

    # json_train = f"D:/new/Data/kaggle/cell1/dataset/train.json"
    # json_test = f"D:/new/Data/kaggle/cell1/dataset/val.json"
    # image_train = f"D:/new/Data/kaggle/cell1/dataset/train/images"
    # image_test = f"D:/new/Data/kaggle/cell1/dataset/val/images"
    # mean = [59.7318, 57.6291, 62.2153]

    # json_train = f"D:/new/Data/cytoDArk0/20x/256x256/split/train_coco.json"
    # json_test = f"D:/new/Data/cytoDArk0/20x/256x256/split/val_coco.json"
    # image_train = f"D:/new/Data/cytoDArk0/20x/256x256/split/train_images"
    # image_test = f"D:/new/Data/cytoDArk0/20x/256x256/split/val_images"
    # mean = [187.4443, 190.4556, 220.6269]

    DatasetCatalog.register("train", lambda: load_coco_json(json_train,image_train,"train"))
    DatasetCatalog.register("test", lambda: load_coco_json(json_test,image_test,"test"))

    MetadataCatalog.get("train").set(thing_classes=[f"cell"],json_file=json_train,image_root=image_train)  # {classes},cell,neuron
    MetadataCatalog.get("test").set(thing_classes=[f"{classes}"],json_file=json_test,image_root=image_test,evaluator_type="coco")

    args = default_argument_parser().parse_args()
    # args.config_file = "zy_config/yes/zy_centermask_V_39_eSE_FPN_ms_3x.yaml"
    # args.config_file = "zy_config/yes/zy_centermask_UNetFPN.yaml"
    args.config_file = "zy_config/yes/zy_V_19_eSE_FPN_yellow_lite.yaml"
    # args.resume = True      # 开启续训模式
    pixel_mean = mean   # ADD
    print("Command Line Args:", args)
    launch(
        main,
        args.num_gpus,
        num_machines=args.num_machines,
        machine_rank=args.machine_rank,
        dist_url=args.dist_url,
        # args=(args),
        args=(args, pixel_mean, std),        # ADD
    )
