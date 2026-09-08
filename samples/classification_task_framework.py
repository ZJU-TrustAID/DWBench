import os
import sys
import copy
import torch
from pathlib import Path
from torchvision import transforms
from datetime import datetime
from itertools import product
from tqdm import tqdm
import argparse

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DWBENCH_DATA_ROOT", PROJECT_ROOT / "data")).expanduser()
ASSET_ROOT = Path(os.environ.get("DWBENCH_ASSET_ROOT", PROJECT_ROOT / "checkpoints")).expanduser()
CLASSIFICATION_EPOCHS = os.environ.get("DWBENCH_CLASSIFICATION_EPOCHS")
sys.path.insert(0, str(PROJECT_ROOT))
from wbench import pipeline, utils


IMAGE_SIZE_CIFAR10 = (3, 32, 32)
IMAGE_SIZE_CIFAR100 = (3, 32, 32)
IMAGE_SIZE_TINYINET = (3, 64, 64)


TIME_STAMP_SCRIPT = datetime.now().strftime('%Y%m%d_%H%M%S')


ALL_TRANSFORMS = {
    "ToTensor": transforms.Compose([
        transforms.ToTensor(),
    ]),
}

ALL_DATASETS = {
    "LocalCIFAR10": {
        "name": str(DATA_ROOT / "cifar10-imagefolder"),
        "is_local": True,
        "args": {},
        "num_classes": 10,
        "image_size": (3, 32, 32),
        "transform_name": "ToTensor"
    },
    "LocalCIFAR100": {
        "name": str(DATA_ROOT / "cifar100-imagefolder"),
        "is_local": True,
        "args": {},
        "num_classes": 100,
        "image_size": (3, 32, 32),
        "transform_name": "ToTensor"
    },
    "TinyImageNet": {
        "name": str(DATA_ROOT / "tiny-imagenet-200"),
        "is_local": True,
        "args": {},
        "num_classes": 200,
        "image_size": (3, 64, 64),
        "transform_name": "ToTensor"
    }
}

ALL_MODELS = {

    "ResNet18": {"name": "resnet18", "args": {"weights": None}},
    "ResNet34": {"name": "resnet34", "args": {"weights": None}},
    "VGG16": {"name": "vgg16", "args": {}},
    "VGG19": {"name": "vgg19", "args": {}},


    "LocalResNet18": {"name": "ResNet", "args": {"num": 18}},
    "LocalVGG16":{"name": "vgg16_bn", "args": {}},
    "LocalViT8": {"name": "ViT", "args": {"model_name": "small", "patch_size": 4}},
    "LocalViT8P8": {"name": "ViT", "args": {"model_name": "small", "patch_size": 8}}
}

ALL_WATERMARKS = {
    "NoWatermark": {
        "name": "NoWatermark",
        "args": {}
    },
    "WANet": {
        "name": "WANet",
        "args": {
            "watermark_rate": 0.1,
            "y_target": 0,
            "noise_rate": 0.05,
            "deform_strength": 0.5,
            "noise_grid_size": 4,
            "grid_rescale": 1,
            "image_size": IMAGE_SIZE_CIFAR10,
        },
    },
    "DVBW": {
        "name": "DVBW",
        "args": {
            "watermark_rate": 0.1,
            "num_classes": 10,
            "image_size": IMAGE_SIZE_CIFAR10,
            "y_target": 0,
            "weight": 0.05,
        },
    },
    "AntiNeuron": {
        "name": "AntiNeuron",
        "args": {
            "watermark_rate": 0.1,
            "hue_key": 60,
            "signature_space_size": 12,
            "recovery_subset_size": 500,
        },
    },
    "DataIsotope": {
        "name": "DataIsotope",
        "args": {
            "tagged_class": 0,
            "watermark_rate": 0.1,
            "image_size": IMAGE_SIZE_CIFAR10,
            "true_weight": 0.2,
            "external_weight": 0.2,
            "num_test": 5000,
            "lambda_threshold": 0.01,
        },
    },
    "UBWP": {
        "name": "UBWP",
        "args": {
            "watermark_rate": 0.1,
            "num_classes": 10,
            "image_size": IMAGE_SIZE_CIFAR10,
            "weight": 0.1,
        },
    },
    "DYTMark": {
        "name": "DYTMark",
        "args": {
            "y_target": 0,
            "watermark_rate": 0.1,
            "adv_model_name": "resnet18",
            "adv_model_params": {
                "num_classes": 10,
            },
            "adv_model_path": str(ASSET_ROOT / "classification" / "resnet18_cifar10.pth"),
            "pgd_steps": 40,
            "pgd_eps": 16./255,
            "image_size": IMAGE_SIZE_CIFAR10,
            "weight": 0.05,
        }
    },
    "LabelConsistent": {
        "name": "LabelConsistent",
        "args": {
            "y_target": 0,
            "watermark_rate": 0.1,
            "adv_model_name": "resnet18",
            "adv_model_params": {"num_classes": 10},
            "adv_model_path": str(ASSET_ROOT / "classification" / "resnet18_cifar10.pth"),
            "amplitude": 32.0 / 255.0,
            "eps": 16.0 / 255.0,
            "alpha": 1.5 / 255.0,
            "steps": 100,
        },
    },
    "RadioActive": {
        "name": "RadioActive",
        "args": {
            "num_classes": 10,
            "watermark_rate": 0.1,
            "epochs": 100,
            "radius": 10,
            "lr": 0.1,
            "lambda_1": 5e-4,
            "lambda_2": 1e-2,
            "use_normalization": False,
        },
    },
    "SleeperAgent": {
        "name": "SleeperAgent",
        "args": {
            "shadow_model_name": "ResNet",
            "shadow_model_args": {"num": 18, "num_classes": 10},
            "shadow_model_ckpt": str(ASSET_ROOT / "classification" / "resnet18_cifar10.pth"),
            "patch": torch.ones((3, 8, 8)),
            "random_patch": False,
            "eps": 16.0 / 255.0,
            "y_target": 0,
            "y_source": 1,
            "poisoned_rate": 0.1,
            "schedule": {
                "craft_iters": 250,
                "retrain_iter_interval": 50,
                "batch_size": 256,
                "num_workers": 4,
                "pretrain_schedule": {
                    "epochs": 40, "lr": 0.1, "weight_decay": 5e-4,
                    "gamma": 0.1, "momentum": 0.9,
                    "milestones": [20, 30], "batch_size": 256,
                    "num_workers": 4,
                },
                "retrain_schedule": {
                    "epochs": 40, "lr": 0.1, "weight_decay": 5e-4,
                    "gamma": 0.1, "momentum": 0.9,
                    "milestones": [20, 30], "batch_size": 256,
                    "num_workers": 4,
                },
            },
        },
    },
    "ImgDuplicate": {
        "name": "ImgDuplicate",
        "args": {
            "owner_data_rate": 0.1,
            "feature_extractor_config": {
                "name": "resnet18",
                "args": {"weights": "DEFAULT"},
            },
            "epsilon": 10,
            "marking_epochs": 90,
            "p_value": 0.05,
            "K_mi": 16,
            "lambda_ft_l2": 1e-2,
            "lambda_l2_img": 5e-4,
        },
    },
}

ALL_EVADERS = {
    "Noevader": {},
    "RCRF": {
        "CIFAR10DataAugmentationWithoutNormalize": {
            "data_img_size": IMAGE_SIZE_CIFAR10[2],
            "random_crop": True,
            "random_horizontal_flip": True
        }
    },
}

ALL_TRAIN_CONFIGS = {
    "SGD_MSLR_507090_100E_512B": {
        "training": {
            "batch_size": 512,
            "epochs": int(CLASSIFICATION_EPOCHS) if CLASSIFICATION_EPOCHS else 100,
            "val_split": 0,
            "log_interval": 5,
            "save_interval": 50
        },
        "optimizer": {
            "type": "SGD",
            "lr": 0.1,
            "momentum": 0.9,
            "weight_decay": 5e-4
        },
        "scheduler": {
            "type": "MultiStepLR",
            "milestones": [50, 70, 90],
            "gamma": 0.1
        },
        "checkpoint": {
            "checkpoint_dir": None,
            "resume_ckpt_path": None,
        },
        "device": "cuda"
    },
    "AdamW_WmCD_200E_512B": {
        "training": {
            "batch_size": 512,
            "epochs": int(CLASSIFICATION_EPOCHS) if CLASSIFICATION_EPOCHS else 200,
            "val_split": 0,
            "log_interval": 5,
            "save_interval": 50
        },
        "optimizer": {
            "type": "AdamW",
            "lr": 5e-4,
            "weight_decay": 1e-3
        },
        "scheduler": {
            "type": "WarmupCosineAnnealingLR",
            "warmup_epochs": 10,
            "T_max": 190,
            "eta_min": 1e-5
        },
        "checkpoint": {
            "checkpoint_dir": None,
            "resume_ckpt_path": None
        },
        "device": "cuda"
    },
}


def run_experiment(exp_config: dict, global_config: dict):
    try:
        d_name = exp_config['dataset']
        m_name = exp_config['model']
        w_name = exp_config['watermark']
        e_name = exp_config['evader']
        tc_name = exp_config['train_config']
        seed = exp_config['seed']

        dataset_lib_entry = ALL_DATASETS[d_name]
        model_lib_entry = ALL_MODELS[m_name]
        watermark_lib_entry = ALL_WATERMARKS[w_name]
        evader_lib_entry = ALL_EVADERS[e_name]
        train_args_lib_entry = ALL_TRAIN_CONFIGS[tc_name]

        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")

        exp_descriptor = f"{timestamp}-{w_name}-{d_name}-{m_name}-{tc_name}-SEED{seed}-{e_name}"

        exp_path = os.path.join(global_config['base_output_dir'], exp_descriptor)
        checkpoints_dir = os.path.join(exp_path, 'checkpoints')
        results_dir = os.path.join(exp_path, 'results')
        saved_dir = os.path.join(exp_path, 'saved')

        for path in [exp_path, checkpoints_dir, results_dir, saved_dir]:
            os.makedirs(path, exist_ok=True)

        print("\n" + "="*80)
        print(f"--- Running Experiment: {exp_descriptor} ---")
        print(f"--- Output will be saved to: {exp_path} ---")
        print("="*80 + "\n")


        is_benign = (w_name == "NoWatermark")

        dataset_config = copy.deepcopy(dataset_lib_entry)
        watermark_config = copy.deepcopy(watermark_lib_entry)
        model_config = copy.deepcopy(model_lib_entry)
        evader_config = copy.deepcopy(evader_lib_entry)
        train_args = copy.deepcopy(train_args_lib_entry)

        transform_name = dataset_lib_entry['transform_name']
        transform = ALL_TRANSFORMS[transform_name]


        watermark_args = watermark_config['args']

        if 'image_size' in watermark_args:
            watermark_args['image_size'] = dataset_config['image_size']
        if 'num_classes' in watermark_args:
            watermark_args['num_classes'] = dataset_config['num_classes']
        watermark_config = {watermark_config['name']:watermark_args}

        model_config['args']['num_classes'] = dataset_config['num_classes']
        if model_config['name'] == "ViT":
            model_config['args']['image_size'] = dataset_config['image_size'][1]
            model_config['args']['n_channels'] = dataset_config['image_size'][0]
        model_config = {model_config['name']: model_config['args']}


        pipeline_params = {
            "data_root": global_config['data_root'],
            "dataset_config": dataset_config,
            "watermark_config": watermark_config,
            "model_config": model_config,
            "evader_config": evader_config,
            "benign_train": is_benign,
            "train_args": train_args,
            "test_args": global_config['test_args'],
            "train_transform": transform,
            "test_transform": transform,
        }

        pipeline_params["train_args"]["checkpoint"]["checkpoint_dir"] = checkpoints_dir

        cpipe = pipeline.ClassificationPipeline(**pipeline_params)

        cpipe.save_pipeline_params(export_dir=results_dir, filename="pipeline_params.json")

        cpipe.data_prepare()


        cpipe.save_processed_datasets(format="image", export_dir=os.path.join(saved_dir, "processed_dataset"))
        cpipe.save_watermarked_datasets(format="image", export_dir=os.path.join(saved_dir, "watermarked_dataset"))

        cpipe.train_model()

        cpipe.save_trained_model(export_dir=checkpoints_dir, checkpoint_name="trained_model.pt")


        cpipe.get_test_result()
        cpipe.save_test_results(export_dir=results_dir)


        cpipe.get_audit_result()
        cpipe.save_audit_results(export_dir=results_dir)

        print(f"\n--- Experiment {exp_descriptor} Finished Successfully! ---\n")

    except Exception as e:
        print("\n" + "!"*80)
        print(f"--- Experiment FAILED: {exp_config} ---")
        print(f"--- Error: {e} ---")
        import traceback
        traceback.print_exc()
        print("!"*80 + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help="Directory for saving experiment results (e.g., './exp_cls')"
    )
    parser.add_argument(
        '--seed',
        type=int,
        required=True,
        help="The seed for the experiment"
    )
    args = parser.parse_args()

    GLOBAL_CONFIG = {
        "data_root": str(DATA_ROOT),
        "base_output_dir": str(Path(args.output_dir).expanduser()),
        "benign_checkpoints": None,
        "test_args": {
            "batch_size": 256,
            "device": "cuda",
            "save_results": False,
            "save_path": None
        }
    }

    DATASET_NAMES_TO_RUN = ["LocalCIFAR10"]
    WATERMARK_NAMES_TO_RUN = ["DVBW"]
    EVADER_NAMES_TO_RUN = ["RCRF"]
    MODEL_TRAIN_CONFIG_PAIRS = [

        ("LocalResNet18", "SGD_MSLR_507090_100E_512B"),
        ("LocalVGG16", "SGD_MSLR_507090_100E_512B"),
        ("LocalViT8", "AdamW_WmCD_200E_512B")
    ]


    experiment_plan_product = list(product(
        DATASET_NAMES_TO_RUN,
        MODEL_TRAIN_CONFIG_PAIRS,
        WATERMARK_NAMES_TO_RUN,
        EVADER_NAMES_TO_RUN,
    ))

    experiment_plan = [
        (d, m, w, e, tc)
        for (d, (m, tc), w, e) in experiment_plan_product
    ]

    print(f"Total experiments to run: {len(experiment_plan)}")
    print("Experiment Plan:")
    for plan in experiment_plan:
        print(f"  - {plan}")

    for i, (d_name, m_name, w_name, e_name, tc_name) in enumerate(tqdm(experiment_plan, desc="Overall Progress")):
        current_seed = args.seed
        utils.set_seed(current_seed)

        exp_config = {
            'dataset': d_name,
            'model': m_name,
            'watermark': w_name,
            'evader': e_name,
            'train_config': tc_name,
            'seed': current_seed
        }
        run_experiment(exp_config, GLOBAL_CONFIG)

if __name__ == "__main__":
    main()
