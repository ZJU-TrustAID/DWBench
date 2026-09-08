import os
import sys
import torch
from pathlib import Path
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DWBENCH_DATA_ROOT", PROJECT_ROOT / "data")).expanduser()
OUTPUT_ROOT = Path(os.environ.get("DWBENCH_OUTPUT_ROOT", PROJECT_ROOT / "outputs")).expanduser()
CLASSIFICATION_EPOCHS = int(os.environ.get("DWBENCH_CLASSIFICATION_EPOCHS", "100"))
sys.path.insert(0, str(PROJECT_ROOT))
from wbench import pipeline, utils


OUTPUT_DIR = OUTPUT_ROOT / "classification_sample"
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")
SAVED_DATA_DIR = os.path.join(OUTPUT_DIR, "saved_data")
PROCESSED_IMG_DIR = os.path.join(SAVED_DATA_DIR, "processed_dataset")
WATERMARK_IMG_DIR = os.path.join(SAVED_DATA_DIR, "watermarked_dataset")


utils.set_seed(42)


totensor_transform = transforms.Compose([
    transforms.ToTensor(),
])


pipeline_config = {
    "data_root": str(DATA_ROOT),


    "dataset_config": {
        "name": str(DATA_ROOT / "cifar10-imagefolder"),
        "is_local": True,
        "args": {},
        "num_classes": 10,
        "image_size": (3, 32, 32),
    },


    "model_config": {
        "ResNet": {
            "num": 18,
            "num_classes": 10
        }
    },


    "watermark_config": {
        "DVBW": {
            "watermark_rate": 0.1,
            "num_classes": 10,
            "image_size": (3, 32, 32),
            "y_target": 0,
            "weight": 0.05
        },
    },


    "evader_config": {
        "CIFAR10DataAugmentationWithoutNormalize": {
            "data_img_size": 32,
            "random_crop": True,
            "random_horizontal_flip": True
        }
    },


    "train_args": {
        "training": {
            "batch_size": 512,
            "epochs": CLASSIFICATION_EPOCHS,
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
            "checkpoint_dir": CHECKPOINTS_DIR,
            "resume_ckpt_path": None,
        },
        "device": "cuda"
    },


    "test_args": {
        "batch_size": 256,
        "device": "cuda",
        "save_results": True,
        "save_path": RESULTS_DIR
    },


    "benign_train": False,
    "train_transform": totensor_transform,
    "test_transform": totensor_transform,
}


def main():
    for path in [OUTPUT_DIR, CHECKPOINTS_DIR, RESULTS_DIR, SAVED_DATA_DIR, PROCESSED_IMG_DIR, WATERMARK_IMG_DIR]:
        os.makedirs(path, exist_ok=True)

    print(f"Output dir: {OUTPUT_DIR}")

    cpipe = pipeline.ClassificationPipeline(**pipeline_config)
    cpipe.save_pipeline_params(export_dir=RESULTS_DIR, filename="pipeline_params.json")


    cpipe.data_prepare()

    cpipe.save_processed_datasets(format="image", export_dir=PROCESSED_IMG_DIR)
    cpipe.save_watermarked_datasets(format="image", export_dir=WATERMARK_IMG_DIR)


    cpipe.train_model()
    cpipe.save_trained_model(export_dir=CHECKPOINTS_DIR, checkpoint_name="trained_model.pt")


    test_result = cpipe.get_test_result()
    print("Test Results:", test_result)
    cpipe.save_test_results(export_dir=RESULTS_DIR)

    audit_result = cpipe.get_audit_result()
    print("Audit Results:", audit_result)
    cpipe.save_audit_results(export_dir=RESULTS_DIR)

    print(f"Results saved to {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
