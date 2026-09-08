import os
import sys
import torch
from pathlib import Path
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = Path(os.environ.get("DWBENCH_OUTPUT_ROOT", PROJECT_ROOT / "outputs")).expanduser()
GENERATION_EPOCHS = int(os.environ.get("DWBENCH_GENERATION_EPOCHS", "100"))
sys.path.insert(0, str(PROJECT_ROOT))
from wbench import pipeline,utils


OUTPUT_DIR = OUTPUT_ROOT / "generation_sample"
CHECKPOINTS_DIR = os.path.join(OUTPUT_DIR, "checkpoints")
GEN_IMG_DIR = os.path.join(OUTPUT_DIR, "generated_images")
WATERMARK_IMG_DIR = os.path.join(OUTPUT_DIR, "watermarked_images")
RAW_IMG_DIR = os.path.join(OUTPUT_DIR, "raw_images")
RESULTS_DIR = os.path.join(OUTPUT_DIR, "results")


utils.set_seed(618)

train_transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor(),
])


pipeline_config = {

    "data_root": "reach-vb/pokemon-blip-captions",
    "dataset_config": {
        "is_dataset_instance": False,
        "is_local_dataset": False,
    },
    "prompts": str(PROJECT_ROOT / "samples" / "prompt.jsonl"),


    "model_config": {
        "is_model_instance": False,
        "model_name": "Stable Diffusion",
    },


    "watermark_config": {
        "Diagnosis": {
            "watermark_rate": 0.4,
            "random_seed": 42,
            "target_type": "wanet",
            "model_path": str(PROJECT_ROOT / "wbench" / "watermarks" / "watermark_model" / "Detector" / "resnet18_watermark_classifier.pth"),
            "unconditional": False,
            "wanet_k": 128,
            "wanet_s": 2,
            "trigger": "lgl",
        },

    },


    "evader_config": {},


    "train_args": {
        "lora": {
            "pretrained_model_name_or_path": "CompVis/stable-diffusion-v1-4",
            "resolution": 512,
            "train_batch_size": 4,
            "num_train_epochs": GENERATION_EPOCHS,
            "learning_rate": 1e-4,
            "lr_scheduler": "constant",
            "lr_warmup_steps": 0,
            "validation_prompt": None,
            "caption_column": "prompt",
            "seed": 42,
            "checkpointing_steps": 5000,
            "output_dir": CHECKPOINTS_DIR,
        }
    },


    "test_args": {
        "batch_size": 64,
        "device": "cuda",
        "evaluation_name": ['LPIPS', 'SSIM'],
        "is_local_generation_img": False,
        "generation_img_dir": None,
        "is_local_benign_generation_img": False,
        "benign_generation_img_dir": None,
        "audit_result_path": os.path.join(RESULTS_DIR, "audit_result.json"),
    },


    "benign_train": False,

    "train_transform": train_transform,


}


def main():
    for path in [OUTPUT_DIR, CHECKPOINTS_DIR, GEN_IMG_DIR, RAW_IMG_DIR, RESULTS_DIR, WATERMARK_IMG_DIR]:
        os.makedirs(path, exist_ok=True)

    print(f"Output dir: {OUTPUT_DIR}")


    gpipe = pipeline.GenerationPipeline(**pipeline_config)


    gpipe.data_prepare()
    gpipe.save_raw_datasets(export_dir=RAW_IMG_DIR)
    gpipe.save_watermarked_datasets(export_dir=WATERMARK_IMG_DIR)


    gpipe.train_model()


    gpipe.generate_images()
    gpipe.save_generation_datasets(export_dir=GEN_IMG_DIR)

    test_result = gpipe.get_test_result()
    print("Test Results:", test_result)
    gpipe.save_test_results(export_dir=RESULTS_DIR)

    audit_result = gpipe.get_audit_result()
    print("Audit Results:", audit_result)
    gpipe.save_audit_results(export_dir=RESULTS_DIR)

if __name__ == "__main__":
    main()
