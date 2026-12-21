import os
import sys
import copy
import argparse
from datetime import datetime
from itertools import product
from pathlib import Path
from tqdm import tqdm
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = Path(os.environ.get("DWBENCH_DATA_ROOT", PROJECT_ROOT / "data")).expanduser()
ASSET_ROOT = Path(os.environ.get("DWBENCH_ASSET_ROOT", PROJECT_ROOT / "checkpoints")).expanduser()
GENERATION_EPOCHS = os.environ.get("DWBENCH_GENERATION_EPOCHS")
DIAGNOSIS_DETECTOR = (
    PROJECT_ROOT
    / "wbench"
    / "watermarks"
    / "watermark_model"
    / "Detector"
    / "resnet18_watermark_classifier.pth"
)
DIFFSHIELD_ROOT = PROJECT_ROOT / "wbench" / "watermarks" / "resources" / "DiffusionShield"
sys.path.insert(0, str(PROJECT_ROOT))
from wbench import pipeline, utils


ALL_DATASETS = {
    "Pokemon": {
        "data_root": "reach-vb/pokemon-blip-captions",
        "dataset_config": {
            "is_dataset_instance": False,
            "is_local_dataset": False,
        },
        "prompts": str(PROJECT_ROOT / "samples" / "prompt.jsonl"),
    },
    "CelebA": {
        "data_root": "irodkin/celeba_with_llava_captions",
        "dataset_config": {
            "is_dataset_instance": False,
            "is_local_dataset": False,
        },
        "prompts": str(DATA_ROOT / "celeba" / "prompts.jsonl"),
    },
    "WikiArt": {
        "data_root": str(DATA_ROOT / "wikiart" / "dataset"),
        "dataset_config": {
            "is_dataset_instance": False,
            "is_local_dataset": True,
        },
        "prompts": str(DATA_ROOT / "wikiart" / "prompts.jsonl"),
    },
}


ALL_MODELS = {
    "StableDiffusionV14": {
        "model_config": {
            "is_model_instance": False,
            "model_name": "Stable Diffusion",
        }
    },
    "Kandinsky22": {
        "model_config": {
            "is_model_instance": False,
            "model_name": "Kandinsky",
        }
    },
    "StableDiffusionXL": {
        "model_config": {
            "is_model_instance": False,
            "model_name": "Stable Diffusion XL",
        }
    },
}


ALL_WATERMARKS = {
    "DiagnoB": {
        "name": "Diagnosis",
        "args": {
            "watermark_rate": 0.4,
            "random_seed": 42,
            "target_type": "wanet",
            "model_path": str(DIAGNOSIS_DETECTOR),
            "unconditional": False,
            "wanet_k": 128,
            "wanet_s": 2,
            "trigger": "lgl",
        },
    },
    "DiagnoM": {
        "name": "Diagnosis",
        "args": {
            "watermark_rate": 0.4,
            "random_seed": 42,
            "target_type": "text",
            "model_path": str(DIAGNOSIS_DETECTOR),
            "unconditional": False,
            "trigger": "lgl",
        },
    },
    "AdvWatermark": {
        "name": "AdvWatermark",
        "args": {
            "watermark_rate": 0.3,
            "random_seed": 42,
            "epsilon": 0.01,
            "lora_path": str(ASSET_ROOT / "advwm" / "lora"),
            "pretrained_model": "CompVis/stable-diffusion-v1-4",
            "detector_path": str(ASSET_ROOT / "advwm" / "detector.pth"),
            "trigger":"sm"
        }
    },
    "ArtificialGANFingerprints": {
        "name": "ArtificialGANFingerprints",
        "args": {
            "watermark_rate": 1.0,
            "random_seed": 42,
            "encoder_path": str(ASSET_ROOT / "artigan" / "encoder.pth"),
            "decoder_path": str(ASSET_ROOT / "artigan" / "decoder.pth"),
            "batch_size":4,
            "fingerprint_file": str(ASSET_ROOT / "artigan" / "fingerprint.pt"),
        }
    },
    "DiffusionShield": {
        "name": "DiffusionShield",
        "args": {
            "watermark_rate": 0.8,
            "random_seed": 42,
            'wm_patches_dir': str(DIFFSHIELD_ROOT / "patches" / "wm_patches.pt"),
            'block_width': 4,
            'image_size': 512,
            'dataset_label': 1,
            'dir_wmlist': str(DIFFSHIELD_ROOT / "lists" / "128_list.pt"),
            'device': 'cuda',
            'checkpoint_path': str(DIFFSHIELD_ROOT / "pretrained" / "classifier.pt"),
        }
    },
    "DWT_DCT_Watermark": {
        "name": "DWT_DCT_Watermark",
        "args": {
            "watermark_rate": 0.8,
            "random_seed": 42,
            "alpha":5.0,
            "bit_length":32,
            "bit_seq_path": None,
        }
    },
    "DWTWatermark": {
        "name": "DWTWatermark",
        "args": {
            "watermark_rate": 0.4,
            "random_seed": 42,
            "wavelet": "haar",
            "detector_path": str(ASSET_ROOT / "dwtwm" / "detector.pth"),
            "trigger":"wm"
        },
    },
    "Entruth": {
        "name":"Entruth",
        "args": {
            "watermark_rate": 0.6,
            "random_seed": 42,
            "model_path": str(ASSET_ROOT / "entruth" / "encoder.pth"),
            "resolution":512,
            "device":'cuda:0',
            "template_path": str(ASSET_ROOT / "entruth" / "template.png"),
            "trigger":"lgl",
            "insert_size":(351, 331),
            "insert_position":(83, 94),
        },
    },
    "FTShield": {
        "name": "FTShield",
        "args": {
            "watermark_rate": 1.0,
            "random_seed": 42,
            "model_ckpt_path": str(ASSET_ROOT / "ftshield" / "model.pth"),
            "image_size": 512,
            "pretrained_model":"CompVis/stable-diffusion-v1-4",
            "detector_path": str(ASSET_ROOT / "ftshield" / "detector.pth"),
            "device":"cuda"
        }
    },
    "GaussianWatermark":{
        "name": "GaussianWatermark",
        "args": {
            "watermark_rate": 0.5,
            "random_seed": 42,
            "sigma": 10.0,
            "detector_path": str(ASSET_ROOT / "gausswm" / "detector.pth"),
            "trigger":'qw'
        }
    },
    "GeneratedWatermark": {
        "name": "GeneratedWatermark",
        "args": {
            "watermark_rate": 0.5,
            "random_seed": 42,
            "generator_path": str(ASSET_ROOT / "genwm" / "generator.pth"),
            "detector_path": str(ASSET_ROOT / "genwm" / "detector.pth"),
            "latent_dim":128,
            "image_size":512
        }
    },
    "RivaGAN": {
        "name": "RivaGAN",
        "args": {
            "watermark_rate": 0.5,
            "random_seed": 42,
            "model_path": str(ASSET_ROOT / "rivagan" / "model.pth"),
            "watermark_bit_path": str(ASSET_ROOT / "rivagan" / "bits.pth"),
            "data_dim":32,
            "device":'cuda:0',
        }
    },
    "RIW": {
        "name": "RIW",
        "args": {
            "watermark_rate": 0.4,
            "random_seed": 42,
            "pretrained_model": "CompVis/stable-diffusion-v1-4",
            "font_path": str(ASSET_ROOT / "riw" / "font.ttf"),
            "alpha": 0.5,
            "image_size": 512,
            "device": "cuda",
            "eps": 0.062745,
            "pgd_alpha": 0.007843,
            "steps":500,
            "decoder_loss": True,
            "lambda2": 1.0,
            "lambda3": 1.0,
            'water_words_file': str(ASSET_ROOT / "riw" / "water_words.txt"),
            "detector_path": str(ASSET_ROOT / "riw" / "detector.pth"),
        }
    },
    "SirenWatermark": {
        "name": "SirenWatermark",
        "args": {
            "watermark_rate": 0.4,
            "random_seed": 42,
            "encoder_path": str(ASSET_ROOT / "siren" / "encoder.pth"),
            "decoder_path": str(ASSET_ROOT / "siren" / "decoder.pth"),
            "output_path": None,
            "resolution":512
        }
    },
    "SSL_multibit": {
        "name": "SSL_multibit",
        "args": {
            "watermark_rate": 1.0,
            "random_seed": 42,
            'model_name':'resnet50',
            "model_path": str(ASSET_ROOT / "ssl" / "model.pth"),
            "normlayer_path": str(ASSET_ROOT / "ssl" / "normlayer.pth"),
            'carrier_dir': str(ASSET_ROOT / "ssl" / "carriers"),
            'msg_type':"bit",
            "num_bits":32,
            'target_psnr':42.0,
            "batch_size":1,
            "message_path": str(ASSET_ROOT / "ssl" / "message.pt"),
        }
    },


}


ALL_EVADERS = {
    "NoEraser": {},
    "PreCropRotate": {
        "PreCropEvaders": {
            "ratio": 0.8
        },
        "PostRotateEvaders": {
            "angle": 15
        }
    },
}


ALL_TRAIN_CONFIGS = {
    "LoRA_SDv14": {
        "lora": {
            "pretrained_model_name_or_path":"CompVis/stable-diffusion-v1-4",
            "resolution": 512,
            "train_batch_size": 4,
            "num_train_epochs": int(GENERATION_EPOCHS) if GENERATION_EPOCHS else 100,
            "learning_rate": 1e-4,
            "lr_scheduler": "constant",
            "lr_warmup_steps": 0,
            "validation_prompt": None,
            "caption_column": "prompt",
            "seed": 42,
            "checkpointing_steps": 5000,
        }
    },
    "LoRA_StableDiffusionXL": {
        "lora": {
            "pretrained_model_name_or_path": "stabilityai/stable-diffusion-xl-base-1.0",
            "pretrained_vae_model_name_or_path":None,
            "random_flip":False,
            "resolution": 512,
            "train_batch_size": 4,
            "num_train_epochs": int(GENERATION_EPOCHS) if GENERATION_EPOCHS else 10,
            "learning_rate": 1e-4,
            "lr_scheduler": "constant",
            "lr_warmup_steps": 0,
            "validation_prompt": None,
            "caption_column": "prompt",
            "seed": 42,
            "mixed_precision":"fp16",
            "checkpointing_steps": 5000,
        },
    },
    "LoRA_Kandinsky22": {
        "lora": {
            "decoder":{
                "pretrained_decoder_model_name_or_path":"kandinsky-community/kandinsky-2-2-decoder",
                "pretrained_prior_model_name_or_path":"kandinsky-community/kandinsky-2-2-prior",
                "resolution": 512,
                "train_batch_size": 1,
                "num_train_epochs": int(GENERATION_EPOCHS) if GENERATION_EPOCHS else 50,
                "learning_rate": 1e-5,
                "lr_scheduler": "constant",
                "lr_warmup_steps": 0,
                "validation_prompt": None,
                "seed": 42,
                "checkpointing_steps": 10000,
            },
            "prior":{
                "pretrained_decoder_model_name_or_path":"kandinsky-community/kandinsky-2-2-decoder",
                "pretrained_prior_model_name_or_path":"kandinsky-community/kandinsky-2-2-prior",
                "resolution": 512,
                "train_batch_size": 1,
                "num_train_epochs": int(GENERATION_EPOCHS) if GENERATION_EPOCHS else 30,
                "learning_rate": 1e-5,
                "lr_scheduler": "constant",
                "lr_warmup_steps": 0,
                "validation_prompt": None,
                "caption_column":"prompt",
                "seed": 42,
                "checkpointing_steps": 10000,
            },
        }

    },


}


DEFAULT_TEST_ARGS = {
    'batch_size': 64,
    'device': 'cuda',
    'evaluation_name': ['LPIPS', 'SSIM'],

    "is_local_generation_img": False,
    "generation_img_dir": None,

    "is_local_benign_generation_img": True,
    "benign_generation_img_dir": None,
}


def run_experiment(exp_config: dict, global_config: dict):
    """
    Complete process of a single experiment:
    1. GenerationPipeline
    2. data_prepare -> Generate/Save Watermark Training Set
    3. train_model
    4. get_test_result & save_test_results
    5. generate_images & save_generation_datasets
    6. get_audit_result & save_audit_results
    """
    try:
        d_name = exp_config['dataset']
        m_name = exp_config['model']
        w_name = exp_config['watermark']
        e_name = exp_config['evader']
        tc_name = exp_config['train_config']
        seed = exp_config['seed']

        dataset_entry = ALL_DATASETS[d_name]
        model_entry = ALL_MODELS[m_name]
        watermark_entry = ALL_WATERMARKS[w_name]
        evader_entry = ALL_EVADERS[e_name]
        train_args_entry = ALL_TRAIN_CONFIGS[tc_name]
        test_args_entry = global_config['test_args']


        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        exp_descriptor = f"{timestamp}-{w_name}-{d_name}-{m_name}-{tc_name}-SEED{seed}-{e_name}"

        base_output_dir = global_config['base_output_dir']
        exp_path = os.path.join(base_output_dir, exp_descriptor)
        checkpoints_dir = os.path.join(exp_path, 'checkpoints')
        results_dir = os.path.join(exp_path, 'results')
        gen_img_root = os.path.join(exp_path, 'generated_images')
        wm_trainset_dir = os.path.join(exp_path, 'watermarked_train_set')
        raw_dir = os.path.join(exp_path, 'raw_train_set')

        for path in [exp_path, checkpoints_dir, results_dir, gen_img_root, wm_trainset_dir,raw_dir]:
            os.makedirs(path, exist_ok=True)

        print("\n" + "=" * 80)
        print(f"--- Running Experiment: {exp_descriptor} ---")
        print(f"--- Output base dir: {exp_path} ---")
        print("=" * 80 + "\n")


        data_root = dataset_entry['data_root']
        dataset_config = copy.deepcopy(dataset_entry['dataset_config'])
        prompts = dataset_entry['prompts']


        watermark_cfg = copy.deepcopy(watermark_entry)
        watermark_name = watermark_cfg['name']
        watermark_args = watermark_cfg['args']
        if watermark_name == "SirenWatermark":
            watermark_args["output_path"] = os.path.join(exp_path, "siren")
        watermark_config = {watermark_name: watermark_args}


        model_config = copy.deepcopy(model_entry['model_config'])
        evader_config = copy.deepcopy(evader_entry)


        train_args = copy.deepcopy(train_args_entry)
        if 'lora' in train_args:
            lora_args = train_args['lora']
            if 'decoder' in lora_args and 'prior' in lora_args:
                lora_args['decoder']['output_dir'] = os.path.join(checkpoints_dir, 'decoder')
                lora_args['prior']['output_dir'] = os.path.join(checkpoints_dir, 'prior')
            else:
                lora_args['output_dir'] = checkpoints_dir


        test_args = copy.deepcopy(test_args_entry)
        test_args['generation_img_dir'] = os.path.join(gen_img_root, 'generation_datasets')
        test_args['audit_result_path'] = os.path.join(results_dir, 'audit_result.json')


        pipeline_args = {
            "data_root": data_root,
            "dataset_config": dataset_config,
            "watermark_config": watermark_config,
            "model_config": model_config,
            "evader_config": evader_config,
            "benign_train": False,
            "train_args": train_args,
            "test_args": test_args,
            "prompts": prompts,
        }

        gpipe = pipeline.GenerationPipeline(**pipeline_args)


        gpipe.data_prepare()


        watermarked_set = gpipe.get_watermarked_train_set()


        raw_set = gpipe.get_raw_train_set()


        gpipe.train_model()


        gpipe.generate_images()
        gpipe.save_generation_datasets(export_dir=gen_img_root)


        test_result = gpipe.get_test_result()
        print("--- Test Results ---")
        print(test_result)
        gpipe.save_test_results(export_dir=results_dir)


        audit_result = gpipe.get_audit_result()
        print("--- Audit Results ---")
        print(audit_result)
        gpipe.save_audit_results(export_dir=results_dir)

        print(f"\n--- Experiment {exp_descriptor} Finished Successfully! ---\n")

    except Exception as e:
        print("\n" + "!" * 80)
        print(f"--- Generation Experiment FAILED: {exp_config} ---")
        print(f"--- Error: {e} ---")
        traceback.print_exc()
        print("!" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--output_dir',
        type=str,
        required=True,
        help="Directory for saving experiment results (e.g., './exp_gen_sd_diagnosis')"
    )
    parser.add_argument(
        '--seed',
        type=int,
        required=True,
        help="Global random seed for experiments (e.g., 42)"
    )
    args = parser.parse_args()

    GLOBAL_CONFIG = {
        "base_output_dir": str(Path(args.output_dir).expanduser()),
        "test_args": copy.deepcopy(DEFAULT_TEST_ARGS),
    }

    DATASET_NAMES_TO_RUN = ["Pokemon"]
    WATERMARK_NAMES_TO_RUN = ["DiagnoB"]
    EVADER_NAMES_TO_RUN = ["NoEraser"]
    MODEL_TRAIN_CONFIG_PAIRS = [
        ("StableDiffusionV14", "LoRA_SDv14"),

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

    for i, (d_name, m_name, w_name, e_name, tc_name) in enumerate(
        tqdm(experiment_plan, desc="Overall Progress")
    ):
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


if __name__ == '__main__':
    main()
