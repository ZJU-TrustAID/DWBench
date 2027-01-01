from pathlib import Path
from torchvision import datasets, transforms
import PIL
import torchvision
import sys
import os
import json
import copy
from PIL import Image
import importlib
import numpy as np
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch import optim
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
import logging
from torch.cuda.amp import GradScaler
from tqdm import tqdm
import torch
from torchvision.utils import save_image
from matplotlib import pyplot as plt
from torch.amp import autocast
from wbench import watermarks,utils
from torch import nn, Tensor
from wbench.models.train_text_to_image_lora import lora
from wbench.models.train_text_to_image_lora_decoder import main_lora_decoder
from wbench.models.train_text_to_image_lora_prior import main_lora_prior
from wbench.models.train_text_to_image_lora_sdxl import main_lora_sdxl
from datasets import Dataset as HFDataset
import jsonlines
import joblib
from datetime import datetime
from typing import Optional
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from typing import Union
class GenerationPipeline:
    def __init__(self,
                data_root: Union[str, dict[str, torch.utils.data.Dataset]],
                dataset_config: dict,
                watermark_config:Union[dict , watermarks.Watermark],
                model_config:dict,
                evader_config: dict,
                benign_train: bool,
                train_args: dict,
                test_args: dict,
                prompts:Union[str,list],
                train_transform:Optional[transforms.Compose] = None,
                ):

        self.data_root = data_root
        self.dataset_config = dataset_config
        self.watermark_config = watermark_config
        self.model_config = model_config
        self.evader_config = evader_config
        self.benign_train = benign_train
        self.train_args = train_args
        self.test_args = test_args
        self.prompts = prompts
        self.train_transform = train_transform


        self.raw_train_set = None
        self.watermarked_train_set = None
        self.dewatermarked_train_set = None

        self.generative_module_instance = None
        self.generation_set = None
        self.benign_generation_set = None
        self.watermark = None
        self.model = None
        self.benign_model = None
        self.evader_instances = {}


        self._status = 0


    def data_prepare(self, type_class="default", raw_train_set=None,watermarked_train_set=None,watermark_instance=None):
        """
        Data preparation function with type-specific behavior.
        Args:
            type (str): Type of preparation. "default" for normal processing, "cover" for directly using provided instances.
        """

        if self._status != 0:
            print(f"Data prepare already finished, reload may lead to unexpected fail. Current status: {self._status}")
            return


        if type_class == "cover":
            self.raw_train_set = copy.deepcopy(raw_train_set)
            self.watermarked_train_set = copy.deepcopy(watermarked_train_set)

            if watermark_instance is None :
                self._instantiate_watermark(self.watermark_config)
            else:
                self.watermark = copy.deepcopy(watermark_instance)


            if (self.raw_train_set is not None and
                    self.watermarked_train_set is not None and
                    self.watermark is not None):
                print("Data preparation finished using replace mode. All instances are ready.")
                self._status = 1
            else:
                print("Data prepare in replace mode failed. One or more instances are missing.")
                print("self.watermark:",self.watermark)
                print("watermarked_train_set:",watermarked_train_set)
            return


        else:

            self._instantiate_dataset(self.dataset_config, self.data_root)
            self._instantiate_watermark(self.watermark_config)

            if self.raw_train_set is None :
                print("Raw datasets not loaded. Check the code logic.")
                return

            if self.watermark is None:
                print("Watermark method not instantiated. Check the code Logic.")
                return

            self.watermarked_train_set = self.watermark.get_watermarked_train_set(self.raw_train_set)

            print(self.watermarked_train_set[0]['image'].shape)
            print(self.raw_train_set[0]['image'].shape)

            if (self.raw_train_set is not None and
                    self.watermarked_train_set is not None and
                    self.watermark is not None):
                print("Stage 1: Data preparation finished. Four datasets and watermark instance are ready now.")
                self._status = 1
            else:
                print("Data prepare in default mode failed. One or more instances are missing.")
            print("self.raw_train_set:",type(self.raw_train_set))
            print("self.watermarked_train_set",type(self.watermarked_train_set))
            return


    def train_model(self):

        if self._status != 1:
            print(
                f"Data prepare not finished or Model have been trained, not in status 1. Cannot start stage 2 execute. Current status: {self._status}")
            return


        pre_instances, mid_instance, post_instances  = self._create_evader_instances(self.evader_config)


        if self.benign_train:
            dewatermarked_train_set = self.raw_train_set
        else:
            dewatermarked_train_set = self.watermarked_train_set

        print(pre_instances)

        for pre_instance in pre_instances:
            try:
                dewatermarked_train_set = pre_instance.get_dewatermarked_dataset(dewatermarked_train_set)
                print(f"Pre-evader {type(pre_instance).__name__} applied.")
            except Exception as e:
                raise RuntimeError(f"Error during pre-evader {type(pre_instance).__name__}: {e}")


        try:
            print("No mid-evader instance found. Applying default training.")
            trained_model = self._default_train(dewatermarked_train_set, self.model_config)
            print("Default training applied.")
        except Exception as e:
            raise RuntimeError(f"Error during mid-evader or default training: {e}")


        for post_instance in post_instances:
            try:
                dewatermarked_train_set = post_instance.get_dewatermarked_dataset(dewatermarked_train_set)
                print(f"Post-evader {type(post_instance).__name__} applied.")
            except Exception as e:
                raise RuntimeError(f"Error during pre-evader {type(post_instance).__name__}: {e}")


        self.dewatermarked_train_set = dewatermarked_train_set
        self.model = trained_model

        self._status = 2
        print("Stage 2: Training and cleaning completed successfully.")


    def generate_images(self):

        if self.model is None:
            print(
                f"Model is None.")
            return
        if self.model is None or not callable(self.model):
            raise ValueError("Model is not loaded or not callable. Please ensure that 'self.model' is a valid DiffusionPipeline.")
        prompts = self.prompts
        images = []
        prompt_texts = []
        if isinstance(prompts, str):

            with jsonlines.open(prompts, mode='r') as reader:
                for line in reader:
                    prompt = line.get("prompt")
                    if prompt is None:
                        raise ValueError("Missing 'prompt' or 'prompt' key in JSONL line.")

                    image = self.model(prompt, num_inference_steps=30, guidance_scale=4.5,height=512, width=512).images[0]


                    images.append(image)
                    prompt_texts.append(prompt)

        elif isinstance(prompts, list):
            for prompt in prompts:
                image = self.model(prompt, num_inference_steps=30, guidance_scale=4,height=512, width=512).images[0]
                images.append(image)
                prompt_texts.append(prompt)

        else:
            raise TypeError("prompts should be either a list of strings or a JSONL file path as string.")


        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        dataset = utils.dataset_operation.InMemoryCustomDataset(images=images, prompts=prompt_texts, transform=transform)
        self.generation_set = dataset

    def get_audit_result(self):

        is_local_generation_img = self.test_args.get("is_local_generation_img", False)
        if self._status != 2 and not is_local_generation_img:
            print(
                f"Data prepare not finished or Model not trained, not in status 2. Cannot start testing or auditing. Current status: {self._status}")
            return
        generation_img_dir = self.test_args.get("generation_img_dir", None)
        post_evader = self.test_args.get("post_evader")
        audit_result_path = Path(
            self.test_args.get("audit_result_path", "audit_result/audit_result.json")
        )

        if is_local_generation_img:
            dataset_path = Path(generation_img_dir)
            metadata_path = self.test_args.get("generation_metadata_path")
            jsonl_file = Path(metadata_path) if metadata_path else dataset_path / "metadata.jsonl"

            if not dataset_path.exists() or not jsonl_file.exists():
                print(f"Generation Dataset folder or jsonl file not found: {dataset_path}. Please provide the correct dataset path.")
                return

            generation_transform = transforms.Compose([transforms.ToTensor()])
            generation_set = utils.dataset_operation.CustomDataset(
                data_dir=dataset_path, jsonl_file=jsonl_file, transform=generation_transform,
                prompt_key=self.test_args.get("generation_prompt_key", "prompt"),
            )
            print(f"Loaded generation set from {dataset_path}, containing {len(generation_set)} samples.")
            self.generation_set = generation_set
        else:
            if self.generation_set is None:
                raise ValueError("Generation set is not initialized. Please run 'generate_images()' first.")


        audit_result_path.parent.mkdir(parents=True, exist_ok=True)
        if post_evader:
            if set(post_evader) != {"MarkNullEvader"}:
                raise ValueError("Select a single MarkNullEvader for generation auditing")
            from wbench.evaders import MarkNullEvader

            evader = MarkNullEvader(**post_evader["MarkNullEvader"])
            with evader.prepare_audit_dataset(self.generation_set, audit_result_path.parent) as images:
                self._instantiate_watermark(self.watermark_config)
                self.watermark.audit_set = images
                try:
                    result = self.watermark.audit_model()
                finally:
                    self.watermark.audit_set = self.generation_set
        else:
            self._instantiate_watermark(self.watermark_config)
            self.watermark.audit_set = self.generation_set
            result = self.watermark.audit_model()


        with audit_result_path.open("w") as json_file:
            json.dump(result, json_file, indent=4)

        self.audit_result = result
        return self.audit_result

    def get_test_result(self):

        if self._status != 2:
            print(
                f"Data prepare not finished or Model not trained, not in status 2. Cannot start testing or auditing. Current status: {self._status}")
            return

        self.watermark_test_results, self.watermark_test_metrics = self._test_watermark()
        self.basic_test_results, self.basic_test_metrics = self._test_model()
        print("Stage 3: Test completed successfully.")
        merged_metrics = self.basic_test_metrics + self.watermark_test_metrics
        merged_results = self.basic_test_results + self.watermark_test_results
        return merged_metrics, merged_results


    def get_watermarked_sample(self, img) -> torch.Tensor:
        if not isinstance(self.watermark, watermarks.Watermark):
            print("Watermark method not instantiated.")
            return
        return self.watermark.get_watermarked_sample(img)


    def get_watermark_instance(self) -> watermarks.Watermark:
        if not isinstance(self.watermark, watermarks.Watermark):
            print("Watermark method not instantiated.")
            return
        return self.watermark


    def get_raw_train_set(self):
        return self.raw_train_set

    def get_watermarked_train_set(self):
        return self.watermarked_train_set

    def get_dewatermarked_train_set(self):
        return self.dewatermarked_train_set

    def get_generation_set(self):
        return self.generation_set

    def get_benign_generation_set(self):
        return self.benign_generation_set


    def save_datasets(self, dataset=None,format="image", export_dir=None):
        if dataset == None:
            print("datasets not initialized.")
            return

        if export_dir == None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        if format == "torch":

            train_path = os.path.join(export_dir, "datasets.pt")
            torch.save(dataset, train_path)
            print(f"datasets saved in Torch format at {export_dir}.")

        elif format == "image":

            train_dir = os.path.join(export_dir)
            os.makedirs(train_dir, exist_ok=True)

            jsonl_data = []

            img_format = "png"
            for idx in range(len(dataset)):
                item = dataset[idx]

                if isinstance(item, dict):
                    img = item["image"]
                    label = item["prompt"]
                else:
                    img, label = item
                img_name = f"{idx}.{img_format}"
                img_path = os.path.join(train_dir, img_name)

                if isinstance(img, torch.Tensor):
                    save_image(img, img_path)
                elif isinstance(img, Image.Image):
                    img.save(img_path)
                else:
                    raise TypeError("Image must be a Tensor or PIL.Image.")

                if isinstance(label, torch.Tensor):
                    label = label.item()
                label_str = str(label)

                jsonl_data.append({
                    "file_name": img_name,
                    "prompt": label_str
                })
            jsonl_file_path = os.path.join(train_dir, "metadata.jsonl")
            with open(jsonl_file_path, "w") as f:
                for entry in jsonl_data:
                    f.write(json.dumps(entry) + "\n")

            print(f"dataset saved as images in {train_dir}")
            print(f"JSONL metadata saved at {jsonl_file_path}")

        else:
            raise ValueError(f"Unsupported format '{format}'. Supported formats: 'torch', 'image'.")

    def save_watermarked_datasets(self, format="image", export_dir=None):
        if self.watermarked_train_set == None:
            print("watermarked datasets not initialized.")
            return

        if export_dir == None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        if format == "torch":

            train_path = os.path.join(export_dir, "Watermarked_train_datasets.pt")
            torch.save(self.watermarked_train_set, train_path)
            print(f"Watermarked datasets saved in Torch format at {export_dir}.")

        elif format == "image":
            train_dir = export_dir
            os.makedirs(train_dir, exist_ok=True)

            jsonl_data = []

            img_format = "png"

            for idx in range(len(self.watermarked_train_set)):
                item = self.watermarked_train_set[idx]

                if isinstance(item, dict):
                    img = item["image"]
                    label = item["prompt"]
                else:
                    img, label = item
                img_name = f"{idx}.{img_format}"
                img_path = os.path.join(train_dir, img_name)

                if isinstance(img, torch.Tensor):
                    save_image(img, img_path)
                elif isinstance(img, Image.Image):
                    img.save(img_path)
                else:
                    raise TypeError("Image must be a Tensor or PIL.Image.")

                if isinstance(label, torch.Tensor):
                    label = label.item()
                label_str = str(label)

                jsonl_data.append({
                    "file_name": img_name,
                    "prompt": label_str
                })
            jsonl_file_path = os.path.join(train_dir, "metadata.jsonl")
            with open(jsonl_file_path, "w") as f:
                for entry in jsonl_data:
                    f.write(json.dumps(entry) + "\n")

            print(f"Watermarked dataset saved as images in {train_dir}")
            print(f"JSONL metadata saved at {jsonl_file_path}")

        else:
            raise ValueError(f"Unsupported format '{format}'. Supported formats: 'torch', 'image'.")

    def save_raw_datasets(self, format="image", export_dir=None):
        if self.raw_train_set == None:
            print("raw datasets not initialized.")
            return

        if export_dir == None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        if format == "torch":

            train_path = os.path.join(export_dir, "raw_train_datasets.pt")
            torch.save(self.raw_train_set, train_path)
            print(f"raw datasets saved in Torch format at {export_dir}.")

        elif format == "image":
            train_dir = export_dir
            os.makedirs(train_dir, exist_ok=True)

            jsonl_data = []

            img_format = "png"

            for idx in range(len(self.raw_train_set)):
                item = self.raw_train_set[idx]

                if isinstance(item, dict):
                    img = item["image"]
                    label = item["prompt"]
                else:
                    img, label = item
                img_name = f"{idx}.{img_format}"
                img_path = os.path.join(train_dir, img_name)

                if isinstance(img, torch.Tensor):
                    save_image(img, img_path)
                elif isinstance(img, Image.Image):
                    img.save(img_path)
                else:
                    raise TypeError("Image must be a Tensor or PIL.Image.")

                if isinstance(label, torch.Tensor):
                    label = label.item()
                label_str = str(label)

                jsonl_data.append({
                    "file_name": img_name,
                    "prompt": label_str
                })
            jsonl_file_path = os.path.join(train_dir, "metadata.jsonl")
            with open(jsonl_file_path, "w") as f:
                for entry in jsonl_data:
                    f.write(json.dumps(entry) + "\n")

            print(f"raw dataset saved as images in {train_dir}")
            print(f"JSONL metadata saved at {jsonl_file_path}")

        else:
            raise ValueError(f"Unsupported format '{format}'. Supported formats: 'torch', 'image'.")

    def save_generation_datasets(self, format="image", export_dir=None):
        if self.generation_set == None:
            print("generation datasets not initialized.")
            return

        if export_dir == None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        if format == "torch":

            train_path = os.path.join(export_dir, "generation_datasets.pt")
            torch.save(self.generation_set, train_path)
            print(f"generation datasets saved in Torch format at {export_dir}.")

        elif format == "image":
            train_dir = export_dir
            os.makedirs(train_dir, exist_ok=True)

            jsonl_data = []

            img_format = "png"

            for idx in range(len(self.generation_set)):
                item = self.generation_set[idx]

                if isinstance(item, dict):
                    img = item["image"]
                    label = item["prompt"]
                else:
                    img, label = item
                img_name = f"{idx}.{img_format}"
                img_path = os.path.join(train_dir, img_name)

                if isinstance(img, torch.Tensor):
                    save_image(img, img_path)
                elif isinstance(img, Image.Image):
                    img.save(img_path)
                else:
                    raise TypeError("Image must be a Tensor or PIL.Image.")

                if isinstance(label, torch.Tensor):
                    label = label.item()
                label_str = str(label)

                jsonl_data.append({
                    "file_name": img_name,
                    "prompt": label_str
                })
            jsonl_file_path = os.path.join(train_dir, "metadata.jsonl")
            with open(jsonl_file_path, "w") as f:
                for entry in jsonl_data:
                    f.write(json.dumps(entry) + "\n")

            print(f"generation dataset saved as images in {train_dir}")
            print(f"JSONL metadata saved at {jsonl_file_path}")

        else:
            raise ValueError(f"Unsupported format '{format}'. Supported formats: 'torch', 'image'.")

    def save_watermark_instance(self, export_dir=None, instance_name="watermark_instance.joblib"):
            if self.watermark is None:
                print("Watermark instance not initialized. Nothing to save.")
                return

            if export_dir is None:
                print("Argument export_dir is None.")
                return
            os.makedirs(export_dir, exist_ok=True)
            save_path = os.path.join(export_dir, instance_name)
            if hasattr(self.watermark, 'executor'):
                self.watermark.executor = None
            joblib.dump(self.watermark, save_path)
            print(f"Watermark instance saved to {save_path}")


    def save_trained_model(self, export_dir=None):
        """
        Save the trained model and its state.

        Args:
            export_dir (str): Directory to save the model.
        """
        if self.model is None:
            print("Trained model not initialized. Nothing to save.")
            return

        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)


        self.model.save_pretrained(export_dir)
        print(f"Trained model saved to {export_dir}")

    def load_trained_model(self, checkpoint_dir=None):
        if checkpoint_dir is None or not os.path.exists(checkpoint_dir):
            print(f"Checkpoint directory is invalid or does not exist: {checkpoint_dir}")
            return False

        try:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            from diffusers import StableDiffusionPipeline
            self.model = StableDiffusionPipeline.from_pretrained(
                checkpoint_dir,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            ).to(self.device)

            print(f"Trained model loaded successfully from {checkpoint_dir}")
            return True

        except Exception as e:
            print(f"Error loading trained model from {checkpoint_dir}: {e}")
            return False


    def load_benign_model(self, checkpoint_dir=None):
        """
        Load a benign model aligned with our model from a checkpoint directory 
        saved by save_pretrained().
        """
        if checkpoint_dir is None or not os.path.exists(checkpoint_dir):
            print(f"Checkpoint directory is invalid or does not exist: {checkpoint_dir}")
            return False

        try:
            from diffusers import StableDiffusionPipeline
            if not hasattr(self, "device"):
                self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.benign_model = StableDiffusionPipeline.from_pretrained(
                checkpoint_dir,
                torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32
            ).to(self.device)

            print(f"Benign model loaded successfully from {checkpoint_dir}")
            return True

        except Exception as e:
            print(f"Error loading benign model from {checkpoint_dir}: {e}")
            return False

    def generate_benign_images(self):

        if self.benign_model is None:
            print(
                f"Benign model is None.")
            return
        if self.benign_model is None or not callable(self.benign_model):
            raise ValueError("Model is not loaded or not callable. Please ensure that 'self.benign_model' is a valid DiffusionPipeline.")
        prompts = self.prompts
        images = []
        prompt_texts = []
        if isinstance(prompts, str):

            with jsonlines.open(prompts, mode='r') as reader:
                for line in reader:
                    prompt = line.get("prompt") or line.get("prompt")
                    if prompt is None:
                        raise ValueError("Missing 'prompt' or 'prompt' key in JSONL line.")

                    image = self.benign_model(prompt, num_inference_steps=30, guidance_scale=4.5,height=512, width=512).images[0]


                    images.append(image)
                    prompt_texts.append(prompt)

        elif isinstance(prompts, list):
            for prompt in prompts:
                image = self.benign_model(prompt, num_inference_steps=30, guidance_scale=4,height=512, width=512).images[0]
                images.append(image)
                prompt_texts.append(prompt)

        else:
            raise TypeError("prompts should be either a list of strings or a JSONL file path as string.")


        transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        dataset = utils.dataset_operation.InMemoryCustomDataset(images=images, prompts=prompt_texts, transform=transform)
        self.benign_generation_set = dataset


    def save_test_results(self, export_dir=None):
        """
        Save test results to JSON files.
        - test_results.json: Combined model and watermark metrics.
        Args:
            export_dir (str): Directory to save the test results.
        """
        if (
            not hasattr(self, "basic_test_metrics")
            or not hasattr(self, "watermark_test_metrics")
            or not hasattr(self, "basic_test_results")
            or not hasattr(self, "watermark_test_results")
        ):
            print("Test results not available. Please run `get_test_result` first.")
            return

        if export_dir is None:
            print("Argument `export_dir` is None.")
            return

        os.makedirs(export_dir, exist_ok=True)


        basic_test_metrics = self.basic_test_metrics
        if isinstance(self.basic_test_metrics, list) and isinstance(self.basic_test_results, list):
            basic_test_metrics = {
                name: value for name, value in zip(self.basic_test_metrics, self.basic_test_results)
            }

        watermark_test_metrics = self.watermark_test_metrics
        if isinstance(self.watermark_test_metrics, list) and isinstance(self.watermark_test_results, list):
            watermark_test_metrics = {
                name: value for name, value in zip(self.watermark_test_metrics, self.watermark_test_results)
            }

        combined_results = {
            "basic": basic_test_metrics,
            "watermark": watermark_test_metrics
        }


        metrics_file_path = os.path.join(export_dir, "test_results.json")
        with open(metrics_file_path, "w") as f:
            json.dump(combined_results, f, indent=4)
        print(f"Combined test metrics saved to {metrics_file_path}")


    def save_audit_results(self, export_dir=None):
        """
        Save audit results to a JSON file.

        Args:
            export_dir (str): Directory to save the audit results.
        """
        if self.audit_result is None:
            print("Audit result not initialized. Please run `get_audit_result` first.")
            return

        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)


        audit_result_file = os.path.join(export_dir, "audit_results.json")
        with open(audit_result_file, "w") as f:
            json.dump(self.audit_result, f, indent=4)
        print(f"Audit results saved to {audit_result_file}")


    def _instantiate_dataset(self, dataset_config: object, dataset: object) -> object:
        is_dataset_instance = dataset_config.get("is_dataset_instance", False)
        is_local_dataset = dataset_config.get("is_local_dataset", False)
        if is_dataset_instance:
            if type(dataset) != dict:
                raise TypeError(f"Argument dataset has wrong type. Expected dict, found {type(dataset)}.")
            train_set = copy.deepcopy(dataset["train"])

        else:
            if self.train_transform is None:
                train_transform = transforms.Compose([
                    transforms.Resize((512, 512)),
                    transforms.ToTensor(),
                ])
            else:
                train_transform = self.train_transform

            if is_local_dataset:

                dataset_path = Path(dataset)
                jsonl_file = dataset_path / "metadata.jsonl"

                if not dataset_path.exists() or not jsonl_file.exists():
                    print(f"Dataset folder or jsonl file not found: {dataset_path}. Please provide the correct dataset path.")
                    return

                train_set = utils.dataset_operation.CustomDataset(data_dir=dataset_path, jsonl_file=jsonl_file, transform=train_transform)

                print(f"Loaded training set from {dataset_path}, containing {len(train_set)} samples.")

            else:
                try:
                    data_set = load_dataset(dataset,split="train")
                    data_set = data_set.rename_column("text", "prompt")

                    col_names = data_set.column_names

                    if "prompt" in col_names:
                        pass
                    elif "text" in col_names:
                        data_set = data_set.rename_column("text", "prompt")
                    elif "caption" in col_names:
                        data_set = data_set.rename_column("caption", "prompt")
                    else:
                        raise ValueError(f"No suitable text column found in dataset: {col_names}")
                except Exception as e:
                    raise RuntimeError(f"Failed to load dataset {dataset}: {e}")
                train_set = utils.dataset_operation.HFDatasetWrapper(data_set, train_transform)

        self.raw_train_set = train_set


        print("Dataset instantiate finished.")
        print(f"Train dataset transform pipeline: {train_transform}")
        print(f"Train dataset size: {len(self.raw_train_set)} samples")


    def _instantiate_watermark(self, watermark_config):
        if isinstance(watermark_config, watermarks.Watermark):
            self.watermark = copy.deepcopy(watermark_config)


        else:
            if type(watermark_config) != dict:
                raise TypeError("Argument watermark (as a dictionary) type check failed.")
            if len(watermark_config) != 1:
                raise ValueError(
                    "Current version only support 1 watermark method in 1 pipeline. Watermark instantiate failed.")
            watermark_name, watermark_args = next(iter(watermark_config.items()))


            try:

                module_name = "wbench.watermarks"
                watermark_module = importlib.import_module(module_name)
                watermark_class = getattr(watermark_module, watermark_name, None)

                if not watermark_class:
                    raise ValueError(f"Watermark method '{watermark_name}' not found in the current namespace.")


                watermark_instance = watermark_class(

                    **watermark_args)

                self.watermark = watermark_instance

            except Exception as e:
                raise RuntimeError(f"Failed to instantiate watermark using method '{watermark_name}': {e}")


    def _create_evader_instances(self, evader_methods):
        pre_classes = []
        mid_class = None
        post_classes = []

        for class_name, params in evader_methods.items():
            module_name = "wbench.evaders"

            try:
                evader_module = importlib.import_module(module_name)
                if not hasattr(evader_module, class_name):
                    raise AttributeError(f"Class '{class_name}' not found in module '{module_name}'.")
                class_obj = getattr(evader_module, class_name)

                category = getattr(class_obj, "CATEGORY", None)
                if category not in {"pre", "mid", "post"}:
                    raise ValueError(f"Class '{class_name}' has an invalid or undefined CATEGORY: {category}")

                if category == "pre":
                    pre_classes.append((class_obj, params))
                elif category == "mid":
                    if mid_class is not None:
                        raise ValueError(
                            f"Multiple 'mid' classes detected. Current: {mid_class[0].__name__}, New: {class_name}.")
                    mid_class = (class_obj, params)
                elif category == "post":
                    post_classes.append((class_obj, params))

            except ImportError as e:
                raise ImportError(f"Failed to import module '{module_name}': {e}")
            except AttributeError as e:
                raise ValueError(f"Failed to find class '{class_name}' in module '{module_name}': {e}")
            except Exception as e:
                raise RuntimeError(f"Unexpected error occurred while processing '{class_name}': {e}")
        try:
            pre_instances = [class_obj(**params) for class_obj, params in pre_classes]
            mid_instance = mid_class[0](**mid_class[1]) if mid_class else None
            post_instances = [class_obj(**params) for class_obj, params in post_classes]
        except TypeError as e:
            raise RuntimeError(f"Failed to instantiate class due to parameter mismatch: {e}")
        except Exception as e:
            raise RuntimeError(f"Unexpected error during instantiation: {e}")
        try:
            for pre_instance in pre_instances:
                instance_name = type(pre_instance).__name__
                self.evader_instances[instance_name] = pre_instance
                print(f"Pre-evader Instance: {instance_name} | Params: {pre_instance.__dict__}")

            if mid_instance:
                mid_instance_name = type(mid_instance).__name__
                self.evader_instances[mid_instance_name] = mid_instance
                print(f"Mid-evader Instance: {mid_instance_name} | Params: {mid_instance.__dict__}")

            for post_instance in post_instances:
                instance_name = type(post_instance).__name__
                self.evader_instances[instance_name] = post_instance
                print(f"Post-evader Instance: {instance_name} | Params: {post_instance.__dict__}")
        except Exception as e:
            raise RuntimeError(f"Error occurred while storing evader instances: {e}")

        return pre_instances, mid_instance, post_instances

    def _default_train(self, dewatermarked_train_set, model_arg):
        args = self.train_args

        if "lora" in args:
            train_type = "lora"

        elif "dreambooth" in args:
            train_type = "dreambooth"
        else:
            raise ValueError("ValueError")
        model_name = model_arg.get("model_name","Stable Diffusion")


        if train_type == "lora" and model_name == "Stable Diffusion":
            lora_args = args.get("lora", {})
            pretrained_model_name_or_path = lora_args.get("pretrained_model_name_or_path", "./data/pokemon/Watermarked_train_datasets")
            output_dir = lora_args.get("output_dir", "output_p1.0_wanet_unconditional_s2.0_k128")
            resolution = lora_args.get("resolution", 512)
            batch_size = lora_args.get("train_batch_size", 1)
            epochs = lora_args.get("num_train_epochs", 100)
            learning_rate = lora_args.get("learning_rate", 1e-4)
            lr_scheduler = lora_args.get("lr_scheduler", "constant")
            lr_warmup_steps = lora_args.get("lr_warmup_steps", 0)
            validation_prompt = lora_args.get("validation_prompt", None)
            caption_column = lora_args.get("caption_column", "prompt")
            seed = lora_args.get("seed", 42)
            checkpointing_steps = lora_args.get("checkpointing_steps", 5000)

            os.makedirs(output_dir, exist_ok=True)


            model=lora(
                pretrained_model_name_or_path, dewatermarked_train_set, output_dir, resolution,
            batch_size, epochs, learning_rate, lr_scheduler,
            lr_warmup_steps, validation_prompt, caption_column, seed, checkpointing_steps
            )

            print("LoRA fine-tuning completed.")


        elif train_type == "lora" and model_name == "Kandinsky":
            lora_args = args.get("lora", {})

            lora_prior_args = lora_args.get("prior",{})
            pretrained_decoder_model_name_or_path = lora_prior_args.get("pretrained_decoder_model_name_or_path", "kandinsky-community/kandinsky-2-2-decoder")
            pretrained_prior_model_name_or_path = lora_prior_args.get("pretrained_prior_model_name_or_path", "kandinsky-community/kandinsky-2-2-prior")
            output_dir_prior = lora_prior_args.get("output_dir", "output_kandinsky_lora_prirp")
            resolution = lora_prior_args.get("resolution", 512)
            batch_size = lora_prior_args.get("train_batch_size", 1)
            epochs = lora_prior_args.get("num_train_epochs", 30)
            learning_rate = lora_prior_args.get("learning_rate", 1e-5)
            lr_scheduler = lora_prior_args.get("lr_scheduler", "constant")
            lr_warmup_steps = lora_prior_args.get("lr_warmup_steps", 0)
            validation_prompt = lora_prior_args.get("validation_prompt", None)
            caption_column = lora_prior_args.get("caption_column", "prompt")
            seed = lora_prior_args.get("seed", 42)
            checkpointing_steps = lora_prior_args.get("checkpointing_steps", 5000)
            os.makedirs(output_dir_prior, exist_ok=True)
            main_lora_prior(
                pretrained_decoder_model_name_or_path,pretrained_prior_model_name_or_path, dewatermarked_train_set,output_dir_prior , resolution,
            batch_size, epochs, learning_rate, lr_scheduler,
            lr_warmup_steps, validation_prompt,caption_column, seed, checkpointing_steps
            )

            lora_decoder_args = lora_args.get("decoder",{})
            pretrained_decoder_model_name_or_path = lora_decoder_args.get("pretrained_decoder_model_name_or_path", "kandinsky-community/kandinsky-2-2-decoder")
            pretrained_prior_model_name_or_path = lora_decoder_args.get("pretrained_prior_model_name_or_path", "kandinsky-community/kandinsky-2-2-prior")
            output_dir_decoder = lora_decoder_args.get("output_dir", "output_kandinsky_lora")
            resolution = lora_decoder_args.get("resolution", 512)
            batch_size = lora_decoder_args.get("train_batch_size", 1)

            epochs = lora_decoder_args.get("num_train_epochs", 100)
            learning_rate = lora_decoder_args.get("learning_rate", 1e-4)
            lr_scheduler = lora_decoder_args.get("lr_scheduler", "constant")
            lr_warmup_steps = lora_decoder_args.get("lr_warmup_steps", 0)
            validation_prompt = lora_decoder_args.get("validation_prompt", None)
            seed = lora_decoder_args.get("seed", 42)
            checkpointing_steps = lora_decoder_args.get("checkpointing_steps", 5000)
            os.makedirs(output_dir_decoder, exist_ok=True)
            model=main_lora_decoder(
                pretrained_decoder_model_name_or_path,pretrained_prior_model_name_or_path, dewatermarked_train_set, output_dir_decoder, resolution,
            batch_size, epochs, learning_rate, lr_scheduler,
            lr_warmup_steps, validation_prompt, seed, checkpointing_steps
            )
            model.prior_prior.load_attn_procs(output_dir_prior)
            model.unet.load_attn_procs(output_dir_decoder)
            model.enable_model_cpu_offload()

            print("LoRA fine-tuning completed.")

        elif train_type == "lora" and model_name == "Stable Diffusion XL":
            lora_args = args.get("lora", {})
            pretrained_model_name_or_path = lora_args.get("pretrained_model_name_or_path", "./data/pokemon/Watermarked_train_datasets")
            pretrained_vae_model_name_or_path = lora_args.get("pretrained_vae_model_name_or_path", None)
            random_flip = lora_args.get("random_flip", False)
            output_dir = lora_args.get("output_dir", "output_p1.0_wanet_unconditional_s2.0_k128")
            resolution = lora_args.get("resolution", 512)
            batch_size = lora_args.get("train_batch_size", 1)
            epochs = lora_args.get("num_train_epochs", 100)
            learning_rate = lora_args.get("learning_rate", 1e-4)
            lr_scheduler = lora_args.get("lr_scheduler", "constant")
            lr_warmup_steps = lora_args.get("lr_warmup_steps", 0)
            validation_prompt = lora_args.get("validation_prompt", None)
            caption_column = lora_args.get("caption_column", "prompt")
            seed = lora_args.get("seed", 42)
            mixed_precision = lora_args.get("mixed_precision", "fp16")
            checkpointing_steps = lora_args.get("checkpointing_steps", 5000)

            os.makedirs(output_dir, exist_ok=True)


            model=main_lora_sdxl(
                pretrained_model_name_or_path,pretrained_vae_model_name_or_path,dewatermarked_train_set,random_flip,output_dir,resolution,
                   batch_size,epochs,learning_rate,lr_scheduler,lr_warmup_steps,validation_prompt,caption_column,
                   seed,mixed_precision,checkpointing_steps
            )

        return model

    def _test_model(self):

        metrics = []
        results = []

        batch_size = self.test_args.get("batch_size", 32)

        evaluation_name = self.test_args.get("evaluation_name",None)
        is_local_generation_img = self.test_args.get("is_local_generation_img",False)
        generation_img_dir = self.test_args.get("generation_img_dir",None)
        is_local_benign_generation_img = self.test_args.get("is_local_benign_generation_img",False)
        benign_generation_img_dir = self.test_args.get("benign_generation_img_dir",None)
        if 'FID' in evaluation_name:
            if is_local_generation_img:
                dataset_path = Path(generation_img_dir)
                jsonl_file = dataset_path / "metadata.jsonl"

                if not dataset_path.exists() or not jsonl_file.exists():
                    print(f"Generation Dataset folder or jsonl file not found: {dataset_path}. Please provide the correct dataset path.")
                    return

                generation_transform = transforms.Compose([transforms.ToTensor()])
                generation_set = utils.dataset_operation.CustomDataset(data_dir=dataset_path, jsonl_file=jsonl_file, transform=generation_transform)
                print(f"Loaded generation set from {dataset_path}, containing {len(generation_set)} samples.")
                self.generation_set = generation_set
            else:
                if self.generation_set is None:
                    raise ValueError("Generation set is not initialized.")

            if is_local_benign_generation_img:
                dataset_path = Path(benign_generation_img_dir)
                jsonl_file = dataset_path / "metadata.jsonl"

                if not dataset_path.exists() or not jsonl_file.exists():
                    print(f"Generation Dataset folder or jsonl file not found: {dataset_path}. Please provide the correct dataset path.")
                    return

                generation_transform = transforms.Compose([transforms.ToTensor()])
                benign_generation_set = utils.dataset_operation.CustomDataset(data_dir=dataset_path, jsonl_file=jsonl_file, transform=generation_transform)
                print(f"Loaded generation set from {dataset_path}, containing {len(benign_generation_set)} samples.")
                self.benign_generation_set = benign_generation_set
            else:
                if self.benign_generation_set is None:
                    raise ValueError("Benign generation set is not initialized.")
            fid = utils.get_fid(batch_size,self.benign_generation_set,self.generation_set)
            metrics.append('FID')
            results.append(fid)


        return results,metrics

    def _test_watermark(self):

        metrics = []
        results = []


        evaluation_name = self.test_args.get("evaluation_name",None)


        if self.watermarked_train_set is None:
            raise ValueError("Watermarked Train Set is not initialized. Please make sure to run 'generate_images()' before training or evaluation.")
        if self.raw_train_set is None:
            raise ValueError("v is not initialized. Please make sure to run 'generate_images()' before training or evaluation.")


        if 'PSNR' in evaluation_name:
            psnr = utils.get_psnr(self.watermarked_train_set, self.raw_train_set)
            metrics.append('PSNR')
            results.append(psnr)


        if 'SSIM' in evaluation_name:
            ssim = utils.get_ssim(self.watermarked_train_set, self.raw_train_set)
            metrics.append('SSIM')
            results.append(ssim)


        if 'LPIPS' in evaluation_name:

            lpips = utils.get_lpips(self.watermarked_train_set, self.raw_train_set)
            metrics.append('LPIPS')
            results.append(lpips)


        return results, metrics


    def _is_vision_dataset(self, dataset_path, image_extensions=None) -> bool:
        """
        Check if dataset_path is a valid vision dataset with:
        - a flat folder containing image files
        - a metadata.jsonl file
        """


        if image_extensions is None:
            image_extensions = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".webp"}


        if not isinstance(dataset_path, Path):
            raise TypeError(
                f"Expected dataset_path to be a Path object, got {type(dataset_path)}."
            )
        if not dataset_path.exists():
            raise FileNotFoundError(f"Dataset path '{dataset_path}' does not exist.")
        if not dataset_path.is_dir():
            raise ValueError(f"Dataset path '{dataset_path}' is not a directory.")


        metadata_file = dataset_path / "metadata.jsonl"
        if not metadata_file.exists():
            print(f"metadata.jsonl not found in dataset: {dataset_path}")
            return False


        image_files = [
            f for f in dataset_path.iterdir()
            if f.is_file() and f.suffix.lower() in image_extensions
        ]

        if len(image_files) == 0:
            print(f"No valid image files found in dataset: {dataset_path}")
            return False


        return True

    def save_pipeline_params(self, export_dir=None, filename="pipeline_params.json"):
        """
        Save all key pipeline parameters to a JSON file.
        This function only saves *configuration-level* information and avoids saving
        large un-serializable objects such as Dataset or Watermark instances.

        The saved JSON can be used to rebuild the entire pipeline.
        """

        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)


        params_to_save = {
            "benign_train": self.benign_train,
            "data_root": self._seri(self.data_root),
            "data_config": self._seri(self.dataset_config),
            "model_arg": self._seri(self.model_arg),
            "watermark_config": self._seri(self.watermark_config),
            "evader_methods": self._seri(self.evader_methods),
            "train_args": self._seri(self.train_args),
            "test_args": self._seri(self.test_args),
            "prompts": self._seri(self.prompts),
        }


        metadata = {
            "timestamp": datetime.now().strftime("%Y%m%d_%H%M%S"),
            "status_at_save": self._status,
            "saved_by_class": self.__class__.__name__
        }

        final_data = {
            "pipeline_parameters": params_to_save,
            "metadata": metadata
        }

        save_path = os.path.join(export_dir, filename)
        with open(save_path, "w") as f:
            json.dump(final_data, f, indent=4, ensure_ascii=False)

        print(f"Pipeline parameters saved to {save_path}")
        return save_path

    def _seri(self,x):
        """
        Convert object x into a JSON-serializable form.
        """


        if isinstance(x, (str, int, float, bool)) or x is None:
            return x


        if isinstance(x, torch.device):
            return str(x)


        if isinstance(x, Path):
            return str(x)


        if isinstance(x, list):
            return [self._seri(i) for i in x]
        if isinstance(x, dict):
            return {k: self._seri(v) for k, v in x.items()}


        if isinstance(x, torch.Tensor):
            return x.detach().cpu().tolist()


        if isinstance(x, torch.utils.data.Dataset):
            return f"<Dataset len={len(x)}>"


        from wbench.watermarks.Watermark import Watermark
        if isinstance(x, Watermark):
            return {
                "__watermark_class__": x.__class__.__name__,
                "config": {
                    k: self._seri(v) for k, v in x.__dict__.items()
                }
            }


        return repr(x)
