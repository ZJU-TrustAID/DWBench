import torch
from torch import nn
from typing import Dict, Union, Optional, List
from torchvision import transforms
from wbench import watermarks
from .generation_pipeline import GenerationPipeline
from .classification_pipeline import ClassificationPipeline

class Pipeline:
    def __new__(
        cls,
        data_root: Union[str, dict],
        dataset_config: dict,
        watermark_config: Union[dict, watermarks.Watermark],
        model_config: Union[dict, torch.nn.Module],
        evader_config: dict,
        benign_train: bool,
        train_args: dict,
        test_args: dict,
        prompts: Optional[Union[str, List[str]]] = None,
        train_transform: Optional[transforms.Compose] = None,
        test_transform: Optional[transforms.Compose] = None,
    ):
        """
        Factory class to automatically determine whether to instantiate GenerationPipeline 
        or ClassificationPipeline based on input parameters and model configuration.

        Args:
            data_root: Root path or dictionary containing datasets.
            dataset_config: Configuration dictionary for the dataset.
            watermark_config: Configuration dict or instance of the Watermark.
            model_config: Configuration dict or instance of the Model.
            evader_config: Configuration dictionary for evaders/evaders.
            benign_train: Boolean flag for benign training.
            train_args: Dictionary of training arguments.
            test_args: Dictionary of testing arguments.
            prompts: (Generation Only) List of prompts or path to JSONL for generation.
            train_transform: Optional transform for training data.
            test_transform: (Classification Only) Optional transform for testing data.

        Returns:
            An instance of GenerationPipeline or ClassificationPipeline.
        """

        if isinstance(model_config, dict):
            model_name = next(iter(model_config.keys()))
        elif isinstance(model_config, (torch.nn.Module, object)):
            model_name = model_config.__class__.__name__
        else:
            raise TypeError(f"Unsupported type for model_config: {type(model_config)}")

        generation_keywords = [
            "Stable Diffusion", "SDXL", "Kandinsky",
            "UNet", "LoRA", "DiffusionPipeline", "LatentDiffusion"
        ]

        classification_keywords = [
            "ResNet", "VGG", "AlexNet", "DenseNet",
            "Inception", "ViT", "EfficientNet", "MobileNet"
        ]

        is_generation = any(k.lower() in model_name.lower() for k in generation_keywords)
        is_classification = any(k.lower() in model_name.lower() for k in classification_keywords)


        if not is_generation and not is_classification:
            if prompts is not None:
                is_generation = True
                print(f"Model name '{model_name}' not recognized, but 'prompts' provided. Defaulting to GenerationPipeline.")
            else:

                is_classification = True
                print(f"Model name '{model_name}' not recognized. Defaulting to ClassificationPipeline.")


        if is_generation:
            print(f"Detected generation task (Model: {model_name}). Instantiating GenerationPipeline.")

            if prompts is None:
                raise ValueError("GenerationPipeline requires 'prompts' (str or list) to be provided.")

            return GenerationPipeline(
                data_root=data_root,
                dataset_config=dataset_config,
                watermark_config=watermark_config,
                model_config=model_config,
                evader_config=evader_config,
                benign_train=benign_train,
                train_args=train_args,
                test_args=test_args,
                prompts=prompts,
                train_transform=train_transform
            )

        else:
            print(f"Detected classification task (Model: {model_name}). Instantiating ClassificationPipeline.")
            return ClassificationPipeline(
                data_root=data_root,
                dataset_config=dataset_config,
                watermark_config=watermark_config,
                model_config=model_config,
                evader_config=evader_config,
                benign_train=benign_train,
                train_args=train_args,
                test_args=test_args,
                train_transform=train_transform,
                test_transform=test_transform
            )