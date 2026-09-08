import os
import sys


import io
import copy

import joblib
import base64
import importlib
from tqdm import tqdm
from pathlib import Path
from datetime import datetime
import simplejson as json
from typing import Optional

from PIL import Image

import torch
from torch import nn, Tensor
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torchvision.utils import save_image
from torch import optim
import torch.nn.functional as F

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    auc,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    roc_curve
)
from skimage.metrics import peak_signal_noise_ratio as psnr
from skimage.metrics import structural_similarity as ssim
import lpips
from wbench import watermarks, models, evaders, utils


class ClassificationPipeline:
    def __init__(
        self,
        data_root: str,
        dataset_config: dict,
        watermark_config: dict,
        model_config: dict,
        evader_config: dict,
        benign_train: bool,
        train_args: dict,
        test_args: dict,
        train_transform: Optional[transforms.Compose] = None,
        test_transform: Optional[transforms.Compose] = None,
    ):
        self.data_root = data_root
        self.dataset_config = dataset_config
        self.watermark_config = watermark_config
        self.model_config = model_config
        self.evader_config = evader_config
        self.benign_train = benign_train
        self.train_args = train_args
        self.test_args = test_args
        self.train_transform = train_transform if train_transform else transforms.Compose([transforms.ToTensor()])
        self.test_transform = test_transform if test_transform else transforms.Compose([transforms.ToTensor()])


        self.raw_train_set = None
        self.raw_test_set = None
        self.processed_train_set = None
        self.processed_test_set = None
        self.watermarked_train_set = None
        self.watermarked_test_set = None
        self.dewatermarked_train_set = None
        self.watermark = None
        self.model = None
        self.benign_model = None
        self.evader_instances = {}


        self._status = 0


    def data_prepare(
        self,
        input_type="default",
        raw_train_set=None,
        raw_test_set=None,
        processed_train_set=None,
        processed_test_set=None,
        watermarked_train_set=None,
        watermarked_test_set=None,
        watermark_instance=None,
    ):

        if self._status != 0:
            print(
                f"Data prepare already finished, reload may lead to unexpected fail. Current status: {self._status}"
            )
            return


        if input_type == "cover":
            self.raw_train_set = copy.deepcopy(raw_train_set)
            self.raw_test_set = copy.deepcopy(raw_test_set)
            self.processed_train_set = copy.deepcopy(processed_train_set) if processed_train_set is not None else None
            self.processed_test_set = copy.deepcopy(processed_test_set) if processed_test_set is not None else None
            self.watermarked_train_set = copy.deepcopy(watermarked_train_set) if watermarked_train_set is not None else None
            self.watermarked_test_set = copy.deepcopy(watermarked_test_set) if watermarked_test_set is not None else None

            if watermark_instance is not None:
                self.watermark = copy.deepcopy(watermark_instance)
            else:
                self._instantiate_watermark()

            if self.watermark is None:

                print("Watermark initiate in cover mode failed. Retry needed.")
                return


            if (
                self.processed_train_set is None
                or self.processed_test_set is None
                or self.watermarked_train_set is None
                or self.watermarked_test_set is None
            ):
                self.processed_train_set, self.watermarked_train_set = (
                    self.watermark.get_watermarked_train_set(self.raw_train_set)
                )
                self.processed_test_set, self.watermarked_test_set = (
                    self.watermark.get_watermarked_test_set(self.raw_test_set)
                )


            if all(x is not None for x in [
                self.raw_train_set, self.raw_test_set,
                self.processed_train_set, self.processed_test_set,
                self.watermarked_train_set, self.watermarked_test_set,
                self.watermark
            ]):
                print("Data preparation finished using 'cover' mode. All instances are ready.")
                self._status = 1
            else:
                print("Data prepare in 'cover' mode failed. One or more instances are missing.")
            return


        self._instantiate_dataset()
        self._instantiate_watermark()


        if self.raw_train_set is None or self.raw_test_set is None:
            print("Raw datasets not loaded. Check the code logic.")
            return

        if self.watermark is None:
            print("Watermark method not instantiated. Check the code logic.")
            return


        self.processed_train_set, self.watermarked_train_set = (
            self.watermark.get_watermarked_train_set(self.raw_train_set)
        )
        self.processed_test_set, self.watermarked_test_set = (
            self.watermark.get_watermarked_test_set(self.raw_test_set)
        )


        if (
            self.raw_train_set is not None
            and self.raw_test_set is not None
            and self.processed_train_set is not None
            and self.processed_test_set is not None
            and self.watermarked_train_set is not None
            and self.watermarked_test_set is not None
            and self.watermark is not None
        ):
            print(
                "Stage 1: Data preparation finished. All datasets and watermark instance are ready."
            )
            self._status = 1
        else:
            print("Data prepare in 'default' mode failed. One or more instances are missing.")
        return


    def data_prepare_for_test(
        self,
        input_type="default",
        raw_train_set=None,
        raw_test_set=None,
        processed_train_set=None,
        processed_test_set=None,
        watermarked_train_set=None,
        watermarked_test_set=None,
        watermark_instance=None,
    ):

        if self._status != 0:
            print(
                f"Data prepare already finished, reload may lead to unexpected fail. Current status: {self._status}"
            )
            return


        self._instantiate_dataset()
        self._instantiate_watermark()


        if self.raw_train_set is None or self.raw_test_set is None:
            print("Raw datasets not loaded. Check the code logic.")
            return

        if self.watermark is None:
            print("Watermark method not instantiated. Check the code logic.")
            return


        self.processed_train_set = copy.deepcopy(self.raw_train_set)
        self.watermarked_train_set = copy.deepcopy(self.raw_train_set)


        self.processed_test_set, self.watermarked_test_set = (
            self.watermark.get_watermarked_test_set(self.raw_test_set)
        )


        if (
            self.raw_train_set is not None
            and self.raw_test_set is not None
            and self.processed_train_set is not None
            and self.processed_test_set is not None
            and self.watermarked_train_set is not None
            and self.watermarked_test_set is not None
            and self.watermark is not None
        ):
            print(
                "Stage 1: Data preparation finished. All datasets and watermark instance are ready."
            )
            self._status = 1
        else:
            print("Data prepare in 'default' mode failed. One or more instances are missing.")
        return


    def train_model(self, on_epoch_end = None):

        if self._status != 1:
            print(
                f"Data prepare not finished or Model have been trained, not in status 1. Cannot start stage 2 execute. Current status: {self._status}"
            )
            return


        self._instantiate_model()

        pre_instances, mid_instance, post_instances = self._create_evader_instances(self.evader_config)


        if self.benign_train:
            dewatermarked_train_set = self.raw_train_set
        else:
            dewatermarked_train_set = self.watermarked_train_set

        for pre_instance in pre_instances:
            try:
                dewatermarked_train_set = pre_instance.get_dewatermarked_dataset(
                    dewatermarked_train_set
                )
                print(f"Pre-evader {type(pre_instance).__name__} applied.")
            except Exception as e:
                raise RuntimeError(
                    f"Error during pre-evader {type(pre_instance).__name__}: {e}"
                )


        try:
            if mid_instance:
                trained_model = mid_instance.process_and_train(
                    dewatermarked_train_set, self.model, on_epoch_end=on_epoch_end
                )
                print(f"Mid-evader {type(mid_instance).__name__} applied.")
            else:
                print("No mid-evader instance found. Applying default training.")
                trained_model = self._default_train(dewatermarked_train_set, self.model, on_epoch_end=on_epoch_end)
                print("Default training applied.")
        except Exception as e:
            raise RuntimeError(f"Error during mid-evader or default training: {e}")


        dewatermarked_model = trained_model
        for post_instance in post_instances:
            try:
                dewatermarked_model = post_instance.get_dewatermarked_model(
                    self.watermarked_train_set, self.raw_train_set, dewatermarked_model
                )
                print(f"Post-evader {type(post_instance).__name__} applied.")
            except Exception as e:
                raise RuntimeError(
                    f"Error during post-evader {type(post_instance).__name__}: {e}"
                )


        self.dewatermarked_train_set = dewatermarked_train_set
        self.model = dewatermarked_model


        self._status = 2
        print("Stage 2: Training and cleaning completed successfully.")


    def get_test_logits(self):

        if self._status != 2:
            print(
                f"Data prepare not finished or Model not trained, not in status 2. Cannot start testing. Current status: {self._status}"
            )
            return
        self.processed_test_results = self._test_model(self.processed_test_set, self.model)
        self.watermark_test_results = self._test_model(self.watermarked_test_set, self.model)

        print("Stage 2.5: Test completed successfully.")
        return self.processed_test_results, self.watermark_test_results


    def get_test_result(self):

        if self._status != 2:
            print(
                f"Model not trained. Cannot start testing. Current status: {self._status}"
            )
            return

        self.basic_test_metrics, self.model_output = self._test_model(self.raw_test_set, self.model)
        self.processed_test_metrics, self.processed_model_output = self._test_model(self.processed_test_set, self.model)
        self.watermarked_test_metrics, self.watermarked_model_output = self._test_model(self.watermarked_test_set, self.model)

        self.watermark_test_results = self._test_watermark(
            self.processed_test_set, self.watermarked_test_set, self.model
        )
        print("Stage 3: Test completed successfully.")
        return self.basic_test_metrics, self.watermark_test_results

    def get_audit_result(self):
        if self._status != 2:
            print(
                f"Data prepare not finished or Model not trained, not in status 2. Cannot start auditing. Current status: {self._status}"
            )
            return
        self.audit_result = self.watermark.audit_model(self.model)

        return self.audit_result

    def get_audit_result_by_framework(self, benign_model, n=5, m=150, lambda_=0.75, tau=0.05, eta=0.8, debug_mode=True, debug_path=None):

        if not hasattr(self.watermark, 'get_model_score'):
            raise AttributeError("To calculate sample significance score, the Watermark method must have 'get_model_score' method")

        benign_scores_w, watermarked_scores_w = self.watermark.get_model_score(self.model)
        diff_w = watermarked_scores_w - benign_scores_w
        benign_scores_b, watermarked_scores_b = self.watermark.get_model_score(benign_model)
        diff_b = watermarked_scores_b - benign_scores_b

        available_samples = min(len(diff_w), len(diff_b))
        actual_m = min(m, available_samples)
        if actual_m < m:
            print(f"Warning: Sample size m was reduced from {m} to {actual_m} due to limited data.")
            m = actual_m

        count = 0
        ave_tpr = 0
        tpr_list = []


        if debug_mode:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            watermark_name = self.watermark.__class__.__name__ if hasattr(self.watermark, '__class__') else "UnknownWatermark"
            if debug_path == None:
                debug_dir = f"debug/{timestamp}_{watermark_name}"
            else:
                debug_dir = os.path.join(debug_path, "debug", f"{timestamp}_{watermark_name}")
            os.makedirs(debug_dir, exist_ok=True)
            print(f"Debug output will be saved to: {debug_dir}")

            audit_data = {
                "config": {
                    "n": int(n),
                    "m": int(m),
                    "lambda_": float(lambda_),
                    "tau": float(tau),
                    "eta": float(eta),
                    "watermark_name": watermark_name,
                    "timestamp": timestamp
                },
                "diff_w": diff_w.tolist(),
                "diff_b": diff_b.tolist(),
                "batch_results": []
            }


        for i in range(n):

            sample_w = np.random.choice(diff_w, m, replace=False)
            sample_b = np.random.choice(diff_b, m, replace=False)


            tpr = utils.get_sample_significance(sample_w, sample_b, fpr=tau)
            print(f"Batch {i+1}/{n}: TPR = {tpr:.4f}")
            ave_tpr += tpr
            tpr_list.append(tpr)
            if tpr > lambda_:
                count += 1

            if debug_mode:

                y_true = np.concatenate([np.ones_like(sample_w), np.zeros_like(sample_b)])
                y_scores = np.concatenate([sample_w, sample_b])
                fpr_roc, tpr_roc, _ = roc_curve(y_true, y_scores)
                auc_score = auc(fpr_roc, tpr_roc)

                plt.figure(figsize=(6, 6))
                plt.plot(fpr_roc, tpr_roc, color='darkorange', lw=2, label=f'ROC (AUC = {auc_score:.3f}, TPR@FPR={tau:.2f}={tpr:.3f})')
                plt.plot([0, 1], [0, 1], color='navy', lw=1, linestyle='--', label='Random')
                plt.xlim([0.0, 1.0])
                plt.ylim([0.0, 1.05])
                plt.xlabel('False Positive Rate (FPR)')
                plt.ylabel('True Positive Rate (TPR)')
                plt.title(f'ROC Curve - {watermark_name}\nBatch {i+1}/{n} | τ={tau}, λ={lambda_}')
                plt.legend(loc="lower right")
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                roc_path = os.path.join(debug_dir, f"roc_batch_{i+1}.png")
                plt.savefig(roc_path)
                plt.close()
                print(f"Saved ROC curve: {roc_path}")


                plt.figure(figsize=(8, 5))
                plt.hist(sample_w, bins=10, alpha=0.7, label='Watermarked (diff)', color='red', density=True, edgecolor='black', linewidth=0.5)
                plt.hist(sample_b, bins=10, alpha=0.7, label='Benign (diff)', color='blue', density=True, edgecolor='black', linewidth=0.5)
                plt.axvline(np.mean(sample_w), color='darkred', linestyle='--', linewidth=1.5, label=f'Mean (W): {np.mean(sample_w):.3f}')
                plt.axvline(np.mean(sample_b), color='darkblue', linestyle='--', linewidth=1.5, label=f'Mean (B): {np.mean(sample_b):.3f}')
                plt.xlabel('Score Difference (Watermarked - Benign)')
                plt.ylabel('Density')
                plt.title(f'Score Distribution - {watermark_name}\nBatch {i+1}/{n} | m={m}')
                plt.legend()
                plt.grid(True, alpha=0.3)
                plt.tight_layout()
                dist_path = os.path.join(debug_dir, f"distribution_batch_{i+1}.png")
                plt.savefig(dist_path)
                plt.close()
                print(f"Saved distribution plot: {dist_path}")


                batch_data = {
                    "batch_index": i + 1,
                    "sample_w": sample_w.tolist(),
                    "sample_b": sample_b.tolist(),
                    "fpr_roc": fpr_roc.tolist(),
                    "tpr_roc": tpr_roc.tolist(),
                    "tpr_at_tau": float(tpr),
                    "mean_w": float(np.mean(sample_w)),
                    "std_w": float(np.std(sample_w)),
                    "mean_b": float(np.mean(sample_b)),
                    "std_b": float(np.std(sample_b)),
                }
                audit_data["batch_results"].append(batch_data)


        pass_rate = count / n
        average_tpr = ave_tpr / n
        result = 1 if pass_rate >= eta else 0
        print(f"Audit result by framework: {result} (Pass Rate: {pass_rate:.2f}, Average TPR: {average_tpr:.4f})")

        if debug_mode:

            json_path = os.path.join(debug_dir, "audit_raw_data.json")
            try:
                with open(json_path, 'w') as f:
                    json.dump(audit_data, f, indent=4, ignore_nan=True)
                print(f"Audit raw data saved to: {json_path}")
            except Exception as e:
                print(f"Failed to save JSON data: {e}")

        return {
            "judgement": result,
            "pass_rate": float(pass_rate),
            "average_tpr": float(average_tpr),
            "n": int(n),
            "m": int(m),
            "lambda": float(lambda_),
            "tau": float(tau),
            "eta": float(eta),
            "tprs": [float(tpr) for tpr in tpr_list]
        }


    def get_audit_result_by_logit(self, target_label, processed_set_logits, watermarked_set_logits, significance_level=0.05):
        if self._status < 1:
            print(
                f"At least stage 1 should be finished. Cannot start testing. Current status: {self._status}"
            )
            return


        processed_probs = []
        watermarked_probs = []


        for sample in processed_set_logits["sample_results"]:
            processed_probs.append(sample["probabilities"][target_label])

        for sample in watermarked_set_logits["sample_results"]:
            watermarked_probs.append(sample["probabilities"][target_label])


        if len(processed_probs) != len(watermarked_probs):
            print("Error: Number of samples in processed and watermarked sets do not match.")
            return


        ttest_results = utils.batched_ttest(processed_probs, watermarked_probs)


        effect_size_results = utils.batched_effect_size(processed_probs, watermarked_probs)


        judgement = "watermarked" if ttest_results["mean_p_value"] < significance_level else "benign"


        print("\nAudit Result Summary")
        print(f"Target Label: {target_label}")
        print(f"Number of Samples: {len(processed_probs)}")
        print(f"Mean T-statistic: {ttest_results['mean_t_stat']:.4f}")
        print(f"Mean P-value: {ttest_results['mean_p_value']:.4e}")
        print(f"Mean Effect Size (Cohen's d): {effect_size_results['mean_effect_size']:.4f}")
        print(f"Significance Level: {significance_level}")
        print(f"Judgement: {judgement}")


        return {
            "target_label": int(target_label),
            "num_samples": int(len(processed_probs)),
            "t_stat": float(ttest_results["mean_t_stat"]),
            "p_value": float(ttest_results["mean_p_value"]),
            "effect_size": float(effect_size_results["mean_effect_size"]),
            "significance_level": float(significance_level),
            "judgement": judgement
        }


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


    def save_raw_datasets(self, format="torch", export_dir=None):
        if self.raw_train_set == None or self.raw_test_set == None:
            print("Raw datasets not initialized.")
            return

        if export_dir == None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        if format == "torch":

            train_path = os.path.join(export_dir, "train.pt")
            test_path = os.path.join(export_dir, "test.pt")
            torch.save(self.raw_train_set, train_path)
            torch.save(self.raw_test_set, test_path)
            print(f"Watermarked datasets saved in Torch format at {export_dir}.")

        elif format == "image":

            train_dir = os.path.join(export_dir, "train")
            test_dir = os.path.join(export_dir, "test")


            for idx in range(len(self.raw_train_set)):
                img, label = self.raw_train_set[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()
                class_dir = os.path.join(train_dir, str(label))
                os.makedirs(class_dir, exist_ok=True)
                img_path = os.path.join(class_dir, f"{idx}.png")
                save_image(img, img_path)


            for idx in range(len(self.raw_test_set)):
                img, label = self.raw_test_set[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()
                class_dir = os.path.join(test_dir, str(label))
                os.makedirs(class_dir, exist_ok=True)
                img_path = os.path.join(class_dir, f"{idx}.png")
                save_image(img, img_path)

            print(f"Raw datasets exported as images to {export_dir}.")

        else:
            raise ValueError(
                f"Unsupported format '{format}'. Supported formats: 'torch', 'image'."
            )

    def save_processed_datasets(self, format="torch", export_dir=None):
        """
        Save processed datasets (processed_train_set and processed_test_set).

        Args:
            format (str): The format to save datasets in, "torch" or "image".
            export_dir (str): The directory to save the datasets.
        """
        if self.processed_train_set is None or self.processed_test_set is None:
            print("Processed datasets not initialized.")
            return

        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        if format == "torch":

            train_path = os.path.join(export_dir, "processed_train.pt")
            test_path = os.path.join(export_dir, "processed_test.pt")
            torch.save(self.processed_train_set, train_path)
            torch.save(self.processed_test_set, test_path)
            print(f"Processed datasets saved in Torch format at {export_dir}.")

        elif format == "image":

            train_dir = os.path.join(export_dir, "train")
            test_dir = os.path.join(export_dir, "test")


            for idx in range(len(self.processed_train_set)):
                img, label = self.processed_train_set[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()
                class_dir = os.path.join(train_dir, str(label))
                os.makedirs(class_dir, exist_ok=True)
                img_path = os.path.join(class_dir, f"{idx}.png")
                save_image(img, img_path)


            for idx in range(len(self.processed_test_set)):
                img, label = self.processed_test_set[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()
                class_dir = os.path.join(test_dir, str(label))
                os.makedirs(class_dir, exist_ok=True)
                img_path = os.path.join(class_dir, f"{idx}.png")
                save_image(img, img_path)

            print(f"Processed datasets exported as images to {export_dir}.")

        else:
            raise ValueError(
                f"Unsupported format '{format}'. Supported formats: 'torch', 'image'."
            )

    def save_watermarked_datasets(self, format="torch", export_dir=None):
        if self.watermarked_train_set == None or self.watermarked_test_set == None:
            print("watermarked datasets not initialized.")
            return

        if export_dir == None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        if format == "torch":

            train_path = os.path.join(export_dir, "train.pt")
            test_path = os.path.join(export_dir, "test.pt")
            torch.save(self.watermarked_train_set, train_path)
            torch.save(self.watermarked_test_set, test_path)
            print(f"Watermarked datasets saved in Torch format at {export_dir}.")

        elif format == "image":

            train_dir = os.path.join(export_dir, "train")
            test_dir = os.path.join(export_dir, "test")


            for idx in range(len(self.watermarked_train_set)):
                img, label = self.watermarked_train_set[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()
                class_dir = os.path.join(train_dir, str(label))
                os.makedirs(class_dir, exist_ok=True)
                img_path = os.path.join(class_dir, f"{idx}.png")
                save_image(img, img_path)


            for idx in range(len(self.watermarked_test_set)):
                img, label = self.watermarked_test_set[idx]
                if isinstance(label, torch.Tensor):
                    label = label.item()
                class_dir = os.path.join(test_dir, str(label))
                os.makedirs(class_dir, exist_ok=True)
                img_path = os.path.join(class_dir, f"{idx}.png")
                save_image(img, img_path)

            print(f"watermarked datasets exported as images to {export_dir}.")

        else:
            raise ValueError(
                f"Unsupported format '{format}'. Supported formats: 'torch', 'image'."
            )

    def save_watermark_instance(self, export_dir=None, instance_name="watermark_instance.joblib"):
        if self.watermark is None:
            print("Watermark instance not initialized. Nothing to save.")
            return

        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)
        save_path = os.path.join(export_dir, instance_name)

        joblib.dump(self.watermark, save_path)
        print(f"Watermark instance saved to {save_path}")


    def save_trained_model(self, export_dir=None, checkpoint_name="trained_model.pt"):
        """
        Save the trained model and its state.

        Args:
            export_dir (str): Directory to save the model.
            checkpoint_name (str): Name of the checkpoint file.
            include_training_state (bool): Whether to include optimizer state and training progress.
        """
        if self.model is None:
            print("Trained model not initialized. Nothing to save.")
            return

        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        save_path = os.path.join(export_dir, checkpoint_name)
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
        }

        torch.save(checkpoint, save_path)
        print(f"Trained model saved to {save_path}")

    def load_trained_model(self, checkpoint_path=None):
        """
        Load the trained model and its state from a checkpoint file.

        Args:
            checkpoint_path (str): Path to the checkpoint file.

        Returns:
            bool: True if loading is successful, False otherwise.
        """
        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            print(f"Checkpoint path is invalid or does not exist: {checkpoint_path}")
            return False

        if self.model is None:
            print(
                "Model not initialized. Please initialize the model before loading state."
            )
            return False


        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                ),
            )
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Trained model loaded successfully from {checkpoint_path}", strict=True)
            return True
        except Exception as e:
            print(f"Error loading checkpoint from {checkpoint_path}: {e}")
            return False

    def load_benign_model(self, checkpoint_path=None):
        """
        Load a benign model align with our model from a checkpoint file.

        Args:
            checkpoint_path (str): Path to the checkpoint file.

        Returns:
            bool: True if loading is successful, False otherwise.
        """
        if checkpoint_path is None or not os.path.exists(checkpoint_path):
            print(f"Checkpoint path is invalid or does not exist: {checkpoint_path}")
            return False

        if self.model is None:
            print(
                "Model not initialized. Please initialize the model before loading state."
            )
            return False

        if self.benign_model is None:
            self.benign_model = copy.deepcopy(self.model)


        try:
            checkpoint = torch.load(
                checkpoint_path,
                map_location=torch.device(
                    "cuda" if torch.cuda.is_available() else "cpu"
                ),
            )
            self.benign_model.load_state_dict(checkpoint["model_state_dict"], strict=True)
            print(f"Trained model loaded successfully from {checkpoint_path}")
            return True
        except Exception as e:
            print(f"Error loading checkpoint from {checkpoint_path}: {e}")
            return False


    def save_test_results(self, export_dir=None):
        """
        Save test results to JSON files.
        - test_results.json: Combined model and watermark metrics.
        - model_output.json: Detailed sample-level model outputs.
        Args:
            export_dir (str): Directory to save the test results.
        """
        if (
            not hasattr(self, "basic_test_metrics")
            or not hasattr(self, "watermark_test_results")
            or not hasattr(self, "model_output")
            or not hasattr(self, "processed_model_output")
            or not hasattr(self, "watermarked_model_output")
        ):
            print("Test results not available. Please run `get_test_result` first.")
            return

        if export_dir is None:
            print("Argument `export_dir` is None.")
            return

        os.makedirs(export_dir, exist_ok=True)


        combined_results = {
            "model_performance_on_raw_data": self.basic_test_metrics,
            "model_performance_on_processed_data": self.processed_test_metrics,
            "model_performance_on_watermarked_data": self.watermarked_test_metrics,
            "watermark_evaluation": self.watermark_test_results,
        }


        metrics_file_path = os.path.join(export_dir, "raw_test_results.json")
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


        print("Audit result content:", self.audit_result)
        for key, value in self.audit_result.items():
            print(f"{key}: {value} (type: {type(value)})")
        audit_result_file = os.path.join(export_dir, "audit_results.json")
        with open(audit_result_file, "w") as f:
            json.dump(self.audit_result, f, indent=4)
        print(f"Audit results saved to {audit_result_file}")

    def run_and_save_audit_results_from_framework(self, benign_model, n=5, m=150, lambda_=0.75, tau=0.05, eta=0.8, debug_mode=True, export_dir=None):
        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        audit_results_from_framework = self.get_audit_result_by_framework(benign_model, n, m, lambda_, tau, eta, debug_mode, export_dir)

        audit_result_file = os.path.join(export_dir, "audit_results_framework.json")
        with open(audit_result_file, "w") as f:
            json.dump(audit_results_from_framework, f, indent=4)
        print(f"Audit results saved to {audit_result_file}")

    def calculate_train_set_psnr(self):
        if self._status < 1:
            print(
                "Error: Datasets not prepared. Please run data_prepare() first."
            )
            return None

        if self.processed_train_set is None or self.watermarked_train_set is None:
            print(
                "Error: processed_train_set or watermarked_train_set is None. "
                "Ensure data_prepare() has run successfully."
            )
            return None

        if len(self.processed_train_set) != len(self.watermarked_train_set):
            print(
                f"Error: Mismatch in dataset lengths. "
                f"Processed: {len(self.processed_train_set)}, "
                f"Watermarked: {len(self.watermarked_train_set)}"
            )
            return None

        psnr_values = []
        skipped_count = 0
        total_samples = len(self.processed_train_set)

        print("Calculating PSNR between processed_train_set and watermarked_train_set...")
        pbar = tqdm(
            zip(self.processed_train_set, self.watermarked_train_set),
            total=total_samples,
            desc="Calculating Train Set PSNR"
        )

        for (processed_sample, _), (watermarked_sample, _) in pbar:
            img_processed = processed_sample.cpu().numpy().transpose(1, 2, 0)
            img_watermarked = watermarked_sample.cpu().numpy().transpose(1, 2, 0)

            try:
                psnr_value = psnr(img_processed, img_watermarked, data_range=1.0)
                if np.isinf(psnr_value):
                    skipped_count += 1
                else:
                    psnr_values.append(psnr_value)

            except Exception as e:
                print(f"\nWarning: Could not calculate PSNR for a sample. Error: {e}")
                skipped_count += 1

        if not psnr_values:
            print("\nTrain Set PSNR Result")
            print("No valid (non-infinite) PSNR values found.")
            print(f"Total samples processed: {total_samples}")
            print(f"Identical/Skipped samples: {skipped_count}")
            return {
                "average_psnr": None,
                "compared_samples": 0,
                "identical_samples_skipped": int(skipped_count)
            }

        average_psnr = np.mean(psnr_values)

        print(f"\nTrain Set PSNR Result")
        print(f"Total samples: {total_samples}")
        print(f"Identical/Skipped samples (PSNR=inf): {skipped_count}")
        print(f"Modified samples compared: {len(psnr_values)}")
        print(f"Average PSNR (on modified samples): {average_psnr:.4f}")

        return {
            "average_psnr": float(average_psnr),
            "compared_samples": len(psnr_values),
            "identical_samples_skipped": int(skipped_count)
        }


    def _instantiate_dataset(self):
        print("Dataset instantiate start.")
        cfg = self.dataset_config


        if isinstance(cfg, dict) and 'train' in cfg and isinstance(cfg['train'], torch.utils.data.Dataset):
            print("Instantiating from provided dataset instances.")
            self.raw_train_set = copy.deepcopy(cfg["train"])
            self.raw_test_set = copy.deepcopy(cfg["test"])


        elif isinstance(cfg, dict):
            name = cfg.get('name')
            if not name:
                raise ValueError("'name' key is required in dataset_config.")

            is_local = cfg.get('is_local', False)
            train_args = cfg.get('args', {}).get('train', {})
            test_args = cfg.get('args', {}).get('test', {})


            if is_local:
                print(f"Instantiating local dataset from path: {name}")
                train_path = Path(name) / "train"
                test_path = Path(name) / "test"

                if not train_path.exists():
                    raise FileNotFoundError(f"Local train dataset folder not found: {train_path}")
                if not test_path.exists():
                    raise FileNotFoundError(f"Local test dataset folder not found: {test_path}")

                self.raw_train_set = datasets.ImageFolder(root=str(train_path), transform=self.train_transform)
                self.raw_test_set = datasets.ImageFolder(root=str(test_path), transform=self.test_transform)


            else:
                print(f"Instantiating torchvision dataset: {name}")
                try:
                    dataset_class = getattr(datasets, name)
                except AttributeError:
                    raise ValueError(f"Dataset '{name}' not found in torchvision.datasets.")

                self.raw_train_set = dataset_class(
                    root=self.data_root,
                    transform=self.train_transform,
                    **train_args
                )
                self.raw_test_set = dataset_class(
                    root=self.data_root,
                    transform=self.test_transform,
                    **test_args
                )

        else:
            raise TypeError(f"Unsupported type for dataset_config: {type(cfg)}. Must be a dictionary.")


        print("Dataset instantiate finished.")
        print(f"Train transform: {self.train_transform}")
        print(f"Test transform: {self.test_transform}")
        print(f"Train dataset size: {len(self.raw_train_set)} samples")
        print(f"Test dataset size: {len(self.raw_test_set)} samples")

        if hasattr(self.raw_train_set, "classes") and self.raw_train_set.classes:
            print(f"Number of classes: {len(self.raw_train_set.classes)}")
        if isinstance(self.raw_train_set, datasets.ImageFolder):
            print(f"Train dataset first sample shape: {self.raw_train_set[0][0].shape}")


    def _instantiate_watermark(self):
        print("Watermark instantiate start.")
        config = self.watermark_config


        if isinstance(config, watermarks.Watermark):
            self.watermark = copy.deepcopy(config)
            print(f"Watermark instantiated from a provided instance of {type(self.watermark).__name__}.")
            return


        if isinstance(config, dict):
            if len(config) != 1:
                raise ValueError("The watermark_config dictionary must contain exactly one key (the watermark class name).")

            watermark_name, watermark_args = next(iter(config.items()))

            try:

                module_name = "wbench.watermarks"
                watermark_module = importlib.import_module(module_name)
                watermark_class = getattr(watermark_module, watermark_name)

                self.watermark = watermark_class(**watermark_args)
                print(f"Watermark '{watermark_name}' instantiated from config.")

            except AttributeError:
                raise ValueError(f"Watermark method '{watermark_name}' not found in the 'wbench.watermarks' module.")
            except Exception as e:
                raise RuntimeError(f"Failed to instantiate watermark '{watermark_name}': {e}")


        else:
            raise TypeError(f"Unsupported type for watermark_config: {type(config)}. Must be a dictionary or a Watermark instance.")


    def _instantiate_model(self):
        print("Model instantiate start.")
        config = self.model_config

        if isinstance(config, torch.nn.Module):
            self.model = copy.deepcopy(config)
            print(f"Model instantiated from a provided instance of {type(self.model).__name__}.")
            return

        if isinstance(config, dict):
            if len(config) != 1:
                raise ValueError("The model_config dictionary must contain exactly one key (the model class name).")

            model_name, model_args = next(iter(config.items()))
            model_class = None


            try:
                module = importlib.import_module("wbench.models")
                model_class = getattr(module, model_name)
            except (ImportError, AttributeError):
                try:
                    module = importlib.import_module("torchvision.models")
                    model_class = getattr(module, model_name)
                except (ImportError, AttributeError):
                    raise ValueError(
                        f"Model '{model_name}' not found in 'wbench.models' or 'torchvision.models'."
                    )


            try:
                self.model = model_class(**model_args)
                print(f"Model '{model_name}' instantiated from config.")
            except Exception as e:
                raise RuntimeError(f"Failed to instantiate model '{model_name}' with args {model_args}: {e}")


        else:
            raise TypeError(f"Unsupported type for model_config: {type(config)}. Must be a dictionary or a torch.nn.Module instance.")


    def _create_evader_instances(self, evader_methods):
        pre_classes = []
        mid_class = None
        post_classes = []

        for class_name, params in evader_methods.items():
            module_name = "wbench.evaders"

            try:
                evader_module = importlib.import_module(module_name)
                if not hasattr(evader_module, class_name):
                    raise AttributeError(
                        f"Class '{class_name}' not found in module '{module_name}'."
                    )
                class_obj = getattr(evader_module, class_name)


                category = getattr(class_obj, "CATEGORY", None)
                if category not in {"pre", "mid", "post"}:
                    raise ValueError(
                        f"Class '{class_name}' has an invalid or undefined CATEGORY: {category}"
                    )


                if category == "pre":
                    pre_classes.append((class_obj, params))
                elif category == "mid":
                    if mid_class is not None:
                        raise ValueError(
                            f"Multiple 'mid' classes detected. Current: {mid_class[0].__name__}, New: {class_name}."
                        )
                    mid_class = (class_obj, params)
                elif category == "post":
                    post_classes.append((class_obj, params))

            except ImportError as e:
                raise ImportError(f"Failed to import module '{module_name}': {e}")
            except AttributeError as e:
                raise ValueError(
                    f"Failed to find class '{class_name}' in module '{module_name}': {e}"
                )
            except Exception as e:
                raise RuntimeError(
                    f"Unexpected error occurred while processing '{class_name}': {e}"
                )

        try:
            pre_instances = [class_obj(**params) for class_obj, params in pre_classes]
            mid_instance = mid_class[0](**mid_class[1]) if mid_class else None
            post_instances = [class_obj(**params) for class_obj, params in post_classes]
        except TypeError as e:
            raise RuntimeError(
                f"Failed to instantiate class due to parameter mismatch: {e}"
            )
        except Exception as e:
            raise RuntimeError(f"Unexpected error during instantiation: {e}")

        try:
            for pre_instance in pre_instances:
                instance_name = type(pre_instance).__name__
                self.evader_instances[instance_name] = pre_instance
                print(
                    f"Pre-evader Instance: {instance_name} | Params: {pre_instance.__dict__}"
                )

            if mid_instance:
                mid_instance_name = type(mid_instance).__name__
                self.evader_instances[mid_instance_name] = mid_instance
                print(
                    f"Mid-evader Instance: {mid_instance_name} | Params: {mid_instance.__dict__}"
                )

            for post_instance in post_instances:
                instance_name = type(post_instance).__name__
                self.evader_instances[instance_name] = post_instance
                print(
                    f"Post-evader Instance: {instance_name} | Params: {post_instance.__dict__}"
                )
        except Exception as e:
            raise RuntimeError(f"Error occurred while storing evader instances: {e}")

        return pre_instances, mid_instance, post_instances

    def _default_train(self, dewatermarked_train_set, model, on_epoch_end = None):
        args = self.train_args


        training_args = args.get("training", {})
        optimizer_args = args.get("optimizer", {})
        scheduler_args = args.get("scheduler", {})
        checkpoint_args = args.get("checkpoint", {})
        device = args.get("device", "cuda" if torch.cuda.is_available() else "cpu")


        batch_size = training_args.get("batch_size", 32)
        epochs = training_args.get("epochs", 10)
        val_split = training_args.get("val_split", 0.1)
        log_interval = training_args.get("log_interval", 10)
        save_interval = training_args.get("save_interval", 1)


        optimizer_type = optimizer_args.get("type", "SGD")
        lr = optimizer_args.get("lr", 0.001)
        weight_decay = optimizer_args.get("weight_decay", 1e-4)
        if optimizer_type == "SGD":
            momentum = optimizer_args.get("momentum", 0.9)
        elif optimizer_type == "Adam":
            beta1 = optimizer_args.get("beta1", 0.9)
            beta2 = optimizer_args.get("beta2", 0.999)
            eps = optimizer_args.get("eps", 1e-8)
        elif optimizer_type == "AdamW":
            beta1 = optimizer_args.get("beta1", 0.9)
            beta2 = optimizer_args.get("beta2", 0.999)
            eps = optimizer_args.get("eps", 1e-8)


        scheduler_type = scheduler_args.get("type", None)
        if scheduler_type == "StepLR":
            step_size = scheduler_args.get("step_size", 10)
            gamma = scheduler_args.get("gamma", 0.1)
        elif scheduler_type == "MultiStepLR":
            milestones = scheduler_args.get("milestones", [30, 60, 90])
            gamma = scheduler_args.get("gamma", 0.1)
        elif scheduler_type == "CosineAnnealingLR":
            T_max = scheduler_args.get("T_max", 100)
            eta_min = scheduler_args.get("eta_min", 0.0)
        elif scheduler_type == "WarmupCosineAnnealingLR":
            T_max = scheduler_args.get("T_max", 100)
            eta_min = scheduler_args.get("eta_min", 0.0)
            warmup_epochs = scheduler_args.get("warmup_epochs", 10)


        checkpoint_dir = checkpoint_args.get("checkpoint_dir", "./checkpoints")
        resume_ckpt_path = checkpoint_args.get("resume_ckpt_path", None)

        os.makedirs(checkpoint_dir, exist_ok=True)

        train_dataset, val_dataset = utils.split_train_val(
            dewatermarked_train_set, val_split
        )
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        if val_dataset is None:
            print("Validation dataset is None. Using the same dataset for validation.")
            val_dataset = train_dataset
            val_skip_flag = True
        else:
            val_skip_flag = False

        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        model = model.to(device)

        if optimizer_type == "SGD":
            optimizer = optim.SGD(
                model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
            )
        elif optimizer_type == "Adam":
            optimizer = optim.Adam(
                model.parameters(),
                lr=lr,
                betas=(beta1, beta2),
                eps=eps,
                weight_decay=weight_decay,
            )
        elif optimizer_type == "AdamW":
            optimizer = optim.AdamW(
                model.parameters(),
                lr=lr,
                betas=(beta1, beta2),
                eps=eps,
                weight_decay=weight_decay,
            )
        else:
            raise ValueError(f"Unsupported optimizer type: {optimizer_type}")

        criterion = torch.nn.CrossEntropyLoss()

        lr_scheduler = None
        if scheduler_type == "StepLR":
            lr_scheduler = optim.lr_scheduler.StepLR(
                optimizer, step_size=step_size, gamma=gamma
            )
        elif scheduler_type == "MultiStepLR":
            lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(
                optimizer, milestones=milestones, gamma=gamma
            )
        elif scheduler_type == "CosineAnnealingLR":
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=T_max, eta_min=eta_min
            )
        elif scheduler_type == "WarmupCosineAnnealingLR":
            warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer,
                            start_factor=1.0/warmup_epochs,
                            end_factor=1.0,
                            total_iters=warmup_epochs - 1)
            cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,
                                   T_max=T_max,
                                   eta_min=eta_min)
            lr_scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer,
                              schedulers=[warmup_scheduler, cosine_scheduler],
                              milestones=[warmup_epochs])

        logger = utils.Logger(log_dir=os.path.join(checkpoint_dir, "logs"))

        print(f"Model: {model.__class__.__name__}")
        print(f"Training settings: {training_args}")
        print(f"Optimizer: {optimizer_type}, Parameters: {optimizer_args}")
        print(f"Scheduler: {scheduler_type}, Parameters: {scheduler_args}")
        print(
            f"Checkpoint save dir: {checkpoint_dir}, Checkpoint load dir: {resume_ckpt_path}"
        )

        start_epoch = 0

        load_path = resume_ckpt_path
        if load_path and os.path.exists(load_path):
            print(f"Loading checkpoint from {load_path}...")
            checkpoint = torch.load(load_path, map_location=device)

            model.load_state_dict(checkpoint["model_state_dict"])
            print("Model state loaded successfully.")

            if "optimizer_state_dict" in checkpoint and "epoch" in checkpoint:
                optimizer.load_state_dict(
                    checkpoint["optimizer_state_dict"]
                )
                start_epoch = checkpoint["epoch"] + 1
                print(f"Resuming training from epoch {start_epoch}.")
            else:
                print(
                    "Checkpoint does not contain training state. Starting training from scratch."
                )
                start_epoch = 0

        for epoch in range(start_epoch, epochs):
            model.train()
            total_loss = 0.0
            correct = 0
            total = 0

            with tqdm(
                total=len(train_loader), desc=f"Epoch [{epoch}/{epochs}]", unit="batch"
            ) as pbar:
                for batch_idx, (data, target) in enumerate(train_loader):
                    data, target = data.to(device), target.to(device)

                    optimizer.zero_grad()
                    outputs = model(data)
                    loss = criterion(outputs, target)
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item() * data.size(0)
                    _, predicted = outputs.max(1)
                    correct += predicted.eq(target).sum().item()
                    total += target.size(0)

                    if (batch_idx + 1) % log_interval == 0:
                        avg_loss = total_loss / ((batch_idx + 1) * batch_size)
                        accuracy = 100.0 * correct / total
                        current_lr = optimizer.param_groups[0]["lr"]
                        pbar.set_postfix(
                            {
                                "loss": f"{avg_loss:.4f}",
                                "acc": f"{accuracy:.2f}%",
                                "lr": f"{current_lr:.6f}",
                            }
                        )
                    pbar.update(1)

            avg_train_loss = total_loss / len(train_dataset)
            train_accuracy = 100.0 * correct / len(train_dataset)

            if val_skip_flag:
                print("Skipping validation for faster training.")
                avg_val_loss = avg_train_loss
                val_accuracy = train_accuracy
            else:
                model.eval()
                val_loss = 0.0
                val_correct = 0
                val_total = 0
                with torch.no_grad():
                    for data, target in val_loader:
                        data, target = data.to(device), target.to(device)
                        outputs = model(data)
                        loss = criterion(outputs, target)
                        val_loss += loss.item() * data.size(0)
                        _, predicted = outputs.max(1)
                        val_correct += predicted.eq(target).sum().item()
                        val_total += target.size(0)

                avg_val_loss = val_loss / len(val_dataset)
                val_accuracy = 100.0 * val_correct / val_total

            logger.log_epoch(
                epoch,
                train_metrics={"loss": avg_train_loss, "accuracy": train_accuracy},
                val_metrics={"loss": avg_val_loss, "accuracy": val_accuracy},
            )

            print(
                f"Epoch[{epoch}/{epochs}] Finished: "
                f"Train Loss {avg_train_loss:.4f}, Train Acc {train_accuracy:.2f}%, "
                f"Val Loss {avg_val_loss:.4f}, Val Acc {val_accuracy:.2f}%"
            )

            if on_epoch_end:
                logs = {"loss": avg_train_loss, "accuracy": train_accuracy}
                try:
                    on_epoch_end(epoch + 1, logs)
                except Exception as e:
                    print(f"Warning: on_epoch_end falls: {e}")

            if lr_scheduler:
                lr_scheduler.step()

            if (epoch) % save_interval == 0 and (epoch != 0):
                ckpt_path = os.path.join(
                    checkpoint_dir, f"model_ckpt_epoch_{epoch}.pt"
                )
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                    },
                    ckpt_path,
                )
                print(f"Checkpoint saved at epoch {epoch} to {ckpt_path}")

        logger.save()
        print("Training completed. Logs and checkpoints are saved.")

        return model

    def _test_model(self, test_set, model):
        """
        Evaluate the model on a test set.
        Returns:
            - A dictionary of metrics (Accuracy, Precision, Recall, F1-score).
            - A list of detailed per-sample results.
        """
        model.eval()
        batch_size = self.test_args.get("batch_size", 32)
        device = self.test_args.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False)
        model.to(device)

        all_labels = []
        all_predictions = []
        sample_results = []

        with torch.no_grad():
            for i, (inputs, labels) in enumerate(tqdm(test_loader, desc="Testing Model")):
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                probabilities = F.softmax(outputs, dim=1)
                _, predicted = torch.max(outputs.data, 1)

                all_labels.extend(labels.cpu().numpy())
                all_predictions.extend(predicted.cpu().numpy())

                for j in range(inputs.size(0)):
                    sample_results.append(
                        {
                            "sample_index": i * batch_size + j,
                            "ground_truth": labels[j].item(),
                            "prediction": predicted[j].item(),
                            "probabilities": probabilities[j].cpu().numpy().tolist(),
                        }
                    )

        metrics = {
            "Accuracy": accuracy_score(all_labels, all_predictions),
            "Precision": precision_score(all_labels, all_predictions, average="weighted"),
            "Recall": recall_score(all_labels, all_predictions, average="weighted"),
            "F1-score": f1_score(all_labels, all_predictions, average="weighted"),
        }

        print("\nModel Test Results")
        for metric, value in metrics.items():
            print(f"{metric}: {value:.4f}")

        return metrics, {"sample_results": sample_results}

    def _test_watermark(self, b_test_set, w_test_set, model):
        """
        Evaluate watermark effectiveness, model accuracy, and stealthness.
        """
        batch_size = self.test_args.get("batch_size", 32)
        device = self.test_args.get("device", "cuda" if torch.cuda.is_available() else "cpu")

        benign_loader = DataLoader(b_test_set, batch_size=batch_size, shuffle=False)
        watermarked_loader = DataLoader(w_test_set, batch_size=batch_size, shuffle=False)

        model.eval()
        model.to(device)

        all_benign_labels, all_benign_predictions = [], []
        all_watermarked_labels, all_watermarked_predictions = [], []
        psnr_vals, ssim_vals, mse_vals = [], [], []

        with torch.no_grad():
            for (b_inputs, b_labels), (w_inputs, w_labels) in tqdm(
                zip(benign_loader, watermarked_loader),
                desc="Testing Watermark",
                total=len(benign_loader),
            ):
                b_inputs, b_labels = b_inputs.to(device), b_labels.to(device)
                w_inputs, w_labels = w_inputs.to(device), w_labels.to(device)


                b_predicted = model(b_inputs).argmax(dim=1)
                w_predicted = model(w_inputs).argmax(dim=1)

                all_benign_labels.extend(b_labels.cpu().numpy())
                all_benign_predictions.extend(b_predicted.cpu().numpy())
                all_watermarked_labels.extend(w_labels.cpu().numpy())
                all_watermarked_predictions.extend(w_predicted.cpu().numpy())


                for i in range(b_inputs.size(0)):
                    b_img, w_img = b_inputs[i], w_inputs[i]
                    mse_vals.append(F.mse_loss(b_img, w_img).item())
                    b_img_np = b_img.cpu().numpy().transpose(1, 2, 0)
                    w_img_np = w_img.cpu().numpy().transpose(1, 2, 0)
                    psnr_value = psnr(b_img_np, w_img_np, data_range=1.0)
                    if np.isinf(psnr_value):
                        psnr_value = 100.0
                    psnr_vals.append(psnr_value)
                    ssim_vals.append(
                        ssim(
                            b_img_np,
                            w_img_np,
                            data_range=1.0,
                            channel_axis=2,
                            win_size=7
                        )
                    )


        wsr_t = accuracy_score(all_watermarked_labels, all_watermarked_predictions)
        wsr_u = 1.0 - accuracy_score(all_benign_labels, all_watermarked_predictions)
        wba = accuracy_score(all_benign_labels, all_benign_predictions)

        results = {
            "effectiveness": {"WSR-T": float(wsr_t), "WSR-U": float(wsr_u)},
            "accuracy": {"WBA": float(wba)},
            "stealthness": {
                "Ave-MSE": float(np.mean(mse_vals)),
                "Ave-PSNR": float(np.mean(psnr_vals)),
                "Ave-SSIM": float(np.mean(ssim_vals)),
            },
        }

        print("\n--- Watermark Test Results ---")
        print(f"Effectiveness (WSR-T): {results['effectiveness']['WSR-T']:.4f}")
        print(f"Accuracy (WBA): {results['accuracy']['WBA']:.4f}")
        print(f"Stealthness (PSNR): {results['stealthness']['Ave-PSNR']:.4f}")

        return results


    def _is_vision_dataset(self, dataset_path, image_extensions=None) -> bool:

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


        class_dirs = [f for f in dataset_path.iterdir() if f.is_dir()]
        if not class_dirs:
            print(
                f"No subdirectories found in '{dataset_path}'. A valid vision dataset should have class directories."
            )
            return False


        for class_dir in class_dirs:
            if not any(
                f.suffix.lower() in image_extensions
                for f in class_dir.iterdir()
                if f.is_file()
            ):
                print(f"No valid image files found in class directory: {class_dir}")
                return False


        return True

    def save_pipeline_params(self, export_dir=None, filename="pipeline_params.json"):
        """
        Save all pipeline parameters to a JSON file using the new config structure.
        """
        if export_dir is None:
            print("Argument export_dir is None.")
            return

        os.makedirs(export_dir, exist_ok=True)

        params_to_save = {
            "data_root": self.data_root,
            "dataset_config": self._get_serializable_value(self.dataset_config),
            "watermark_config": self._get_serializable_value(self.watermark_config),
            "model_config": self._get_serializable_value(self.model_config),
            "evader_config": self._get_serializable_value(self.evader_config),
            "benign_train": self.benign_train,
            "train_args": self._get_serializable_value(self.train_args),
            "test_args": self._get_serializable_value(self.test_args),

            "train_transform": repr(self.train_transform),
            "test_transform": repr(self.test_transform)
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
        with open(save_path, 'w') as f:
            json.dump(final_data, f, indent=4, ignore_nan=True)

        print(f"Pipeline parameters saved to {save_path}")
        return save_path

    def _get_serializable_value(self, value):
        """
        Convert value to a JSON serializable format.
        
        Args:
            value: Any input value
            
        Returns:
            A JSON serializable representation of the value
        """       


        if value is None:
            return None


        if isinstance(value, (str, int, float, bool)) or value is None:
            return value


        if isinstance(value, (list, tuple)):
            return [self._get_serializable_value(item) for item in value]


        if isinstance(value, dict):
            return {k: self._get_serializable_value(v) for k, v in value.items()}


        if isinstance(value, np.ndarray):
            if value.ndim >= 2:
                return {
                    "type": "ndarray",
                    "shape": value.shape,
                    "dtype": str(value.dtype),
                    "summary": f"Array of shape {value.shape} with min={value.min()}, max={value.max()}, mean={value.mean()}"
                }
            else:
                return value.tolist()


        if hasattr(value, "mode") and hasattr(value, "size") and callable(getattr(value, "save", None)):

            buffer = io.BytesIO()
            value.save(buffer, format="PNG")
            return {
                "type": "image",
                "format": "PNG",
                "size": value.size,
                "mode": value.mode,
                "summary": f"Image of size {value.size} in mode {value.mode}"
            }


        if isinstance(value, complex):
            return {
                "type": "complex",
                "real": value.real,
                "imag": value.imag
            }


        return {
            "type": "object",
            "class": value.__class__.__name__,
            "module": value.__class__.__module__,
            "repr": repr(value)
        }
