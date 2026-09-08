import os
import sys
import time
import random
import numpy as np
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .evaders import PostEvader
from wbench import utils


class FineTuning(PostEvader):
    """FineTuning process.
    
    Args:
        training (dict): Training configuration.
        optimizer (dict): Optimizer configuration.
        scheduler (dict): Scheduler configuration.
        checkpoint (dict): Checkpoint configuration.
        device (str): Device to run the model, e.g., "cuda" or "cpu".
        layer (list or None): Layers to fine-tune, None for all layers.
    """
    def __init__(self, training, optimizer, scheduler, checkpoint, device="cuda", layer=None):


        self.training = training
        self.optimizer_config = optimizer
        self.scheduler_config = scheduler
        self.checkpoint_config = checkpoint
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.layer = layer

    def frozen(self, watermarked_model):
        """Frozen the layers which don't need to fine tuning.
        """
        if self.layer:
            for name, child in watermarked_model.named_children():
                if not name in self.layer:
                    for param in child.parameters():
                        param.requires_grad = False

    def get_dewatermarked_model(self, watermarked_train_set, raw_train_set, watermarked_model):
        """Fine-tune the watermarked model based on the provided schedule."""
        self.frozen(watermarked_model)
        print("Fine Tuning Started")


        logger = utils.Logger(log_dir=os.path.join(self.checkpoint_config["checkpoint_dir"], "logs"))


        train_loader = DataLoader(raw_train_set, batch_size=self.training["batch_size"], shuffle=True, pin_memory=True)


        watermarked_model.to(self.device)
        print(f"Model is on device: {next(watermarked_model.parameters()).device}")


        optimizer_type = self.optimizer_config['type']
        if optimizer_type == "SGD":
            optimizer = torch.optim.SGD(watermarked_model.parameters(), lr=self.optimizer_config['lr'],
                                        momentum=self.optimizer_config['momentum'],
                                        weight_decay=self.optimizer_config['weight_decay'])
        elif optimizer_type == "Adam":
            optimizer = torch.optim.Adam(watermarked_model.parameters(), lr=self.optimizer_config['lr'],
                                         weight_decay=self.optimizer_config['weight_decay'])
        else:
            raise ValueError(f"Unsupported optimizer type '{optimizer_type}'.")


        scheduler_type = self.scheduler_config['type']
        if scheduler_type == None or scheduler_type == "None":
            scheduler = None
        elif scheduler_type == "StepLR":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=self.scheduler_config['step_size'],
                                                        gamma=self.scheduler_config['gamma'])
        else:
            raise ValueError(f"Unsupported scheduler type '{scheduler_type}'.")


        criterion = torch.nn.CrossEntropyLoss()


        os.makedirs(self.checkpoint_config["checkpoint_dir"], exist_ok=True)
        checkpoint_path = os.path.join(self.checkpoint_config["checkpoint_dir"], f"fine_tuning_epoch_0.pth")
        torch.save({"model_state_dict": watermarked_model.state_dict()}, checkpoint_path)
        print(f"Raw checkpoint saved at {checkpoint_path}")


        for epoch in range(self.training['epochs']):
            watermarked_model.train()
            running_loss = 0.0
            correct = 0
            total = 0
            epoch_start_time = time.time()

            current_lr = optimizer.param_groups[0]['lr']

            progress_bar = tqdm(enumerate(train_loader), total=len(train_loader), desc=f"Epoch {epoch+1}/{self.training['epochs']}")
            for i, (inputs, labels) in progress_bar:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                optimizer.zero_grad()
                outputs = watermarked_model(inputs)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()


                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                accuracy = 100. * correct / total


                progress_bar.set_postfix({
                    'Loss': f'{(running_loss / (i + 1)):.4f}',
                    'Accuracy': f'{accuracy:.2f}%',
                    'LR': current_lr
                })

            if scheduler:
                scheduler.step()


            epoch_end_time = time.time()
            epoch_duration = epoch_end_time - epoch_start_time


            avg_loss = running_loss / len(train_loader)
            epoch_accuracy = 100. * correct / total
            logger.log_train_only(epoch+1, {"loss":avg_loss, "acc": epoch_accuracy, "lr": current_lr})

            print(f"Fine-Tuning epoch {epoch+1} completed in {epoch_duration:.2f} seconds.")


            if (epoch + 1) % self.training["save_interval"] == 0 or (epoch + 1) == self.training["epochs"]:
                checkpoint_path = os.path.join(self.checkpoint_config["checkpoint_dir"], f"fine_tuning_epoch_{epoch+1}.pth")
                torch.save({"model_state_dict": watermarked_model.state_dict()}, checkpoint_path)
                print(f"Checkpoint saved at {checkpoint_path}")

        logger.save()


        return watermarked_model