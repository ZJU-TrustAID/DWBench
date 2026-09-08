import os
import json

class Logger:
    def __init__(self, log_dir: str):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)
        self.epoch_logs = []
        self.log_data = {}

    def add_scalar(self, tag, scalar_value, global_step):
        if tag not in self.log_data:
            self.log_data[tag] = []

        self.log_data[tag].append({
            'step': global_step,
            'value': scalar_value
        })

    def log_epoch(self, epoch: int, train_metrics: dict, val_metrics: dict = None):
        epoch_log = {"epoch": epoch}
        epoch_log.update({f"train_{k}": v for k, v in train_metrics.items()})
        if val_metrics:
            epoch_log.update({f"val_{k}": v for k, v in val_metrics.items()})
        self.epoch_logs.append(epoch_log)

    def log_train_only(self, epoch: int, train_metrics: dict):
        self.log_epoch(epoch, train_metrics, val_metrics=None)

    def save(self):
        log_path = os.path.join(self.log_dir, "training_log.json")
        with open(log_path, "w") as f:
            json.dump({"epoch_logs": self.epoch_logs}, f, indent=4)
        print(f"Logs saved to {log_path}")

    def load(self):
        log_file = os.path.join(self.log_dir, 'log_data.json')
        if os.path.exists(log_file):
            with open(log_file, 'r') as f:
                self.log_data = json.load(f)
        else:
            print("Log file does not exist.")