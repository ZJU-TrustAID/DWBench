"""Run the MarkNull backend on generated images before watermark auditing."""
from contextlib import contextmanager
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_pil_image, to_tensor


class _ProcessedImages(Dataset):
    """Read processed files lazily, including for auditors that index or revisit samples."""

    def __init__(self, directory, records):
        self.directory = directory
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        if index < 0:
            index += len(self.records)
        with Image.open(self.directory / f"{index}.png") as image:
            if image.size != (512, 512):
                raise ValueError(f"Unexpected MarkNull output dimensions for sample {index}")
            pixels = to_tensor(image.convert("RGB"))
        return {**record, "image": pixels}


class MarkNullEvader:
    CATEGORY = "post"

    def __init__(self, python, worker, cuda_visible_devices=None):
        self.python = Path(python).resolve(strict=True)
        self.worker = Path(worker).resolve(strict=True)
        self.cuda_visible_devices = cuda_visible_devices
        if not self.python.is_file() or not self.worker.is_file():
            raise ValueError("MarkNull requires a Python executable and a cohort worker file")

    @contextmanager
    def prepare_audit_dataset(self, generated_images, work_dir):
        """Preserve the sample metadata and keep decoded output images on disk."""
        with TemporaryDirectory(prefix="marknull-audit-", dir=work_dir) as scratch:
            root = Path(scratch)
            inputs = root / "inputs"
            inputs.mkdir()
            records = []
            for index, sample in enumerate(generated_images):
                record = dict(sample)
                pixels = record.pop("image")
                if pixels.shape != (3, 512, 512):
                    raise ValueError(f"MarkNull expects a 512×512 RGB tensor, got {pixels.shape}")
                to_pil_image(pixels.cpu()).save(inputs / f"{index}.png")
                records.append(record)
            if not records:
                raise ValueError("No generated images to audit")

            output = root / "outputs"
            env = os.environ.copy()
            if self.cuda_visible_devices is not None:
                env["CUDA_VISIBLE_DEVICES"] = str(self.cuda_visible_devices)
            subprocess.run(
                [str(self.python), "-E", "-B", "-u", str(self.worker),
                 "--cohort", str(inputs), "--output", str(output)],
                check=True,
                env=env,
            )
            processed = output / "marknull"
            if {path.name for path in processed.glob("*.png")} != {
                    f"{index}.png" for index in range(len(records))}:
                raise ValueError("MarkNull output does not match the audit cohort")

            yield _ProcessedImages(processed, records)
