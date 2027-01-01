# MarkNull for auditing generated images

This extension adds an opt-in image transformation to `GenerationPipeline.get_audit_result()`. The generation dataset is loaded first, MarkNull transforms the images while preserving sample order and prompts, and the existing watermark detector then audits the transformed dataset. The same entry point accepts saved images before a training stage has been run.

The MarkNull evader calls an external local backend. Use the audited `run_marknull_one.py` cohort worker in the reproduction project, with its own Python environment and existing SD 1.5 and VGG assets. The backend takes `--cohort` and `--output` and writes processed PNGs in the output's `marknull` subfolder. It runs in a separate process so its Python and Diffusers versions can differ from the DWBench environment. See the [MarkNull authors' implementation](https://github.com/NISP-Cybersecurity/USENIX-Security26_MarkNull) for the method and its dependencies.

## Running a local DiagnoB audit

From the DWBench checkout, use `samples/audit_diagnob_images.py` with the standard DWBench dependencies installed. The input metadata is a JSONL file with `file_name` and a prompt field. Use `--metadata` for a file outside the image folder, and `--prompt-key prompt_11` for the CelebA experiment's metadata format. The example keeps the Diagnosis detector on CPU so GPU memory is available to the transformation backend.

```powershell
python samples/audit_diagnob_images.py --images path/to/generated-images --metadata path/to/metadata.jsonl --detector path/to/detector.pth --output results/original.json

python samples/audit_diagnob_images.py --images path/to/generated-images --metadata path/to/metadata.jsonl --detector path/to/detector.pth --output results/marknull.json --marknull-python path/to/marknull/python.exe --marknull-worker path/to/run_marknull_one.py
```

The backend reads the existing weights and its Torch checkpoint cache. Set its `TORCH_HOME` and other cache directories to the existing local paths before enabling offline mode. The audit does not use a fine-tuned model to regenerate saved images. Use the same detector and metadata for the original and MarkNull conditions.

If the audit process needs to avoid GPU allocation, set `CUDA_VISIBLE_DEVICES=-1` for the audit and pass `--marknull-gpu 0` to expose the first GPU to the worker.

The same option is available when configuring `test_args` directly.

```python
{
    "post_evader": {
        "MarkNullEvader": {
            "python": "path/to/marknull/python.exe",
            "worker": "path/to/run_marknull_one.py",
        }
    }
}
```

The `TPR` field from the upstream Diagnosis implementation is the detected fraction under its default class decision. For a control image folder, interpret this same fraction as its false-positive rate. The example also records each image's score in the order of the supplied metadata. Use the saved scores to compare conditions at the same empirical false-positive rate.
