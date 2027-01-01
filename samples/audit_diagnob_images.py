"""Audit existing DiagnoB images through DWBench with an optional MarkNull evader."""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--metadata", type=Path)
    parser.add_argument("--prompt-key", default="prompt")
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--marknull-python", type=Path)
    parser.add_argument("--marknull-worker", type=Path)
    parser.add_argument("--marknull-gpu", help="Optional CUDA device list for the MarkNull worker alone")
    args = parser.parse_args()
    if bool(args.marknull_python) != bool(args.marknull_worker):
        parser.error("Supply both MarkNull backend paths to enable that PostEvader")
    if args.output.exists():
        parser.error("Choose a new audit result path")
    if not args.images.is_dir() or not args.detector.is_file():
        parser.error("Supply an image directory and a detector checkpoint")
    metadata = args.metadata or args.images / "metadata.jsonl"
    if not metadata.is_file():
        parser.error("Supply the matching image metadata JSONL")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch
    from wbench.pipeline import GenerationPipeline

    torch.set_num_threads(2)
    post = None
    if args.marknull_python:
        post = {"MarkNullEvader": {
            "python": args.marknull_python, "worker": args.marknull_worker,
            "cuda_visible_devices": args.marknull_gpu,
        }}
    pipeline = GenerationPipeline(
        data_root="", dataset_config={}, model_config={}, evader_config={},
        benign_train=False, train_args={}, prompts=[],
        watermark_config={"Diagnosis": {
            "watermark_rate": 0.4, "target_type": "wanet", "trigger": "lgl",
            "model_path": str(args.detector), "device": "cpu", "record_scores": True,
        }},
        test_args={
            "is_local_generation_img": True,
            "generation_img_dir": str(args.images),
            "generation_metadata_path": str(metadata),
            "generation_prompt_key": args.prompt_key,
            "audit_result_path": str(args.output),
            "post_evader": post,
        },
    )
    result = pipeline.get_audit_result()
    if result is None:
        raise RuntimeError("DWBench did not produce an audit result")
    print(f"Audited {len(result['scores'])} images with a detected fraction of {result['TPR']:.4f}")


if __name__ == "__main__":
    main()
