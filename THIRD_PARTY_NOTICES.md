# Third-Party Notices

DWBench evaluates and adapts techniques introduced by third-party research
projects. Incorporated third-party material remains under its upstream terms.

The following source areas contain code derived from, adapted from, or informed
by upstream implementations. The license column records the status published
by each upstream repository.

| DWBench area | Upstream project | Upstream license status |
| --- | --- | --- |
| `wbench/models/train_text_to_image_lora*.py` | [Hugging Face Diffusers](https://github.com/huggingface/diffusers) training examples | Apache-2.0 |
| `wbench/utils/torchattacks/` | [torchattacks](https://github.com/Harry24k/adversarial-attacks-pytorch) and [BackdoorBox](https://github.com/THUYimingLi/BackdoorBox) | MIT and GPL-2.0 |
| `wbench/watermarks/SleeperAgent.py` | [Sleeper Agent](https://github.com/hsouri/Sleeper-Agent) and BackdoorBox | No license file in Sleeper Agent; GPL-2.0 for BackdoorBox |
| `wbench/watermarks/RadioActive.py` | [radioactive-lab](https://github.com/EleutherAI/radioactive-lab) | CC BY-NC 4.0 |
| `wbench/watermarks/watermark_model/models/siren/` | SIREN and [active_indexing](https://github.com/facebookresearch/active_indexing) components | CC BY-NC 4.0 for active_indexing; no license file identified for the remaining SIREN code |
| `wbench/watermarks/watermark_model/models/rivagan/` | [RivaGAN](https://github.com/DAI-Lab/RivaGAN) | MIT |
| `wbench/watermarks/SSL_multibit.py` | [SSL watermarking](https://github.com/facebookresearch/ssl_watermarking) and [pytorch-ssim](https://github.com/Po-Hsun-Su/pytorch-ssim) | CC BY-NC 4.0 and MIT |

Method citations are provided in the DWBench paper. Upstream copyright and
license headers are retained in the corresponding source files.
