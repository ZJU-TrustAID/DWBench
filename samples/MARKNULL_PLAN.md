# MARKNULL 接入规划与验证

基于 DWBench `9d7c1ad`，分支 `feat/marknull-postevader`。对照论文 2608.10166v1 第 7 页 Algorithm 1，首版选逐图 MARKNULL。论文第 5.4 节的 MARKNULL-A 需要另行训练和验证，留作独立扩展。

## 目标与位置

要测的是生成图经过 MARKNULL 后，数据集水印还能被审计器检出多少。论文研究生成图片中的水印，DWBench 的 DiagnoB 从训练数据引入信号。两者的信号来源不同，迁移效果需要实验确认。

```text
已保存的生成图或 generate_images() 的输出
  → get_audit_result() 取得图像和提示词
  → 可选的 MarkNullEvader 调用本地处理程序
  → Diagnosis 逐图打分
  → 保存 scores、TPR 和 VSR
```

现有生成管线的 train_model() 在训练结束后仍把训练集交给 post 模块，此时尚未出图。因此在 test_args.post_evader 启用本扩展，调用时机在生成之后、检测之前。现有 get_test_result() 的训练图指标不能衡量这次处理造成的画质变化。

## 分阶段实施

| 阶段 | 具体工作 | 验收条件 |
| --- | --- | --- |
| 1. 复用后端 | 使用工作区 marknull_reproduction/run_marknull_one.py。由独立 Python 进程加载本地 SD 1.5 和 VGG 资源，执行论文的编码、反演、逐图优化及解码。 | 后端接受编号 PNG，并为每个输入写回同名结果。 |
| 2. 对接数据 | [marknull.py](../wbench/evaders/marknull.py) 接受 512×512 RGB 张量，按顺序导出，校验返回文件名和尺寸。用可索引的数据集按需读回，保留每条记录的提示词。 | 样本顺序一致，缺图报错，退出后清理临时文件。 |
| 3. 对接审计 | [生成管线](../wbench/pipeline/generation_pipeline.py) 支持用已有图片直接审计。[数据适配](../wbench/utils/dataset_operation.py) 支持指定提示词字段。[Diagnosis](../wbench/watermarks/Diagnosis.py) 支持选择设备和逐图分数。 | 关闭选项时审计原图，开启后审计处理图。两组用同一权重和同一预处理。 |
| 4. 小规模验证 | [单独的审计入口](audit_diagnob_images.py) 用已有的 fixture-31 做一次原图和现场处理的对照。 | 两份 JSON 都包含一个样本和总体判定，且后端实际运行。 |
| 5. 后续效果验证 | 在当前版本先复核 DiagnoB 阳性组和干净组的基线，再对同一批图片做原图、仅 VAE 重建、MARKNULL 三组配对测试。 | 报告各组检出率、误报率、固定误报率下的检出率，单列原本检出后转为未检出的比例。另比对原图与处理图的 LPIPS、SSIM 和耗时。 |

## 本机复现

从 DWBench 根目录用 PowerShell 执行。依赖相邻目录的复现环境、模型缓存和测试图。输出文件名需使用新路径。以下命令把审计放在 CPU，独立后端使用 GPU 0。

```powershell
$rep = (Resolve-Path ../marknull_reproduction).Path
$env:PYTHONPATH = "$rep/dwbench_audit_deps"
$env:TORCH_HOME = "$rep/cache/torch"
$env:HF_HOME = "$rep/cache/huggingface"
$env:HF_HUB_OFFLINE = "1"
$env:CUDA_VISIBLE_DEVICES = "-1"
$pythonPath = "$rep/env-gs/Scripts/python.exe"
$images = "$rep/runs/dwbench-marknull-acceptance/fixture-31"
$detector = "wbench/watermarks/watermark_model/Detector/resnet18_watermark_classifier.pth"
$out = "outputs/marknull-" + (Get-Date -Format yyyyMMdd-HHmmss)
& $pythonPath -B samples/audit_diagnob_images.py --images $images --detector $detector --output "$out/original.json"
& $pythonPath -B samples/audit_diagnob_images.py --images $images --detector $detector --output "$out/processed.json" --marknull-python $pythonPath --marknull-worker "$rep/run_marknull_one.py" --marknull-gpu 0
```

## 本次结果

复用了旧版 6abd52c 的本地补丁，按 9d7c1ad 的 Diagnosis 改写检测器接入。新版保留 Resize 和 ImageNet 归一化，加载已有权重时通过本地 torchvision 构建 ResNet18。旧版报告和本次分数不能直接混用。

同一张 31.png 的原图分数为 0.224316，第一次现场处理后为 0.230426，两次均未检出。后端报告单图处理耗时 35.02 秒。该样本只能验证执行顺序和接口。另用模拟后端验证了顺序、提示词、多次读取、缺失输出报错和临时目录清理。输出 JSON 位于本机 outputs/marknull-check/。第 5 阶段仍待执行。
