# DarkIR 任务4与任务5操作手册

本手册对应工作表第4、5项：用成对公开测试图像评估恢复质量；用自拍暗光照片对照 Gamma、CLAHE 与 DarkIR；并启动一个可本地演示的图像恢复界面。仓库路径为 `D:\code_third\DarkIR`。公开数据上的 PSNR/SSIM 与无参考自拍照片的视觉观察分开记录，不能把论文表格中的数字当成本组实测结果。

## 一、先核对模型、环境和数据

在 PowerShell 中进入仓库：

```powershell
cd D:\code_third\DarkIR
```

任务4和任务5共用同一个配置和权重。当前示例配置 `options/test/AllLOL.yml` 使用 DarkIR-m（width=32）。权重文件应放在 `models\DarkIR_1k_cr_mt.pt`，并确认它确为该网络对应的多任务 checkpoint。若改用其他权重，必须同时换成相匹配的网络配置；不要只改文件名，也不要用 `strict=False` 忽略结构不匹配。

本项目已有的 `.venv` 是 Python 3.13 空环境，不适合仓库固定的 PyTorch 2.5.1。下面的操作统一使用 `.venv_task45`：

```powershell
py -3.10 -m venv .venv_task45
.\.venv_task45\Scripts\python.exe -m pip install --upgrade pip
# NVIDIA CUDA 12.4 环境：
.\.venv_task45\Scripts\python.exe -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
# 然后安装仓库依赖：
.\.venv_task45\Scripts\python.exe -m pip install -r requirements.txt
```

若使用 CPU，把 PyTorch 安装命令的 index URL 换成 `https://download.pytorch.org/whl/cpu`。官方仓库给出的参考环境是 Python 3.10.12、PyTorch 2.5.1、CUDA 12.4。历史本地评测使用 Python 3.10.6、PyTorch 2.7.1+cpu 和 torchvision 0.22.1+cpu。指标复测时记录实际使用的环境。

网页 Demo 的验收环境为 Gradio 5.12.0、Pydantic 2.10.6 和 FastAPI 0.115.6。已有项目环境可单独升级网页依赖：

```powershell
.\.venv_task45\Scripts\python.exe -m pip install gradio==5.12.0 pydantic==2.10.6 fastapi==0.115.6 requests
```

确认当前环境可以导入 `torch`、`torchvision`、`gradio`、`cv2`、`pytorch_msssim`、`PIL` 和 `yaml`：

```powershell
.\.venv_task45\Scripts\python.exe -c "import torch, torchvision, gradio, cv2, pytorch_msssim, PIL, yaml; print(torch.__version__, torch.cuda.is_available())"
```

如果仓库环境尚未配置，先依照官方 README 的 Python 3.10.12、PyTorch 2.5.1 / CUDA 12.4 版本要求建立环境，再安装 `requirements.txt`。已有可运行的项目环境不必重复安装。

成对数据目录中需有暗图与参考图文件夹，文件主名一致且尺寸相同。程序会递归查找 `Low`/`Normal`、`Input`/`GT` 等常见目录组合，并按不含扩展名的文件名配对。LOLv2-real 镜像的 `Test/Input` 和 `Test/GT` 可直接交给程序；LOLv2-synthetic 镜像同样检查测试集目录结构后运行。

真实照片测试建议至少 30 张：暗但较清晰、暗且有运动/失焦模糊、暗且噪声明显各 10 张。尽量覆盖室内/室外、人物/静物、亮暗混合场景；每类来自多个不同场景，避免连续拍摄的近重复照片。资源允许可增加到 45–60 张（每类 15–20 张）。保留原始相机文件，不对输入做手工提亮、降噪或锐化；记录设备、拍摄场景和类别。避免包含他人隐私、屏幕通知或证件信息。不要把作者示例图写成自拍实验。

## 二、任务4A：成对公开数据的定量评估

先在 LOLv2-real 测试集运行完整 100 对：

```powershell
.\.venv_task45\Scripts\python.exe task4_experiments.py `
  --config options/test/AllLOL.yml `
  --weights models/DarkIR_1k_cr_mt.pt `
  --dataset-root data/datasets/LOL-v2/Real_captured/test `
  --output-dir eval_results/task4_v2/lolv2_real
```

再运行 LOLv2-synthetic 测试集：

```powershell
.\.venv_task45\Scripts\python.exe task4_experiments.py `
  --config options/test/AllLOL.yml `
  --weights models/DarkIR_1k_cr_mt.pt `
  --dataset-root data/datasets/LOL-v2/Synthetic/test `
  --output-dir eval_results/task4_v2/lolv2_synth
```

SICE Part1 使用 `prepare_sice_subset.py` 按固定测试索引和曝光选择规则准备子集。已存在的完整准备目录会直接复用；运行评测：

```powershell
.\.venv_task45\Scripts\python.exe prepare_sice_subset.py `
  --sice-root data/datasets/SICE/Dataset_Part1 `
  --output-root eval_results/task4/sice_test_input

.\.venv_task45\Scripts\python.exe task4_experiments.py `
  --config options/test/AllLOL.yml `
  --weights models/DarkIR_1k_cr_mt.pt `
  --dataset-root eval_results/task4/sice_test_input `
  --output-dir eval_results/task4_v2/sice_part1_test `
  --max-side 1280
```

当前本机实际得到 41 对：测试索引列表中的 17 个场景不符合 7/9 张曝光的固定选图规则，故跳过。完整选择清单和跳过原因分别在 `selection_manifest.csv`、`skipped_scenes.csv`。本次将输入缩放到最长边 1280 推理，输出插值回原尺寸后计算指标；必须在结果说明中保留该设置。SICE Label 由多曝光融合/成像算法生成并经筛选，不等同于直接拍摄的正常曝光真值，因此单独报告，不与 LOLv2 成绩直接比较。

如数据目录不是上述结构，可用 `--low-dir` 和 `--gt-dir` 显式传入两侧目录。结果包括：

- `per_image_metrics.csv`：每张测试图的 PSNR、SSIM 与尺寸；
- `summary.csv`：图像数量、逐图指标算术平均、配对规则和缩放设置；
- `darkir_outputs/`：模型输出图；
- `worst_median_best.jpg`：按 PSNR 排序后最差、中位、最好三例的输入、DarkIR、参考图对照。

指标按 RGB、数据范围 `[0,1]` 计算。PSNR 由每张图的全像素 MSE 换算；SSIM 使用 `pytorch_msssim`；随后对图像逐张求算术平均。模型输出在指标计算前不做额外裁剪，保存图片时才裁剪到显示范围。默认 `--max-side 0` 不缩放；若为显存临时改用 `--max-side 768`，必须在结果说明中写出缩放设置，不能把该结果与原尺寸协议直接混为一谈。

论文 DarkIR-m 的 LOLv2-real 与 LOLv2-synthetic 报告值分别为 23.87 / 0.880 和 25.54 / 0.934（PSNR / SSIM）。这两个数字只作为论文对照列；要写成本组结果，必须以本次 CSV、权重来源、样本数量和预处理记录为依据。不同权重或评测实现可能造成差异，不以“接近论文数字”替代完整记录。

## 三、任务4B：自拍照片的视觉对照

确认 `images\inputs\personal` 中至少包含三类照片后运行：

```powershell
.\.venv_task45\Scripts\python.exe task4_experiments.py `
  --config options/test/AllLOL.yml `
  --weights models/DarkIR_1k_cr_mt.pt `
  --real-images images/inputs/personal `
  --output-dir eval_results/task4/personal `
  --gamma 0.5 `
  --max-side 1280
```

如需放大某处细节，可加 `--crop X Y W H`（原始照片像素坐标），例如 `--crop 420 180 300 240`。每张输入会得到三种结果图以及全图、局部放大对照图：

- `*_gamma.png`：Gamma 指数 0.5 的简单提亮；
- `*_clahe.png`：在 Lab 亮度通道上使用 CLAHE（clipLimit=2.0，8×8 tiles）；
- `*_darkir.png`：DarkIR 恢复结果；
- `*_comparison.jpg`、`*_zoom.jpg`：全图和局部并排图；
- `real_photo_manifest.csv`：文件名、尺寸、Gamma 和裁剪区域记录。

这部分没有清晰参考图，不计算 PSNR/SSIM。对全部 30 张进行检查，每类至少挑 3 张作为报告图，同时保留失败案例。观察亮度是否足够、颜色是否自然、噪声是否放大、纹理/边缘是否清楚、是否出现光晕或伪影。建议 3 位组员独立按 1–5 分评价亮度、细节、噪声控制、色彩自然度和伪影，并记录各方法平均分、每类结果和分歧；主观评分不能称为客观图像质量指标。若照片是裁剪或缩放后输入，也在记录中说明。

## 四、任务5：启动本地演示

先单张运行命令行实验或用任务4B 处理一张选定照片。确认模型权重和输入图片已在本机，再启动界面：

```powershell
.\.venv_task45\Scripts\python.exe app.py `
  --config options/test/AllLOL.yml `
  --weights models/DarkIR_1k_cr_mt.pt `
  --host 127.0.0.1 `
  --port 7860 `
  --max-side 1280
```

浏览器打开终端显示的 `http://127.0.0.1:7860`。如果 Gradio 提示无法访问 localhost，在启动 Demo 的 PowerShell 中执行 `$env:NO_PROXY = "127.0.0.1,localhost"` 后重启。选择仓库示例或上传照片，点击“运行恢复”，并检查原图、Gamma、CLAHE、DarkIR 四栏。通过 X/Y/宽/高滑块选取细节区域，点“放大对照”查看原图与 DarkIR 的局部对比。默认仅监听本机且关闭 Gradio 分享；运行时保持终端打开，结束按 `Ctrl+C`。

批量处理时，在页面下方“批量处理与统一下载”区域选择图片后点击“批量运行恢复”。若超过 50 张，页面会保留上传列表中的前 50 张并提示再次点击，第二次点击才开始处理。完成后可在预览区查看结果，并通过统一下载控件保存 ZIP。压缩包按 DarkIR、Gamma、CLAHE 分目录保存图像，并附 `manifest.csv`（原文件名、处理状态、尺寸、结果文件名和错误信息）。图片较多时分批上传。

最低演示检查清单：

1. 用一张仓库自带示例图走通单张上传、恢复、输出和放大；
2. 批量上传 3–5 张测试图，确认预览、ZIP 下载、三类输出目录和 CSV 清单；
3. 再用小组真实照片走通流程；
4. 记录模型权重、设备、演示图片和命令；
5. 保存一张结果截图并录制 30–60 秒备用视频；
6. 若界面出现显存不足，先将 `--max-side` 降至 768；将恢复结果已插值回原尺寸这一点记入演示说明。

## 五、现阶段材料状态

脚本会生成需要汇报的指标表、逐图结果、全图与局部对照图。真实照片必须由组员提供后才能产生真实场景结果；批量界面可将多张图片的输出统一打包下载。不要把尚未实际运行的个人照片结果写成已完成实验。
