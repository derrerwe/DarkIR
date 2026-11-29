# DarkIR 任务4与任务5实验记录

## 任务4A：LOLv2 成对测试集

使用 DarkIR-m（3,321,638 参数，width=32）和 LOLv2-real、LOLv2-synthetic 各自的完整测试拆分。暗图与参考图递归按文件名匹配；synthetic 暗图名的前导 `r` 会规范化后与参考文件名配对。两侧尺寸必须一致。两组各配成 100 对，没有因尺寸问题丢弃图像。

| 数据集 | 本次样本数 | 本次 PSNR (dB) | 本次 SSIM | 论文 DarkIR-m PSNR / SSIM |
|---|---:|---:|---:|---:|
| LOLv2-real | 100 | 23.8773 | 0.8794 | 23.87 / 0.880 |
| LOLv2-synthetic | 100 | 25.5449 | 0.9347 | 25.54 / 0.934 |

PSNR 每张图按 RGB 像素 MSE、range `[0,1]` 计算，SSIM 使用 `pytorch_msssim.ssim(data_range=1)`；逐图计算后取算术平均。推理不缩放，指标计算前不裁剪预测，保存可视化结果时才裁剪到 `[0,1]`。每张图指标和输入/输出/参考图案例分别保存在 `eval_results/task4/lolv2_real/` 和 `eval_results/task4/lolv2_synth/`。

与论文报告值的差距均小于 0.01 dB 与 0.001 SSIM。当前数字是本次本机计算结果；论文值是单独的对照数据，两者没有混写。当前运行环境使用 Python 3.10.6、PyTorch 2.7.1+cpu、torchvision 0.22.1+cpu、OpenCV 4.11、Pillow 10.4、PyYAML 6.0.2、pytorch-msssim 1.0.0 和 Gradio 3.41.2。没有使用 CUDA；这与原报告记录的 RTX 4060 / torch 2.5.1 CUDA 环境不同，故只据此报告质量指标，不把本次运行作为原硬件测速的复核。

### 权重来源说明

沿用前一份小组报告使用的 `DarkIR_1k_cr_mt.pt` 文件名和 DarkIR-m 配置。该 checkpoint 从 Hugging Face 数据集镜像 `zsn1434/pth` 下载，下载后的 SHA-256 为 `FAFA5D8B48F645E4AF1AD96F811B9135A8C92458CD4F0180558F2CFE51F9BAA2`，与该仓库文件元数据一致；通过 `torch.load(weights_only=True)` 加载并严格匹配网络参数。该镜像不是 CIDAUT 作者账号，不能表述为作者官方托管文件，也没有独立的作者签名可验证。官方仓库说明 LOLv2 最佳结果来自联合多任务训练；官方 Hugging Face 模型页当前可见的权重为 `DarkIR_384.pt`。因此本次结果应准确表述为“使用小组沿用的 1k checkpoint 镜像在 LOLv2 测试拆分上的复测”，不要写成官方权重认证复现。

## 任务4B：Gamma / CLAHE / DarkIR 图像对照

程序已在仓库自带的 4 张作者示例输入（`assets/qualis/inputs/0010.png`、`0075.png`、`0087.png`、`0088.png`）上跑通，分别生成 Gamma、CLAHE、DarkIR 输出、全图对照图和局部放大图，位于 `eval_results/task4/author_examples/`。这仅用于验证实验脚本；它们不是组员自拍照片，不作为工作表要求的真实自拍实验结论。

已对 `assets/realtest/` 下 6 个图像文件运行 Gamma（γ=0.5）、CLAHE 和 DarkIR 对照，推理最长边 1280。目录中有 5 张相机照片和 1 张带视频平台叠字的截图；结果均保留，但截图不计作真实相机照片样本。对无参考图结果只做视觉观察，不计算 PSNR/SSIM。当前样本还没有按“暗但清晰 / 暗且模糊 / 暗且噪声明显”三类充分分层，后续若作为课程的自拍实验，需要补齐类别并记录拍摄设备与场景。

初步视觉观察：DarkIR 对较暗区域的提亮明显，台阶、河岸和室内摆件等细节更容易看见；对灯源和高亮区域可能提亮过度，个别图也能看到偏冷或偏艳的色彩变化。Gamma 的提亮较均匀，CLAHE 在这些样例中整体提亮较弱。上述是小样本主观观察，不是质量指标结论；报告应同时展示效果不理想的例子。

结果保存在 `eval_results/task4/assets_realtest/`：每张图都有 Gamma、CLAHE、DarkIR 输出、全图对照、局部放大和 `real_photo_manifest.csv`。当前项目目录中已重新出现 `assets/realtest/` 原始输入，共 6 个图像文件；以上结果仍是既有实验记录，并非本轮重新运行结果。该输入目录由 Git 忽略，需显式添加才会上传。

### 额外样例批次：LEDNet 仓库输入图

为扩大定性检查范围，又对项目内 `data/datasets/LEDNet/inputs/real/` 的 10 张图和 `inputs/synthetic/` 的 4 张图运行 Gamma、CLAHE、DarkIR 对照。共 14 张，结果分别位于 `eval_results/task4/lolblur_real_unpaired/` 和 `eval_results/task4/lolblur_synthetic_unpaired/`。这些是 LEDNet 仓库提供的推理输入样例，不是 LOLBlur 官方测试拆分，且没有对应 GT；因此只作为额外视觉检查，不报告 PSNR/SSIM，也不把它们称作新增数据集定量成绩。

### 任务4C：SICE Part1 外部配对子集

在原始 SICE Part1 的 360 个场景中，依据第三方整理版 SICE 测试集卡列出的测试场景索引和曝光选择规则构造子集。测试索引共 58 个；本地原始数据里仅 41 个场景符合该规则（7 张曝光取第 3 张，9 张曝光取第 4 张），且与对应 Label 尺寸一致，因此实际评测 41 对。其余 17 个因曝光数为 4、5、8 或 17–20 张而没有该整理版定义的明确选图规则，予以排除。每对输入和 Label 尺寸一致，未裁剪。

推理在最长边 1280 下进行，DarkIR 输出插值回输入原尺寸后，与原尺寸 Label 计算 RGB PSNR/SSIM；未在指标前裁剪预测。逐图结果均值为 **17.6193 dB / 0.7164**。SICE 的 Label 是由多曝光融合/成像算法生成并筛选的参考图，不等同于相机直接拍摄的正常曝光真值；同时本次使用缩放推理。因此该数值只代表上述 41 对子集与本次协议，不应与 LOLv2 或论文数值直接比较，也不宣称覆盖 SICE 完整测试集。

结果目录 `eval_results/task4/sice_part1_test/` 保存逐图指标、汇总和最差/中位/最好案例；`eval_results/task4/sice_test_input/selection_manifest.csv` 记录逐场景暗图索引、参考图和分辨率，`skipped_scenes.csv` 记录被排除的场景。准备脚本为 `prepare_sice_subset.py`，可从原始数据重新建立评测输入。

## 任务5：本地 demo

将官方简单入口重做为本地 Gradio Blocks 界面，提供单图选择、Gamma/CLAHE/DarkIR 四栏、状态提示、可调局部框和输入/DarkIR 放大对照。新增批量上传（最多 50 张）、结果预览和 ZIP 统一下载；压缩包包含 DarkIR/Gamma/CLAHE 输出与 `manifest.csv`。启动后绑定 `127.0.0.1:7860`，`share=False`。单图界面此前在 CPU 下成功加载权重并启动，`GET http://127.0.0.1:7860` 返回 HTTP 200。批量上传和 ZIP 下载是本次新增，尚未在本轮重新启动界面做端到端确认；实际小组自拍的演示仍需照片到位后再确认。

另生成了约 32 秒的 `DarkIR_demo_backup.mp4`：由四张作者示例的全图和局部对照结果拼成，用于结果展示备用；它不是录制 Gradio 操作过程的屏幕录像。若老师要求操作录屏，需在加入小组自拍后现场录制一次。

## 生成内容

- `task4_experiments.py`：成对数据评估及真实照片对照脚本；
- `app.py`：改造后的本地 demo；
- `Task4_5_使用手册.md`：数据、命令、输出、演示和评价边界；
- `eval_results/task4/lolv2_real/`、`eval_results/task4/lolv2_synth/`：逐图 CSV、汇总 CSV、恢复输出和最差/中位/最好对照图；
- `eval_results/task4/author_examples/`：仓库示例图的 Gamma/CLAHE/DarkIR 全图与局部对照。
- `eval_results/task4/lolblur_real_unpaired/`、`eval_results/task4/lolblur_synthetic_unpaired/`：LEDNet 仓库输入样例的 10+4 张定性对照；无参考图，不含 PSNR/SSIM。
- `prepare_sice_subset.py`：按固定测试场景索引与曝光规则准备 SICE 配对子集；
- `eval_results/task4/sice_test_input/`：41 对 SICE 输入/Label、选样和排除清单；
- `eval_results/task4/sice_part1_test/`：41 对 SICE 子集的逐图指标、均值和案例图。
- `eval_results/task4/assets_realtest/`：`assets/realtest/` 中 6 个图像文件的真实场景定性对照（含 5 张相机照片和 1 张截图）。

## 来源

- 作者仓库与论文表格、训练说明：[Fundacion-Cidaut/DarkIR](https://github.com/Fundacion-Cidaut/DarkIR)
- 作者账号当前公开的 Hugging Face checkpoint：[Cidaut/DarkIR](https://huggingface.co/Cidaut/DarkIR/tree/main)
- 本次沿用的 1k 文件镜像及其哈希元数据：[zsn1434/pth](https://huggingface.co/datasets/zsn1434/pth/tree/main)
- LOLv2-real 测试拆分镜像：[okhater/lolv2-real](https://huggingface.co/datasets/okhater/lolv2-real/tree/main)
- LOLv2-synthetic 测试拆分镜像：[okhater/lolv2-synthetic](https://huggingface.co/datasets/okhater/lolv2-synthetic/tree/main)
- SICE 配对测试集整理说明（尚未下载、尚未评测）：[okhater/SICE dataset card](https://huggingface.co/datasets/okhater/SICE)
