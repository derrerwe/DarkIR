# [CVPR 2025] DarkIR：鲁棒低光照图像恢复

[![Hugging Face](https://img.shields.io/badge/Demo-%F0%9F%A4%97%20Hugging%20Face-blue)](https://huggingface.co/spaces/Cidaut/DarkIR) 
[![论文](https://img.shields.io/badge/arXiv-Paper-<COLOR>.svg)](https://arxiv.org/abs/2412.13443)

**[Daniel Feijoo](https://scholar.google.com/citations?hl=en&user=hqbPn4YAAAAJ), [Juan C. Benito](https://scholar.google.com/citations?hl=en&user=f186MIUAAAAJ), [Alvaro Garcia](https://scholar.google.com/citations?hl=en&user=c6SJPnMAAAAJ), [Marcos V. Conde](https://scholar.google.com/citations?user=NtB1kjYAAAAJ&hl=en)**（CIDAUT AI 与维尔茨堡大学）

🚀 本模型发表于 CVPR 2025。欢迎在 🤗 [Hugging Face Spaces：DarkIR](https://huggingface.co/spaces/Cidaut/DarkIR) 在线体验，也可下载[模型权重/检查点](https://cidautes-my.sharepoint.com/:f:/g/personal/alvgar_cidaut_es/Epntbl4SucFNpeIT_jyYZ-cB9BamMbacbyq_svrkMCpShA?e=XB9YBB)或访问 [Hugging Face 检查点页面](https://huggingface.co/Cidaut/DarkIR/)。

**简要介绍：** 夜间或暗光环境下拍摄的图像常同时存在亮度不足、噪声和模糊。以往方法往往分别处理这些问题。DarkIR 使用单个模型联合处理照明、噪声和模糊，完成一体化低光照图像恢复。

## 课程任务4和任务5

任务进度见[项目索引](docs/task4_5/README.md)，操作步骤见[使用手册](docs/task4_5/Task4_5_使用手册.md)，实验设置和结果见[实验记录](docs/task4_5/Task4_5_实验记录.md)。本地 Gradio 界面支持单张图片对照，以及多张图片上传后统一下载 DarkIR、Gamma、CLAHE 结果。评测脚本为 `task4_experiments.py` 和 `prepare_sice_subset.py`，界面入口为 `app.py`；实验输出位于 `eval_results/task4/`。

各目录及主要项目文件的用途见[项目目录说明](docs/项目目录说明.md)。

*论文在 LOLBlur、RealLOLBlur、LOL、LOLv2 和 LSRW 数据集上评估了模型。欢迎关注本仓库获取更新。*

🔥 [2025 年消息] DarkIR 在 3 项 NTIRE 挑战赛中取得了优异成绩：
- “NTIRE 2024 低光照图像增强挑战赛”
- “NTIRE 2025 高效连拍 HDR 与图像恢复挑战赛”
- “NTIRE 2025 日夜场景双焦点图像去雨挑战赛”

<details>
<summary> <b> 摘要 </b> </summary>
> 夜间或暗光条件下拍摄的照片通常会因环境亮度低和长曝光而出现噪声、亮度不足及模糊。去模糊与低光照图像增强（LLIE）在这类场景中彼此相关，但许多图像恢复方法仍将它们分开处理。本文提出一种高效、鲁棒的多任务低光照图像恢复网络。与当前常见的 Transformer 模型路线不同，本文设计了新的注意力机制，以扩大高效 CNN 的感受野。与以往方法相比，该方法减少了参数量和 MAC 运算量。DarkIR 在 LOLBlur、LOLv2 和 Real-LOLBlur 等数据集上取得了具有竞争力的结果，并能泛化到真实夜景和暗光图像。
</details>



| <img src="assets/teaser/0085_low.png" alt="add" width="450"> | <img src="assets/teaser/0085_retinexformer.png" alt="add" width="450"> | <img src="assets/teaser/0085_darkir.png" alt="add" width="450"> |
|:-------------------------:|:-------------------------:|:-------------------------:|
| 暗光且模糊 | RetinexFormer | **DarkIR（本文方法）** |
| <img src="assets/teaser/low00747.png" alt="add" width="450"> | <img src="assets/teaser/low00747_lednet.png" alt="add" width="450"> | <img src="assets/teaser/low00747_darkir.png" alt="add" width="450"> |
| 暗光但无明显模糊 | LEDNet | **DarkIR（本文方法）** |

&nbsp;

## 网络结构

![DarkIR 网络结构示意图](/assets/networks-scheme.png)

## 环境依赖与安装

- Python == 3.10.12
- PyTorch == 2.5.1
- CUDA == 12.4
- 其他依赖包见 `requirements.txt`

```
# 克隆本仓库
git clone https://github.com/Fundacion-Cidaut/DarkIR.git
cd DarkIR

# 创建 Python 环境
python3 -m venv venv_DarkIR
source venv_DarkIR/bin/activate

# 安装 Python 依赖
pip install -r requirements.txt
```

## 数据集
训练和/或评测使用的数据集如下：

| 数据集 | 图像数量 | 来源 |
| -----------| :---------------:|------|
| LOL-Blur | 10,200 对训练图像 / 1,800 对测试图像 | [LEDNet](https://github.com/sczhou/LEDNet) |
| LOLv2-real | 689 对训练图像 / 100 对测试图像 | [Google Drive](https://drive.google.com/file/d/1dzuLCk9_gE2bFF222n3-7GVUlSVHpMYC/view) |
| LOLv2-synth | 900 对训练图像 / 100 对测试图像 | [Google Drive](https://drive.google.com/file/d/1dzuLCk9_gE2bFF222n3-7GVUlSVHpMYC/view) |
| LOL | 485 对训练图像 / 15 对测试图像 | [官方网站](https://daooshee.github.io/BMVC2018website/) |
| Real-LOLBlur | 1,354 张非配对图像 | [LEDNet](https://github.com/sczhou/LEDNet) |
| LSRW-Nikon | 3,150 对训练图像 / 20 对测试图像 | [R2RNet](https://github.com/JianghaiSCU/R2RNet) |
| LSRW-Huawei | 2,450 对训练图像 / 30 对测试图像 | [R2RNet](https://github.com/JianghaiSCU/R2RNet) |
<!-- |DICM|||
|NPE|||
|MEF|||
|LIME|||
|VV||| -->

可下载所需数据集并放入 `/data/datasets` 目录进行测试。

## 论文结果
下表为论文报告的结果，不是本项目本机复测结果。论文评估了不同规模的 DarkIR：**DarkIR-m** 的通道数为 32，参数量为 3.31 M，计算量为 7.25 GMACs；**DarkIR-l** 的通道数为 64，参数量为 12.96 M，计算量为 27.19 GMACs。

| 数据集 | 模型 | PSNR | SSIM | LPIPS |
| -----------| :---------------:|:------:|------|------|
|LOL-Blur    | DarkIR-m| 27.00| 0.883| 0.162|
|   | DarkIR-l| 27.30| 0.898| 0.137|
|LOLv2-real  | DarkIR-m| 23.87| 0.880| 0.186|
|LOLv2-synth | DarkIR-m| 25.54| 0.934| 0.058|
|LSRW-Both | DarkIR-m| 18.93| 0.583| 0.412|

Real-LOLBlur 数据集上的感知质量指标如下：

| 模型 | MUSIQ | NRQM | NIQE |
| -----------| :---------------:|:------:|:------:|
| DarkIR-m| 48.36| 4.983| 4.998|
| DarkIR-l| 48.79| 4.917| 5.051|

> LOLBlur 的结果来自仅使用该数据集训练的模型。LOLv2-real、LOLv2-synth 和 LSRW 上的最佳结果来自联合多任务训练：训练数据包括 LOLBlur 及另外三个数据集；该模型在 LOLBlur 上达到 26.63 dB PSNR 和 0.875 SSIM。Real-LOLBlur 的结果则来自仅使用 LOLBlur 训练的模型。

此外，论文还使用 **DarkIR-m** 在真实场景的非配对低光照图像数据集上进行了测试，数据集可从 [Google Drive](https://drive.google.com/drive/folders/0B_FjaR958nw_djVQanJqeEhUM1k?usp=sharing) 下载：

| | DICM| MEF  | LIME | NPE | VV |
| -----------| :---------------:|:------:|:------:|:------:|:------:|
| BRISQUE| 18.688| 13.903| 21.62| 12.877|  26.87|
| NIQE| 3.759| 3.448| 4.074| 3.991|  3.74|

<!--
## 模型训练

运行以下命令，可从头开始训练网络：

```python train.py```

训练配置文件位于 `/options/train/Baseline.yml`，可在其中选择训练所用的数据集。 -->

## 评测

如需复现论文结果，可在对应数据集上运行 DarkIR 评测：

- 从 [OneDrive](https://cidautes-my.sharepoint.com/:f:/g/personal/alvgar_cidaut_es/Epntbl4SucFNpeIT_jyYZ-cB9BamMbacbyq_svrkMCpShA?e=XB9YBB) 下载模型权重并放入 `/models`。
- 运行 `python testing.py -p ./options/test/<config.yml>`。默认配置用于 LOLBlur。

> 也可运行 `python testing_unpaired.py -p ./options/test/<config.yml>`，查看 Real-LOLBlur 和其他非配对低光照数据集的定性结果。默认配置为 RealBlur。

## 推理

运行以下命令，可恢复指定文件夹中的全部图像：

```python inference.py -i <folder_path>```

恢复后的图像保存在 `./images/results`。

运行以下命令，可对视频逐帧进行推理：

```python inference_video.py -i /path/to/video.mp4```

处理结果保存在 `./videos/results`。

## 效果示例

<p align="center"> <strong>  LOLv2-real </strong> </p>

| <img src="assets/lolv2real/low00733_low.png" alt="add" width="300"> | <img src="assets/lolv2real/00733_snr.png" alt="add" width="300"> | <img src="assets/lolv2real/low00733_retinexformer.png" alt="add" width="300"> | <img src="assets/lolv2real/low00733_darkir.png" alt="add" width="300"> | <img src="assets/lolv2real/normal00733.png" alt="add" width="300"> |
|:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|
| 暗光输入 | SNR-Net | RetinexFormer | **DarkIR（本文方法）** | 参考图 |

<p align="center"> <strong>  LOLv2-synth </strong> </p>

| <img src="assets/lolv2synth/r13073518t_low.png" alt="add" width="300"> | <img src="assets/lolv2synth/r13073518t_snr.png" alt="add" width="300"> | <img src="assets/lolv2synth/r13073518t_retinexformer.png" alt="add" width="300"> | <img src="assets/lolv2synth/r13073518t_darkir.png" alt="add" width="300"> | <img src="assets/lolv2synth/r13073518t_normal.png" alt="add" width="300"> |
|:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|:-------------------------:|
| 暗光输入 | SNR-Net | RetinexFormer | **DarkIR（本文方法）** | 参考图 |

&nbsp;

<p align="center"> <strong> Real-LOLBlur 夜景示例 </strong> </p>


<p align="center">  <img src="assets/qualis_realblur_night.jpg" alt="Real-LOLBlur 夜景恢复示例" width="70%"> </p>

## 引用

本文已被 IEEE/CVF Conference on Computer Vision and Pattern Recognition（CVPR）2025 接收并发表。如在研究中使用本项目，请引用：

```
@InProceedings{Feijoo_2025_CVPR,
    author    = {Feijoo, Daniel and Benito, Juan C. and Garcia, Alvaro and Conde, Marcos V.},
    title     = {DarkIR: Robust Low-Light Image Restoration},
    booktitle = {Proceedings of the Computer Vision and Pattern Recognition Conference (CVPR)},
    month     = {June},
    year      = {2025},
    pages     = {10879-10889}
}
```

## 联系方式

如有问题，请联系 danfei@cidaut.es 或 marcos.conde@uni-wuerzburg.de。

