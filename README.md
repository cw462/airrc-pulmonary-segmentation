# AirRC pulmonary segmentation

三维肺动脉、肺静脉和气道腔分割研究。

## 分割方法与对照实验

| 研究 | 评估范围 | 内容 |
|---|---|---|
| **[PARSE2022 · VesMamba 改进方案与五指标](studies/parse2022_refinement/README.md)** | 独立训练，16 例验证 | 原 Ours、VesMamba、A0 至 E1 的设计与配对差值，[修正头和损失实现](studies/parse2022_refinement/methods/) |
| **[PARSE2022 · M4 与 M3-B](studies/parse2022_refinement/m4/README.md)** | 64 例四折与 16 例开发验证 | [双尺度分支保护](studies/parse2022_refinement/m4/DESIGN.md)、[四折 Probe](studies/parse2022_refinement/m4/probe/README.md)、[六指标三线表](studies/parse2022_refinement/m4/figures/PARSE2022_M4_val16.pdf)、[假阳性与分支恢复](studies/parse2022_refinement/m4/diagnostics/README.md)及 M5 设计依据 |
| **[PARSE2022 · M3-A1、M3-A2、M3-B](studies/parse2022_refinement/m3/README.md)** | 64 例四折与 16 例开发验证 | [管壁与路径设计](studies/parse2022_refinement/m3/DESIGN.md)、[六指标三线表](studies/parse2022_refinement/m3/figures/PARSE2022_M3_val16.pdf)、[假阳性与分支补回](studies/parse2022_refinement/m3/diagnostics/README.md)及 M4 设计依据 |
| **[PARSE2022 · M2-A 与 M2-B](studies/parse2022_refinement/m2/README.md)** | 16 例验证，固定规则与融合头五轮 | [融合设计](studies/parse2022_refinement/m2/DESIGN.md)、[六指标三线表](studies/parse2022_refinement/m2/figures/PARSE2022_M2_val16.pdf)、假阳性与漏分割、边界分区及 Dice 上限 |
| **[PARSE2022 · M1 与 Vmatch](studies/parse2022_refinement/m1/README.md)** | 同一批 16 例验证，单种子五轮 | [改进设计](studies/parse2022_refinement/m1/code/DESIGN.md)、六指标及配对区间、管壁与末梢增删、边界误添分析 |
| **[PARSE2022 · K4-A 至 K4-D](studies/parse2022_refinement/k4/README.md)** | 训练集 64 例四折，K4-C 验证 16 例 | 局部增删、表面与分支风险、六指标验证、[选择器代码](studies/parse2022_refinement/k4/code/README.md) |
| **[PARSE2022 · K1、K2、K3 与 Probe](studies/parse2022_refinement/k123/README.md)** | 16 例验证，另列训练集 64 例四折分析 | 冻结 VesMamba 的三种改进、五轮六指标、增删误差分解、[三线表](studies/parse2022_refinement/k123/figures/all_rounds.pdf)与[代码](studies/parse2022_refinement/k123/code/README.md) |
| **[PARSE2022 · K0 纠错潜力与 K1 设计依据](studies/parse2022_refinement/k0/README.md)** | 同一批 16 例验证 | H3 与 J3 的增删候选、真值辅助上界、中心线保护，以及 J3 与 Vmatch 的两轮对照 |
| **[PARSE2022 · J1、J2、J3 与 Vmatch](studies/parse2022_refinement/j123/README.md)** | 同一批 16 例验证 | 六指标、分支得失和误检分析，分别对照原始 VesMamba 与等步续训，[三线表](studies/parse2022_refinement/j123/figures/PARSE2022_val16_04000.pdf)与[方法实现](studies/parse2022_refinement/j123/code/) |
| **[PARSE2022 · H1、H2、H3 与 I1](studies/parse2022_refinement/h123/README.md)** | 同一批 16 例验证 | 四种 VesMamba 改进方案、20 轮六指标、分支与误差分析、[三线表](studies/parse2022_refinement/h123/figures/PARSE2022_val16.pdf)与[训练代码](studies/parse2022_refinement/h123/code/) |
| **[PARSE2022 · F2+、G1 与 G1D](studies/parse2022_refinement/f2plus_g1/README.md)** | 同一批 16 例验证 | 五轮对照、选模结果、三线表与[训练代码](studies/parse2022_refinement/f2plus_g1/code/) |
| **[PARSE2022 · F2 与 F3 逐轮对照](studies/parse2022_refinement/f23/README.md)** | 同一批 16 例验证 | 跳连引导上采样、前景与邻近背景原型，含五指标、分支得失和训练统计 |
| **[AirRC · TfeNet 重训与最大连通域过滤](studies/airrc_airway/README.md)** | 38 例独立测试 | 双模型并集、过滤、填洞及 AirRC Ours 的对照 |

PARSE2022 独立训练按患者划分为 64 例训练、16 例验证、20 例测试。下方 AirRC M0 的跨数据集评估使用全部 100 例 PARSE2022 公开标注病例，两套结果分别报告。

## AirRC M0 基线

- AirRC M0 已完成 100,000 步，最佳权重来自第 400 个 epoch。
- AirRC 按患者固定为 178 例训练、38 例验证、38 例独立测试，seed 为 2026。
- PARSE2022 使用官方公开有标注的 100 例 train 子集作为本模型的外部评估数据。

## AirRC 结果

下表为患者级均值 ± 标准差。Dice 与 clDice 使用百分数，HD95 使用毫米。

| 数据划分 | 结构 | Dice（%） | clDice（%） | HD95（mm） |
|---|---|---:|---:|---:|
| 验证 | 肺动脉 | 96.32 ± 0.79 | 97.23 ± 1.05 | 1.01 ± 0.07 |
| 验证 | 肺静脉 | 96.53 ± 0.70 | 97.52 ± 1.10 | 1.01 ± 0.07 |
| 验证 | 气道腔 | 95.94 ± 2.10 | 94.45 ± 1.98 | 1.01 ± 0.07 |
| 测试 | 肺动脉 | 96.43 ± 0.43 | 97.43 ± 0.55 | 1.00 ± 0.00 |
| 测试 | 肺静脉 | 96.48 ± 0.91 | 97.59 ± 0.63 | 1.11 ± 0.66 |
| 测试 | 气道腔 | 95.29 ± 2.93 | 93.62 ± 2.66 | 1.04 ± 0.15 |

[逐例结果](reports/airrc_m0/per_case.csv) · [完整汇总](reports/airrc_m0/summary.json) · [400 个 epoch 训练记录](reports/airrc_m0/training_history.csv) · [50 次完整验证记录](reports/airrc_m0/validation_history.csv)

![训练曲线](figures/airrc_m0_training.png)

## 动静脉错分补充评价

已完成固定 38 例验证和 38 例测试的六项补充指标。下表为患者级均值 ± sample_std，单位为百分数。

| 指标 | 验证（%） | 测试（%） |
|---|---:|---:|
| av_mcs | 0.233 ± 0.136 | 0.215 ± 0.107 |
| A→V | 0.437 ± 0.293 | 0.411 ± 0.269 |
| V→A | 0.513 ± 0.371 | 0.463 ± 0.272 |
| 合并血管 Dice | 96.891 ± 0.528 | 96.901 ± 0.515 |
| 合并血管 Precision | 97.152 ± 0.995 | 97.110 ± 0.663 |
| 合并血管 Recall | 96.642 ± 0.755 | 96.701 ± 0.949 |

[中位数、有效数量与逐例结果](reports/airrc_m0/av_metrics/README.md) · [公式和复用命令](docs/av_metrics.md)

## 骨架与分支补充评价

已完成验证38例、测试38例的三类评价，以下为患者级均值 ± 样本标准差。

| 划分 | 结构 | 骨架召回（%） | 骨架精度（%） | 主指标 BDR80（%） |
|---|---|---:|---:|---:|
| 验证 | 肺动脉 | 97.32 ± 0.97 | 97.16 ± 1.70 | 95.58 ± 1.78 |
| 验证 | 肺静脉 | 97.52 ± 1.09 | 97.52 ± 1.51 | 95.94 ± 2.02 |
| 验证 | 气道管腔 | 93.38 ± 3.11 | 95.60 ± 1.48 | 88.96 ± 5.61 |
| 测试 | 肺动脉 | 97.61 ± 0.63 | 97.26 ± 0.97 | 96.08 ± 1.22 |
| 测试 | 肺静脉 | 97.62 ± 0.95 | 97.58 ± 0.97 | 96.23 ± 1.66 |
| 测试 | 气道管腔 | 92.45 ± 3.94 | 94.88 ± 1.84 | 87.56 ± 6.75 |

[完整统计、BDR90和中位数、分支明细与预览](reports/airrc_m0/skeleton_branch/README.md) · [固定评价协议](docs/skeleton_branch_metrics.md)

## HiPaS 公开250例外部评价

固定M0最佳权重完成公开250例外部评价；每类 n_valid=250，患者级均值 ± 样本标准差。

| 结构 | Dice（%） | clDice（%） | HD95（mm） |
|---|---:|---:|---:|
| 肺动脉 | 81.16 ± 5.74 | 76.59 ± 8.81 | 8.45 ± 3.79 |
| 肺静脉 | 77.95 ± 5.86 | 78.14 ± 8.29 | 9.11 ± 5.88 |

[完整统计、动静脉错分、逐例结果及空间协议](reports/hipas_m0/README.md)。这是公开250例子集，无气道GT。

[HiPaS250例骨架与分支补充结果](reports/hipas_m0/skeleton_branch/README.md)，复用现有预测及固定GT，沿用AirRC评价口径。

## PARSE2022 外部测试

| 指标 | 肺动脉外部测试，100 例 |
|---|---:|
| Dice（%） | 80.67 ± 3.42 |
| IoU（%） | 67.74 ± 4.73 |
| Precision（%） | 73.14 ± 6.99 |
| Recall（%） | 90.97 ± 5.47 |
| clDice（%） | 79.15 ± 7.24 |
| HD95（mm） | 7.51 ± 3.61 |

[逐例结果](reports/parse2022/per_case.csv) · [完整汇总](reports/parse2022/summary.json)

PARSE2022 的目标标签为肺动脉。预测取 M0 原三类 argmax 输出中的类别 1，并恢复至原始 PARSE2022 标签网格计分。该实验的权重、归一化及推理设置由 AirRC 实验确定。[PARSE2022 数据说明](https://parse2022.grand-challenge.org/Dataset/)

## 最佳权重

下载 [v0.1.0 的 checkpoint_best.pth](https://github.com/cw462/airrc-pulmonary-segmentation/releases/download/v0.1.0/checkpoint_best.pth)。模型类别为背景 0、肺动脉 1、肺静脉 2、气道腔 3。模型目录结构见 [权重说明](weights/README.md)。

## 环境

实际运行环境为 Linux、Python 3.8.12、PyTorch 2.1.0、CUDA 12.1、Mamba 1.2.0.post1 和 RTX 3090 24 GB。[完整版本记录](configs/runtime_versions.json)

安装 U-Mamba 作者仓库所需的 nnU-Net 分支和 CUDA 算子，并将 UMAMBA_ROOT 指向其中包含 nnunetv2 的 umamba 目录。requirements-runtime.txt 记录本次核心 Python 包版本。[U-Mamba 安装说明](https://github.com/bowang-lab/U-Mamba)

~~~bash
export UMAMBA_ROOT=/path/to/U-Mamba/umamba
export RUN_ROOT=/path/to/airrc_experiment
export AIRRC_SOURCE=/path/to/AirRC
~~~

AirRC 输入目录需要一份病例对应 CSV，列名包含 PatientID、CT_mhd、CT_raw、AirRC_mask，图像与标签路径相对于输入根目录。源 CT 使用配套的 .mhd 和 .raw，标签为官方 NIfTI。该数据组织方式由 prepare_airrc.py 读取。

~~~bash
python prepare_airrc.py --source "$AIRRC_SOURCE" --cache "$RUN_ROOT/full/raw" --workers 4
CUDA_VISIBLE_DEVICES=0 bash scripts/run_m0.sh "$RUN_ROOT"

python prepare_airrc.py --source "$AIRRC_SOURCE" --cache "$RUN_ROOT/full/raw" --workers 4 --test
CUDA_VISIBLE_DEVICES=0 bash scripts/evaluate_airrc.sh "$RUN_ROOT"
~~~

使用同一 M0 进行 PARSE2022 外部评估。PARSE_SOURCE 下应为 PAxxxxxx/image/ 与 PAxxxxxx/label/ 的病例目录。

~~~bash
export PARSE_SOURCE=/path/to/PARSE2022/train
export PARSE_RUN=/path/to/parse_external
export MODEL="$RUN_ROOT/full/results/Dataset926_AirRC/AirRCTrainer__nnUNetPlans__3d_fullres"

python prepare_parse_manifest.py --source "$PARSE_SOURCE" --output "$PARSE_RUN/manifest.json" --airrc-summary "$RUN_ROOT/evaluation/results/summary.json"
bash scripts/evaluate_parse.sh "$PARSE_RUN/manifest.json" "$MODEL" "$PARSE_RUN/results" 0 1
~~~

图像和标签由数据提供方获取。实验定义、标签转换、实际优化器设置、评价口径及引用见 [实验协议](docs/experiment_protocol.md) 和 [第三方来源](THIRD_PARTY_NOTICES.md)。

对新 CT 使用已有权重并导出原始空间标签，见 [独立推理说明](docs/inference.md)。

## PARSE22 早期独立训练方案

早期二分类 U-Mamba P0/P1/P2 方案使用固定的 64/16/20 划分，每组计划从头训练 100,000 步，P2 使用 CT 引导的残差细化。该批次的 P0 记录停在第 1,750 步，详见[训练协议](docs/parse22_supervised_protocol.md)和[归档报告](reports/parse22_supervised/README.md)。后续 [VesMamba 改进实验](studies/parse2022_refinement/README.md)单独记录初始化与选模过程。

## AirRC M0 / P1 / P2

Reuse the completed M0 as P0_M0. AirRC-P1 adds three-foreground-class Skeleton Recall Loss; AirRC-P2 adds the supplied four-class CT residual refiner to P1. Both variants start independently from scratch, each using one GPU, retaining M0's178/38/38 split,1mm plan,128³ patch,batch2, original4/2 augmentation workers and100000 training-iteration budget. Validation selects the mean patient Dice across PA/PV/airway lumen. All three structures receive the frozen basic and skeleton/branch metrics, with AV confusion metrics for PA/PV.

See the [AirRC variant protocol](docs/airrc_ablation_protocol.md) and [reports](reports/airrc_ablation/README.md). The November 10, 2026 archive records 100,000 training iterations for P1 and a restart from iteration 8,500 for P2.
