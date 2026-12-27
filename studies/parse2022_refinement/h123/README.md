# PARSE2022 肺动脉分割 · H1、H2 与 H3

**H1 在 +6,000 步时的 Dice 和 HD95 均为五轮最优。** 与同卡 VesMamba 相比，Dice 提高 0.0320 个百分点，HD95 降低 0.0141 mm。五项百分制指标中 Dice、clDice、NSD 改善，Tsens 和 BDR80 下降。BDR80 的损失为 0.2465 个百分点，H1 未达到同时改善重叠度、保留分支覆盖并控制边界误差的目标。

[逐轮均值与标准差](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/validation.csv) · [配对差值与区间](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/paired.csv) · [误差分区](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/regions.csv) · [误检与漏检分组](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/direction_groups.csv) · [选模](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/selection.csv) · [训练统计](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/training.csv) · [前一轮 F2+、G1 与 G1D](../f2plus_g1/README.md)

## 训练与验证进度

北京时间 2026-12-27 22:23。每组从同一份 VesMamba 第 90,000 步权重独立续训 10,000 步。训练步数取已归档的进度，正式验证只统计完成全体 16 例评分的续训轮次。

| 方案 | 设备 | 续训进度 | 正式验证 | 选中轮次 |
|---|---|---:|---:|---:|
| H1 | RTX 4090 | +10,000 步 | 5/5 | +6,000 步 |
| H2 | RTX 3090 · 0 | +200 步 | 0/5 | 待五轮完成 |
| H3 | RTX 3090 · 1 | +2,025 步 | 1/5 | 待五轮完成 |

## 六指标对照

患者等权均值，前五项以 % 计，HD95 以 mm 计。括号内为该轮减去同设备 VesMamba 的逐例配对平均差，前五项用百分点，HD95 用 mm。**粗体差值表示改善**，HD95 越小越好。加粗步数为按 Dice 选出的轮次。NSD 容差为 1 mm。

| 方法 | 步数 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| VesMamba（H1 对照） | 90,000 | 87.6727 | 87.0602 | 91.7021 | 88.6677 | 81.1701 | 3.4271 |
| H1 | +2,000 | 87.6774 **(+0.0047)** | 87.0425 (-0.0177) | 91.6918 (-0.0103) | 88.4847 (-0.1830) | 80.6745 (-0.4956) | 3.4330 (+0.0059) |
| H1 | +4,000 | 87.6384 (-0.0343) | 87.1168 **(+0.0565)** | 91.6862 (-0.0159) | 88.8432 **(+0.1755)** | 81.2690 **(+0.0989)** | 3.4719 (+0.0447) |
| H1 | **+6,000** | 87.7047 **(+0.0320)** | 87.1692 **(+0.1089)** | 91.7265 **(+0.0245)** | 88.6074 (-0.0603) | 80.9235 (-0.2465) | 3.4130 **(-0.0141)** |
| H1 | +8,000 | 87.6475 (-0.0252) | 87.1387 **(+0.0784)** | 91.6734 (-0.0286) | 88.4320 (-0.2357) | 80.5981 (-0.5719) | 3.5002 (+0.0730) |
| H1 | +10,000 | 87.6730 **(+0.0003)** | 87.1541 **(+0.0938)** | 91.6965 (-0.0056) | 88.2790 (-0.3887) | 80.3573 (-0.8127) | 3.4139 **(-0.0132)** |
| VesMamba（H2 对照） | 90,000 | 87.6729 | 87.0599 | 91.7026 | 88.6693 | 81.1701 | 3.4271 |
| VesMamba（H3 对照） | 90,000 | 87.6729 | 87.0599 | 91.7026 | 88.6693 | 81.1701 | 3.4271 |
| H3 | +2,000 | 87.6488 (-0.0241) | 87.1370 **(+0.0771)** | 91.6348 (-0.0677) | 87.5744 (-1.0949) | 79.1372 (-2.0329) | 3.4063 **(-0.0209)** |

每组先在本卡重测 VesMamba，要求零初始化模型在 16 例上的二值预测与该基线完全一致。表中的 90,000 步为各组独立的基线复测，训练前检查不计入正式轮次。不同设备的推理结果有微小差异，配对时按 `validation.csv` 的 `run` 列匹配同组的 `V90k`。

**H3 首轮**　+2,000 步时，clDice 提高 0.0771 个百分点，HD95 降低 0.0209 mm，Dice 下降 0.0241 个百分点。BDR80 在 14 例上下降，2 例持平，平均下降 2.0329 个百分点。

## H1 的收益与取舍

| +6,000 步相对 VesMamba | 配对均值差 | 配对 95% 区间 | 改善 / 持平 / 下降 |
|---|---:|---:|---:|
| Dice（百分点） | +0.0320 | [−0.1024, +0.1783] | 7 / 0 / 9 |
| BDR80（百分点） | −0.2465 | [−0.4368, −0.0518] | 2 / 3 / 11 |
| HD95（mm） | −0.0141 | [−0.0725, +0.0401] | 5 / 7 / 4 |

- **边界和体积**　+6,000 步时平均每例误检减少 0.641 mL，漏检增加 0.502 mL。按到真值相反类别体素中心的距离划分，≤1.6 mm 区域对 Dice 变化贡献 −0.0471 个百分点，其他区域贡献 +0.0791 个百分点。HD95 下降与边界带内的 Dice 损失同时出现。
- **基线误差方向**　VesMamba 误检体积大于漏检体积的 7 例中，平均 Dice 提高 0.1337 个百分点。其余 9 例平均下降 0.0472 个百分点。分组使用真值，仅用于分析。
- **分支覆盖**　+4,000 步是 H1 唯一 BDR80 提高的轮次，Dice 同期下降 0.0343 个百分点，HD95 增加 0.0447 mm。固定终点 +10,000 步的 Dice 差为 +0.0003 个百分点，16 例的 BDR80 均下降。

![H1 五轮六指标三线表](figures/h1_val16.png)

## 三种改动分别检验什么

三组都冻结 VesMamba 原参数，在复制的解码层上更新权重。新增分支用零初始化卷积写回特征。主损失为 soft Dice 损失与 0.25 倍二元交叉熵之和。保护项约束有序路径覆盖、教师已命中的中心点和邻近决策边界的真背景，前 1,000 步线性增加权重。

| 方案 | 新分支与监督 | 观察重点 |
|---|---|---|
| [H1 模型](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h1/h1run/model.py) · [损失](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h1/h1run/loss.py) | 在 1/16 和 1/8 尺度沿三个空间轴分别计算注意力，修正三级跳连和两级解码特征。复制末三级解码层，加半分辨率中心线监督。 | 深层上下文能否提高 Dice 并保住分支覆盖？ |
| [H2 模型](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h23/h23run/model.py) · [距离监督](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h23/h23run/distance.py) | 拼接 CT 局部对比、浅层编码和解码特征，将 2³ 个体素重排到通道维，保留每个位置。复制末两级解码层，监督 2.4 mm 内的有符号体素中心距离。 | 1.6 mm 边界带的 Dice 贡献能否转正，其他区域的漏检是否同步减少？ |
| [H3 模型](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h23/h23run/model.py) · [走向监督](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h23/h23run/axes.py) | 预测 13 个无向轴的权重，在两个半径上聚合沿轴两端的特征。复制末三级解码层，用有序路径的局部方向和中心线监督。 | 分支覆盖和累计漏检长度能否同时改善，误检体积及 HD95 是否增加？ |

[H2 与 H3 的损失函数](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h23/h23run/loss.py) · [分区算法](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h23/h23run/regions.py) · [跨组对照](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h23/compare_h123.py)

## 旧预测掩膜能提供多少纠错空间

每个候选集合都包括 VesMamba。下表用验证真值模拟最理想的选择，逐例选择取该患者 Dice 最高的一整份掩膜，逐体素选择在候选有分歧时取正确标签。所有 Dice 为百分数。

| 额外候选 | 逐例选择上限 | 逐体素选择上限 | 共同漏检 mL/例 | 共同误检 mL/例 |
|---|---:|---:|---:|---:|
| F2+ +4,000 | 87.69992 | 87.79423 | 22.11494 | 15.11868 |
| F2+ +2,000、G1 与 G1D 各 +6,000 | 87.73304 | 88.01497 | 21.85400 | 14.73317 |
| F2+、G1 与 G1D 的五轮共 15 份 | 87.77698 | 88.21566 | 21.57429 | 14.43095 |
| 上述 15 份再加 F2+ 的 5 个早期轮次 | 87.78212 | 88.25978 | 21.46323 | 14.42408 |

只在这 20 份旧掩膜与基线之间选择，要达到 88% 至少需实现理想 Dice 增益的 55.7%。该[分析](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/h123/code/h1/PARSE2022_ZeroTrain_Audit.py)使用真值，未加入 BDR80 或 HD95 限制。它不能作为推理成绩，也不限制能够修改候选一致区域的 H 系列模型。

## 评估与复现范围

H2 和 H3 已通过各自的零步检查。两张 RTX 3090 上的 VesMamba 在 16 例上的逐例评分一致。

- 按患者固定划分 64 例训练、16 例验证、20 例测试。本页仅报告 16 例验证，单种子 2026。0.8 mm 网格，128³ 裁块，批量 2。滑窗步长比例 0.5，关闭镜像增强，按原始网格评分。
- H2 使用 `CUBLAS_WORKSPACE_CONFIG=:4096:8`，整例推理时启用 PyTorch 确定性算法，推理结束后恢复训练设置。各组分别使用同卡、同设置的基线作为参照。
- AdamW，新增层与复制层峰值学习率分别为 2×10⁻⁴ 和 3×10⁻⁶，预热 250 步后余弦退火，FP16 混合精度。每 2,000 步验证一次。五轮齐全后按未舍入的平均 Dice 选最高轮，并列时取较早轮，同时单列固定终点。
- 选中轮的 Dice 须高于基线、BDR80 不低于基线、HD95 不高于基线，三项同时成立才算取得进展。开发目标另要求 Dice 严格超过 88%。`selection.csv` 的 `stop` 表示该配置完成后没有通过上述联合条件。
- 患者配对 bootstrap 重采样 10,000 次。区间描述这批验证患者的变异，未校正多轮选模，无法估计跨种子波动。HD95 降幅的区间包含零。
- [H1 运行入口](code/h1/run.py) 使用 PyTorch 2.8，读取 `$SRC/f23_20261226/results/F3/config.json`。[H2 和 H3 运行入口](code/h23/run.py) 使用 PyTorch 2.1，读取 `code/reference/F3/config.json`。两者都需要原 PARSE2022 工程、VesMamba、V90k 权重、预处理数据、路径标注和原评分模块。公开材料包含方法实现和汇总统计，未包含患者影像、标签、逐例记录或模型权重。
