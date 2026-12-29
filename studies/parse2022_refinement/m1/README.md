# PARSE2022 肺动脉分割 · M1 五轮验证及 Vmatch 对照

**M1 的最佳验证 Dice 为 87.6797%，距 88% 还差 0.3203 个百分点。** 入选的 +2,000 步相对 VesMamba 90k 的 Dice 提高 0.0068 个百分点，BDR80 提高 0.1210 个百分点，HD95 增加 0.0136 mm。五轮的 HD95 均高于基线。没有一轮同时满足 Dice > 88%、BDR80 ≥ 81.17006%、HD95 ≤ 3.42714 mm。判定使用未舍入均值。

**值得优先研究的是补入时的误检。** +10,000 步有 707 条参考分支新达到 80% 覆盖，7 条跌落。与此同时，16 例的误检体积全部增加。对已执行的修改做真值诊断，若只撤回 1.6 mm 边界带外的错误补入，五轮最高 Dice 仍只有 87.8626%。近壁误添也限制了 Dice。

[方法与公式](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/DESIGN.md) · [五轮六指标与标准差](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/validation.csv) · [M1 相对 VesMamba](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/paired.csv) · [Vmatch 配对结果](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/vmatch/paired.csv) · [动作分解](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/experts.csv) · [误添上限](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/dice_bounds.csv)

## 1　同一批 16 例上的五轮验证

2026 年 12 月 29 日。PARSE2022 独立训练，64 例训练、16 例开发验证、20 例独立测试留出。单种子 2026。V90k 为本项目复现的 VesMamba 第 90,000 步。M1 使用同一权重，零步在同卡 16 例上的预测与 V90k 相差 0 个体素。各轮均完成 16 例整例评分，按患者等权求均值。

前五项以 % 计，HD95 以 mm 计。NSD 容差为 1 mm。Tsens 为参考骨架召回率，BDR80 为覆盖至少 80% 的有效参考分支占比。HD95 为每例两个方向的表面距离 P95 中较大者，再对各例取均值。

| 模型与续训步数 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VesMamba 90k | 87.6729 | 87.0599 | 91.7026 | 88.6693 | 81.1701 | 3.4271 |
| M1 +2,000（入选） | 87.6797 | 87.1374 | 91.6825 | 88.7732 | 81.2910 | 3.4407 |
| M1 +4,000 | 87.6092 | 87.5961 | 91.4713 | 90.4203 | 84.1589 | 3.6720 |
| M1 +6,000 | 87.6755 | 87.2162 | 91.6091 | 90.7522 | 84.6867 | 3.5590 |
| M1 +8,000 | 87.5574 | 87.2715 | 91.4526 | 91.2979 | 85.5865 | 3.6444 |
| M1 +10,000（终点） | 87.5388 | 87.2467 | 91.4529 | 91.4088 | 85.7043 | 3.6580 |

### 各轮相对 VesMamba 90k 的变化

下表和全文的差值均为前者减后者，分数用百分点，距离用 mm。HD95 为负表示改善。

| M1 | ΔDice ↑ | ΔclDice ↑ | ΔNSD ↑ | ΔTsens ↑ | ΔBDR80 ↑ | ΔHD95 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +2,000（入选） | +0.0068 | +0.0775 | −0.0200 | +0.1039 | +0.1210 | +0.0136 |
| +4,000 | −0.0637 | +0.5362 | −0.2312 | +1.7510 | +2.9889 | +0.2448 |
| +6,000 | +0.0026 | +0.1563 | −0.0935 | +2.0829 | +3.5166 | +0.1318 |
| +8,000 | −0.1155 | +0.2116 | −0.2500 | +2.6285 | +4.4164 | +0.2172 |
| +10,000（终点） | −0.1341 | +0.1868 | −0.2497 | +2.7395 | +4.5342 | +0.2309 |

五轮全部结束后，按未舍入的平均 Dice 选最大值，并列时选更早的一轮。+6,000 步的分支覆盖收益较明显，但其 HD95 比 V90k 高 0.1318 mm。+10,000 步是固定终点。所有目标必须由同一轮同时达到。

| M1 | 指标 | 平均差 | 配对 95% 区间 | 改善 / 持平 / 变差 | 去掉任一例后的均差范围 |
| --- | --- | ---: | ---: | ---: | ---: |
| +2,000 | Dice | +0.00682 | [−0.01431, +0.02611] | 9 / 0 / 7 | [+0.00272, +0.01268] |
| +2,000 | BDR80 | +0.12096 | [+0.06202, +0.18420] | 9 / 7 / 0 | [+0.10017, +0.12903] |
| +2,000 | HD95 (mm) | +0.01356 | [+0.00209, +0.02860] | 0 / 12 / 4 | [+0.00838, +0.01447] |
| +6,000 | Dice | +0.00264 | [−0.21449, +0.22805] | 8 / 0 / 8 | [−0.05502, +0.05571] |
| +6,000 | BDR80 | +3.51661 | [+2.49093, +4.53220] | 15 / 1 / 0 | [+3.26389, +3.75105] |
| +6,000 | HD95 (mm) | +0.13182 | [−0.10612, +0.38372] | 8 / 0 / 8 | [+0.07172, +0.17612] |
| +10,000 | Dice | −0.13412 | [−0.58815, +0.32623] | 6 / 0 / 10 | [−0.25464, −0.02072] |
| +10,000 | BDR80 | +4.53421 | [+3.17029, +5.89255] | 15 / 1 / 0 | [+4.21327, +4.83649] |
| +10,000 | HD95 (mm) | +0.23088 | [−0.10147, +0.58117] | 8 / 0 / 8 | [+0.15391, +0.28984] |

入选轮有 9/16 例 Dice 提高。逐例剔除后的平均差保持为正，但配对区间跨零，现有结果不足以确认 Dice 稳定提升。HD95 有 4 例升高，12 例不变，增加全部来自预测表面到参考表面方向。

[M1 全指标均值](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/m1_validation.csv) · [选型记录](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/m1_selection.csv) · [五轮配对及去一例分析](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/paired.csv) · [每 500 步训练记录](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/training.csv)

## 2　M1 改了什么

[K4-C](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/k4/README.md) 的修改即使用真值逐体素筛选，固定已执行修改后的 Dice 上限也只有 87.9047%。M1 从 V90k 原图预测重新产生候选，覆盖更多管壁和末梢位置。M1 未读取 K 系列学生权重，复用 K1 缓存中的训练 CT、标签及 V90k 掩膜。

| 环节 | M1 实现 |
|---|---|
| 冻结主干 | 固定 VesMamba 的 68,838,373 个参数，用最后三级解码特征、CT 和 V90k 类别分差生成 6 个辅助通道。新增模块有 46,388 个可训练参数。 |
| 候选生成 | 候选覆盖原血管、外侧 1.6 mm 壳层和沿可信骨架末端方向延伸的区域，延伸长度上限 3.2 mm、半径 1.2 mm。 |
| 局部与整例信息 | 在原 CT 上沿法向采样 11 个位置。基于 6.4 mm 方格及格内的 26 邻域连通片段建图，读取双向第 1、2、4、8 跳的信息。 |
| 三种操作 | 对原前景预测删除。对外部候选按端点支持分配管壁补入或末梢延伸。通过风险约束、轴线保护与连通检查后写入最终掩膜。 |
| 训练 | 每步两个 128³ 裁块，每块另取 4,096 个点。按混合采样概率校正，联合训练体素分割、管壁定位、片段可信度、增删收益、表面及分支风险。 |
| 优化与推理 | AdamW，峰值学习率 0.0002，预热 250 步后余弦衰减，10,000 次更新。0.8 mm 网格，滑窗步长比例 0.5，关闭镜像增强，原图网格评分。 |

令 q 为对应操作正确的预测概率。以目标 Dice 0.88 定义未扣除风险的收益，补入为 2q − 0.88，删除为 2q − 1.12。补入惩罚远离血管、表面误差、支撑不足和低可信片段，删除惩罚中心线损失、分支跌落及表面风险。仅在净收益大于零且满足额外约束时执行。训练时用软门控近似硬判定，风险监督使用训练标签。推理时只使用模型输出和影像信息。

[完整设计与损失](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/DESIGN.md) · [代码导航](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/README.md) · [决策与损失](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/lrun/m1.py) · [候选生成](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/lrun/proposals.py) · [片段图](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/lrun/graph.py) · [风险标签](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/lrun/targets.py) · [推理](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/lrun/inference.py)

## 3　Vmatch 续训对照

Vmatch 是 J 系列原结构续训对照，从相同 V90k 出发，开放深层编码、瓶颈、MSAG 及末三级解码相关参数。M1 冻结原模型，训练新增分支。两者共享患者划分、种子、裁块和基础增强，M1 另有稀疏点采样及整例图。对照衡量这两套完整方案的差异。

### Vmatch 五轮绝对值

| Vmatch | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +2,000 | 87.3925 | 87.0777 | 91.4383 | 89.5831 | 82.3548 | 3.8070 |
| +4,000（入选） | 87.4343 | 87.0790 | 91.4931 | 88.8689 | 81.2472 | 3.7081 |
| +6,000 | 87.4187 | 87.2037 | 91.4838 | 88.4360 | 80.6333 | 3.5900 |
| +8,000 | 87.4154 | 87.2264 | 91.4784 | 88.3640 | 80.5341 | 3.5751 |
| +10,000 | 87.4184 | 87.2550 | 91.4789 | 88.4118 | 80.5871 | 3.5769 |

### M1 减 Vmatch

前五行在相同步数比较，最后一行分别取两组入选轮。

| M1 / Vmatch | ΔDice ↑ | ΔclDice ↑ | ΔNSD ↑ | ΔTsens ↑ | ΔBDR80 ↑ | ΔHD95 ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2,000 / 2,000 | +0.2872 | +0.0597 | +0.2442 | −0.8099 | −1.0638 | −0.3663 |
| 4,000 / 4,000 | +0.1748 | +0.5170 | −0.0218 | +1.5515 | +2.9118 | −0.0361 |
| 6,000 / 6,000 | +0.2569 | +0.0125 | +0.1253 | +2.3162 | +4.0534 | −0.0311 |
| 8,000 / 8,000 | +0.1420 | +0.0451 | −0.0258 | +2.9339 | +5.0523 | +0.0692 |
| 10,000 / 10,000 | +0.1204 | −0.0083 | −0.0260 | +2.9970 | +5.1171 | +0.0811 |
| 2,000 / 4,000 | +0.2454 | +0.0583 | +0.1894 | −0.0957 | +0.0439 | −0.2674 |

M1 的 Dice 在五个相同步数均高于 Vmatch。Vmatch 五轮的 Dice 均低于原始 V90k，因此需要保留 V90k 作为主要达标参照。各自入选时，M1 相对 Vmatch 的 Dice 高 0.2454 个百分点，HD95 低 0.2674 mm。BDR80 的配对区间跨零。

| M1 / Vmatch | ΔDice [95% 区间] | ΔBDR80 [95% 区间] | ΔHD95 [95% 区间] | Dice 胜 / 平 / 负 |
| --- | ---: | ---: | ---: | ---: |
| 2,000 / 4,000 | +0.2454 [+0.0930, +0.4138] | +0.0439 [−0.2326, +0.3427] | −0.2674 [−0.5375, −0.0643] | 11 / 0 / 5 |
| 2,000 / 2,000 | +0.2872 [+0.0024, +0.5776] | −1.0638 [−1.3175, −0.8136] | −0.3663 [−0.7159, −0.0658] | 10 / 0 / 6 |
| 10,000 / 10,000 | +0.1204 [−0.2663, +0.5135] | +5.1171 [+3.4965, +6.7497] | +0.0811 [−0.2814, +0.4430] | 8 / 0 / 8 |

| 方案 | 训练参数 | 构建缓存 (s) | 训练 (s) | 训练峰值 (MiB) | 16 例推理中位时间 (s) | 推理峰值 (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| M1 | 46,388 | 485.9 | 2,864.3 | 5,704.0 | 987.5 | 7,976.0 |
| Vmatch | 38,303,387 | 2.2 | 6,365.3 | 10,260.0 | 719.0 | 4,472.0 |

历史缓存没有单独记录生成训练集 V90k 预测的耗时，因而无法给出等时间预算下的结论。Vmatch 没有单独记录两个方向的 P95，跨模型配对仅使用共同指标。

[Vmatch 配对区间及胜平负](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/vmatch/paired.csv) · [协议](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/vmatch/protocol.json) · [筛选结果](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/vmatch/screen.csv) · [资源开销](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/vmatch/cost.csv) · [配对分析实现](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/compare.py) · [Vmatch 参数范围](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/j123/code/j12/jrun/model.py)

## 4　哪些修改带来了收益和损失

### 分支覆盖与表面距离

五轮均在相同的 12,495 条有效参考分支上统计。新增达标和跌落是相对 V90k 穿过 80% 覆盖线的分支总数。BDR80 按患者等权，不能直接用全体分支的总数相除代替。误检和漏检体积、双向表面距离均为相对 V90k 的患者平均变化。

| 步数 | 新达标 / 跌落 | ΔBDR80 | Δ误检 (mL) | Δ漏检 (mL) | Δ预测→参考 P95 (mm) | Δ参考→预测 P95 (mm) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +2,000 | 18 / 0 | +0.1210 | +0.0845 | −0.0991 | +0.0136 | 0.0000 |
| +4,000 | 453 / 2 | +2.9889 | +1.4467 | −1.2361 | +0.3388 | −0.1145 |
| +6,000 | 538 / 7 | +3.5166 | +1.0335 | −1.0255 | +0.2605 | −0.1801 |
| +8,000 | 685 / 7 | +4.4164 | +2.2407 | −1.9202 | +0.3841 | −0.2228 |
| +10,000 | 707 / 7 | +4.5342 | +2.5322 | −2.1827 | +0.4073 | −0.2228 |

+10,000 步时，15 例 BDR80 提高，1 例持平。跌落的 7 条分支原本覆盖均在 80% 至 90% 之间，原覆盖至少 90% 的分支无跌落。参考到预测方向 P95 缩短 0.2228 mm，预测到参考方向 P95 却增加 0.4073 mm。16 例漏检体积均减少，误检体积也在 16 例上全部增加。

### 管壁、末梢与删除

每格给出正确体素数 / 错误体素数，以及该操作对平均 Dice 变化的贡献（百分点）。补入的正确与错误分别指补回漏检和新增误检，删除则指修复误检和误删真血管。计数使用整例连通约束后的实际修改。

| 步数 | 管壁补入 | 末梢延伸 | 删除 |
| --- | ---: | ---: | ---: |
| +2,000 | 3,228 / 3,080（+0.00682） | 0 / 0（0.00000） | 0 / 0（0.00000） |
| +4,000 | 33,705 / 44,333（−0.04939） | 5,692 / 8,900（−0.02066） | 1,422 / 625（+0.00631） |
| +6,000 | 26,976 / 30,817（+0.00521） | 7,106 / 9,876（−0.01403） | 3,812 / 2,129（+0.01147） |
| +8,000 | 52,821 / 71,152（−0.09387） | 9,114 / 14,447（−0.03441） | 5,124 / 3,054（+0.01280） |
| +10,000 | 59,854 / 81,265（−0.11236） | 9,339 / 14,636（−0.03375） | 4,586 / 2,686（+0.01200） |

+2,000 步所有已执行操作均为管壁补入。此后四轮，末梢延伸对平均 Dice 的贡献均为负，删除的净贡献均为正。+10,000 步的管壁补入对 Dice 的损失最大。单条参考分支的覆盖变化由最终掩膜决定，不能单凭体素贡献把分支收益归于某个预测头。

三项贡献逐例相加等于该例的 Dice 差。设 d 为基线 Dice 比例，a、b、c、e 分别为补回漏检、新增误检、修复误检、误删真阳性的体素数。每类贡献为 100 × [(2 − d)(a − e) − d(b − c)] / (最终预测前景数 + 真值前景数)。各类共用最终分母。这是对一次预测的分解，不能直接推断去掉该模块重训的效果。

### 哪些误差抵消了边界收益

按修改位置到最近异类真值体素中心的物理距离分组，≤ 1.6 mm 为带内，其余为带外。这里的真值边界只用于事后解释。模型生成候选时依据的是 V90k 预测边界。两者与按预测头分组是不同的划分。

| 步数 | 带内 ΔDice | 带外 ΔDice | 带内误添 | 带外误添 | 带外补入正确率 | 带外删除正确率 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +2,000 | +0.01922 | −0.01240 | 1,865 | 1,215 | 0.08% | — |
| +4,000 | +0.12937 | −0.19311 | 32,633 | 20,600 | 0.39% | 99.92% |
| +6,000 | +0.15750 | −0.15486 | 21,861 | 18,832 | 1.20% | 99.71% |
| +8,000 | +0.14576 | −0.26124 | 54,678 | 30,921 | 1.30% | 99.61% |
| +10,000 | +0.13602 | −0.27013 | 64,473 | 31,428 | 1.18% | 99.59% |

+6,000 步带外补入 229 个真阳性，同时引入 18,832 个误检。带外删除修复 3,095 个误检，误删 9 个真阳性。同一距离区间的增删表现截然不同。带内净收益 +0.15750 个百分点几乎被带外损失 −0.15486 个百分点抵消。

+10,000 步时，按 V90k 误检体积大于漏检体积分组的 7 例平均 Dice 降低 0.81035 个百分点，其余 9 例提高 0.39184 个百分点。该分组用到真实标签，可能受回归均值影响，推理时不能据此分配策略。

[候选与接受数](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/action_summary.csv) · [三种操作](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/experts.csv) · [分支得失](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/branch_summary.csv) · [边界分区](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/regions.csv) · [误检与漏检分组](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/m1_direction_groups.csv) · [分解公式实现](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/code/lrun/regions.py)

## 5　只筛除已执行的错误修改，Dice 能达到多少

**右侧五列均依赖真值，仅给出事后诊断。** 每列都从同一轮实测掩膜出发，仅撤回该列指定的错误。最后一列保留全部正确修改，允许逐体素自由选择，给出固定这一轮已执行修改时的 Dice 上限。

| 步数 | 实测 | 撤回带外误添 | 撤回带内误添 | 撤回全部误添 | 撤回全部误删 | 两类错误均撤回 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| +2,000 | 87.6797 | 87.6921 | 87.6974 | 87.7099 | 87.6797 | 87.7099 |
| +4,000 | 87.6092 | 87.8147 | 87.9159 | 88.1231 | 87.6165 | 88.1305 |
| +6,000 | 87.6755 | 87.8626 | 87.8796 | 88.0678 | 87.7006 | 88.0929 |
| +8,000 | 87.5574 | 87.8616 | 88.0681 | 88.3767 | 87.5932 | 88.4125 |
| +10,000 | 87.5388 | 87.8471 | 88.1406 | 88.4542 | 87.5702 | 88.4857 |

- **+2,000 步**的已执行修改即使完全筛对，Dice 也只有 87.7099%。仅在入选轮的现有修改中做减法，无法突破 88%。
- **+6,000 步**有较好的覆盖收益。只去掉带外误添，Dice 从 87.6755% 提至 87.8626%，仍需解决带内误添或补回新的真阳性。
- **+10,000 步**只撤回全部误删，Dice 为 87.5702%。只撤回全部误添则达到 88.4542%。这组对照把主要改进空间指向补入决策。它无法证明某种可学习的判别器能够实现同样效果。

对一例患者，撤回错误补入时真阳性体素数不变，Dice 倒数随撤回个数线性变化。设 D 为实测 Dice，Q 为撤回全部误添后的 Dice，r 为该例本次撤回的误添占全部误添的比例，则修正分数为 1 / [(1 − r) / D + r / Q]。没有误添时沿用 D。逐例计算后取患者均值。上表未重做连通传播或重算 BDR80、HD95，不能用来判定联合目标。

[诊断汇总](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/dice_bounds.csv) · [按区域撤回误添的计算](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/m1/diagnostics/false_additions.py)

## 6　下一步最值得区分的假设

1. **带内和带外误添分别需要什么证据？** 保持候选集合相同，在训练集内比较局部法向边界定位、片段可信度和邻近预测阳性支撑。分别报告两区补入正确率和 Dice 贡献，以及预测到参考方向 P95。
2. **怎样保留分支覆盖，同时减少无效扩张？** 在训练集内对比管壁补入和沿骨架末端延伸的独立贡献，整例重算分支新达标、跌落及双向距离。不能用真实边界、真实分支覆盖或真实误差分组做推理输入。
3. **变化来自训练哪个部分？** 固定采样、训练步数和可训练参数范围，再分别改动补入判别、表面风险损失与删除保护。保留原始 V90k 和续训对照，分别报告选中轮、相同步数和固定终点。

这些问题尚待实验验证。阈值和选型规则在训练内部确定后再验证。三项目标应当在同一份预测上判断。

## 统计范围与文件说明

配对区间按同一患者的差值有放回重采样 10,000 次，随机种子 2026，取 2.5% 和 97.5% 分位数。改善、持平、变差按指标方向计算。差值基于未舍入数值。单种子、同一验证集反复参与开发和选轮，区间未校正选模及多重比较，也不含更换训练种子的波动。20 例独立测试集未参与本轮分析。

- [原始方法与公式](code/DESIGN.md) · [实现说明](code/README.md) · [Vmatch 历史实现](../j123/code/j12/jrun/model.py) · [K4 结果](../k4/README.md)
- [六指标长表](validation.csv) 中 `step` 为相对 V90k 的更新步数，`selected` 和 `fixed_final` 分别标识各自入选轮与固定终点，`_sd` 为患者样本标准差。
- [Vmatch 配对表](vmatch/paired.csv) 中 `fixed` 表示固定步数，`own_best` 表示各自入选，`same_step` 表示以 M1 入选轮为共同步数。`delta` 始终为 `arm` 减 `control`，配对表中 `min_loo_delta` 和 `max_loo_delta` 为每次去掉一例后差值均值的最小值和最大值。
- [诊断表](diagnostics/) 中动作计数按体素合计，精确率为 0 至 1 的比例，分母为零时留空。`_GT` 标记使用真实标注的事后计算。
