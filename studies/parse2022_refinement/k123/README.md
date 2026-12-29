# PARSE2022 肺动脉分割 · K1、K2、K3 与 Probe

**K1 的 Dice 与原始 VesMamba 几乎相同。K2、K3 提高了分支覆盖率，同时增加了误检。** 三组均完成 10,000 步，尚无一组在同一轮同时达到 Dice 高于 88% 且超过 VesMamba、BDR80 不下降、HD95 不增加的目标。

[报告纯文本](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/refs/heads/main/studies/parse2022_refinement/k123/README.md) · [六指标三线表](figures/selected.png) · [入选轮及五轮全表 PDF](figures/all_rounds.pdf) · [Probe 四折分析](probe/README.md) · [K1 设计](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K1/DESIGN.md) · [K2、K3 设计](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K23/DESIGN.md) · [算法实现](code/README.md)

## 1　同一批 16 例验证患者

以本地复现的 VesMamba 第 90,000 步权重为基线，简称 V90k。Vmatch 沿用原架构继续训练。K1、K2、K3 分别冻结 V90k，独立训练新增分支。每组从 +2,000 步到 +10,000 步，每 2,000 步验证一次，按未舍入的患者平均 Dice 选最高轮，同分取早。另列固定终点。

前五项为百分数，HD95 为毫米。NSD 容差为 1 mm。Tsens 为参考骨架召回率，BDR80 为覆盖率达到 80% 的参考分支比例。指标先逐例计算，再患者等权平均。

| 方法 | 步数 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| VesMamba | 90,000 | 87.6729 | 87.0599 | 91.7026 | 88.6693 | 81.1701 | 3.4271 |
| Vmatch | +4,000 | 87.4343 | 87.0790 | 91.4931 | 88.8689 | 81.2472 | 3.7081 |
| K1 | +4,000 | 87.6730 | 87.0601 | 91.7025 | 88.6701 | 81.1701 | 3.4271 |
| K2 | +6,000 | 87.6145 | 86.4936 | 91.3763 | 91.5027 | 86.0530 | 3.8251 |
| K3 | +10,000 | 87.6174 | 86.5657 | 91.6853 | 90.1181 | 83.3081 | 3.5620 |

### 相对原始 VesMamba 的变化

差值取各方法减同设备 V90k，前五列为百分点，HD95 为毫米。K1 多保留两位小数以显示微小变化。

| 方法 | ΔDice ↑ | ΔclDice ↑ | ΔNSD ↑ | ΔTsens ↑ | ΔBDR80 ↑ | ΔHD95 ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Vmatch | −0.2386 | +0.0191 | −0.2094 | +0.1995 | +0.0771 | +0.2809 |
| K1 | +0.000155 | +0.000177 | −0.000046 | +0.000756 | 0 | 0 |
| K2 | −0.0584 | −0.5663 | −0.3263 | +2.8334 | +4.8829 | +0.3980 |
| K3 | −0.0554 | −0.4942 | −0.0173 | +1.4488 | +2.1380 | +0.1349 |

### 五轮 Dice 与固定终点

| 方法 | +2,000 | +4,000 | +6,000 | +8,000 | +10,000 |
|---|---:|---:|---:|---:|---:|
| Vmatch | 87.392490 | 87.434318 | 87.418664 | 87.415406 | 87.418378 |
| K1 | 87.672891 | 87.673048 | 87.671589 | 87.672233 | 87.668811 |
| K2 | 87.610721 | 87.597218 | 87.614465 | 87.605325 | 87.595837 |
| K3 | 87.588380 | 87.605403 | 87.598223 | 87.612742 | 87.617448 |

| 方法 | 步数 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ | HD95 ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vmatch | +10,000 | 87.4184 | 87.2550 | 91.4789 | 88.4118 | 80.5871 | 3.5769 |
| K1 | +10,000 | 87.6688 | 87.0534 | 91.6975 | 88.6832 | 81.1920 | 3.4309 |
| K2 | +10,000 | 87.5958 | 86.4559 | 91.2879 | 91.7337 | 86.4498 | 3.8877 |
| K3 | +10,000 | 87.6174 | 86.5657 | 91.6853 | 90.1181 | 83.3081 | 3.5620 |

### 配对变化

| 入选轮 | 指标 | 平均差 | 95% 配对区间 | 改善 / 持平 / 变差 |
|---|---|---:|---:|---:|
| K1 | Dice | +0.000155 | [−0.000069, +0.000408] | 8 / 3 / 5 |
| K1 | BDR80 | 0 | [0, 0] | 0 / 16 / 0 |
| K1 | HD95 | 0 | [0, 0] | 0 / 16 / 0 |
| K2 | Dice | −0.0584 | [−0.2635, +0.1558] | 8 / 0 / 8 |
| K2 | BDR80 | +4.8829 | [+3.5061, +6.2678] | 15 / 1 / 0 |
| K2 | HD95 | +0.3980 | [+0.0117, +0.7906] | 7 / 0 / 9 |
| K3 | Dice | −0.0554 | [−0.1442, +0.0337] | 5 / 0 / 11 |
| K3 | BDR80 | +2.1380 | [+1.4908, +2.7901] | 16 / 0 / 0 |
| K3 | HD95 | +0.1349 | [−0.1059, +0.3754] | 7 / 0 / 9 |

三组入选轮相对各自选优的 Vmatch，Dice 分别高 0.2387、0.1801 和 0.1831 个百分点。Vmatch 的 Dice 本身比 V90k 低 0.2386 个百分点，因此判断改进是否超过原模型时，采用相对 V90k 的配对差值。K1 的 Dice 增幅仅 0.000155 个百分点，配对区间跨零。K2、K3 的 BDR80 增益在患者间更一致。

[各轮均值与样本标准差](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/validation.csv) · [相对 V90k 的配对差值](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/paired.csv) · [相对 Vmatch 的对照](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/vs_Vmatch.csv) · [选轮与联合目标](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/selection.csv)

## 2　三种改进与误差来源

| 方法 | 新参数 | 实际推理方式 | 训练信号 |
|---|---:|---|---|
| K1 局部增删 | 4,862 | 读取 V 的两层解码特征与 CT，预测增删候选、前景证据和风险 | H3、J3 的候选，体素与块收益、错误决策代价、远处误增与中心线误删风险 |
| K2 管壁定位 | 16,034 | 在原始 CT 上沿预测表面的法向采样，保护预测骨架，新增区域须与保留的 V 连通 | 体素分类、整例 Dice 增量近似、中心线风险与保护项 |
| K3 局部原型 | 4,137 | 每个窗口从三层解码特征构造各四个前景和相似背景原型，在 V 邻域修正 logits | Dice、局部分类、原型区分、中心线、远处误检与高置信区域变化约束 |

**K1 的主要限制在提议之后。** 训练时由 J3 +2k 提供补入候选，H3 +2k 提供删除候选，推理只需 V 和新分支。原图 6.4 mm 方格内按 26 邻域分块，补入要求平均前景概率大于 0.50 且平均风险低于 0.20，删除要求平均前景概率低于 0.36 且最大风险低于 0.10。入选轮候选覆盖了原有漏检的 63.36% 和误检的 63.96%（患者等权）。218,871 个补入块仅 46 个通过，共补入 47 个体素，其中 29 个正确。114,271 个删除块均未通过。五轮均无删除。现有记录只表明联合条件通过率低，无法分辨收益或风险各拦截多少。

**K2 找回最多分支。** 可修改范围由 V 的预测边界限定在 1.6 mm 内。沿法向每 0.8 mm 采样一次，从 −4 到 +4 mm 共 11 点。补入概率阈值为 0.62，删除需前景概率低于 0.32 且风险分数低于 0.40。入选轮有 728 条分支新达到 80% 覆盖，零条跌落。16 例漏检体积均减少，平均少 0.8207 mL，但误检体积均增加，平均多 1.0511 mL，骨架精确率下降 3.5861 个百分点。

**K3 的覆盖改善遍及 16 例。** 前景或背景支持量小于 4 时保持 V，其余窗口只在邻近 V 前景的区域修正。入选轮有 319 条分支新达标、14 条跌落。平均漏检少 0.2357 mL，误检多 0.3915 mL，骨架精确率下降 2.2541 个百分点。Dice 在 5 例提高、11 例降低。

### 带内与带外的 Dice 贡献

分析时，原图体素中心在 1.6 mm 内能找到相反类别的**标注**体素中心，则归入带内。这个划分只用于评分。K2 的候选带围绕**预测**边界，K3 训练中的远处误检项使用预处理网格 5³ 邻域，三者定义不同。

| 入选轮 | 区域 | 补回漏检 | 新增误检 | 正确删除 | 误删血管 | 补入正确率 | ΔDice 贡献（百分点） |
|---|---|---:|---:|---:|---:|---:|---:|
| K1 | 带内 | 29 | 15 | 0 | 0 | 65.91% | +0.000180 |
| K1 | 带外 | 0 | 3 | 0 | 0 | 0.00% | −0.000025 |
| K2 | 带内 | 26,781 | 14,406 | 418 | 195 | 65.02% | +0.1731 |
| K2 | 带外 | 71 | 23,670 | 42 | 0 | 0.30% | −0.2316 |
| K3 | 带内 | 20,571 | 17,112 | 19,489 | 16,161 | 54.59% | +0.0671 |
| K3 | 带外 | 3,017 | 18,335 | 2,678 | 475 | 14.13% | −0.1225 |

体素计数跨病例求和，补入正确率为补回漏检占新增体素总数的比例。Dice 贡献在各病例内按改动后的共同分母计算再取平均，带内和带外相加等于该方法相对 V90k 的变化。[分解公式与实现](code/K23/k23/regions.py)

按 V90k 原有误差分组，7 例误检体积大于漏检体积，K2 的 Dice 平均下降 0.2475 个百分点，HD95 增加 0.8280 mm。另 9 例漏检更多，Dice 提高 0.0886 个百分点，HD95 增加 0.0636 mm。分组依赖真值，只能用于事后解释。

[各轮区域统计](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/regions.csv) · [基线误差分组](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/direction_groups.csv) · [12,495 条分支的达标变化](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/branch_summary.csv) · [K1 提案和执行](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/K1_actions.csv) · [K2 候选和执行](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/K2_actions.csv)

## 3　仅筛选已经执行的修改，Dice 能否达到 88%？

在固定入选轮的实际增删集合中逐例撤回指定修改，重算 Dice 分母再取患者均值。后三列使用真实标注，是用于判断潜力的事后推算。它们不参与选轮，也不代表可部署模型的验证成绩。

| 入选轮 | 实测 Dice | 撤回全部删除 | 仅撤回带外新增误检¹ | 撤回所有新增误检¹ | 仅保留所有正确修改¹ |
|---|---:|---:|---:|---:|---:|
| K1 | 87.6730 | 87.6730 | 87.6731 | 87.6732 | 87.6732 |
| K2 | 87.6145 | 87.6125 | 87.8473 | 87.9818 | 87.9842 |
| K3 | 87.6174 | 87.6034 | 87.7941 | 87.9505 | 88.1489 |

¹ 各列均从原始实测结果独立出发。最后一列同时撤回新增误检和误删血管，是在已执行动作中允许逐体素自由筛选的 Dice 上限。未重算改动后掩膜的分支和表面指标。

- **超过 V90k 与超过 88% 所需的改动不同。** 若能完全辨认带外新增误检且不损失真阳性，K2、K3 会超过 87.6729% 的 V90k，但两组都达不到 88%。15 个实测轮次中，该情形最高为 K2 +10k 的 87.8721%。
- K2 +6k 即使保留全部正确修改也只有 87.9842%。+10k 同一上限为 88.0746%。K3 +10k 若只去掉新增误检为 87.9505%，同时保护误删的血管可到 88.1489%。因此可以优先研究**如何同时识别错误补入和错误删除**，并保留原有正确删除。
- 上限取决于候选范围。若允许在 K1 +4k 的全部提议体素中按真值选择，理想值为 95.0533%。K2 全部可编辑体素在保留预测骨架、放宽连通与风险要求时为 97.3512%。两者都允许加入模型没有实际执行的修改，不能与上表最后一列或 [K0 的按块上界](../k0/README.md)等同。

[15 轮增删推算](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/edit_audit.csv) · [基于逐例计数的计算方法](code/edit_audit.py) · [K2 完整候选范围](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/K2_ceiling.csv)

## 4　Probe 只评价训练集上的选择器

64 例训练患者按患者分四折，每折 48 例拟合、16 例预测。上游三个模型均见过这批患者。Probe 直接使用 H3 和 J3 产生候选，正式 K1 推理则自行生成候选。Probe 的 89.75323% 是训练集基线，不能与上面的 16 例验证成绩混排。

| 策略 | Dice（%） | ΔDice | ΔBDR80 | ΔHD95（mm） | 新达标分支 | 跌落分支 |
|---|---:|---:|---:|---:|---:|---:|
| VesMamba 90k | 89.75323 | — | — | — | 0 | 0 |
| 全部增删 | 89.67007 | −0.08317 | −0.62021 | +0.05634 | 659 | 1017 |
| 匹配随机 | 89.73799 | −0.01524 | +0.42698 | +0.02653 | 393 | 176 |
| 仅看收益 | 89.78315 | +0.02992 | +1.18818 | +0.07847 | 690 | 82 |
| 只补 | 89.79046 | +0.03722 | +0.42333 | +0.02755 | 212 | 0 |
| 只删 | 89.72829 | −0.02494 | −0.02237 | −0.00237 | 0 | 11 |
| 联合保护 | 89.76566 | +0.01243 | +0.40095 | +0.02711 | 211 | 10 |

只补在四折中有三折 Dice 提高，四折 HD95 均变差。联合保护相对 V90k 的四折 Dice 变化依次为 −0.03133、−0.00920、+0.03748、+0.05277 个百分点。相对匹配随机，联合保护四折 Dice 均提高，平均提高 0.02768 个百分点。与只看收益相比，联合保护使跌落分支从 82 条降到 10 条，新达标分支也从 690 条降到 211 条。

[Probe 分析原文](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/probe/README.md) · [七策略绝对值及增删计数](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/probe/summary.csv) · [四折差值、胜平负与留一范围](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/probe/paired.csv) · [选择器实现](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K1/probe/probe.py)

## 5　下一轮可检验的假设

**首选在 K3 上拆开补入和删除的风险。** 保留原型主干，独立估计新增背景和误删血管的风险。先在训练患者上按折比较原 K3、只控制补入、只保护删除和两者联合。跟踪每类修改的候选数、阈值通过数、正确率和分支得失，以区分候选不足与筛选过严。训练标签可使用真值，推理只用 CT、V 的输出和解码特征。以上为待验证设计。

**另一条路线是改进 K2 的错误扩张识别。** 按法向强度变化、局部相似背景和与原有预测的连接方式区分真实管壁偏移与误扩张。需要同时保留带内真阳性，并检验在基线误检较多的病例上能否减少 HD95 损失。不能直接用真值距离决定是否执行修改。

## 6　实验范围与数据索引

- PARSE2022 独立训练，64 例训练、16 例开发验证、20 例测试留出。本轮未用测试集。单种子 2026，正式验证均使用 RTX 3090。K1 训练缓存的 V90k 和 H3 由 RTX 3090 生成，J3 由 RTX 4080 SUPER 生成，未做 J3 的跨卡逐体素一致性对照。
- 95% 区间以同一批 16 例配对重采样 10,000 次，取患者平均差的 2.5% 与 97.5% 分位数。多轮选模与重复使用验证集会影响解释，区间不含不同基座种子的波动。
- [训练统计](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/training.csv) 每 500 步一条。不同方法专用的损失列留空表示不适用。[计算开销](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/cost.csv) 以秒、MiB 计，K1 教师时间为累计计算耗时，K2 共享 V 训练掩膜的生成时间未单独计量。Vmatch 比较控制了起点和更新步数，未统一计算量。
- [K1 模型](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K1/krun/model.py) · [K1 损失](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K1/krun/loss.py) · [K1 推理](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K1/krun/inference.py) · [K2 剖面与损失](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K23/k23/profile.py) · [K3 原型与损失](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/k123/code/K23/k23/prototype.py)
- [历史实验总览](../README.md) · [J 系列与 Vmatch](../j123/README.md) · [K0 增删上界](../k0/README.md)
