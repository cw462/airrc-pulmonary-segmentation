# PARSE2022 肺动脉分割 · F2+、G1 与 G1D

**F2+ 在续训 4,000 步时提高了分支覆盖率。** 同一批 16 例中，11 例的 BDR80 上升，5 例持平，均值提高 0.1923 个百分点。同期 Dice 比 VesMamba 低 0.0039 个百分点。G1 与 G1D 的主要增益出现在 clDice，分支覆盖率均下降。

[逐轮均值与标准差](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/f2plus_g1/validation.csv) · [相对 VesMamba 的配对差值](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/f2plus_g1/paired.csv) · [模型](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/f2plus_g1/code/parse_run/model.py) · [损失函数](https://raw.githubusercontent.com/cw462/airrc-pulmonary-segmentation/main/studies/parse2022_refinement/f2plus_g1/code/parse_run/loss.py) · [实验配置](protocol.json) · [前一轮 F2 与 F3](../f23/README.md)

## 4,000 步同轮对照

两组训练从同一份 VesMamba 第 90,000 步权重出发。G1D 在同轮 G1 权重上启用方向头。表中为患者等权均值（%），括号内为各方法减去 VesMamba 的差值（百分点），正值加粗。所有差值均由未舍入的逐例结果计算。NSD 容差为 1 mm。

| 方法 | 续训步数 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| VesMamba | 基线 | 87.6727 | 87.0602 | 91.7021 | 88.6677 | 81.1701 |
| G1 | +4,000 | 87.6625 (−0.0103) | 87.1328 **(+0.0726)** | 91.6570 (−0.0450) | 88.4738 (−0.1939) | 80.6984 (−0.4717) |
| G1D | +4,000 | 87.6582 (−0.0145) | 87.1439 **(+0.0836)** | 91.6497 (−0.0524) | 88.5669 (−0.1009) | 80.8091 (−0.3609) |
| F2+ | +4,000 | 87.6688 (−0.0039) | 87.0346 (−0.0257) | 91.6768 (−0.0252) | 88.8290 **(+0.1613)** | 81.3623 **(+0.1923)** |

![续训 4,000 步的均值、样本标准差与配对变化](figures/val_4000.png)

**F2+ 的召回和精度**　Tsens 在 15 例上提高，平均差为 +0.1613 个百分点。骨架精确率 Tprec 在 16 例上均下降，平均差为 −0.2004 个百分点。体素误检体积平均减少 0.0762 mL，漏检体积增加 0.0789 mL。骨架与体素指标衡量的范围不同。

**F2+ 的配对区间**　患者层面重采样 10,000 次。BDR80 的均值差 95% 区间为 [+0.1124, +0.2733]，Tsens 为 [+0.1158, +0.2102]，Dice 为 [−0.0400, +0.0292]，单位均为百分点。HD95 增加 0.0380 mm。

## 五轮选模与固定终点

[2,000 步](figures/val_2000.png) · [4,000 步](figures/val_4000.png) · [6,000 步](figures/val_6000.png) · [8,000 步](figures/val_8000.png) · [10,000 步](figures/val_10000.png) · [选中轮次三线表](figures/val_selected.png)

每种输出在以上五轮中按验证集未舍入的平均 Dice 取最高值，同分取较早轮次。F2+ 在 2,000 步和 4,000 步的 Dice 分别为 87.66885% 和 87.66882%，按规则选中 2,000 步。4,000 步的 Tsens 和 BDR80 在五个正式轮次中最高。额外观察的 500、1,000、1,500、2,500、3,000 步不参与选模。

| 方法 | 续训步数 | Dice ↑ | clDice ↑ | NSD ↑ | Tsens ↑ | BDR80 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| VesMamba | 基线 | 87.6727 | 87.0602 | 91.7021 | 88.6677 | 81.1701 |
| G1 | +6,000 | 87.6627 (−0.0100) | 87.1686 **(+0.1084)** | 91.6491 (−0.0529) | 88.1946 (−0.4732) | 80.3596 (−0.8104) |
| G1D | +6,000 | 87.6611 (−0.0116) | 87.1780 **(+0.1177)** | 91.6477 (−0.0544) | 88.2421 (−0.4256) | 80.4091 (−0.7609) |
| F2+ | +2,000 | 87.6689 (−0.0039) | 87.0117 (−0.0486) | 91.6834 (−0.0187) | 88.7326 **(+0.0648)** | 81.1827 **(+0.0126)** |

| 方法 | 选中步数 | HD95 (mm) ↓ | ΔHD95 (mm) | 10,000 步 Dice (%) | 10,000 步 BDR80 (%) |
|---|---:|---:|---:|---:|---:|
| G1 | +6,000 | 3.43385 | +0.00671 | 87.64637 | 80.98282 |
| G1D | +6,000 | 3.43727 | +0.01013 | 87.64234 | 81.03589 |
| F2+ | +2,000 | 3.44657 | +0.01943 | 87.66526 | 81.22582 |

三种输出均已完成 10,000 步验证。预设晋级条件为 Dice 严格超过 88%、BDR80 不低于基线且 HD95 不增加。三种输出均未同时满足这些条件。[选模记录](selection.csv) 中的 `stop` 表示本轮不晋级。

### 方向头的独立作用

G1D 与 G1 共用训练轨迹。两者在 6,000 步时，G1D 相对 G1 的 BDR80 提高 0.0495 个百分点、Tsens 提高 0.0475 个百分点、Dice 下降 0.0016 个百分点。Dice 差的配对 95% 区间为 [−0.0117, +0.0076] 个百分点。

按 VesMamba 的误检与漏检体积分组，漏检偏多的 9 例中有 8 例启用方向头后 Dice 提高，误检偏多的 7 例中有 0 例提高。该分组使用验证标签，仅用于事后分析，推理阶段不读取真值。

## 模型设计

- **F2+**　沿用 F2 最后两级的跳连引导上采样和末级解码块、分割头微调。在真值边界内外 1.6 mm 增加权重 0.05 的二元交叉熵。对教师硬覆盖率在 80% 至 90% 的训练路径，将覆盖缺损惩罚加倍。[解码器](code/parse_run/model.py) · [边界与路径约束](code/parse_run/loss.py)
- **G1**　微调最后两级解码块、分割头和上采样投影。只用训练集建立教师误检与漏检缓存。每批两个裁块，保留一个常规采样位置，另一个位置交替针对误检和漏检采样，缺少对应错误时沿用原采样。[错误缓存](code/parse_run/hard.py) · [训练采样](code/parse_run/g1loader.py)
- **G1D**　用分离梯度的方向头从常规裁块学习保留、增加、删除三类局部操作，损失权重为 0.02。推理时仅缩放学生相对教师的前景与背景 logit 差值增量，保留增量方向。[方向头](code/parse_run/direction.py) · [训练和权重恢复](code/parse_run/engine.py)

## 训练与评测

患者级固定划分为训练 64 例、验证 16 例、留出测试 20 例。本页只报告验证结果。随机种子为 2026，使用 RTX 4090。工作网格为 0.8 mm 各向同性，裁块为 128³，批量为 2。AdamW 预热 250 步后按余弦衰减至峰值的 10%。滑窗步长比例为 0.5，关闭镜像增强，在原始网格计分。两条训练分别重测 VesMamba，12 个指标逐例一致。

Tsens 是参考骨架召回率，BDR80 为按物理弧长计覆盖率达到 80% 的参考分支比例。HD95 采用两个方向表面距离第 95 百分位数的较大值。五指标表中各项均越高越好，HD95、误检体积和漏检体积越低越好。[评分实现](code/site_local.py) · [NSD](code/surface1.py) · [统计实现](code/parse_run/report.py)

### 可下载的汇总数据

| 文件 | 内容 |
|---|---|
| [validation.csv](validation.csv) | 1 行基线和 20 行验证结果。基线步数为绝对步数，其余为续训步数。每项均含患者均值和样本标准差，`phase` 区分基线、正式轮次和额外观察，`selected` 标记选中轮次。 |
| [paired.csv](paired.csv) | 各轮相对同设备 VesMamba 的 12 项差值、配对 95% 区间、改善与持平及变差例数、逐次去掉一例后的均值差范围。 |
| [g1d_vs_g1.csv](g1d_vs_g1.csv) | G1D 减 G1。`same_step` 为同轮对照，`selected` 为各自选中轮次，本次与 6,000 步同轮结果重合。 |
| [direction_groups.csv](direction_groups.csv) | 按基线误检、漏检体积分组的指标差和体素增删总数。 |
| [training.csv](training.csv) | 两条训练每 500 步的损失、学习率、显存与采样统计。F2+ 另记录两级偏移量。 |
| [protocol.json](protocol.json) | 训练和推理参数、选模轮次、随机种子及重采样次数。 |

表内 `F2plus` 对应 F2+，`V90k` 对应 VesMamba。配对差值一律按候选减参照计算。`pp` 表示百分点，`improved` 按指标优劣方向计数。

### 运行代码

在包含 PyTorch、NumPy、SciPy、scikit-image 和 surface-distance 的 Python 环境中，进入 [code](code/) 目录后可运行九个合成测试脚本。

```bash
for f in test_*.py; do python "$f" || exit 1; done
```

正式训练使用 Linux、CUDA 与原 PARSE2022 项目环境。[接入代码](code/parse_run/project.py) 通过 `--src` 加载原项目的 `data_v2.py`、`val_v2.py`、`plan22`、训练路径缓存、训练增强参数快照和 `f23_20261226/results/F3/config.json`。运行需要本地 VesMamba 90,000 步权重、固定划分、nnU-Net 预处理数据和原网格标签。评分还依赖 SimpleITK 以及仓库根目录的 [evaluate_airrc.py](../../../evaluate_airrc.py) 与 [evaluation](../../../evaluation/)。

```bash
# 在 code 目录执行，PARSE_SRC 指向已配置的原项目目录
export PYTHONPATH="$(git rev-parse --show-toplevel):$PARSE_SRC:$PYTHONPATH"
python run.py run --src "$PARSE_SRC" --site site_local.py --out ./runs/parse_f2plus_g1 --arms both --gpus 0
```

## 结果范围

本轮在同一批 16 例上选模并比较多个轮次，配对区间用于描述单种子验证结果，未校正多重比较。独立测试集和其他随机种子的表现仍待评估。
