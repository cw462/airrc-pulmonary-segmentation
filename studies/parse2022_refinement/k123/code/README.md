# K 系列模型与评估实现

[实验报告](../README.md) · [K1 设计与损失公式](K1/DESIGN.md) · [K2 与 K3 设计及损失公式](K23/DESIGN.md) · [Probe 分析](../probe/README.md)

三组分别从同一个 VesMamba 90k 权重起步，主干全程冻结。共同设置为单种子 2026、AdamW、权重衰减 0.0001、预热 250 步后余弦衰减至峰值的 10%，共 10,000 步。原模型的输入间距为 0.8 mm，滑窗步长比例 0.5，关闭镜像增强。K2 的法向剖面来自原始 CT 网格。

| 组别 | 每次更新 | 峰值学习率 | 梯度裁剪 | 关键代码 |
|---|---|---:|---:|---|
| K1 | 随机和前景中心 128³ 裁块各一 | 0.0002 | 12 | [解码特征](K1/krun/model.py) · [损失](K1/krun/loss.py) · [分块](K1/krun/pieces.py) · [增删判定](K1/krun/inference.py) · [提议覆盖](K1/krun/support.py) |
| K2 | 两名训练患者各 4,096 个候选点 | 0.0005 | 5 | [原生网格缓存](K23/k23/native_cache.py) · [管壁采样、损失和连通约束](K23/k23/profile.py) · [候选范围与区域贡献](K23/k23/regions.py) |
| K3 | 随机和前景中心 128³ 裁块各一 | 0.0002 | 5 | [采样](K23/k23/data.py) · [解码器接入](K23/k23/model.py) · [原型、残差和损失](K23/k23/prototype.py) |
| Probe | 训练患者四折交叉拟合 | 0.06 | — | [特征、收益和风险](K1/probe/probe.py) · [交叉拟合及计分](K1/probe/train64.py) |

## 训练和评价接口

- [K1 入口](K1/run.py) 和 [K2、K3 入口](K23/run.py) 分属两个独立目录。正式实验使用原 PARSE 工程中的 `data_v2`、`val_v2`、`plan22`、nnU-Net 推理器、预处理数据、划分及 V90k 检查点。这些实现用于核对方法和实验设置，复训需要原工程环境和数据。
- [K1 训练缓存](K1/EXPORT.md)供 K1 和 Probe 读取。K1 的整例验证使用与原始基线相同的预处理 CT 缓存，半精度存储、单精度读取。K2 只用缓存中的原 CT、标注及 V90k 硬掩膜，K3 在每个裁块内计算冻结模型特征。
- [原图整例评分](K23/site_local.py) · [NSD](K23/surface1.py) · [K1 配对统计](K1/krun/report.py) · [K2、K3 配对统计](K23/k23/report.py) · [K1 与 Vmatch](K1/compare_k1.py) · [K2、K3 与 Vmatch](K23/compare.py)。HD95 取双向表面距离各自第 95 百分位中的较大者。
- [增删诊断](edit_audit.py) 用于解释已执行修改的 Dice 潜力。输入是 K1、K2、K3 结果目录内的逐例计数。用 V90k 的 Dice 和 FP、FN 体素数还原 TP，按每例的增删重算分子和分母。脚本核对还原的基线和实测分数，再对各假设取患者均值。[公开汇总](../edit_audit.csv) 以 `_GT` 标记依赖真值的推算。

## 统计表字段

- [validation.csv](../validation.csv) 的 `selected` 与 `fixed_final` 分别标识按平均 Dice 选中的轮次和固定 +10k。V90k 的 step 为 0。所有 `_sd` 均为样本标准差。
- [paired.csv](../paired.csv) 给出相对 V90k 的变化，`lo95` 和 `hi95` 为配对区间端点，`min_loo_delta` 和 `max_loo_delta` 为依次去掉一例后的均值范围，方向保持为方法减对照。计数列已按指标改善方向处理。
- [vs_Vmatch.csv](../vs_Vmatch.csv) 的 `fixed` 表示对照全部同一步数，`own_best` 表示两者分别选轮，`same_step` 表示入选轮与同一步数对照，`time_cap` 只对 K3 给出共同时间预算内的结果。
- [selection.csv](../selection.csv) 的 `joint_point_pass` 要求 Dice 提高、BDR80 不降、HD95 不升。`target_pass` 还要求 Dice 严格大于 88%。[regions.csv](../regions.csv) 的两种精确率为 0 到 1 的比例，分母为零时留空。
- [K1_actions.csv](../K1_actions.csv) 的 `n_add`、`n_drop` 为块数，`allow_add`、`allow_drop` 为通过条件的块数。覆盖率为患者比例的均值。其他体素计数为跨患者合计。[K2_ceiling.csv](../K2_ceiling.csv) 的上界使用真值且放开连通和风险要求。
