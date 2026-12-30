# M2 核心实现

[算法与 51 维输入](../DESIGN.md) · [验证与误差分析](../README.md)

## 计算顺序

| 阶段 | 程序 | 输入与输出 |
| --- | --- | --- |
| 共享推理 | [extract.py](extract.py)、[capture.py](capture.py) | 在同一滑窗记录 V90k、H1 和 M1 输出。合并候选索引，按病例写入 `maps/`。校对验证集 V90k 与 M1 掩膜。 |
| 整理候选 | [fusion.py](fusion.py) | 加入 K4-C 块级估计和邻域计数。训练特征包含监督标签，验证特征只保存输入和各方法的修改，写入 `features/`。M2-A 在此执行。 |
| 训练与推理 | [train_m2.py](train_m2.py) | `train` 用训练特征拟合增删和风险预测头，将权重和归一化参数写入 `models/`。`infer` 逐例写出五轮相对 V90k 的稀疏翻转索引及决定，存入 `pred/`。 |
| 整例评价 | [score_m2.py](score_m2.py) | 将获准翻转的体素应用于 V90k，调用 [K4 评分器](../../k4/code/k4_score.py) 评价 16 例，按方法写入 `scores/`。 |
| 汇总 | [summarize.py](summarize.py) | 按病例配对，以完整 16 例为一组。发布的 [validation.csv](../validation.csv) 对应输出 summary.csv，另有 [paired.csv](../paired.csv)。 |
| 误差分析 | [edit_analysis.py](../diagnostics/edit_analysis.py) | 使用已完成验证的决定、基线和参考标注，逐例拆解 Dice 贡献，输出各区域统计、A 与 B 的重叠计数和撤回错误的理想上限。 |

## 依赖与数据约定

这组代码记录原工程中 M2 的计算，单独克隆仓库无法直接复现实验。依赖原始 PARSE2022 数据与划分、预处理缓存、VesMamba 和 nnU-Net 运行环境、上游权重与训练记录。主要模块来自 [H1](../../h123/code/h1/)、[M1](../../m1/code/)、[K4](../../k4/code/) 以及原工程的 `plan22`、`data_v2` 和 `val_v2`。

- `M2` 指向工作目录，`H1/` 下保留入选配置和 6,000 步权重。两张卡各自只暴露一块设备，分别执行 `extract.py 0` 和 `extract.py 1`，参数决定病例顺序。两进程共享候选文件并按病例加锁。
- `M1` 指向 M1 实验目录，读取 `M1/site_local.py`、`results/m1_job.json`、`results/M1/config.json`、6,000 步权重与对应验证掩膜。滑窗步长比例为 0.5，关闭镜像。
- `K4` 指向 K4 实验目录，依赖候选块、四折选择器及锁定的验证决策。[k4_io.py](../../k4/code/k4_io.py) 还通过 `OUT`、`CACHE`、`VA`、`H3_VAL_MASKS` 和 `J3_VAL_MASKS` 构建路径。M2 不读取 H3 和 J3 的预测值。
- `idx` 为原始 ZYX 数组上的一维索引，`take` 为同位置的翻转标记。评分与诊断中的体素增删均相对 V90k。计算假阳性体积和漏分割体积时使用每例 CT 的物理间距。

汇总表提供患者等权均值、样本标准差和配对差值。重新计算配对区间需要本地逐例评分，重新划分误差区域还需要参考标注和稀疏修改记录。
