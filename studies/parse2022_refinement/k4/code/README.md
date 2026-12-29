# K4 选择器与评分代码

[结果与消融](../README.md) · [K1 与共享缓存](../../k123/code/K1/) · [K2 和 K3](../../k123/code/K23/)

## 从候选到整例评分

| 环节 | 实现 | 数据范围 |
|---|---|---|
| 原图网格与预测导出 | [k4_io.py](k4_io.py) · [export.py](export.py) | K2 +6,000、K3 +10,000 相对 V90k 的修改位置及局部特征。验证时使用存档掩膜。 |
| 候选分块与特征 | [prepare.py](prepare.py) · [k4_features.py](k4_features.py) | 6.4 mm 方格内按增删方向和连通性分块，每块 58 维。A、B、C 共用核心候选。D 还允许 J3 补入和 H3 删除。 |
| 训练监督 | [k4_risk.py](k4_risk.py) | 仅在 64 例训练数据上构造块前景比例、表面风险和分支风险标签。 |
| 拟合与接受条件 | [k4_select.py](k4_select.py) | 按患者分四折。每折用 48 例拟合，16 例折外推断。最终验证前用全部 64 例重新拟合。 |
| 选型与整例评分 | [run.py](run.py) · [k4_score.py](k4_score.py) | 在原图上一次性执行所选修改，再计算整例指标。B、C 中未有方案同时满足三个方向时，按预定规则以 C 做诊断性验证。 |

## 原实验运行条件

使用 Linux、PyTorch 2.1.0、NumPy 1.24.3、scikit-learn 1.3.2、SciPy、SimpleITK、nnU-Net v2、joblib 和 threadpoolctl。重跑依赖原 PARSE2022 工程的 `plan22`、`data_v2`、`val_v2`、`evaluation`、预处理数据及已训练权重。公开材料包含方法实现和汇总结果，影像、权重及逐例记录保留在实验环境中。

- 保留原实验的 `ROOT`、`BASE`、`SRC` 和 `F3` 配置。`WK` 指向含 `K23/site_local.py` 的父目录。将 K1、K23 和原工程的模块目录分别加入 `PYTHONPATH`。
- `OUT` 下的 K2 和 K3 结果目录提供入选步数、检查点与验证预测。`CACHE` 下的 `ct`、`gt`、`v90k`、`h3_02000`、`j3_02000` 提供训练图像和掩膜。
- `VA` 指向验证影像目录。`H3_VAL_MASKS`、`J3_VAL_MASKS` 指向各自 +2,000 步的验证掩膜。导出时用它们确定稀疏特征的保存范围，验证时 C 的候选和来源特征仅使用 K2、K3。D 仅在训练集上做四折评估。
- `K4` 指向独立运行目录，包含 `maps`、`data`、`models`、`results` 和 `logs` 子目录。重跑不同配置时使用新目录，避免复用旧的缓存、拟合结果和选型记录。

在上述环境中从本目录运行。两路 GPU 按奇偶索引拆分患者，CPU 可在导出期间并行生成特征。

```bash
set -e
CUDA_VISIBLE_DEVICES=0 python export.py 0 &
lane0=$!
CUDA_VISIBLE_DEVICES=1 python export.py 1 &
lane1=$!
wait "$lane0"
wait "$lane1"
python prepare.py
python run.py core
python run.py plus
```

`core` 先完成四折，再写入 [selection.json](../val16/selection.json) 并评估锁定的方案。`plus` 在核心四折汇总完成后可以单独启动，使用与核心方案相同的分折。

## 结果字段

- [core](../core/) 和 [expanded](../expanded/) 分别对应 A 至 C 和 D。各目录的 `matched` 分别以 C 和 D 为参照，在同一患者、同方向、同块大小内打乱接受标记。`add_only` 与 `drop_only` 分别只保留 C 的补入与删除。
- `summary.csv` 报告患者等权均值和样本标准差，`folds.csv` 报告折内均值和相对同折 V90k 的变化，`paired.csv` 报告相对 V90k 的配对均差和 95% 区间。[contrasts.csv](../contrasts.csv) 的差值方向为 `method` 减 `control`。分数差用百分点，距离差用 mm，体积差用 mL。
- [decisions.csv](../decisions.csv) 的 `branch_reject_after_surface` 是表面条件通过后由分支条件追加拒绝的块数。`branch_reject_alone` 是仅施加分支约束的统计，可能与表面项重叠。最终接受数等于正收益数减去表面拦截数和分支追加拦截数。

## 已执行修改的 Dice 上限

[audit_k4.py](audit_k4.py) 依次读取 K4 的 `val16_cases.csv` 和 K1 的 `proposal_audit_04000.csv`，后者提供相同基线的 `original_fp` 和 `original_fn`。设原始 Dice 百分数为 D，每例还原 TP = round((FP + FN) × D / (2 × (100 − D)))。

令 a 为补回的漏检，b 为新增误检，c 为正确删除的误检，e 为误删的真前景。修改后的 Dice 百分数为 200 × (TP + a − e) / (2TP + FP + FN + a + b − c − e)。核对原始和实测 Dice 后，分别将对应计数置零，逐例重算再取均值。

[edit_audit.csv](../val16/edit_audit.csv) 中带 `_GT` 的行使用真值筛选已执行的修改，仅刻画这些修改的潜力。该计算不涉及未接受的候选，也不能从计数推算 HD95 或 BDR80。
