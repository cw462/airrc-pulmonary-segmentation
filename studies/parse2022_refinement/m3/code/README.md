# M3 管壁校正与分支补回代码

[实验结果与分析](../README.md) · [M2 融合模型](../../m2/code/) · [K4 分块与评分](../../k4/code/)

## 从候选到预测

| 阶段 | 实现 | 输入、输出和比较 |
|---|---|---|
| 折内拟合 | [crossfit.py](crossfit.py)、[fit_b3.py](fit_b3.py) | 沿用 K4 的患者四折。拟合 10 组补充 K4 选择器和 10 个 M2-B 融合头，训练每个融合头 10,000 步。 |
| 管壁候选 | [prepare_m3.py](prepare_m3.py)、[m3_patches.py](m3_patches.py) | 只考虑 M2-B 相对 VesMamba 新增前景的非骨架表层。构建 64 维特征和四通道的 5 × 5 × 13 采样块。只在训练池构建误添、管壁位置、分支与表面标签。 |
| 训练与推理 | [m3_model.py](m3_model.py)、[m3_jobs.py](m3_jobs.py) | 四折分别训练 Tab51、Single、M3-A1 和 M3-A2，各 2,000 步。正式模型用 64 例折外候选训练 2,667 步，保存到 models 下的 F0_multi.pt 和 F0_risk.pt。 |
| 撤回与评分 | [monitor_m3.py](monitor_m3.py)、[m3_eval.py](m3_eval.py) | 比较误添分数排序，根据训练池折外预测确定全局门限，再对候选按原始索引依次执行 26 连通保护，整例重算六指标。 |
| 短路径补回 | [m3_paths.py](m3_paths.py)、[path_train.py](path_train.py) | 从 M3-A2 的保留末端出发，在原 M2-B 阴性候选内提议连接路径。用训练池的折外预测生成路径训练数据，拟合四个梯度提升回归器，按整条路径接纳。 |
| 分支追踪 | [m3_rescue_eval.py](m3_rescue_eval.py) | 比较同一病例的参考分支编号，分别统计 M2-B 新恢复分支的保留数和所有参考分支的新增达标、跌落数。 |
| 误差诊断 | [wall_strata.py](wall_strata.py)、[path_ceiling.py](path_ceiling.py) | 前者在训练折外按方向与管壁定位条件拆解排序能力。后者在开发验证完成预测后，用真实标签测算给定路径体素池的理想 Dice 上限。 |

## 四折和门限

折号 1 至 4 表示留出的患者组，组合标签表示同时留出多折。例如，外层评估第 1 折时，第 2 折患者的训练候选来自留出 1、2 折的融合头。拟合该融合头时，第 3 折患者的 K4 特征来自留出 1、2、3 折的选择器。单折 K4 特征复用 M2 存档。标签 0 表示按正式流程评估 16 例开发验证，使用冻结的 M2-B 10,000 步预测。

- Tab51 的分类输入只有 M2 原有 51 维。Single、M3-A1、M3-A2 都有扩展的 64 维特征。比较单截面与五截面的增量时，使用 Single 和 M3-A1。
- 四折排序表对每例按误添分数排序并以真值限制正确补入损失。M3-A2 的排序列只用误添头。四折完整掩膜使用固定门限 0.56，M3-A2 加入风险惩罚、否决和分支预算。
- 正式门限从 64 例折外正确补入的分数确定。每例等权，取第 95 百分位和 0.56 中的较大者。实际误删率在应用保护规则后统计。M3-B 依赖 M3-A2，独立列入开发验证比较。

## 运行条件

原实验使用 Linux、PyTorch 2.1、NumPy、SciPy、SimpleITK、scikit-learn 1.3.2、joblib 和 threadpoolctl。需要原工程的 plan22 模块、固定划分、CT、标注、预处理缓存及上游模型产物。公开仓库提供计算代码与聚合结果。冻结的上游模型使用过训练池，四折结果仅用于比较纠错器。

在本目录使用 Bash。保留 [K4 数据约定](../../k4/code/README.md) 中的 K4、OUT、CACHE、VA、H3_VAL_MASKS 和 J3_VAL_MASKS 配置，以及 [M2 工作目录](../../m2/code/README.md) 的 M2 变量。K4 需要 data 中的核心分块和 models 中的折内选择器。M2 需要 features、models/M2-B_10000.pt 和 pred/10000。M3 与 M3_CACHE 分别指向新建的结果目录和临时特征目录。

```bash
export PYTHONPATH="$PWD/../../m2/code:$PWD/../../k4/code:$PWD/../../../..${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${M3:?}"/{splits,models,locks,training,pred,scores,report}
mkdir -p "${M3_CACHE:?}"/{k4,patches,base}
python crossfit.py
CUDA_VISIBLE_DEVICES=0 python fit_b3.py 0 &
b0=$!
CUDA_VISIBLE_DEVICES=1 python fit_b3.py 1 &
b1=$!
wait "$b0"
wait "$b1"
CUDA_VISIBLE_DEVICES="" python prepare_m3.py
```

在相同环境下同时启动评分和两路训练。评分进程生成 report/probe/policy.json 后，训练进程才会进入正式模型阶段。路径拟合可与评分并行，等待正式 M3-A2 预测后再做开发验证。

```bash
CUDA_VISIBLE_DEVICES="" python monitor_m3.py &
scoring=$!
CUDA_VISIBLE_DEVICES=0 python m3_jobs.py 0 &
gpu0=$!
CUDA_VISIBLE_DEVICES=1 python m3_jobs.py 1 &
gpu1=$!
CUDA_VISIBLE_DEVICES="" python path_train.py &
paths=$!
wait "$gpu0"
wait "$gpu1"
wait "$scoring"
wait "$paths"
python wall_strata.py
python path_ceiling.py
```

结果目录下的 report/probe、report/validation 和 report/rescue 分别保存四折、管壁校正与路径补回结果。两项误差诊断分别输出 report/probe/wall_strata.csv 和 report/path_ceiling.json。
