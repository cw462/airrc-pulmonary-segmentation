# M4 双向管壁纠错代码

[结果与误差分析](../README.md) · [M3 折外缓存](../../m3/code/) · [M2-B 融合头](../../m2/code/) · [K4 评分器](../../k4/code/k4_score.py)

## 从候选到整例评分

| 阶段 | 实现 | 计算 |
|---|---|---|
| 候选与几何 | [m4_data.py](m4_data.py)、[m4_geometry.py](m4_geometry.py) | 在 VesMamba 90k 掩膜上重放 M2-B 的翻转。删除限于两者共有的 M2-B 表面，距预测骨架超过 1.2 mm、距 M2-B 新增前景超过 2.4 mm。补入限于两者共同的背景，须与至少两个 M2-B 前景体素面相邻。 |
| 四折探针 | [m4_probe.py](m4_probe.py) | 分方向比较绝对灰度 HU、相对邻接前景均值的灰度差 Local 和八维特征梯度提升树 Tree。逐例排序按 0.5%、1%、2% 误改上限统计召回，整例预测用校准集确定的统一阈值。 |
| 训练 | [m4_batch.py](m4_batch.py)、[m4_net.py](m4_net.py)、[m4_train.py](m4_train.py)、[m4_branch.py](m4_branch.py) | A 使用原分辨率 48³ 图块，B0 加入覆盖 96³ 的粗尺度和邻域排序损失。B 再加入中心线、表面风险及分支覆盖监督，后半程每 16 步抽取一条分支，合并各图块内可修改节点的贡献。 |
| 推理与保护 | [m4_infer.py](m4_infer.py)、[m4_decide.py](m4_decide.py)、[m4_guard.py](m4_guard.py) | 对重叠的 32³ 输出加权平均。B 按中心线和表面风险扣分、否决，并按预测骨架的 4.8 mm 区段撤销高风险删除。C 复用 B 输出，四折中重放放宽保护带的删除。所有方法先删后补，逐点检查局部 26 连通性。 |
| 评分与选型 | [m4_assess.py](m4_assess.py)、[m4_score.py](m4_score.py)、[m4_final.py](m4_final.py) | 重算整例六指标，按同一患者的参考分支编号追踪 80% 覆盖变化，分别计数撤回误检、误删、补回和误补。仅用训练池四折结果选择一组配置重训。 |

四折沿用 K4 的患者划分，种子为 2026。每折 40 例训练、8 例校准、16 例评估，神经网络每折更新 4,000 步。按患者等权取无需修改候选的分数第 99 百分位，删除与补入各自定阈值。Tree 和神经网络的阈值下限分别按动作设为删除 0.56、补入 0.44，严格超过阈值才提议修改。

三组网络均未通过四折选型条件，按预定规则用 B 做诊断性验证。折号 0 表示在全部 64 例上训练 5,333 步，用这 64 例各自的折外预测确定阈值，再应用于 16 例开发验证。上游模型使用过训练池，四折结果仅用于比较纠错器。

## 运行条件

使用 Linux、支持 BF16 的 CUDA GPU、PyTorch、NumPy、SciPy、SimpleITK、scikit-image、scikit-learn、joblib 和 threadpoolctl。需要原工程的 `plan22` 模块、固定划分、CT、标注、VesMamba 90k 掩膜和上游缓存。保留 [K4 数据路径](../../k4/code/README.md) 及 [M3 环境](../../m3/code/README.md) 中的 `M2`、`M3`、`M3_CACHE`。运行到 [prepare_m3.py](../../m3/code/prepare_m3.py) 即可获得所需的 `M3_CACHE/patches`，M4 读取其中的 `idx` 和 `take`。训练和推理通过 `M3/locks` 领取各折任务。

在本目录使用 Bash，`M4` 和 `M4_CACHE` 分别指向新的结果和缓存目录。命令末尾的 0 是进程编号，GPU 由 `CUDA_VISIBLE_DEVICES` 指定。

```bash
export PYTHONPATH="$PWD/../../m3/code:$PWD/../../m2/code:$PWD/../../k4/code:$PWD/../../../..${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "${M4:?}"/{models,training,pred,scores,report} "${M4_CACHE:?}"/{raw,pool,feat}
python m4_data.py
python m4_geometry.py
python m4_probe.py
python m4_train.py 0
python m4_infer.py 0
python m4_assess.py
```

评分进程会继续等待开发验证预测。`$M4/report` 下的 `A/cv`、`B0/cv`、`B/cv` 均写出 `COMPLETE` 后，在相同目录和环境的另一终端执行 `python m4_final.py 0`。选型写入 `report/selection.json`，评分进程自动完成 `report/Final/validation`。探针排序汇总在 `report/probe/ranking_summary.csv`，对应的整例评分在 `report/Probe/cv`。各整例报告目录的 `summary.csv` 给出患者等权均值与计数，`paired.csv` 给出患者配对差和 10,000 次重采样区间。
