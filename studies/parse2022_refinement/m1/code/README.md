# M1 的模型、训练与整例评价

[五轮结果及 Vmatch 对照](../README.md) · [候选构造、决策公式和损失](DESIGN.md)

M1 冻结 VesMamba 第 90,000 步的 68,838,373 个参数，训练 46,388 个纠错参数。一次滑窗推理输出原始两类分数与六个辅助通道。原始 CT 网格上分别判断管壁补入、末梢延伸和前景删除，并对整例掩膜评分。

| 研究问题 | 实现 |
|---|---|
| 哪些位置有机会被修改？ | [候选壳层与端点外推](lrun/proposals.py) · [法向强度剖面](lrun/wall.py) · [冻结主干](lrun/model.py) · [解码特征与距离](lrun/surface.py) |
| 怎样估计片段可信度和删除风险？ | [6.4 mm 网格内的连通片段](lrun/graph.py) · [双向路径编码](lrun/pathway.py) · [整段删除的训练标签](lrun/targets.py) |
| 各预测头何时修改掩膜？ | [收益、风险、门控与损失](lrun/m1.py) · [整例推理与连通约束](lrun/inference.py) |
| 怎样训练和选轮？ | [原工程接口](lrun/project.py) · [原始网格缓存](lrun/native_cache.py) · [裁块与点采样](lrun/data.py) · [优化、验证与断点](lrun/worker.py) · [选轮和报告](lrun/report.py) |
| 如何判断误差来源？ | [原图评分](site_local.py) · [NSD](surface1.py) · [双向 P95](lrun/metrics.py) · [区域和三个预测头的 Dice 贡献](lrun/regions.py) · [Vmatch 配对分析](compare.py) |

## 实验接口

正式实验使用 Linux、PyTorch 2.1.0、nnU-Net v2、Mamba、NumPy、SciPy、SimpleITK 和 surface-distance。原 PARSE2022 工程提供 `plan22`、`data_v2`、`val_v2`、`evaluate_airrc`、`evaluation`、预处理数据与 V90k 检查点。原始影像、权重及患者级记录保留在实验环境中。

- [Project](lrun/project.py) 通过 F3 配置识别 V90k。64 例训练缓存只读取 CT、参考掩膜及 V90k 预测。16 例验证在同卡重算基线，并对 M1 零步输出做逐体素比较。
- [训练入口](lrun/worker.py) 使用种子 2026，每 500 步保存断点，每 2,000 步完成一轮整例验证。推理时 `restore_selected` 将选中轮的纠错参数加载至同一 V90k 上。
- [比较入口](compare.py) 读取 M1 和 Vmatch 各自完整运行目录。比较前要求两组使用相同基座、数据协议、GPU 型号和训练步数，并核对每例基线的共有指标。两组共享裁块采样与空间增广，M1 另有点级采样。Vmatch 只记录 HD95，双向 P95 仅用于 M1 与自身基线的比较。

[合成数据测试](tests/) 覆盖点采样、图构造、风险监督、梯度、门控、选轮及比较。可在装有上述依赖的 Linux 环境中从本目录运行 `python -B -m unittest discover -s tests -q`。
