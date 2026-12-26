# PARSE2022 肺动脉拓扑门控与残差修正

[B1–B4 与 C1](model_b.py)联合训练 VesMamba 主干和拓扑门控，用中心线与不确定性调节前景引导信号。[C2](model_c.py)固定主干，只训练输出端的残差修正头。[D 组](model_d.py)引入中心点保护、双尺度特征和固定间隔，[E1](model_e.py)按误分体素的可修正幅度调整间隔。[监督项](loss_b.py)包括中心线、分支覆盖和背景误检。

[F2 与 F3](../f23/README.md) 在解码器末两级添加[跳连对齐或原型对比模块](model_f23.py)，共享[分支、中心线和背景保护损失](loss_f23.py)。[接入函数](integrate_f23.py)包含构建、零步等价性核对、损失和学习率更新。可在仓库根目录运行 `python -m studies.parse2022_refinement.methods.check_f23`。合成主干用于接口、梯度和输出测试。

## 合成测试

安装 NumPy 和 PyTorch 后，在仓库根目录运行

```bash
python -m studies.parse2022_refinement.methods.check_e
```

也可进入本目录运行 `python check_e.py`。[测试](check_e.py)使用 CPU 和合成张量。三尺度解码器检查 B1–B4 与 C1 的门控初值、梯度、损失差异和推理输出。五尺度输出检查 C2、D1–D4 与 E1 的冻结主干、初始零修正、两次反向传播、推理输出、路径积分、梯度方向和间隔上限。C2、D1、D2 各有 1,773 个可训练参数，D3、D4、E1 各有 2,301 个。

## 接入主干

`core` 需先载入 PARSE2022 VesMamba 第 90,000 步的权重。其 `decoder.mask_heads` 按从粗到细的顺序执行，末两层的输入分别为 64 和 32 个特征通道，各追加一个引导通道。训练时输出列表的第一项是原分辨率的两类 logits，通道顺序为背景、肺动脉。关闭深监督后，推理返回单个两通道张量。

### B1–B4 与 C1

`model_b.Variant` 从 `core.encoder.stages` 取特征，调用主干的 `bsf`、`bottleneck`、`msag` 和解码器各层。对 128³ 输入，中心线监督位于 64³，门控修正也会插值到原分辨率。训练保留主干的深监督分割损失 `criterion`，附加项在前 1,000 步线性升至表中权重。

| 组别 | 方向上下文 | 中心线 | 分支覆盖 | 背景误检 |
|---|---|---:|---:|---:|
| B1 | 关 | 0.05 | 0 | 0 |
| B2 | 关 | 0.05 | 0.03 | 0.01 |
| B3 | 开 | 0.05 | 0 | 0 |
| B4 | 开 | 0.05 | 0.03 | 0.01 |
| C1 | 关 | 0.05 | 0.03 | 0 |

```python
from studies.parse2022_refinement.methods import loss_b, model_b, model_c

arm = "C1"  # B1, B2, B3, B4, C1
net = model_b.Variant(core, "B1" if arm == "C1" else arm).to(image.device).train()
outputs, center = net(image, return_aux=True)
if arm == "C1":
    extra = model_c.branch_loss(outputs, center, ordered, step)
else:
    z = outputs[0][:, 1:2].float() - outputs[0][:, :1].float()
    extra = loss_b.extra_loss(z, center, ordered, step, arm, labels[0])
loss = criterion(outputs, labels) + extra
```

### C2、D1–D4 与 E1

C2 用 `model_c.Variant(core)`，配合 `model_c.refine_loss(outputs, aux, labels, ordered, step)`。D 组和 E1 通过 `arm` 指定结构与监督。训练循环负责学习率、混合精度、梯度更新与验证。

```python
from studies.parse2022_refinement.methods import model_d, model_e

arm = "E1"  # D1, D2, D3, D4, E1
method = model_e if arm == "E1" else model_d
net = method.Variant(core, arm).to(image.device).train()
outputs, aux = net(image, return_aux=True)
base, extra = method.refine_loss(outputs, aux, labels, ordered, step, arm)
loss = base + extra
```

## 数据接口

- `image` 为预处理后的三维图像，形状为 `(B, 1, D, H, W)`。`labels[0]` 形状相同，肺动脉标为 1。`step` 从 0 开始。
- `ordered` 为批内每个裁块提供一个 NumPy 四元组 `(center, path, spacing, valid)`。空间坐标采用裁块内的 `(z, y, x)` 索引，所有点须随裁块一同增强。
- `center` 是形状为 `(N, 3)` 的整数骨架坐标。`path` 是形状为 `(M, 4)` 的有序整数路径，末列为可见路径段编号。裁块中断开的路径使用不同编号。`spacing` 沿同一坐标顺序给出毫米间距。`valid` 为形状为 `(D, H, W)` 的布尔有效域。
- 分支项在每条可见路径内按边长积分，再对路径等权平均，最后对含有效路径的裁块取均值。0.85 是训练中用于调节损失权重的软覆盖阈值，评估 BDR80 使用 0.80 的覆盖率阈值。

E1 使用 D4 的网络结构和 D3 的基础监督，单独加入可达间隔损失。训练和分析时应把外部实验名 `arm` 传入对应的损失函数。`E_D3`、`E_D4` 是用于检验损失等价性的别名。
