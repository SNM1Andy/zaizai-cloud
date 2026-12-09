# zaizai-cloud

[English](#english) | [中文](#中文)

## English

### What this is
A small PyTorch implementation of a **cloud-representation world model**: model code and loss functions only. No data, no training scripts, no trained weights are included.

### Cloud representation = centre + width
Instead of a single vector, a state is encoded as a *cloud*: a **centre** `mu` (128-d) and a **width** (per-dimension variance, 128-d). The model predicts the cloud of the next state given the current state and an action, and is trained by a KL divergence between the (target) next-state cloud and the predicted cloud.

### Architecture
- **Encoder**: byte-level embedding (vocab 260), 6 Transformer layers (d=192, 6 heads, FFN 768), heads for centre and width.
- **Predictor**: 2 Transformer layers; the input cloud (centre, log-width) is projected into the sequence, followed by the action tokens; outputs a residual centre and a width.
- **EMA target encoder**: a slowly-updated copy of the encoder (rate 0.004) that produces regression and contrastive targets.
- About 3.76M parameters for the full arm.

### Arms
| Arm | Description |
|---|---|
| `M`  | Full model: residual centre, learned widths, EMA target, contrastive loss, hinge + covariance regularisers |
| `M0` | M without the contrastive term and without the temperature parameter; it also has **no residual centre** (the predicted centre is not `mu + delta`) |
| `A`  | Frozen online encoder, no target encoder, separate action embedding; covariance recorded only (not in the loss) |
| `D`  | Point-estimate variant: no width head, one learned global width, covariance in the loss |

### Three anti-collapse terms
1. **Variance hinge** (`_hinge`): penalises per-dimension batch standard deviation of the centres below 1.
2. **Covariance penalty** (`_offdiag_cov`): squared off-diagonal batch covariance of the centres (weight `lambda_cov`; used by `M`, `D`).
3. **In-batch contrastive loss** (`_contrastive`): the predicted cloud must be closest to its own next-state cloud among all next-state clouds in the batch (plus its own pre-state cloud when the action changed the state), with one trainable temperature.

### Quick start
```bash
pip install -r requirements.txt
python examples/smoke.py      # CPU, a few seconds, random tensors
```
```python
from cloud import model as cm
arm = cm.make_arm('M', seed=0, lambda_cov=0.05)
total, pred, hinge, nce, cov = cm.loss_parts(arm, pre, action, post)  # int64 byte tensors, PAD=256
```
**Note:** when training arms `M`, `A` and `D`, the batch size must be **≥ 2**, because the covariance term needs at least two rows.

### License
[Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](LICENSE). **Commercial use is prohibited**; derivative works must be shared under the same license. Note that Creative Commons licenses are **not OSI-approved open-source licenses** and are not designed primarily for software; this repository is "source-available" under non-commercial terms.

---

## 中文

### 这是什么
一个**云表示世界模型**的小型 PyTorch 实现：只包含模型代码和损失函数，**不含**数据、训练脚本和训练好的权重。

### 云表示 = 中心 + 宽度
状态不是编码成单个向量，而是编码成一朵"云"：**中心** `mu`（128 维）加**宽度**（逐维方差，128 维）。模型根据当前状态和动作预测下一状态的云，训练目标是目标云与预测云之间的 KL 散度。

### 结构
- **编码器**：字节级嵌入（词表 260），6 层 Transformer（d=192，6 头，FFN 768），分别输出中心和宽度。
- **预测器**：2 层 Transformer；输入云（中心、对数宽度）投影后放在序列开头，后接动作 token；输出残差中心和宽度。
- **EMA 目标编码器**：编码器的慢速滑动平均副本（速率 0.004），提供回归与对比学习的目标。
- 完整臂约 376 万参数。

### 各臂差异
| 臂 | 说明 |
|---|---|
| `M`  | 完整模型：残差中心、可学习宽度、EMA 目标、对比损失、hinge + 协方差正则 |
| `M0` | 去掉对比项和温度参数的 M；同时**没有残差中心**（预测中心不是在 `mu` 上加 delta） |
| `A`  | 冻结在线编码器，无目标编码器，独立动作嵌入；协方差只记录、不进损失 |
| `D`  | 点估计变体：无宽度头，单一全局可学习宽度，协方差进损失 |

### 防坍缩三项
1. **方差 hinge**（`_hinge`）：中心在批内逐维标准差低于 1 时受罚。
2. **协方差惩罚**（`_offdiag_cov`）：中心批内协方差的非对角元平方和（权重 `lambda_cov`，`M`、`D` 使用）。
3. **批内对比损失**（`_contrastive`）：预测云须在批内所有下一状态云中最接近自己的目标（动作改变了状态时，还把自身的前状态云作为额外负例），带一个可学习温度。

### 快速开始
```bash
pip install -r requirements.txt
python examples/smoke.py      # CPU，数秒，随机张量
```
**注意：** 训练 `M`、`A`、`D` 三个臂时，batch size 必须 **≥ 2**，因为协方差项至少需要两行。

### 许可证
[知识共享 署名-非商业性使用-相同方式共享 4.0 国际（CC BY-NC-SA 4.0）](LICENSE)。**禁止商用**；衍生作品须以相同协议公开。请注意：CC 协议**不是 OSI 认证的开源许可证**，也并非为软件专门设计；本仓库属于带非商业条款的"源码可见"发布。

---

## Acknowledgements / 致谢
Thanks to 贾老师 for an independent evaluation of this release.

感谢贾老师对本次发布所做的独立评估。
