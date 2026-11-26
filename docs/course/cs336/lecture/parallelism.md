---
title: Parallelism
topics:
  - training-systems
comments: false
---

# CS336 Lecture · Parallelism

## Motivation {#motivation}

- **Compute bottleneck**：单 GPU 训练耗时长，多 GPU 提高 throughput。
- **Memory bottleneck**：parameters、gradients、optimizer states、activations 超出单 GPU memory，需要 sharding。

Communication 和 synchronization 会限制多 GPU 的 speedup。

## Collective Communication {#hardware}

以两个 GPU 为例，reduction 采用 sum。

| Primitive | Operation | Example |
| --- | --- | --- |
| All-Reduce | 每个 GPU 得到完整 reduction 结果 | `[1,2]`、`[3,4]` → 每个 GPU `[4,6]` |
| Broadcast | source GPU 向其他 GPU 发送相同数据 | source `[1,2]` → 每个 GPU `[1,2]` |
| Reduce | 仅 target GPU 得到 reduction 结果 | `[1,2]`、`[3,4]` → target `[4,6]` |
| All-Gather | 每个 GPU 收集全部 shards | `[1,2]`、`[3,4]` → 每个 GPU `[1,2,3,4]` |
| Reduce-Scatter | reduction 后，每个 GPU 保留一个 shard | `[1,2]`、`[3,4]` → GPU 0 `[4]`，GPU 1 `[6]` |

相同 shard 顺序下：**All-Reduce = Reduce-Scatter + All-Gather**。平均 gradients 还需相应 scaling。

## Data Parallelism {#data-parallelism}

### Naïve DP

每个 GPU 保存完整 parameters、gradients、optimizer states，处理不同 mini-batch。backward 后 All-Reduce gradients，再同步更新 parameters。

提高 throughput，但不减少每个 GPU 的 model states。

### ZeRO

沿 DP group 对 model states 做 sharding。设 GPU 数为 $D$，parameters、gradients、optimizer states 的大小分别为 $P,G,O$：

| Stage | Sharded states | Memory per GPU |
| --- | --- | --- |
| Naïve DP | — | $P+G+O$ |
| ZeRO-1 | optimizer states | $P+G+O/D$ |
| ZeRO-2 | optimizer states、gradients | $P+(G+O)/D$ |
| ZeRO-3 | optimizer states、gradients、parameters | $(P+G+O)/D$ |

- **ZeRO-1**：各 GPU 更新自己的 parameter shard，再同步 parameters。
- **ZeRO-2**：Reduce-Scatter gradients，各 GPU 仅保留自己的 shard。
- **ZeRO-3**：计算某层前 All-Gather parameters，用后释放临时完整副本。

上表不含 activations、communication buffers 和临时 memory。ZeRO 不直接切分单层的 matrix computation。

## Model Parallelism {#model-parallelism}

将模型不同部分放到不同 GPU。

### Pipeline Parallelism

按 layers 划分 stages；forward 传 activations，backward 传 activation gradients。多个 micro-batch 交错执行。

主要开销：pipeline bubbles、stage load imbalance。

### Tensor Parallelism

沿维度切分单层 weights。例如 $W=[W_1,W_2]$，两个 GPU 分别计算 $XW_1$、$XW_2$。

通过 All-Reduce、All-Gather 或 Reduce-Scatter 组合结果；通信频繁，依赖高速 interconnect。

### Expert Parallelism {#expert-parallelism}

用于 MoE：不同 experts 放在不同 GPU。router 选择 experts，通过 All-to-All 分发 tokens 并返回结果。

主要开销：expert load imbalance、token routing。All-to-All 中，每个 GPU 向其他 GPU 发送对应的数据 shard。

## Activation Parallelism

切分 activation tensors，减少每个 GPU 的 activation memory。

### Sequence Parallelism {#sequence-parallelism}

沿 sequence dimension 切分 $X\in\mathbb{R}^{B\times S\times H}$，$p$ 个 GPU 各持有约 $B\times(S/p)\times H$。

Megatron SP 配合 TP：LayerNorm、Dropout 处理本地 sequence shard，通过 All-Gather、Reduce-Scatter 衔接 TP computation。

若 attention 本身也沿 sequence dimension 切分，则通常称为 **Context Parallelism**，需要跨 shards 交换 K、V 等信息。

## Hybrid Parallelism {#combining}

DP/ZeRO 分 data 与 model states；PP 分 layers；TP 分 tensors；EP 分 experts；SP 分 activations。

## References

- [PyTorch: Collective Communication](https://docs.pytorch.org/docs/stable/distributed)
- [DeepSpeed: ZeRO Stages](https://www.deepspeed.ai/docs/config-json/#zero-optimizations-for-fp16-training)
- [Megatron Core: Parallelism Strategies](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)
