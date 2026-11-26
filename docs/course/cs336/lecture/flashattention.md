---
title: FlashAttention
topics:
  - architecture
  - inference
  - training-systems
comments: false
---

# CS336 Lecture · FlashAttention

## MHA

设 $X\in\mathbb{R}^{B\times N\times d_{model}}$。MHA 将 Q、K、V projection 后的结果拆成 $H$ 个 heads；以下对单个 batch、单个 head 推导，设 $Q,K,V\in\mathbb{R}^{N\times d}$。

$$
Q=XW^Q,\qquad K=XW^K,\qquad V=XW^V.
$$

这里的 projection 公式表示相应 head 的权重切片。令 $c=1/\sqrt d$：

$$
S=cQK^{\mathsf T}+M,\qquad
P=\operatorname{softmax}_{row}(S),\qquad
O=PV.
$$

$M$ 是 mask：可见位置为 $0$，不可见位置为 $-\infty$。MHA 最后拼接各 head 的 $O$ 并做 output projection；FA 优化的是 $Q,K,V\rightarrow O$，不包含这些 projection。

## Why FlashAttention

普通的分步实现会将 $S,P\in\mathbb{R}^{N\times N}$ 写入 HBM，再由后续 kernel 读取。长 sequence 下，intermediate tensors 的 memory 和 IO 成为瓶颈。

FA 使用 **tiling + kernel fusion + recomputation**：在片上处理 score/probability tiles，不将完整 $S,P$ 写回 HBM。它计算相同的 dense attention，差异来自 floating-point rounding。

| Item | Materialized attention | FA |
| --- | --- | --- |
| Arithmetic complexity | $O(N^2d)$ | $O(N^2d)$ |
| Stored score/probability | $O(N^2)$ | 不保存完整矩阵 |
| Saved tensors for backward | 通常包含 $P$ | $Q,K,V,O$ 与 row-wise logsumexp |

FA 主要减少 HBM IO 与 intermediate memory，并未将 dense attention 变成 linear attention。[FlashAttention paper](https://arxiv.org/abs/2205.14135)

## Safe Softmax

对一行 $x\in\mathbb{R}^{N}$：

$$
p_j=\frac{e^{x_j}}{\sum_k e^{x_k}}.
$$

直接计算 $e^{x_j}$ 可能 overflow。减去相同常数不改变结果，取 $m=\max_j x_j$：

$$
p_j=\frac{e^{x_j-m}}{\sum_k e^{x_k-m}}.
$$

此时指数不大于 $0$。但常规实现仍需先求整行 max，再求 denominator；分块计算时，需要能更新已有的 normalization state。

## Online Softmax

### Scalar recurrence

已处理前 $t-1$ 个元素，保存：

$$
m_{t-1}=\max_{j\lt t}x_j,
\qquad
\ell_{t-1}=\sum_{j\lt t}e^{x_j-m_{t-1}}.
$$

读入 $x_t$ 后：

$$
\boxed{
\begin{aligned}
m_t&=\max(m_{t-1},x_t),\\
\ell_t&=e^{m_{t-1}-m_t}\ell_{t-1}+e^{x_t-m_t}.
\end{aligned}}
$$

初始化 $m_0=-\infty,\ell_0=0$。max 改变时，$e^{m_{t-1}-m_t}$ 将旧 denominator 换算到新的尺度。

### Block recurrence

对已有 state $(m,\ell)$ 和新 block $x^{(b)}$：

$$
m'=\max\left(m,\max_jx_j^{(b)}\right),
\qquad \alpha=e^{m-m'},
$$

$$
\ell'=\alpha\ell+\sum_je^{x_j^{(b)}-m'}.
$$

Online softmax 可以一次扫描得到 normalization state，但早期元素的最终 $p_j$ 仍取决于后续元素。FA 不单独输出整行 $P$，而是同时累积 $PV$。[Online softmax paper](https://arxiv.org/abs/1805.02867)

## FA Forward

### Online weighted sum

除 $m,\ell$ 外，再保存未归一化的 weighted sum：

$$
U=\sum_{j\in\mathrm{processed}}e^{s_j-m}v_j.
$$

新 block 的 score 为 $s^{(b)}$，对应 $V_b$。定义 $E_b=\exp(s^{(b)}-m')$：

$$
\boxed{
\begin{aligned}
m'&=\max\left(m,\max_js_j^{(b)}\right),\\
\alpha&=e^{m-m'},\\
\ell'&=\alpha\ell+\operatorname{sum}(E_b),\\
U'&=\alpha U+E_bV_b.
\end{aligned}}
$$

遍历全部 KV blocks 后：

$$
\boxed{O=U/\ell,\qquad L=m+\log\ell.}
$$

$L$ 是每行的 logsumexp，backward 用它重建 probability tiles。本文始终使用自然底 $e$。

### Tiled execution

每个 program 负责 $B_q$ 行 Q，沿 sequence 扫描 K、V：

```text
load Q_i
m = -inf; l = 0; U = 0
for each K_j, V_j:
    S_ij = scale * Q_i @ K_j.T + mask
    m_new = max(m, rowmax(S_ij))
    alpha = exp(m - m_new)
    E = exp(S_ij - m_new)
    l = alpha * l + rowsum(E)
    U = alpha[:, None] * U + E @ V_j
    m = m_new
store O_i = U / l[:, None]
store L_i = m + log(l)
```

$m,\ell$ 各有 $B_q$ 个元素，$U$ 的 shape 为 $B_q\times d$。$S_{ij},E$ 只在 tile 内存在。实际 placement 和 tile size 决定 register/shared-memory 压力。

这采用 Q-block ownership 与未归一化 accumulator 的 FA2-style 组织；原始 FA 的循环组织不同，online normalization 的原理一致。[FlashAttention-2](https://arxiv.org/abs/2307.08691)

## Jacobian and Autograd

### Softmax Jacobian

把一行 softmax 输出记为 column vector $p$：

$$
\frac{\partial p_j}{\partial x_k}=p_j(\delta_{jk}-p_k),
\qquad
J=\operatorname{diag}(p)-pp^{\mathsf T}.
$$

Autograd 通常不显式构造 $N\times N$ Jacobian，而计算 vector-Jacobian product。设 upstream gradient 为 $g_p$：

$$
g_x=J^{\mathsf T}g_p
=p\odot\left(g_p-\sum_jp_jg_{p,j}\right).
$$

因此 softmax backward 只需要 elementwise operations 和 row reduction。

### Custom Autograd

令 scalar loss 为 $\mathcal L$，统一用 $G_X=\partial\mathcal L/\partial X$ 表示 gradient，避免与 head dimension $d$ 混淆。

`torch.autograd.Function` 的接口是：

```text
forward(Q, K, V) -> O
    save Q, K, V, O, L
backward(G_O) -> G_Q, G_K, G_V
```

PyTorch 传入 $G_O$；custom backward 返回 Q、K、V 的 gradients。QKV projection 的 gradients 由外围 autograd 继续计算。无需保存完整 $P$，也无需对 forward 中的 running max 单独求导。

## Attention Backward

从 $O=PV$ 开始，按 chain rule 反推：

$$
G_V=P^{\mathsf T}G_O,
\qquad
G_P=G_OV^{\mathsf T}.
$$

令每行的 reduction 为：

$$
\delta_i=\sum_jP_{ij}(G_P)_{ij}.
$$

应用 softmax Jacobian：

$$
G_S=P\odot\left(G_P-\delta[:,\mathrm{None}]\right).
$$

再由 $S=cQK^{\mathsf T}+M$ 得到：

$$
\boxed{G_Q=cG_SK,\qquad G_K=cG_S^{\mathsf T}Q.}
$$

这里 $G_S$ 已包含 softmax derivative，但尚未乘 $c$；scale 在 Q、K gradients 中各乘一次。mask 不求导，不可见位置的 $P,G_S$ 为零。

## FA Backward

### Recompute P

对每个 tile，只需加载 Q、K 和 forward 保存的 $L$：

$$
\boxed{P_{ij}=\exp\left(cQ_iK_j^{\mathsf T}+M_{ij}-L_i[:,\mathrm{None}]\right).}
$$

不读取完整 $P$，而是重算局部 probability，用额外计算换取更少 HBM IO。

### Compute delta from O

$\delta$ 不需要完整 $G_P$：

$$
\begin{aligned}
\delta_i
&=\sum_jP_{ij}\sum_k(G_O)_{ik}V_{jk}\\
&=\sum_k(G_O)_{ik}\sum_jP_{ij}V_{jk}\\
&=\boxed{\sum_k(G_O)_{ik}O_{ik}}.
\end{aligned}
$$

先用一个 kernel 计算 $\delta=\operatorname{rowsum}(G_O\odot O)$。

### Tiled gradients

对 Q block $i$、KV block $j$：

$$
\begin{aligned}
P_{ij}&=\exp(S_{ij}-L_i[:,\mathrm{None}]),\\
(G_P)_{ij}&=(G_O)_iV_j^{\mathsf T},\\
(G_S)_{ij}&=P_{ij}\odot\left((G_P)_{ij}-\delta_i[:,\mathrm{None}]\right),\\
(G_Q)_i&\mathrel{+}=c(G_S)_{ij}K_j,\\
(G_K)_j&\mathrel{+}=c(G_S)_{ij}^{\mathsf T}Q_i,\\
(G_V)_j&\mathrel{+}=P_{ij}^{\mathsf T}(G_O)_i.
\end{aligned}
$$

下方实现分两个 ownership kernels：

- **dQ kernel**：每个 program 独占一个 Q block，遍历全部 KV blocks。
- **dK/dV kernel**：每个 program 独占一个 KV block，遍历全部 Q blocks。

这样无需 atomic accumulation，但会重复部分 score/probability 计算。它是便于核对公式的实现，不包含完整的性能优化。

## Triton Implementation

[下载 flashattention.py](assets/flashattention/flashattention.py)

支持 contiguous `[B, H, N, D]` self-attention、FP32/FP16/BF16、causal/non-causal；`D` 为 16、32、64、128，`N` 可以不是 block size 的倍数。不包含 dropout、GQA、任意 attention mask 或 higher-order gradients。

| Kernel | Main operations |
| --- | --- |
| `_forward` | tiled QK、online softmax、weighted sum、保存 O/L |
| `_delta` | rowsum(O × dO) |
| `_backward_dq` | 重算 P、累积 dQ |
| `_backward_dkdv` | 重算 P、累积 dK/dV |

代码使用 FP32 accumulators 和自然底指数。FP16/BF16 路径会在 dot 前转换局部 probability/gradient tiles；比较时需考虑 rounding。固定 block size 与 `input_precision='ieee'` 方便理解，未做 autotuning。

??? example "Full implementation"

    ```python
    --8<-- "docs/course/cs336/lecture/assets/flashattention/flashattention.py"
    ```

### Check

在安装 PyTorch、Triton 的 CUDA 环境执行：

```bash
python docs/course/cs336/lecture/assets/flashattention/flashattention.py --check
```

脚本比较 FP32 forward 和 Q/K/V gradients，覆盖 causal/non-causal、非整除 sequence lengths、多 batch/head。reference 使用显式 PyTorch attention 与 autograd。

无 GPU 时，可用 Triton interpreter 做 CPU 诊断：

```bash
TRITON_INTERPRET=1 python docs/course/cs336/lecture/assets/flashattention/flashattention.py --check --device cpu
```

Interpreter 验证不等于 GPU 编译、运行或性能验证。FP16/BF16 路径也需在目标设备上单独验证；本文不提供未经测量的 speedup。

## References

- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867)
- [FlashAttention-2](https://arxiv.org/abs/2307.08691)
- [Triton: Fused Attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html)
