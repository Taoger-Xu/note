---
title: 02A · DDPM
topics: [aigc]
comments: false
---

# 02A · Denoising Diffusion Probabilistic Models

[CMU 10-799 · Lecture 2 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

[上一讲](basics.md#gaussian-fit)里，机器人绕开障碍物时可以从左侧走，也可以从右侧走。如果只预测平均位置，两条路线就会被合到中间。**怎样从一团 Gaussian Noise 出发，生成左右两种都合理的路线？**

DDPM 把这个问题拆成许多小步。训练时，我们知道原始位置，也知道加进去了多少 Noise。生成时，我们只拿到当前位置，让同一个网络反复估计怎样退回一步。

```mermaid
flowchart LR
    A[Clean Data] -->|Add Noise| B[Noisy Data]
    B -->|Add Noise| C[Nearly Gaussian]
    C -->|Denoise| B
    B -->|Denoise| A
    style A fill:#246347,color:#fff
    style B fill:#285477,color:#fff
    style C fill:#875622,color:#fff
```

从左向右是我们预先规定的 **Forward Process**。从右向左是模型要学习的 **Reverse Process**。生成时会重新抽取起点，因此目标是恢复原来的数据分布，无须找回训练集中的某一条路线。

## 1. Forward Process：怎样构造训练输入？ {#forward}

### 1.1 每一步只加一点 Noise

记 $x_0$ 为真实样本，$x_t$ 为第 $t$ 步的结果。预先选好 Noise Schedule，令 $\beta_t$ 表示这一步新加入的 Noise Variance，$\alpha_t=1-\beta_t$。每一步独立抽取 $\epsilon_t\sim\mathcal N(0,I)$：

$$
x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_t.
$$

例如 $\beta_t=0.01$，旧信号乘以 $\sqrt{0.99}$，新 Noise 乘以 $0.1$。反复做这件事，原始信号的影响逐渐减弱。

### 1.2 训练时可以直接跳到第 900 步吗？

可以。记 $\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$，并约定 $\bar\alpha_0=1$。合并前 $t$ 步的独立 Gaussian Noise，就能直接从 $x_0$ 构造 $x_t$：

$$
\boxed{x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon},
\qquad \epsilon\sim\mathcal N(0,I).
$$

只需区分两个量。$\alpha_t$ 管**当前一步**，$\bar\alpha_t$ 管**从起点到现在的累计效果**。公式里的 $\epsilon$ 代表前 $t$ 步合成并标准化后的 Noise，和最后一步单独加入的 $\epsilon_t$ 不同。

??? note "为什么可以跳步？展开两步看一下"

    $$
    x_2=\sqrt{\alpha_2\alpha_1}x_0+
    \sqrt{\alpha_2\beta_1}\epsilon_1+\sqrt{\beta_2}\epsilon_2.
    $$

    两份独立 Gaussian Noise 合并后，每一维的 Variance 为 $\alpha_2\beta_1+\beta_2=1-\alpha_2\alpha_1$。递推到第 $t$ 步，就得到上式。直接跳步和逐步加入 Noise 产生相同的 $q(x_t\mid x_0)$，但分别抽取各时刻的样本不会复原同一条轨迹。

### 1.3 双峰实验：为什么生成可以从 Gaussian 开始？

假设两条路线的横向位置分别集中在 $-2$ 和 $+2$，各占一半，各自的 Standard Deviation 为 $0.3$。向右拖动滑块，观察蓝绿色曲线怎样接近虚线。

<iframe src="../../assets/ddpm.html" title="DDPM Forward Process · 两个 Gaussian 如何逐渐重叠" loading="lazy" style="width:100%;height:365px;border:0;border-radius:12px"></iframe>

| 滑块 $1-\bar\alpha_t$ | 两侧中心 | 各自的 Standard Deviation |
| --- | --- | --- |
| 0 | $\pm2$ | 0.30 |
| 0.75 | $\pm1$ | 0.88 |
| 1 | 0 | 1.00 |

当 $\bar\alpha_T$ 足够小时，左右两侧几乎完全重叠，$x_T$ 的分布接近 Standard Gaussian。**这就给了我们一个容易采样的起点。** 接下来要学的是怎样往回走。

## 2. Training：网络究竟在预测什么？ {#noise-prediction}

### 2.1 从一条记录构造一对输入和答案

假设抽到右绕记录 $x_0=2$，选中的时刻满足 $\bar\alpha_t=0.36$，再抽到 $\epsilon=-0.5$。代入上一节的公式：

$$
x_t=0.6\times 2+0.8\times(-0.5)=0.8.
$$

| 角色 | 在这个例子里 |
| --- | --- |
| Input | 网络看到 $x_t=0.8$ 和时间 $t$ |
| Target | 我们保留刚刚抽到的 $\epsilon=-0.5$ |
| Prediction | 网络输出 $\epsilon_\theta(x_t,t)$ |
| Loss | 若网络预测 $-0.3$，本次平方误差为 $(-0.3+0.5)^2=0.04$ |

对不同的原始样本、时间步和 Noise 重复这个过程，就得到 DDPM 常用的 Simple Objective：

$$
\boxed{L_{\rm simple}=
\mathbb E_{x_0,t,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|^2.}
$$

每次训练都可以随机挑一个 $t$。一张图片只需一次加噪、一次网络调用，便能得到一份训练信号。

### 2.2 为什么预测 Noise 有用？

把第 1 节的等式移项，用网络预测代替未知的 $\epsilon$，就能估计干净样本：

$$
\hat x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon_\theta(x_t,t)}
{\sqrt{\bar\alpha_t}}.
$$

沿用刚才的数字，若预测恰好是 $-0.5$，就能算回 $(0.8+0.4)/0.6=2$。这说明预测 Noise 包含恢复原始信号所需的信息。

**那为什么还要分很多步？** 同一个 $x_t$ 可能来自不同的 $x_0$。当两峰重叠时，网络无法确定原来走的是哪一侧。MSE 下的最优预测是给定 $x_t,t$ 的平均 Noise。用它一次性还原 $x_0$，得到的也只是 Conditional Mean，可能落在两条路线之间。

DDPM 用这份预测计算**前一步可能出现在哪里**，然后从中抽取一个位置。这样就能保留不同的走法。

## 3. Sampling：怎样从 Noise 生成新样本？

### 3.1 先估计中心，再抽取下一步

从 $x_T\sim\mathcal N(0,I)$ 开始，对 $t=T,\ldots,1$ 重复下面三步。

1. **Predict**：把 $x_t,t$ 输入网络，得到 $\hat\epsilon=\epsilon_\theta(x_t,t)$。
2. **Compute Mean**：按 Noise Schedule 对预测进行缩放，算出前一步的中心 $\mu_\theta$。
3. **Sample**：在这个中心附近抽取 $x_{t-1}$，把结果交给下一轮。

第二步的具体公式是

$$
\boxed{\mu_\theta(x_t,t)=\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right).}
$$

第三步可以写成

$$
x_{t-1}=\mu_\theta(x_t,t)+\sigma_t z,\qquad z\sim\mathcal N(0,I).
$$

这里使用固定的 $\sigma_t^2=\beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$。当 $t=1$ 时它等于零，直接返回最后的 Mean。

### 3.2 已经在去噪，为什么还要加新的 Noise？

$\hat\epsilon$ 帮我们定位前一步的中心，$z$ 则决定这次具体走向哪里。以前面的双峰为例，当 $x_t$ 恰好位于对称中心时，左右方向同样合理。只取 Mean 可能一直停在中心。从反向分布中采样，就有机会向两侧分开。

| | Training | Sampling |
| --- | --- | --- |
| 起点 | 已知真实样本 $x_0$ | 新抽取的 $x_T$ |
| 时间 | 随机选一步 $t$ | 从 $T$ 逐步退到 1 |
| 网络输出 | 用来和已知 Noise 算 MSE | 用来计算 Reverse Mean |
| 能否直接跳步？ | 能，已知 $x_0$ | 标准 DDPM 需要上一轮的输出 |

这也回答了开头的问题。训练时，我们给真实样本加入已知 Noise，教会网络在不同时间做预测。生成时，网络每次提供一步更新所需的信息。重复采样，才得到完整的数据分布。

如果你关心的是**为什么 Reverse Mean 恰好有这些系数**，可以继续读下面的推导。如果你关心的是**平均 Noise 与数据分布有什么关系**，可以直接读 [Score Matching](score.md#dsm)。

---

## 补充推导：从 ELBO 到 Noise Prediction {#derivation}

### A. 为什么可以用 VAE 的 ELBO？

[上一讲的 VAE](basics.md#elbo) 用一个 $z$ 解释观测。DDPM 把一整串带噪状态当作 Latent Variables，固定 Forward Process，学习相反方向的转移。

| | Gaussian VAE | DDPM |
| --- | --- | --- |
| Latent Variables | 一个 $z$ | 一串 $x_1,\ldots,x_T$ |
| Encoder | 学习 $q_\phi(z\mid x)$ | 固定 $q(x_{1:T}\mid x_0)$ |
| Prior | 通常为 Standard Gaussian | $p(x_T)=\mathcal N(0,I)$ |
| Decoder | 从 $z$ 生成 $x$ | 从 $x_T$ 开始，反复调用 $p_\theta(x_{t-1}\mid x_t)$ |

生成时从 $p(x_T)$ 开始。用一个接收 $t$ 的共享网络参数化每一步：

$$
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t).
$$

如果试图直接最大化 $\log p_\theta(x_0)$，就得对整条隐藏路径积分。与 VAE 相同，我们可以引入一个容易采样的 $q$。这里的 $q$ 就是已经指定好的 Forward Process。

$$
\log p_\theta(x_0)\ge
\mathbb E_q\left[\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right].
$$

为让分子和分母都按反向一步排列，固定 $x_0$，对 $q$ 反向分解：

$$
q(x_{1:T}\mid x_0)=q(x_T\mid x_0)
\prod_{t=2}^{T}q(x_{t-1}\mid x_t,x_0).
$$

将两个乘积代入，取负号，把同一时刻的项配对。对一条给定的 $x_0$，Negative ELBO 分为三部分：

$$
\begin{aligned}
L_{\rm VLB}={}&
\underbrace{D_{\rm KL}(q(x_T\mid x_0)\Vert p(x_T))}_{L_T}\\
&+\sum_{t=2}^T\mathbb E_{q(x_t\mid x_0)}
\underbrace{D_{\rm KL}\big(q(x_{t-1}\mid x_t,x_0)\Vert p_\theta(x_{t-1}\mid x_t)\big)}_{L_{t-1}}\\
&+\underbrace{\mathbb E_{q(x_1\mid x_0)}[-\log p_\theta(x_0\mid x_1)]}_{L_0}.
\end{aligned}
$$

| 项 | 比较什么？ | 训练时怎样处理？ |
| --- | --- | --- |
| $L_T$ · Prior Matching | 最后一步是否接近 Standard Gaussian？ | 固定 Schedule 和 Prior 后与 $\theta$ 无关 |
| $L_{t-1}$ · Transition Matching | 网络能否从 $x_t$ 预测前一步？ | 中间各步的主要学习信号 |
| $L_0$ · Reconstruction | 从 $x_1$ 能否恢复原图？ | 单独的 Decoder NLL |

### B. 为什么训练时能用生成时看不到的原图？

| 记号 | 已知条件 | 谁负责计算？ |
| --- | --- | --- |
| $q(x_t\mid x_{t-1})$ | 上一步的图 | 我们指定的 Forward Transition |
| $q(x_{t-1}\mid x_t,x_0)$ | 当前图和原图 | 训练时可精确计算的 Posterior |
| $p_\theta(x_{t-1}\mid x_t)$ | 当前图和时间 | 生成时实际调用的 Reverse Transition |

中间一行能看到答案 $x_0$，最后一行看不到。训练的关键就是让前者指导后者。

考虑两条不同的干净轨迹，它们加噪后都可能经过 $x_t=0$。知道原始轨迹就能更准确地判断上一步在哪一侧。生成时没有原图，需要综合所有可能的来源：

$$
q(x_{t-1}\mid x_t)
=\int q(x_{t-1}\mid x_t,x_0)\,q(x_0\mid x_t)\,dx_0.
$$

训练中 $x_0$ 来自真实记录，$x_t$ 由它加噪得到。反复抽取这样的配对，就能在平均意义上学习反向转移。真实的 $q(x_{t-1}\mid x_t)$ 可能是多峰的。DDPM 用 Gaussian 近似每一小步，步子过大时，这个近似可能变差。

### C. Gaussian Posterior 怎样算出来？

对 $t\ge2$ 使用 Bayes’ Rule，并利用 Forward Process 的 Markov Property：

$$
q(x_{t-1}\mid x_t,x_0)
=\frac{q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}.
$$

分子第一项来自第 1.1 节，第二项来自第 1.2 节。分母不随待求的 $y=x_{t-1}$ 变化，可以先并入常数。记 $A=\bar\alpha_{t-1}$，则

$$
\begin{aligned}
\log q(y\mid x_t,x_0)
=C-\frac12\left(
\frac{\|x_t-\sqrt{\alpha_t}y\|^2}{\beta_t}
+\frac{\|y-\sqrt A x_0\|^2}{1-A}\right).
\end{aligned}
$$

展开平方项，收集 $\|y\|^2$ 和 $y$ 的系数。对照 Gaussian 的标准形式，读出

$$
\begin{aligned}
\tilde\beta_t^{-1}&=\frac{\alpha_t}{\beta_t}+\frac1{1-A},\\
\tilde\mu_t&=\tilde\beta_t\left(
\frac{\sqrt{\alpha_t}}{\beta_t}x_t+\frac{\sqrt A}{1-A}x_0\right).
\end{aligned}
$$

使用 $A\alpha_t=\bar\alpha_t$ 和 $\alpha_t+\beta_t=1$ 化简：

$$
\boxed{\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t}
$$

$$
\tilde\mu_t=
\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t.
$$

于是 $q(x_{t-1}\mid x_t,x_0)=\mathcal N(\tilde\mu_t,\tilde\beta_t I)$。这给出了训练时的参考答案。问题只剩下，怎样让只看到 $x_t$ 和 $t$ 的网络预测这个 Mean？

### D. 从 Mean Prediction 到 Noise Prediction

选择 $p_\theta(x_{t-1}\mid x_t)=\mathcal N(\mu_\theta(x_t,t),\sigma_t^2I)$。当 $\sigma_t^2$ 固定且为正时，两个 Gaussian 的 KL 中依赖 $\theta$ 的只剩 Mean 之差：

$$
L_{t-1}=\frac{1}{2\sigma_t^2}
\|\tilde\mu_t-\mu_\theta(x_t,t)\|^2+C_t.
$$

从 Closed-form Sampling 中解出 $x_0$：

$$
x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon}{\sqrt{\bar\alpha_t}}.
$$

代入补充推导 C的 $\tilde\mu_t$，把两项中的 $x_t$ 合并，得到

$$
\tilde\mu_t=\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\right).
$$

用 $\epsilon_\theta(x_t,t)$ 替换上式中的 $\epsilon$，就得到正文第 3 节的 Reverse Mean。

让两个 Mean 相减，$x_t$ 项抵消。对 $t\ge2$，

$$
L_{t-1}=
\underbrace{\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}}_{w_t}
\|\epsilon-\epsilon_\theta(x_t,t)\|^2+C_t.
$$

DDPM 常用的 Simple Objective 去掉随时间变化的 $w_t$，并把同一种 Noise Prediction 用到 $t=1$：

这是对不同时间步重新加权后的训练目标。它与完整 Negative ELBO 有区别，尤其不能把 $t=1$ 的 $\tilde\beta_1=0$ 代入上面的 KL 权重。

## 实现参考

### PyTorch · Training

下面是一组最小 PyTorch 示例。数据形状为 `[B, ...]`，网络接收形状为 `[B]` 的整数时间索引，输出与输入数据同形状。代码从 1 开始编号，索引 0 保留给原始数据。

```python
import torch
import torch.nn.functional as F

def schedule(T, device):
    beta = torch.linspace(1e-4, 0.02, T, device=device)
    beta = torch.cat([beta.new_zeros(1), beta])
    alpha = 1 - beta
    return beta, alpha, alpha.cumprod(dim=0)

def ddpm_loss(model, x0, params):
    _, _, abar = params
    t = torch.randint(1, len(abar), (len(x0),), device=x0.device)
    a = abar[t].view(-1, *([1] * (x0.ndim - 1)))
    eps = torch.randn_like(x0)
    xt = a.sqrt() * x0 + (1 - a).sqrt() * eps
    return F.mse_loss(model(xt, t), eps)
```

例如用 `params = schedule(1000, x0.device)` 构造一条 Linear Schedule。一个 Batch 内的每张图可以独立选择时间步。即使抽到 $t=900$，也只需一次加噪和一次网络调用。

### PyTorch · Sampling

生成时用同一套 Schedule，先将网络切到 `eval()`。这里选择固定的 $\sigma_t^2=\tilde\beta_t$，最后一步直接输出 Mean。

```python
@torch.no_grad()
def ddpm_sample(model, shape, params):
    beta, alpha, abar = params
    x = torch.randn(shape, device=beta.device)
    for t in range(len(beta) - 1, 0, -1):
        times = torch.full((len(x),), t, device=x.device, dtype=torch.long)
        eps_hat = model(x, times)
        mean = (x - beta[t] * eps_hat / (1 - abar[t]).sqrt()) / alpha[t].sqrt()
        variance = beta[t] * (1 - abar[t - 1]) / (1 - abar[t])
        x = mean + variance.sqrt() * torch.randn_like(x) if t > 1 else mean
    return x
```

### U-Net 与 Prediction Targets

[课件第 44–45 页](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=44)解释了原始 DDPM 的架构选择。预测 Noise 要输出与原图相同大小的张量，又要结合全局结构与局部细节。

```mermaid
flowchart LR
    A[Noisy Image] --> B[High Resolution]
    B --> C[Downsampling]
    C --> D[Bottleneck]
    D --> E[Upsampling]
    B -->|Skip Connection| E
    T[Time Embedding] --> C
    T --> E
    E --> F[Predicted Noise]
    style T fill:#875622,color:#fff
    style F fill:#246347,color:#fff
```

Downsampling 让网络看到更大的区域，Skip Connection 保留空间细节。Time Embedding 让同一个网络知道当前污染程度。U-Net 是一种架构选择，上面的概率推导只要求网络能根据 $x_t,t$ 给出对应的预测。

| Prediction Target | 输出 | 怎样得到 Reverse Mean？ |
| --- | --- | --- |
| Mean Prediction | $\mu_\theta$ | 直接使用 |
| Data Prediction | $\hat x_0$ | 代入补充推导 C的 Posterior Mean |
| Noise Prediction | $\hat\epsilon$ | 代入第 3 节的 Reverse Mean |

在给定 Schedule 和时间的条件下，这些量可以换算。但换一个预测目标后仍使用相同的 MSE，就可能改变不同 Noise Level 的训练权重。

### Lecture 2 · Slides

| 原课页码 | 内容 |
| --- | --- |
| [3–13](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=3) · [14–19](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=14) | Generative Models、VAE、ELBO 与 Reparameterization |
| [20–27](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=20) | 现有方法的局限与多步生成 |
| [28–32](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=28) | Forward / Reverse Process 与 Variational Bound |
| [33–38](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=33) | Closed-form Sampling 与 Gaussian Posterior |
| [39–43](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=39) | Training、Sampling 与 VAE 的联系 |
| [44–47](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=44) | U-Net 与不同的 Parameterization |
| [48–49](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=48) | 通往 Score-Based Models 的问题 |

双峰实验、PyTorch 实现与展开的中间计算为补充说明。

---

[课程首页](../index.md) · 上一篇 [Generative Modeling](basics.md) · 下一篇 [Score Matching](score.md)
