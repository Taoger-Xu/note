---
title: 02A · DDPM
topics: [aigc]
comments: false
---

# 02A · Denoising Diffusion Probabilistic Models

[CMU 10-799 · Lecture 2 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

给一张照片加上自己生成的 Gaussian Noise，再训练一个网络预测这份 Noise。乍看之下，这只能教会网络修复照片。**为什么训练结束后，给它一团全新的 Noise，它却能一步步生成一张从未见过的照片？**

关键在于，预测 Noise 就提供了计算反向一步所需的 Mean。训练时可以直接构造这一步的监督信号，生成时便能把同一个网络反复用在不同的 Noise Level 上。

```mermaid
flowchart TD
    A[Data x₀] --> B[Fixed Forward Process]
    B --> C[Sample xₜ at any t]
    C --> D[Posterior given xₜ and x₀]
    E[VAE · ELBO] --> F[Match Reverse Transitions]
    D --> F
    F --> G[Mean Prediction]
    G --> H[Noise Prediction]
    H --> I[Ancestral Sampling]
    style B fill:#285477,color:#fff
    style F fill:#875622,color:#fff
    style H fill:#246347,color:#fff
```

## 1. From VAE to Diffusion

### 1.1 VAE 已经能生成图片，为什么还要拆成多步？

[Lecture 01](basics.md#elbo) 中，VAE 的 Encoder 用 $q_\phi(z\mid x)$ 描述一张图片可能对应哪些 $z$，Decoder 再用 $p_\theta(x\mid z)$ 解释这张图片。课件前半段先检查这两项怎样进入训练。

$$
\mathrm{ELBO}(x)=
\mathbb E_{q_\phi(z\mid x)}\log p_\theta(x\mid z)
-D_{\rm KL}(q_\phi(z\mid x)\Vert p(z)).
$$

若 Decoder 使用固定方差的 Gaussian，第一项取负后，除常数和缩放外就是 Reconstruction MSE。若同一个 $z$ 仍对应多种细节，输出 Conditional Mean 容易把这些细节平均掉。Autoregressive Models 可以逐项生成，但长序列需要许多次串行调用。GAN 可以直接生成，却需要协调 Generator 与 Discriminator 的训练。

DDPM 选择把生成过程沿 **Noise Level** 拆开。先构造从原图到 Noise 的许多中间状态，再让网络每次只学习怎样退回一步。

| | Gaussian VAE | DDPM |
| --- | --- | --- |
| Latent Variables | 一个 $z$ | 一串 $x_1,\ldots,x_T$ |
| Encoder | 学习 $q_\phi(z\mid x)$ | 固定 $q(x_{1:T}\mid x_0)$ |
| Prior | 通常为 Standard Gaussian | $p(x_T)=\mathcal N(0,I)$ |
| Decoder | 从 $z$ 生成 $x$ | 从 $x_T$ 开始，反复调用 $p_\theta(x_{t-1}\mid x_t)$ |

### 1.2 先分清三个容易混淆的对象

| 记号 | 已知条件 | 谁负责计算？ |
| --- | --- | --- |
| $q(x_t\mid x_{t-1})$ | 上一步的图 | 我们指定的 Forward Transition |
| $q(x_{t-1}\mid x_t,x_0)$ | 当前图和原图 | 训练时可精确计算的 Posterior |
| $p_\theta(x_{t-1}\mid x_t)$ | 当前图和时间 | 生成时实际调用的 Reverse Transition |

中间一行能看到答案 $x_0$，最后一行看不到。训练的关键就是让前者指导后者。

## 2. Forward Process：怎样直接得到任意时刻的图？ {#forward}

### 2.1 One-step Transition

令 $x_0\sim p_{\mathrm{data}}$。选定一串 $0 < \beta_t < 1$ 作为 Noise Schedule，记 $\alpha_t=1-\beta_t$。每一步独立抽取 $\epsilon_t\sim\mathcal N(0,I)$：

$$
x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_t.
$$

给定 $x_{t-1}$，这等价于

$$
q(x_t\mid x_{t-1})=\mathcal N(\sqrt{\alpha_t}x_{t-1},\beta_t I).
$$

为什么要把旧图乘以 $\sqrt{\alpha_t}$？如果某一维原来的 Variance 为 1，经过这一步，它仍为 $\alpha_t+\beta_t=1$。新 Noise 逐渐替代原始信息，同时整体尺度保持可控。

### 2.2 Closed-form Sampling

展开两步：

$$
x_2=\sqrt{\alpha_2\alpha_1}x_0+
\sqrt{\alpha_2\beta_1}\epsilon_1+\sqrt{\beta_2}\epsilon_2.
$$

两份独立 Gaussian 的加权和仍是 Gaussian，其每维 Variance 为 $\alpha_2\beta_1+\beta_2=1-\alpha_2\alpha_1$。记 $\bar\alpha_0=1$、$\bar\alpha_t=\prod_{s=1}^{t}\alpha_s$，递推得到

$$
\boxed{x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\epsilon},
\qquad \epsilon\sim\mathcal N(0,I).
$$

这里的 $\epsilon$ 表示前 $t$ 步合成并标准化后的 Noise，**它与最后一步的 $\epsilon_t$ 不同**。直接生成和逐步生成有相同的 $q(x_t\mid x_0)$，但为每个时刻独立重抽 $\epsilon$ 并不能复原同一条 Markov Chain。

### 2.3 双峰实验：原来的两种选择去了哪里？

沿用[上一讲的 Gaussian Mixture](basics.md#gaussian-fit)。两侧中心为 $\pm2$，各自的 Variance 为 $0.09$。加噪后，令 $a=\bar\alpha_t$，两个中心变成 $\pm2\sqrt a$，各自的 Variance 变成 $0.09a+1-a$。

<iframe src="../../assets/ddpm.html" title="DDPM Forward Process · 两个 Gaussian 如何逐渐重叠" loading="lazy" style="width:100%;height:365px;border:0;border-radius:12px"></iframe>

把滑块移到 $a=0.25$。两个中心已经移到 $\pm1$，各自的 Standard Deviation 约为 0.88。同一个 $x_t$ 开始可能来自两侧。继续减小 $a$，两团样本最终几乎无法区分。图中展示解析密度，$a=0$ 是理想极限，实际只需让 $\bar\alpha_T$ 足够小。

这一步解释了为什么生成时可以从 Standard Gaussian 起步。它还没有回答沿哪条路径回来。

## 3. Reverse Process：训练时究竟要匹配什么？

生成时从 $p(x_T)$ 开始。用一个接收 $t$ 的共享网络参数化每一步：

$$
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t).
$$

如果试图直接最大化 $\log p_\theta(x_0)$，就得对整条隐藏路径积分。与 VAE 相同，我们可以引入一个容易采样的 $q$。这里的 $q$ 就是已经指定好的 Forward Process。

### 3.1 从整条路径的 ELBO 出发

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

### 3.2 为什么允许训练目标看到原图？

考虑两条不同的干净轨迹，它们加噪后都可能经过 $x_t=0$。知道原始轨迹就能更准确地判断上一步在哪一侧。生成时没有原图，需要综合所有可能的来源：

$$
q(x_{t-1}\mid x_t)
=\int q(x_{t-1}\mid x_t,x_0)\,q(x_0\mid x_t)\,dx_0.
$$

训练中 $x_0$ 来自真实记录，$x_t$ 由它加噪得到。反复抽取这样的配对，就能在平均意义上学习反向转移。真实的 $q(x_{t-1}\mid x_t)$ 可能是多峰的。DDPM 用 Gaussian 近似每一小步，步子过大时，这个近似可能变差。

## 4. Gaussian Posterior：为什么目标可以手算？

对 $t\ge2$ 使用 Bayes’ Rule，并利用 Forward Process 的 Markov Property：

$$
q(x_{t-1}\mid x_t,x_0)
=\frac{q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)}{q(x_t\mid x_0)}.
$$

分子第一项来自第 2.1 节，第二项来自第 2.2 节。分母不随待求的 $y=x_{t-1}$ 变化，可以先并入常数。记 $A=\bar\alpha_{t-1}$，则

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

## 5. 从 ELBO 到 Noise Prediction {#noise-prediction}

### 5.1 为什么 KL 可以写成 MSE？

选择 $p_\theta(x_{t-1}\mid x_t)=\mathcal N(\mu_\theta(x_t,t),\sigma_t^2I)$。当 $\sigma_t^2$ 固定且为正时，两个 Gaussian 的 KL 中依赖 $\theta$ 的只剩 Mean 之差：

$$
L_{t-1}=\frac{1}{2\sigma_t^2}
\|\tilde\mu_t-\mu_\theta(x_t,t)\|^2+C_t.
$$

### 5.2 如何换成预测 Noise？

从 Closed-form Sampling 中解出 $x_0$：

$$
x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\epsilon}{\sqrt{\bar\alpha_t}}.
$$

代入第 4 节的 $\tilde\mu_t$，把两项中的 $x_t$ 合并，得到

$$
\tilde\mu_t=\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon\right).
$$

所有系数都由 Schedule 决定。将唯一未知的 $\epsilon$ 换成网络预测，便得到生成时实际使用的 Mean：

$$
\boxed{\mu_\theta(x_t,t)=\frac1{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right).}
$$

**网络预测的是合成 Noise，采样器用它计算退回一步的 Mean。** 直接从 $x_t$ 估计 $x_0$ 也可行，但当 $x_t$ 几乎全是 Noise 时，多种原图都说得通。一次性输出 Conditional Mean 可能落在双峰中间。

### 5.3 为什么代码里通常只剩一行 MSE？

让两个 Mean 相减，$x_t$ 项抵消。对 $t\ge2$，

$$
L_{t-1}=
\underbrace{\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}}_{w_t}
\|\epsilon-\epsilon_\theta(x_t,t)\|^2+C_t.
$$

DDPM 常用的 Simple Objective 去掉随时间变化的 $w_t$，并把同一种 Noise Prediction 用到 $t=1$：

$$
\boxed{L_{\rm simple}=
\mathbb E_{x_0,t,\epsilon}\|\epsilon-\epsilon_\theta(x_t,t)\|^2.}
$$

这是对不同时间步重新加权后的训练目标。它与完整 Negative ELBO 有区别，尤其不能把 $t=1$ 的 $\tilde\beta_1=0$ 代入上面的 KL 权重。

## 6. Training and Sampling

### 6.1 Training：随机选一步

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

### 6.2 Sampling：从终点逐步返回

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

| 符号 | 何时出现？ | 用途 |
| --- | --- | --- |
| $\epsilon_t$ | Forward Process 的单步 | 向 $x_{t-1}$ 注入新的 Noise |
| $\epsilon$ | Training | 直接构造 $x_t$ 并作为 Target |
| $\epsilon_\theta$ | Training 与 Sampling | 根据 $x_t,t$ 估计合成 Noise |
| $z\sim\mathcal N(0,I)$ | Sampling 的每个 $t>1$ | 围绕 $\mu_\theta$ 抽取前一步，保留不确定性 |

Forward Process 的闭式表达式依赖已知的 $x_0$。生成时没有它，下一次网络调用需要用到刚生成的 $x_{t-1}$。这就是为什么训练可以跳步，而标准 DDPM Sampling 需要按顺序执行。

## 7. U-Net 与 Prediction Targets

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
| Data Prediction | $\hat x_0$ | 代入第 4 节的 Posterior Mean |
| Noise Prediction | $\hat\epsilon$ | 代入第 5 节的 Reverse Mean |

在给定 Schedule 和时间的条件下，这些量可以换算。但换一个预测目标后仍使用相同的 MSE，就可能改变不同 Noise Level 的训练权重。

## 8. Summary

- **Forward Process** 提供了任意 $t$ 上的训练输入和已知的 Noise。
- **ELBO** 把整条生成路径的学习拆成一系列局部问题。Gaussian Posterior 让每一步都有可计算的参考答案。
- **Noise Prediction** 决定 Reverse Mean；Sampling 再按选定的 Variance 抽取下一步。

还有一个问题：同一张带噪图片可能来自不同原图，因此网络通常无法猜中当时抽到的确切 Noise。它在 MSE 下学到的平均值到底有什么意义？[下一篇](score.md#dsm)从 Score 的角度解释这个结果。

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
