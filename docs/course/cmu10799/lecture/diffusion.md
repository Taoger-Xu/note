---
title: 02A · DDPM
topics: [aigc]
comments: false
---

# 02A · Denoising Diffusion Probabilistic Models

[CMU 10-799 · Lecture 2 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

[上一讲](basics.md)介绍了 Generative Modeling 的基本目标。给定来自未知分布 $p_{\mathrm{data}}$ 的样本，我们希望学习一个模型分布 $p_\theta$，使得

$$
p_\theta(x)\approx p_{\mathrm{data}}(x).
$$

我们很容易从 Standard Gaussian 中采样。**如何将这些随机样本逐步转换为服从目标分布的新样本？**

Denoising Diffusion Probabilistic Models（DDPM）将这一问题分为两个过程。

- **Forward Process**：从真实样本 $x_0$ 出发，逐步加入 Gaussian Noise，使 $x_T$ 的分布接近 $\mathcal N(0,I)$。
- **Reverse Process**：从 $\mathcal N(0,I)$ 中采样，利用训练好的模型逐步生成 $x_{T-1},\ldots,x_0$。

```mermaid
flowchart LR
    A[Data x₀] -->|Forward| B[x₁]
    B -->|Forward| C[xₜ]
    C -->|Forward| D[Noise xT]
    D -->|Reverse| C
    C -->|Reverse| B
    B -->|Reverse| A
    style A fill:#246347,color:#fff
    style D fill:#285477,color:#fff
```

Forward Process 由我们预先指定。**DDPM 需要学习的是 Reverse Process。** 为了说明如何训练这个模型，首先需要知道任意时刻的 $x_t$ 是怎样得到的。

## 1. Forward Process：如何构造训练数据？ {#forward}

### 1.1 如何从 $x_{t-1}$ 得到 $x_t$？

给定真实样本 $x_0\sim p_{\mathrm{data}}$，我们预先指定一组 Noise Schedule $\beta_1,\ldots,\beta_T$，其中 $0 < \beta_t < 1$。在第 $t$ 步，独立采样 $\epsilon_t\sim\mathcal N(0,I)$，并令

$$
x_t=\sqrt{1-\beta_t}\,x_{t-1}+\sqrt{\beta_t}\,\epsilon_t.
$$

第一项保留上一步的部分信号，第二项加入新的 Noise。由于 $\epsilon_t$ 的 Covariance 为 $I$，新加入的 Noise 的 Covariance 为 $\beta_t I$。

因此，给定 $x_{t-1}$，$x_t$ 服从以下 Gaussian Distribution：

$$
q(x_t\mid x_{t-1})
=\mathcal N\left(x_t;\sqrt{1-\beta_t}\,x_{t-1},\beta_t I\right).
$$

如果训练时需要 $x_t$，是否必须从 $x_0$ 开始连续执行 $t$ 次？

### 1.2 如何从 $x_0$ 直接得到 $x_t$？

为了简化表示，定义

$$
\alpha_t=1-\beta_t,\qquad
\bar\alpha_t=\prod_{s=1}^{t}\alpha_s,\qquad \bar\alpha_0=1.
$$

将前两步展开：

$$
\begin{aligned}
x_1&=\sqrt{\alpha_1}x_0+\sqrt{\beta_1}\epsilon_1,\\
x_2&=\sqrt{\alpha_2}x_1+\sqrt{\beta_2}\epsilon_2\\
&=\sqrt{\alpha_2\alpha_1}x_0+
\sqrt{\alpha_2\beta_1}\epsilon_1+\sqrt{\beta_2}\epsilon_2.
\end{aligned}
$$

由于 $\epsilon_1$ 和 $\epsilon_2$ 相互独立，后两项之和仍服从 Gaussian Distribution。每一维的 Variance 为

$$
\alpha_2\beta_1+\beta_2=1-\alpha_2\alpha_1.
$$

将上述结果推广到第 $t$ 步，可以得到

$$
q(x_t\mid x_0)=
\mathcal N\left(x_t;\sqrt{\bar\alpha_t}x_0,(1-\bar\alpha_t)I\right).
$$

利用 Reparameterization Trick，只需采样一次 $\epsilon\sim\mathcal N(0,I)$：

$$
\boxed{x_t=\sqrt{\bar\alpha_t}x_0+\sqrt{1-\bar\alpha_t}\,\epsilon.}
$$

这里的 $\epsilon$ 表示前 $t$ 步合成并标准化后的 Noise，$\epsilon_t$ 只表示第 $t$ 步新加入的 Noise。训练时可以直接使用上式构造任意时刻的 $x_t$。

### 1.3 为什么生成时可以从 Standard Gaussian 开始？

当 $\bar\alpha_T$ 足够接近 0 时，原始样本 $x_0$ 的系数趋近于 0，Noise 的系数趋近于 1。因此

$$
q(x_T\mid x_0)\approx\mathcal N(0,I).
$$

这就确定了生成过程的起点。接下来的问题是，**给定 $x_t$，模型需要学习什么，才能生成 $x_{t-1}$？**

??? note "补充实验 · Forward Process 如何改变 Data Distribution？"

    沿用[上一讲的 Gaussian Fit 实验](basics.md#gaussian-fit)。两个 Gaussian 的 Mean 分别为 $-2$ 和 $2$，Standard Deviation 均为 $0.3$，权重各为 $0.5$。

    <iframe src="../../assets/ddpm.html" title="DDPM Forward Process · 两个 Gaussian 如何逐渐重叠" loading="lazy" style="width:100%;height:365px;border:0;border-radius:12px"></iframe>

    滑块控制 $1-\bar\alpha_t$。当它从 0 增加到 1 时，两个 Gaussian 的 Mean 从 $\pm2$ 逐渐接近 0，Variance 从 $0.09$ 逐渐接近 1。图中展示的是理论分布，最右端对应 $\bar\alpha_t=0$ 的极限。

## 2. Training：为什么可以通过预测 Noise 学习 Reverse Process？ {#noise-prediction}

### 2.1 Reverse Transition：模型需要学习什么？

DDPM 将生成过程分解为 $T$ 个 Reverse Transitions：

$$
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^{T}p_\theta(x_{t-1}\mid x_t).
$$

其中 $p(x_T)=\mathcal N(0,I)$。对于每一步，DDPM 使用 Gaussian Distribution 近似真实的 Reverse Transition：

$$
p_\theta(x_{t-1}\mid x_t)=
\mathcal N\left(x_{t-1};\mu_\theta(x_t,t),\sigma_t^2 I\right).
$$

本讲采用固定的 $\sigma_t^2$。因此，网络只需要根据 $x_t$ 和 $t$ 估计 Reverse Mean $\mu_\theta(x_t,t)$。

但训练数据只提供 $x_0$，并没有直接给出每一步的 Reverse Mean。如何构造训练目标？

### 2.2 Gaussian Posterior：如何获得训练目标？

训练时，我们知道原始样本 $x_0$，也能直接生成 $x_t$。给定这两个量，可以利用 Bayes’ Rule 计算中间状态 $x_{t-1}$ 的 Posterior。

$$
q(x_{t-1}\mid x_t,x_0)
=\frac{q(x_t\mid x_{t-1})q(x_{t-1}\mid x_0)}
{q(x_t\mid x_0)}.
$$

右侧各项均由第 1 节的 Forward Process 确定。对于 $t\ge2$，这个 Posterior 仍然是 Gaussian：

$$
q(x_{t-1}\mid x_t,x_0)
=\mathcal N(x_{t-1};\tilde\mu_t,\tilde\beta_t I).
$$

| Distribution | 已知信息 | 用途 |
| --- | --- | --- |
| $q(x_{t-1}\mid x_t,x_0)$ | $x_t$、$t$ 和 $x_0$ | 训练时计算 Posterior Mean |
| $p_\theta(x_{t-1}\mid x_t)$ | $x_t$ 和 $t$ | 生成时估计 Reverse Mean |

根据 [ELBO 推导](#derivation)，在固定 Reverse Variance 的条件下，每个中间步骤的训练目标可以写成

$$
D_{\rm KL}(q\Vert p_\theta)=\frac{1}{2\sigma_t^2}
\|\tilde\mu_t-\mu_\theta(x_t,t)\|^2+C_t,
$$

其中 $C_t$ 与 $\theta$ 无关。因此，我们可以用已知的 Posterior Mean 监督网络。**原始样本 $x_0$ 用于计算训练目标，网络的输入仍然只有 $x_t$ 和 $t$。**

### 2.3 Noise Prediction：为什么可以用 $\epsilon$ 作为 Target？

由第 1 节的公式可得

$$
x_0=\frac{x_t-\sqrt{1-\bar\alpha_t}\,\epsilon}{\sqrt{\bar\alpha_t}}.
$$

将它代入 [Posterior Mean](#posterior)，得到

$$
\tilde\mu_t=
\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,\epsilon\right).
$$

对于给定的 $x_t$ 和 $t$，上式中的系数都是已知的。因此，只要网络能预测 $\epsilon$，就可以计算 Reverse Mean：

$$
\boxed{
\mu_\theta(x_t,t)=
\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\,
\epsilon_\theta(x_t,t)\right).
}
$$

比较这两个公式可以发现，两个 Mean 的差只取决于 $\epsilon$ 与 $\epsilon_\theta(x_t,t)$ 的差。这就是 DDPM 使用 Noise Prediction 的原因。

### 2.4 Simple Objective：如何训练网络？

DDPM 常用的训练目标是 Mean Squared Error（MSE）：

$$
\boxed{
L_{\mathrm{simple}}(\theta)=
\mathbb E_{x_0,t,\epsilon}
\left[\|\epsilon-\epsilon_\theta(x_t,t)\|^2\right].
}
$$

每次训练只需完成以下四步。

| Step | 操作 |
| --- | --- |
| 1 | 从 Dataset 中抽取 $x_0$，从 $\{1,\ldots,T\}$ 均匀抽取 $t$ |
| 2 | 采样 $\epsilon\sim\mathcal N(0,I)$ |
| 3 | 用 $x_0$ 和 $\epsilon$ 直接构造 $x_t$ |
| 4 | 输入 $x_t,t$，计算预测结果与 $\epsilon$ 之间的 MSE，更新 $\theta$ |

**我们知道加入了哪一份 Noise，因此可以直接构造 Target。** 从 Mean Prediction 换算到 Noise Prediction 是代数变换。进一步去掉随 $t$ 变化的权重，才得到这里的 Simple Objective。两者的区别见[补充推导](#weighting)。

## 3. Sampling：如何从 Gaussian Noise 生成新样本？

### 3.1 Ancestral Sampling

训练完成后，从 $x_T\sim\mathcal N(0,I)$ 开始。对于 $t=T,T-1,\ldots,1$，首先利用网络预测 Noise：

$$
\hat\epsilon=\epsilon_\theta(x_t,t).
$$

将预测结果代入第 2.3 节的公式，得到 $\mu_\theta(x_t,t)$。然后从 Reverse Transition 中采样：

$$
\boxed{x_{t-1}=\mu_\theta(x_t,t)+\sigma_t z,\qquad z\sim\mathcal N(0,I).}
$$

本讲采用 $\sigma_t^2=\tilde\beta_t$。在最后一步，$\tilde\beta_1=0$，因此直接输出 $x_0=\mu_\theta(x_1,1)$。

### 3.2 为什么预测 Noise 后还需要采样？

给定同一个 $x_t$，可能有多个不同的 $x_{t-1}$。Reverse Mean 只能描述这些可能结果的中心，Reverse Variance 描述它们的离散程度。

| 符号 | 含义 |
| --- | --- |
| $\epsilon$ | Training 时用于构造 $x_t$ 的 Noise |
| $\epsilon_\theta(x_t,t)$ | 网络的预测结果，用于计算 Reverse Mean |
| $z$ | Sampling 时独立抽取的随机量，用于从 Reverse Transition 中生成样本 |

训练时已知 $x_0$，因此可以直接构造任意时刻的 $x_t$。生成时只有 $x_T$，标准 DDPM 必须依次生成 $x_{T-1},\ldots,x_0$。这也是后续 [Fast Sampling](sampling.md) 要解决的问题。

## 4. DDPM Overview：如何理解 Training 与 Sampling 的区别？ {#ddpm-overview}

下面两张图来自 CMU 10-799 Lecture 4 第 6–7 页。课件用 $T=4$ 展示图像在不同时间步的变化。点击图片可以查看对应的原始课件。

### 4.1 Forward Process：为什么训练时可以直接得到 $x_t$？

[![Forward Process：蓝色箭头表示逐步加入 Gaussian Noise，绿色箭头表示从原图直接构造中间图像](../assets/ddpm-forward.png)](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=6)

从左向右看，$x_0$ 是原始图片。随着时间步增加，猫的轮廓逐渐模糊，最终 $x_4$ 的分布接近 Standard Gaussian。

**蓝色箭头**表示每次从 $x_{t-1}$ 出发，加入一份独立的 Gaussian Noise，得到 $x_t$。例如，要从 $x_0$ 得到 $x_2$，可以依次生成 $x_1$ 和 $x_2$。

**绿色箭头**表示已知 $x_0$ 时，也可以将前两步的 Noise 合并，直接采样 $x_2$：

$$
x_2=\sqrt{\bar\alpha_2}\,x_0+\sqrt{1-\bar\alpha_2}\,\epsilon,
\qquad \bar\alpha_2=(1-\beta_1)(1-\beta_2).
$$

两种方法得到的 $x_2$ 服从相同的 Conditional Distribution $q(x_2\mid x_0)$。独立采样时，得到的两张图片不必逐像素相同。

这就是绿色箭头对 Training 的意义。**只要知道原图 $x_0$，就可以随机选择一个时间步 $t$，直接构造输入 $x_t$，同时保留已知的 $\epsilon$ 作为 Target。**

### 4.2 Reverse Process：如何利用预测的 Noise 生成图片？

[![Reverse Process：橙色箭头从右向左表示逐步生成，红色公式说明如何将 Noise Prediction 用于 Training 和 Sampling](../assets/ddpm-reverse.png)](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=7)

这次从右向左看。**橙色箭头**表示从 $x_4\sim\mathcal N(0,I)$ 出发，依次生成 $x_3$、$x_2$、$x_1$ 和 $x_0$。两张图使用同一组图片展示方向。实际生成时从新的 Noise 出发，得到的可以是一张全新的图片。

图中下方的红色公式说明了同一个网络 $\epsilon_\theta(x_t,t)$ 在两个阶段的作用。以 $t=2$ 为例：

| 阶段 | 已知信息 | 如何使用网络输出？ |
| --- | --- | --- |
| Training | 原图 $x_0$ 和构造 $x_2$ 时使用的 $\epsilon$ | 比较 $\epsilon_\theta(x_2,2)$ 与 $\epsilon$，计算 MSE 并更新参数 |
| Sampling | 上一步生成的 $x_2$ 和时间步 $t=2$ | 将 $\epsilon_\theta(x_2,2)$ 代入 Reverse Mean 的公式，再采样 $x_1$ |

当 Reverse Variance 固定时，采样公式为

$$
x_{t-1}=
\underbrace{\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\epsilon_\theta(x_t,t)\right)}_{\text{Reverse Mean}}
+\sigma_t z,\qquad z\sim\mathcal N(0,I).
$$

其中 $\epsilon_\theta(x_t,t)$ 决定 Reverse Mean，$z$ 是这一步新采样的随机量。按照本讲的设定，最后一步 $\sigma_1=0$，直接返回 Reverse Mean。

> **课件勘误**　第二张图顶部橙色采样公式左侧的 $x_t$ 应为 $x_{t-1}$，与下方红色 Sampling 公式一致。

**为什么第二张图没有对应的绿色箭头？** 第一张图可以跨步，因为训练时已知 $x_0$。生成时，$x_0$ 正是要求解的结果。标准 DDPM 需要先从 $x_4$ 生成 $x_3$，才能将 $x_3$ 输入网络并继续生成 $x_2$。

还有一个问题。不同的 $x_0$ 与 $\epsilon$ 可能产生同一个 $x_t$，因此网络通常无法准确恢复每一次加入的 Noise。在 MSE 下，网络学到的 Conditional Mean 与数据分布有什么关系？[下一讲](score.md#dsm)将从 Score Matching 的角度推导这一关系。

---

## 补充推导：从 ELBO 到 Noise Prediction {#derivation}

### A. DDPM 如何使用 VAE 的 ELBO？

[上一讲](basics.md#elbo)中，VAE 引入 Latent Variable $z$，通过最大化 ELBO 学习生成模型。DDPM 将 $z$ 扩展为 $x_{1:T}$，并用固定的 Forward Process 代替需要训练的 Encoder。

| | VAE | DDPM |
| --- | --- | --- |
| Latent Variables | $z$ | $x_1,\ldots,x_T$ |
| Encoder | $q_\phi(z\mid x)$ | $q(x_{1:T}\mid x_0)$ |
| Decoder | $p_\theta(x\mid z)$ | $\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t)$ |

对给定的 $x_0$，使用 Jensen’s Inequality：

$$
\begin{aligned}
\log p_\theta(x_0)
&=\log\mathbb E_q\left[\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right]\\
&\ge\mathbb E_q\left[\log\frac{p_\theta(x_{0:T})}{q(x_{1:T}\mid x_0)}\right].
\end{aligned}
$$

这里的期望取自 $q(x_{1:T}\mid x_0)$。为了与 Reverse Process 逐项比较，利用 Markov Property 将 $q$ 按时间倒序分解：

$$
q(x_{1:T}\mid x_0)=q(x_T\mid x_0)
\prod_{t=2}^{T}q(x_{t-1}\mid x_t,x_0).
$$

代入上式，将 ELBO 取负并展开对数，得到

$$
-\mathrm{ELBO}(x_0)=L_T+\sum_{t=2}^T L_{t-1}+L_0.
$$

**Prior Matching** 衡量终点分布与 Prior 的差异。固定 Noise Schedule 和 Prior 后，该项与 $\theta$ 无关。

$$
L_T=D_{\rm KL}(q(x_T\mid x_0)\Vert p(x_T)).
$$

**Transition Matching** 比较每一步的 Posterior 和模型预测的 Reverse Transition。这是正文第 2 节使用的训练信号。

$$
L_{t-1}=\mathbb E_{q(x_t\mid x_0)}
\left[D_{\rm KL}\big(q(x_{t-1}\mid x_t,x_0)\Vert p_\theta(x_{t-1}\mid x_t)\big)\right].
$$

**Reconstruction** 衡量从 $x_1$ 恢复 $x_0$ 的效果。最后一步单独使用 Decoder NLL。

$$
L_0=-\mathbb E_{q(x_1\mid x_0)}\log p_\theta(x_0\mid x_1).
$$

### B. 如何计算 Gaussian Posterior？ {#posterior}

对 $t\ge2$，记 $y=x_{t-1}$，$A=\bar\alpha_{t-1}$。由 Bayes’ Rule，

$$
q(y\mid x_t,x_0)\propto q(x_t\mid y)q(y\mid x_0).
$$

将第 1 节的两个 Gaussian 代入，对两边取对数，把与 $y$ 无关的项记为 $C$：

$$
\log q(y\mid x_t,x_0)=C-\frac12\left(
\frac{\|x_t-\sqrt{\alpha_t}y\|^2}{\beta_t}
+\frac{\|y-\sqrt A x_0\|^2}{1-A}\right).
$$

展开平方项，与 $-\|y-\tilde\mu_t\|^2/(2\tilde\beta_t)$ 比较。由二次项系数得到

$$
\frac1{\tilde\beta_t}=\frac{\alpha_t}{\beta_t}+\frac1{1-A}
=\frac{1-\bar\alpha_t}{\beta_t(1-A)}.
$$

因此 Posterior Variance 为

$$
\boxed{\tilde\beta_t=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t.}
$$

由一次项系数得到

$$
\frac{\tilde\mu_t}{\tilde\beta_t}
=\frac{\sqrt{\alpha_t}}{\beta_t}x_t+
\frac{\sqrt A}{1-A}x_0.
$$

代入 $\tilde\beta_t$，得到 Posterior Mean：

$$
\boxed{\tilde\mu_t=
\frac{\sqrt{\bar\alpha_{t-1}}\beta_t}{1-\bar\alpha_t}x_0+
\frac{\sqrt{\alpha_t}(1-\bar\alpha_{t-1})}{1-\bar\alpha_t}x_t.}
$$

这里能够精确计算的是给定 $x_0$ 的 Posterior。生成时 $x_0$ 未知，真实的 Reverse Transition 需要对所有可能的 $x_0$ 求平均：

$$
q(x_{t-1}\mid x_t)=\int q(x_{t-1}\mid x_t,x_0)\,q(x_0\mid x_t)\,dx_0.
$$

这个分布未必是 Gaussian。因此，DDPM 对 Reverse Transition 使用 Gaussian 是一项建模假设。

### C. 为什么 Simple Objective 与 Negative ELBO 有区别？ {#weighting}

固定 $\sigma_t^2>0$。对给定的 $x_t,x_0$，两个 Gaussian 的 KL Divergence 中，只有 Mean 对应的项依赖 $\theta$：

$$
D_{\rm KL}(q\Vert p_\theta)
=\frac{1}{2\sigma_t^2}\|\tilde\mu_t-\mu_\theta\|^2+C_t.
$$

利用第 2.3 节的表达式，两个 Mean 相减后，$x_t$ 项抵消：

$$
\tilde\mu_t-\mu_\theta
=\frac{\beta_t}{\sqrt{\alpha_t(1-\bar\alpha_t)}}
\left(\epsilon_\theta(x_t,t)-\epsilon\right).
$$

因此，对于 $t\ge2$，将上式代入 Transition Matching 并取期望，得到

$$
L_{t-1}=
\underbrace{\frac{\beta_t^2}{2\sigma_t^2\alpha_t(1-\bar\alpha_t)}}_{w_t}
\mathbb E_\epsilon\|\epsilon-\epsilon_\theta(x_t,t)\|^2+C_t.
$$

到这里仍是等价变换。DDPM 的 Simple Objective 省略了 $w_t$，并对 $t=1$ 也采用 Noise Prediction。这样改变了不同时间步对总 Loss 的贡献。由于 $\tilde\beta_1=0$，不能直接将它代入上式。

## 实现参考：DDPM 如何训练和采样？

### U-Net 与 Prediction Targets

[Lecture 2 第 44–45 页](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=44) 使用 U-Net 实现 $\epsilon_\theta(x_t,t)$。输入是带噪图像和时间步，输出与图像具有相同的形状。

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

Downsampling 扩大 Receptive Field，Upsampling 恢复空间分辨率，Skip Connection 保留局部细节。Time Embedding 使同一个网络能够区分不同的 Noise Level。

[课件第 46–47 页](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=46) 进一步说明，同一个 Reverse Mean 可以采用不同的 Parameterization。

| Prediction Target | 网络输出 | 如何计算 Reverse Mean？ |
| --- | --- | --- |
| Mean Prediction | $\mu_\theta$ | 直接使用 |
| Data Prediction | $\hat x_0$ | 将 $\hat x_0$ 代入 [Posterior Mean](#posterior) |
| Noise Prediction | $\hat\epsilon$ | 将 $\hat\epsilon$ 代入第 2.3 节的公式 |

### PyTorch · Training

下面使用 Linear Schedule。数组从下标 1 开始存放 $\beta_t$，下标 0 对应 $\bar\alpha_0=1$。输入形状为 `[B, ...]`，时间索引形状为 `[B]`。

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

使用 `params = schedule(1000, x0.device)` 初始化。每个样本独立选择时间步，`abar[t]` 对应 $\bar\alpha_t$。最后一行计算第 2.4 节的 Simple Objective。

### PyTorch · Sampling

生成时复用同一组参数，先调用 `model.eval()`。以下实现采用 $\sigma_t^2=\tilde\beta_t$，并在 $t=1$ 时直接返回 Mean。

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

### Lecture 2 · Slides

| 课件页码 | 主题 |
| --- | --- |
| [3–13](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=3) · [14–19](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=14) | VAE、ELBO 与 Reparameterization Trick |
| [20–27](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=20) | 从单步生成到多步生成 |
| [28–32](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=28) | Forward Process、Reverse Process 与 Variational Bound |
| [33–38](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=33) | Closed-form Sampling 与 Gaussian Posterior |
| [39–43](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=39) | DDPM Training、Sampling 及其与 VAE 的关系 |
| [44–47](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=44) | U-Net 与 Parameterization |
| [48–49](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=48) | Score-Based Models |

交互实验和 PyTorch 代码为补充内容，用于验证公式与实现的对应关系。

---

[课程首页](../index.md) · 上一篇 [Generative Modeling](basics.md) · 下一篇 [Score Matching](score.md)
