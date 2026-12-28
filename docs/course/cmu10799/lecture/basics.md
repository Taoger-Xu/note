---
title: 01 · Generative Modeling
topics: [aigc]
comments: false
---

# 01 · Generative Modeling

[CMU 10-799 · Lecture 1 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

假设我们有一个包含 $N$ 张真实图片的 Dataset $\mathcal D=\{x_1,\ldots,x_N\}$。这些图片来自未知的 Data Distribution $p_{\text{data}}(x)$。

我们希望利用这批图片学习一个由 $\theta$ 决定的 Model Distribution $p_\theta(x)$，使它尽可能逼近 $p_{\text{data}}(x)$，并能从中生成新的图片。

$$
p_\theta(x)\approx p_{\text{data}}(x),
\qquad x_{\text{new}}\sim p_\theta.
$$

然而，我们只能看到采集到的图片，并不知道 $p_{\text{data}}(x)$ 的具体表达式。比如，即使有一万张卧室照片，我们也不知道每一张可能的照片在真实世界中有多常见。

**那么，如何利用手里的图片构造 Training Signal，让 $p_\theta$ 逐渐逼近 $p_{\text{data}}$？**

这是 Generative Modeling 的核心问题。Autoregressive、VAE、GAN、Diffusion 和 Flow Matching 给出了五种不同的解决方案。

## 五种 Generative Models 怎样获得 Training Signal？

[![Generative Models · Input、Architecture 与 Training Signal 对照](../assets/generative-models.png)](../assets/generative-models.svg)

点击图片查看 SVG。每行从左向右读，先看网络拿到了什么，再看用什么检验它的预测。例如，DDPM 给图片加入已知的 Noise，再让网络预测刚才加入了什么。我们可以直接核对答案，无须知道原图的 Probability Density。

| Generative Model | Learning Task | Training Signal | Example |
| --- | --- | --- | --- |
| Autoregressive | Next-token Prediction | Ground-truth Token | GPT |
| VAE | Encoding & Reconstruction | Reconstruction Loss + KL Regularization | VAE |
| GAN | Real vs. Fake Classification | Discriminator Feedback | StyleGAN |
| [Diffusion](diffusion.md) | Noise Prediction | Injected Noise | DDPM |
| [Flow Matching](flow.md) | Velocity Prediction | Target Velocity | Rectified Flow |

## Lecture 1 课件索引

本讲先讨论 Autoregressive Models、VAE 和 GAN。后两篇再看如何利用已知的 Noise 和 Interpolation Path 构造 Training Signal。

| Slides | 主题 | 核心问题 |
| --- | --- | --- |
| [2–5](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=2) | Probabilistic Modeling | 如何用 Likelihood 比较参数？ |
| [6–8](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=6) | Generative Modeling | Classification、Generation 和 Density Estimation 有何区别？ |
| [9–11](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=9) | Maximum Likelihood 与 Autoregression | 为什么 Next-token Prediction 可以用 Cross Entropy？ |
| [12–14](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=12) | Latent Variables 与 VAE | 怎样描述照片背后看不见的因素？ |
| [15–17](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=15) | KL Divergence 与 ELBO | 如何衡量 Posterior Approximation Error？ |
| [18–20](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=18) | ELBO 的两种推导 | ELBO 何时等于 Log-Likelihood？ |
| [21–23](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=21) | GAN 与下一讲 | 不计算 Likelihood，也能训练 Generator 吗？ |

## 1. Probabilistic Modeling

### 1.1 Joint、Marginal 与 Conditional Distribution

假设我们收集了一批卧室照片。用 $X$ 表示照片，$Y$ 表示卧室是否豪华。判断一张照片是否豪华，与给定“豪华”这个条件生成一张照片，分别需要学习什么分布？

| Distribution | 记号 | 回答的问题 |
| --- | --- | --- |
| Joint | $p(x,y)$ | 哪些照片和描述更常一起出现？ |
| Marginal | $p(x)=\sum_y p(x,y)$ | 不区分是否豪华时，哪些照片更常见？ |
| Conditional | $p(y\mid x)$ | 给定照片，它有多大可能属于豪华卧室？ |
| Conditional | $p(x\mid y)$ | 指定卧室的豪华程度，可能出现哪些照片？ |

由 $p(x,y)=p(y\mid x)p(x)=p(x\mid y)p(y)$ 可知，从 Joint Distribution 可以推得两个方向的 Conditional Distribution。只知道 Classifier 给出的 $p(y\mid x)$ 时，还缺少 $p(x)$。例如，两批照片可以采用同一套豪华程度判定规则，却分别以酒店套房和普通住宅为主。

### 1.2 Parameters 与 Likelihood

如果 $X$ 是房间面积，可以先尝试 Gaussian Distribution，用 Mean 和 Variance 描述它。若 $X$ 是整张照片，还要描述床、窗户和光照之间的关系。我们可以用 Neural Network 的参数 $\theta$ 表示这些依赖。

固定 $\theta$，$p_\theta(x)$ 描述哪些观测更常见。固定已看到的 $x$，把同一个式子看作 $\theta$ 的函数，就得到了 **Likelihood**。当 $X$ 连续时，$p_\theta(x)$ 表示 Probability Density，对它在某个区间上积分才能得到该区间的 Probability。

## 2. Generative Modeling

### 2.1 Generation 与 Density Estimation

- **Generation**：从 $p_\theta$ 抽取新的图片。输入可以只有随机 Noise，也可以附加文字描述。
- **Density Estimation**：给定一张图片，计算或估计 $p_\theta(x)$。

这两件事的难度可以相差很大。一个程序可能很容易生成图片，却很难算出某张指定图片的 Density。学习 $p_\theta(x)$ 时，Training Signal 可以来自图片本身，无须人为标注每张图片的类别。

### 2.2 Data、Empirical 与 Model Distribution

设 $X_1,\ldots,X_N$ 是来自 $p_{\mathrm{data}}$ 的 i.i.d. Samples，实际记录为 $x_1,\ldots,x_N$。训练时要区分三个对象。

| Distribution | 记号 | 如何获得新观测？ |
| --- | --- | --- |
| Data Distribution | $p_{\mathrm{data}}$ | 按原来的方式收集新数据 |
| Empirical Distribution | $\hat p_N$ | 从 Dataset 中等概率抽一条，抽完放回 |
| Model Distribution | $p_\theta$ | 运行模型的 Sampling 程序 |

Empirical Distribution 给每条记录分配 $1/N$ 的权重。用 $\delta_{x_i}$ 表示集中在 $x_i$ 上的 Point Mass，就有

$$
\hat p_N=\frac1N\sum_{i=1}^N\delta_{x_i},
\qquad
\mathbb E_{\hat p_N}[f(X)]=\frac1N\sum_{i=1}^N f(x_i).
$$

例如，100 条绕行记录中有 53 条向左。令 $f(x)=\mathbf 1\{x < 0\}$，左绕的 Empirical Frequency 就是 0.53。即使真实值恰好是 0.5，有限次观察也可能出现这样的偏差。

仅凭有限的记录通常无法唯一确定 $p_{\mathrm{data}}$。下面选一个已知的 Bimodal Distribution 做实验。训练时只给模型看记录，评估时再对照已知答案。

### 2.3 为什么只预测 Mean 不够？

为了直观看到两个峰，我们把图片换成一个数字。这个例子会贯穿后续讲义。

用 $X$ 表示推杆绕过障碍物时的横向位移。假设左右绕行各占一半，用 Gaussian Mixture 描述两种动作，两个 Gaussian 的 Mean 分别为 $-2$ 和 $2$，Standard Deviation 都是 $0.3$。

$$
p_{\rm data}(x)=\tfrac12\mathcal N(x;-2,0.3^2)
+\tfrac12\mathcal N(x;2,0.3^2).
$$

给定同一幅画面，假设模型只能输出一个数字 $u$。它的 Mean Squared Error（MSE）为

$$
\mathbb E[(X-u)^2]=\operatorname{Var}(X)+(u-\mathbb E[X])^2=4.09+u^2.
$$

MSE 最小时 $u=0$，那里却几乎没有人走。即使允许输出一个 Gaussian，按总体 Maximum Likelihood 拟合也会得到 Mean 为零、Variance 为 4.09 的宽峰。它给中间危险区域分配了过多的 Probability Mass。

## 3. Maximum Likelihood Estimation（MLE）

### 3.1 从 Likelihood 到 Negative Log-Likelihood（NLL）

在 i.i.d. 假设下，整个 Dataset 的 Likelihood 是每条记录对应的 Likelihood 之积。取对数保持最大值的位置，还能把连乘变成求和。

$$
\begin{aligned}
\hat\theta
&=\arg\max_\theta\prod_{i=1}^N p_\theta(x_i)\\
&=\arg\max_\theta\sum_{i=1}^N\log p_\theta(x_i)\\
&=\arg\min_\theta\left[-\frac1N\sum_{i=1}^N\log p_\theta(x_i)\right].
\end{aligned}
$$

若 100 条记录中有 53 条左绕，用 $r$ 表示左绕的 Probability，则 Likelihood 为 $r^{53}(1-r)^{47}$。Log-Likelihood 对 $r$ 的导数为 $53/r-47/(1-r)$，令其为零得到 $\hat r=0.53$。这个估计仍可能偏离真实值。

### 3.2 MLE 与 KL Divergence

用训练数据计算的平均 NLL 估计下面的总体目标。当各项有限时，加减同一项即可分解为

$$
\begin{aligned}
-\mathbb E_{p_{\mathrm{data}}}\log p_\theta(X)
&=-\mathbb E_{p_{\mathrm{data}}}\log p_{\mathrm{data}}(X)
+\mathbb E_{p_{\mathrm{data}}}\log\frac{p_{\mathrm{data}}(X)}{p_\theta(X)}\\
&=H(p_{\mathrm{data}})+D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta).
\end{aligned}
$$

第一项是 Data Entropy，与 $\theta$ 无关。最小化总体 NLL 相当于最小化从 $p_{\mathrm{data}}$ 到 $p_\theta$ 的 KL Divergence。实际训练只需计算 $\log p_\theta(x_i)$，无须先求出 Data Entropy。

模型的表达能力同样重要。上例中的单个 Gaussian 即使找到了最优参数，也无法长出第二个峰。

## 4. Autoregressive Modeling：把一个难题拆成许多预测

### 4.1 Chain Rule

将一条记录写成 $x=(x_1,\ldots,x_T)$。这里的下标表示同一条记录内部的位置。由 Chain Rule 可得

$$
p_\theta(x)=\prod_{k=1}^{T} p_\theta(x_k\mid x_{ < k}).
$$

这个分解允许后面的词依赖前面所有内容。假设一段指令由三个 Token 构成，模型给出了以下预测。

| Prefix | Target Token | Predicted Probability |
| --- | --- | --- |
| BOS | 向 | 0.8 |
| 向 | 左 | 0.5 |
| 向左 | 走 | 0.9 |

对于固定长度的这段指令，三项相乘得到 $0.8\times0.5\times0.9=0.36$，对应的 NLL 为 $-\log 0.36\approx1.02$。若还要学习何时停止，需要计入 EOS。

### 4.2 为什么用 Cross Entropy 训练 Language Models？

令 $y_{k,v}$ 表示位置 $k$ 的真实 Token 是否为 $v$。One-hot Label 只有一项为 1，因此

$$
-\sum_{v\in\mathcal V} y_{k,v}\log p_\theta(v\mid x_{ < k})
=-\log p_\theta(x_k\mid x_{ < k}).
$$

把每个位置的 Cross Entropy 加起来，恰好是整段话的 NLL。训练时真实 Prefix 已知，Transformer 可以用 Causal Mask 并行计算各位置的 Loss。生成时未来的 Prefix 还不存在，通常要逐个生成 Token。

## 5. Latent Variables：能不能先决定绕哪边？

### 5.1 手写一个 Sampler

抛硬币得到等可能的方向 $C\in\{-1,+1\}$，再独立抽取 $Z\sim\mathcal N(0,1)$。

$$
X=2C+0.3Z.
$$

$C$ 决定绕哪边，$Z$ 决定在这一侧偏多远。这里我们亲手写出了生成机制。换成图像，哪些变量决定物体类别、姿态和光照往往未知，我们只能拿到最终样本。

| 观察生成结果 | 为什么要检查？ |
| --- | --- |
| Mean 约为 0 | 只能说明整体平衡，恒定输出 0 也能通过 |
| 左右各约一半 | 检查是否只学会了一侧 |
| 两峰分别靠近 $\pm2$，各自的 Standard Deviation 约为 0.3 | 检查是否把每一侧都压缩成固定动作 |

当 Latent Variable 只有左右两种取值时，直接求和就能算出 $p(x)$。面对图片，若用连续的 $z$ 表示隐藏因素，就需要对所有可能的解释积分：

$$
p_\theta(x,z)=p(z)p_\theta(x\mid z),\qquad
p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz.
$$

生成一张图只需抽一次 $z$，再从 Decoder 给出的 $p_\theta(x\mid z)$ 中抽取图片。计算指定图片的 Likelihood 却要综合所有可能生成它的 $z$。当 Decoder 是复杂的非线性函数时，这个积分通常很难精确计算。

### 5.2 VAE 的 Encoder 在近似什么？

根据 Bayes’ Rule，看到图片后，$z$ 的 Posterior 为

$$
p_\theta(z\mid x)=\frac{p(z)p_\theta(x\mid z)}{p_\theta(x)}.
$$

分母恰好是难算的积分。Variational Autoencoder（VAE）引入 Encoder $q_\phi(z\mid x)$ 近似这个 Posterior。

```mermaid
flowchart LR
    A[Training Sample x] --> B[Encoder]
    B --> C[Sample z from Approximate Posterior]
    C --> D[Decoder]
    D --> E[Reconstruction Likelihood]
    F[Sample z from Prior] --> D
    D --> G[New Sample]
    style B fill:#285477,color:#fff
    style D fill:#246347,color:#fff
    style F fill:#875622,color:#fff
```

| 符号 | 含义 | 使用场景 |
| --- | --- | --- |
| $p(z)$ | Prior | 常取 Standard Gaussian，生成新图片时提供起点 |
| $p_\theta(x\mid z)$ | Decoder | 给定 $z$，生成图片或评估 Reconstruction |
| $p_\theta(z\mid x)$ | True Posterior | 看到图片后，哪些 $z$ 更可能生成它？ |
| $q_\phi(z\mid x)$ | Approximate Posterior | Encoder 根据图片给出候选 $z$ 的权重 |

## 6. KL Divergence

对两个 Discrete Distributions $P,Q$，定义

$$
D_{\mathrm{KL}}(P\Vert Q)=\sum_z P(z)\log\frac{P(z)}{Q(z)}.
$$

按 $P$ 抽取数据，如果改用 $Q$ 解释，平均 NLL 会增加多少？答案就是上式。连续情形把求和换成积分。KL Divergence 非负，$P$ 和 $Q$ 几乎处处相等时为零，交换顺序通常会改变结果。

例如 $P=(0.8,0.2)$、$Q=(0.5,0.5)$。使用自然对数，$D_{\mathrm{KL}}(P\Vert Q)\approx0.193$，反过来则约为 $0.223$。方向不同，决定了哪些事件的误差权重更高。

第 3 节在 Data Space 中比较 $p_{\mathrm{data}}$ 和 $p_\theta$。接下来要在 Latent Space 中区分两个 KL 项。一个比较 Approximate Posterior 与 True Posterior，另一个比较 Approximate Posterior 与 Prior。

## 7. 为什么优化 ELBO？ {#elbo}

### 7.1 从 Posterior Approximation Error 出发

固定 $x$，简记 $q=q_\phi(z\mid x)$。展开 Approximate Posterior 到 True Posterior 的 KL Divergence，代入 Bayes’ Rule：

$$
\begin{aligned}
D_{\mathrm{KL}}(q\Vert p_\theta(z\mid x))
&=\mathbb E_q\left[\log q_\phi(z\mid x)-\log p_\theta(z\mid x)\right]\\
&=\log p_\theta(x)-\mathbb E_q\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}.
\end{aligned}
$$

将最后的 Expectation记为 Evidence Lower Bound（ELBO），得到

$$
\boxed{\log p_\theta(x)=\mathrm{ELBO}(x)
+D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_\theta(z\mid x)).}
$$

KL Divergence 非负，所以 ELBO 不会超过 Log-Likelihood。固定生成过程时，Encoder 越接近 True Posterior，ELBO 就越紧。

### 7.2 从 Jensen’s Inequality 出发

假设 $q$ 覆盖了 $p_\theta(x,z)$ 非零的区域。在积分中乘除 $q$，再对 Log 函数应用 Jensen’s Inequality：

$$
\begin{aligned}
\log p_\theta(x)
&=\log\int q_\phi(z\mid x)\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\,dz\\
&=\log\mathbb E_q\left[\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right]\\
&\ge\mathbb E_q\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
=\mathrm{ELBO}(x).
\end{aligned}
$$

第一种推导告诉我们 ELBO 与 Log-Likelihood 相差多少。第二种推导说明怎样把难算的积分换成可以用 Monte Carlo Sampling 估计的 Expectation。

### 7.3 训练中真正计算哪两项？

将 $p_\theta(x,z)=p(z)p_\theta(x\mid z)$ 代入 ELBO，整理得到

$$
\boxed{
\mathrm{ELBO}(x)=
\underbrace{\mathbb E_q\log p_\theta(x\mid z)}_{\text{Reconstruction}}
-\underbrace{D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))}_{\text{KL Regularization}}.
}
$$

Reconstruction Term 鼓励 Encoder 保留足够的信息，让 Decoder 能解释输入。KL Regularization 限制 Approximate Posterior 偏离 Prior 的程度。第 7.1 节中的 KL 则衡量它与 True Posterior 的差距。训练时只需计算前者。

### 7.4 交互实验：ELBO Gap 有多大？

设 Latent Variable $z$ 是左绕或右绕，Prior 为左右各半。观测 $x$ 表示传感器报告「向左」。若实际左绕，传感器有 80% 的机会报告向左。若实际右绕，仍有 20% 的机会误报向左。

$$
p_\theta(x)=0.5\times0.8+0.5\times0.2=0.5,\qquad
p_\theta(z=\text{左}\mid x)=\frac{0.5\times0.8}{0.5}=0.8.
$$

<iframe src="../../assets/elbo.html" title="ELBO Gap 与 Posterior KL" loading="lazy" style="width:100%;height:295px;border:0;border-radius:12px"></iframe>

图中使用 Negative ELBO，数值越小越好。先把左绕的权重设为 0.5，此时 Approximate Posterior 与 Prior 完全一致，KL Regularization 为零，但 ELBO Gap 仍约为 0.223。再点「Match Posterior」，差距降到零，KL Regularization 反而约为 0.193。

## 8. Generative Adversarial Network（GAN）

假设 Generator $G_\theta$ 能把 Standard Gaussian 中的 $z$ 变成图片，却无法方便地计算 $p_\theta(x)$。我们可以训练一个 Discriminator $D_\psi(x)$，让它判断图片来自真实数据还是 Generator。

| 更新谁 | 固定谁 | Training Signal |
| --- | --- | --- |
| Discriminator $D_\psi$ | Generator | 提高真实图片的评分，降低生成图片的评分 |
| Generator $G_\theta$ | Discriminator | 利用 Discriminator 的 Gradient 提高生成图片的评分 |

经典 GAN 的 Minimax Objective 为

$$
\min_\theta\max_\psi
\left[
\mathbb E_{X\sim p_{\mathrm{data}}}\log D_\psi(X)
+\mathbb E_{Z\sim p(z)}\log(1-D_\psi(G_\theta(Z)))
\right].
$$

回到左右绕行的例子。假如 Generator 只输出右峰，单看每条动作都可能合理，但左峰完全缺失。检查两侧占比可以发现这种 Mode Collapse。Discriminator 的评分表示来源判断，不能当作 $p_\theta(x)$。

## 9. 这节课与 Diffusion 有什么关系？

| 路线 | Training Signal | 生成时怎么做？ |
| --- | --- | --- |
| Autoregressive | Token-level NLL | 根据 Prefix 逐个生成 Token |
| VAE | ELBO | 从 Prior 抽取 $z$，再用 Decoder 生成图片 |
| GAN | Discriminator Feedback | 将 Noise 输入 Generator |

下一讲会把 Chain Rule 和 Latent Variables 结合起来。设 $x_0$ 是真实数据，$x_1,\ldots,x_T$ 是逐步加入 Noise 后的中间状态。把它们当作一串 Latent Variables，反向生成过程就可以写成

$$
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t).
$$

这里使用 First-order Markov Assumption。训练时可以提前规定 Forward Process，得到每个时刻的中间状态。接下来的问题是，**既然每一步的 Noise 都由我们自己产生，能否直接用它当作 Target？**

---

[课程首页](../index.md) · 下一篇 [Diffusion & Score](diffusion.md)
