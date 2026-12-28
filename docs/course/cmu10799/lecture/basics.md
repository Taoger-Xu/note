---
title: 01 · Generative Modeling
topics: [aigc]
comments: false
---

# 01 · Generative Modeling

[CMU 10-799 · Lecture 1 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

## 1. What Is Generative Modeling?

### 1.1 From Dataset to Distribution

假设我们有一个包含 $N$ 张真实图片的 Dataset $\mathcal D=\{x_1,\ldots,x_N\}$。这些图片来自未知的 Data Distribution $p_{\text{data}}(x)$。

我们希望利用这批图片学习一个由 $\theta$ 决定的 Model Distribution $p_\theta(x)$，使它尽可能逼近 $p_{\text{data}}(x)$，并能从中生成新的图片。

$$
p_\theta(x)\approx p_{\text{data}}(x),
\qquad x_{\text{new}}\sim p_\theta.
$$

然而，我们只能看到采集到的图片，并不知道 $p_{\text{data}}(x)$ 的具体表达式。比如，即使有一万张卧室照片，我们也不知道每一张可能的照片在真实世界中有多常见。

**那么，如何利用手里的图片构造 Training Signal，让 $p_\theta$ 逐渐逼近 $p_{\text{data}}$？**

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

从 $\hat p_N$ 抽一张图片很容易，但无论抽多少次，只会抽到已有的图片。学习 $p_\theta$ 的目的，是让模型也能给未见过的合理图片分配足够的概率。

### 1.2 Discriminative vs. Generative Modeling

假设我们收集了一批卧室照片。用 $X$ 表示照片，$Y$ 表示卧室是否豪华。判断一张照片是否豪华，与给定“豪华”这个条件生成一张照片，分别需要学习什么分布？

| Distribution | 记号 | 回答的问题 |
| --- | --- | --- |
| Joint | $p(x,y)$ | 哪些照片和描述更常一起出现？ |
| Marginal | $p(x)=\sum_y p(x,y)$ | 不区分是否豪华时，哪些照片更常见？ |
| Conditional | $p(y\mid x)$ | 给定照片，它有多大可能属于豪华卧室？ |
| Conditional | $p(x\mid y)$ | 指定卧室的豪华程度，可能出现哪些照片？ |

由 $p(x,y)=p(y\mid x)p(x)=p(x\mid y)p(y)$ 可知，从 Joint Distribution 可以推得两个方向的 Conditional Distribution。只知道 Classifier 给出的 $p(y\mid x)$ 时，还缺少 $p(x)$。例如，两批照片可以采用同一套豪华程度判定规则，却分别以酒店套房和普通住宅为主。

**Discriminative Modeling** 关心给定 $x$ 后如何判断 $y$。**Generative Modeling** 关心如何描述 $x$ 本身，或者如何在给定 $y$ 时生成 $x$。后者有两种常见任务：

- **Generation**：从 $p_\theta$ 抽取新的图片。输入可以只有随机 Noise，也可以附加文字描述。
- **Density Estimation**：给定一张图片，计算或估计 $p_\theta(x)$。

这两件事的难度可以相差很大。一个程序可能很容易生成图片，却很难算出某张指定图片的 Density。学习 $p_\theta(x)$ 时，Training Signal 可以来自图片本身，无须人为标注每张图片的类别。

### 1.3 Overview of Generative Models

[![Generative Models · Input、Architecture 与 Training Signal 对照](../assets/generative-models.png)](../assets/generative-models.svg)

点击图片查看 SVG。每行从左向右读，先看网络拿到了什么，再看用什么检验它的预测。例如，DDPM 给图片加入已知的 Noise，再让网络预测刚才加入了什么。我们可以直接核对答案，无须知道原图的 Probability Density。

| Generative Model | Learning Task | Training Signal | Example |
| --- | --- | --- | --- |
| Autoregressive | Next-token Prediction | Ground-truth Token | GPT |
| VAE | Encoding & Reconstruction | Reconstruction Loss + KL Regularization | VAE |
| GAN | Real vs. Fake Classification | Discriminator Feedback | StyleGAN |
| [Diffusion](diffusion.md) | Noise Prediction | Injected Noise | DDPM |
| [Flow Matching](flow.md) | Velocity Prediction | Target Velocity | Rectified Flow |

本讲选择前三种方法展开。我们先从一个可以计算的目标入手：**如果 $p_\theta$ 和 $p_{\mathrm{data}}$ 不一致，怎样衡量差距？**

## 2. How to Learn a Distribution?

### 2.1 KL Divergence

给定 $P,Q$ 两个离散的 Probability Distributions，定义

$$
D_{\mathrm{KL}}(P\Vert Q)=\sum_z P(z)\log\frac{P(z)}{Q(z)}.
$$

假设真实情况服从 $P$，但我们用 $Q$ 给观测打分。与使用 $P$ 相比，平均多付出的 Negative Log-Likelihood（NLL）就是 $D_{\mathrm{KL}}(P\Vert Q)$。连续情形把求和换成积分。KL Divergence 非负，只有当两个分布几乎处处相同时才为零。

例如 $P=(0.8,0.2)$、$Q=(0.5,0.5)$。使用自然对数，$D_{\mathrm{KL}}(P\Vert Q)\approx0.193$，反过来则约为 $0.223$。方向不同，决定了哪些事件的误差权重更高。

令 $P=p_{\mathrm{data}}$、$Q=p_\theta$。若真实数据中有一半来自左侧，模型却把左侧的概率压到接近零，那些真实的左绕记录会贡献很大的惩罚。可是我们并不知道 $p_{\mathrm{data}}$ 的表达式，该怎样优化这个目标？

### 2.2 Maximum Likelihood Estimation

在各项有限时，把 KL Divergence 展开：

$$
\begin{aligned}
D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)
&=\mathbb E_{p_{\mathrm{data}}}\log p_{\mathrm{data}}(X)\\
&\quad-\mathbb E_{p_{\mathrm{data}}}\log p_\theta(X).
\end{aligned}
$$

第一项未知，但它与 $\theta$ 无关。于是，最小化这个 KL 等价于最大化第二行中被减去的 Expected Log-Likelihood。用手头的 $N$ 条记录近似这个期望，就得到了 Maximum Likelihood Estimation（MLE）。

固定 $\theta$，$p_\theta(x)$ 描述哪些观测更常见。固定已看到的 $x$，把同一个式子看作 $\theta$ 的函数，就得到了 **Likelihood**。当 $X$ 连续时，$p_\theta(x)$ 表示 Probability Density，对它在某个区间上积分才能得到该区间的 Probability。

在 i.i.d. 假设下，整个 Dataset 的 Likelihood 是每条记录对应的 Likelihood 之积。取对数保持最大值的位置，还能把连乘变成求和。

$$
\begin{aligned}
\hat\theta
&=\arg\max_\theta\prod_{i=1}^N p_\theta(x_i)\\
&=\arg\max_\theta\sum_{i=1}^N\log p_\theta(x_i)\\
&=\arg\min_\theta\left[-\frac1N\sum_{i=1}^N\log p_\theta(x_i)\right].
\end{aligned}
$$

例如，抛一枚硬币 100 次，其中 53 次正面朝上。设正面概率为 $r$，则这串结果的 Likelihood 为 $r^{53}(1-r)^{47}$。Log-Likelihood 对 $r$ 的导数为 $53/r-47/(1-r)$，令其为零得到 $\hat r=0.53$。这个估计会随数据变化，真实概率仍然未知。

### 2.3 Negative Log-Likelihood

上式最后一行就是训练中常用的平均 NLL。我们只需在每条已知记录上算出 $\log p_\theta(x_i)$，无须先恢复整个 $p_{\mathrm{data}}$。但即使把 NLL 降到模型允许的最低值，模型是否就一定学到了正确的形状？

### 2.4 Gaussian Fit：一个峰能拟合两条路线吗？ {#gaussian-fit}

后续几篇笔记会沿用同一个例子。令 $X$ 表示机器人避开障碍物时的横向位移。左绕和右绕各占一半，两个方向都允许少量变化。为便于检验答案，这里设定已知的 Bimodal Distribution：

$$
p_{\rm data}(x)=\tfrac12\mathcal N(x;-2,0.3^2)
+\tfrac12\mathcal N(x;2,0.3^2).
$$

给定同一幅画面，假设模型只能输出一个数字 $u$。它的 Mean Squared Error（MSE）为

$$
\mathbb E[(X-u)^2]=\operatorname{Var}(X)+(u-\mathbb E[X])^2=4.09+u^2.
$$

所以只预测一个数时，MSE 最小的答案是 0，恰好指向障碍物。现在允许模型输出整个 Gaussian $\mathcal N(\mu,\sigma^2)$。代入上面的二阶矩，得到

$$
\mathbb E[-\log p_\theta(X)]
=\tfrac12\log(2\pi\sigma^2)+\frac{4.09+\mu^2}{2\sigma^2}.
$$

<iframe src="../../assets/distribution.html" title="Gaussian Fit · 调整 Mean 和 Standard Deviation，比较 Expected NLL" loading="lazy" style="width:100%;height:386px;border:0;border-radius:12px"></iframe>

先把 $\mu$ 移到某一个峰上，再减小 $\sigma$。这一侧拟合得更紧，另一侧的 NLL 却会急剧上升。点击 **Fit Gaussian**，查看总体最优解 $\mu=0,\ \sigma=\sqrt{4.09}\approx2.022$。图中按上式直接计算 Expected NLL，按钮使用解析解，未运行迭代训练。

最优的单个 Gaussian 仍然给两峰之间分配了过多概率。要表达复杂数据，需要更灵活的 $p_\theta$。对于包含大量像素或 Token 的观测，**怎样既允许各部分相互依赖，又能算出整条记录的 Likelihood？**

## 3. Autoregressive Models

### 3.1 Chain Rule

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

### 3.2 From MLE to Cross Entropy

令 $y_{k,v}$ 表示位置 $k$ 的真实 Token 是否为 $v$。One-hot Label 只有一项为 1，因此

$$
-\sum_{v\in\mathcal V} y_{k,v}\log p_\theta(v\mid x_{ < k})
=-\log p_\theta(x_k\mid x_{ < k}).
$$

把每个位置的 Cross Entropy 加起来，恰好是整段话的 NLL。训练文本中已经写出了每个位置的正确答案，无需另外标注。

### 3.3 Training and Inference

| 阶段 | 输入从哪里来？ | 预测「向左走」时发生什么？ |
| --- | --- | --- |
| Training · Teacher Forcing | 从记录中读取真实 Prefix | 输入 BOS、向、左，用 Causal Mask 并行计算三个位置的 Loss |
| Inference · Autoregressive Sampling | 把刚生成的 Token 加入 Prefix | 先生成「向」，再选择「左」或「右」，最后生成「走」 |

### 3.4 Limitations

Chain Rule 可以按不同顺序分解同一个 Joint Distribution。实现时需要选定顺序，标准的逐项生成还要等待前面的位置完成。把大图按像素展开，串行步骤会很长。

回到左右绕行。决定向左还是向右，已经能解释整条路径的许多细节。**能否先抽取决定全局结构的变量，再让网络一次生成所有细节？**

## 4. Latent Variable Models & VAE

### 4.1 Latent Variables

抛硬币得到等可能的方向 $C\in\{-1,+1\}$，再独立抽取 $Z\sim\mathcal N(0,1)$。

$$
X=2C+0.3Z.
$$

$C$ 决定绕哪边，$Z$ 决定在这一侧偏多远。这里我们亲手写出了生成机制。换成图像，哪些变量决定物体类别、姿态和光照往往未知，我们只能拿到最终样本。

对这个例子，给定 $C$ 后，$X$ 就是一个容易处理的 Gaussian。把 $C$ 的两个取值按概率加权求和，又恢复了第 2 节的双峰。复杂的边缘形状可以来自几个简单的 Conditional Distributions。

### 4.2 Intractable Marginalization

把决定图片内容的隐藏因素记为连续的 $z$。生成过程先从 Prior $p(z)$ 采样，再由 Decoder 给出 $p_\theta(x\mid z)$。

$$
p_\theta(x,z)=p(z)p_\theta(x\mid z),\qquad
p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz.
$$

生成一张图只需抽一次 $z$，再从 Decoder 给出的 $p_\theta(x\mid z)$ 中抽取图片。计算指定图片的 Likelihood 却要综合所有可能生成它的 $z$。当 Decoder 是复杂的非线性函数时，这个积分通常很难精确计算。

### 4.3 Variational Inference

根据 Bayes’ Rule，看到图片后，$z$ 的 Posterior 为

$$
p_\theta(z\mid x)=\frac{p(z)p_\theta(x\mid z)}{p_\theta(x)}.
$$

分母恰好是难算的积分。Variational Autoencoder（VAE）引入 Encoder $q_\phi(z\mid x)$ 近似这个 Posterior。

| 符号 | 含义 | 使用场景 |
| --- | --- | --- |
| $p(z)$ | Prior | 常取 Standard Gaussian，生成新图片时提供起点 |
| $p_\theta(x\mid z)$ | Decoder | 给定 $z$，生成图片或评估 Reconstruction |
| $p_\theta(z\mid x)$ | True Posterior | 看到图片后，哪些 $z$ 更可能生成它？ |
| $q_\phi(z\mid x)$ | Approximate Posterior | Encoder 根据图片给出候选 $z$ 的权重 |

### 4.4 Evidence Lower Bound（ELBO） {#elbo}

#### 从 Posterior Approximation Error 出发

固定 $x$，简记 $q=q_\phi(z\mid x)$。展开 Approximate Posterior 到 True Posterior 的 KL Divergence，代入 Bayes’ Rule：

$$
\begin{aligned}
D_{\mathrm{KL}}(q\Vert p_\theta(z\mid x))
&=\mathbb E_q\left[\log q_\phi(z\mid x)-\log p_\theta(z\mid x)\right]\\
&=\log p_\theta(x)-\mathbb E_q\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}.
\end{aligned}
$$

将最后的 Expectation 记为 Evidence Lower Bound（ELBO），得到

$$
\boxed{\log p_\theta(x)=\mathrm{ELBO}(x)
+D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_\theta(z\mid x)).}
$$

KL Divergence 非负，所以 ELBO 不会超过 Log-Likelihood。固定生成过程时，Encoder 越接近 True Posterior，ELBO 就越紧。

#### 从 Jensen’s Inequality 出发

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

#### 训练时计算哪两项？

将 $p_\theta(x,z)=p(z)p_\theta(x\mid z)$ 代入 ELBO，整理得到

$$
\boxed{
\mathrm{ELBO}(x)=
\underbrace{\mathbb E_q\log p_\theta(x\mid z)}_{\text{Reconstruction}}
-\underbrace{D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))}_{\text{KL Regularization}}.
}
$$

Reconstruction Term 鼓励 Encoder 保留足够的信息，让 Decoder 能解释输入。KL Regularization 限制 Approximate Posterior 偏离 Prior 的程度。第 7.1 节中的 KL 则衡量它与 True Posterior 的差距。训练时只需计算前者。

#### 交互实验：ELBO Gap 有多大？

设 Latent Variable $z$ 是左绕或右绕，Prior 为左右各半。观测 $x$ 表示传感器报告「向左」。若实际左绕，传感器有 80% 的机会报告向左。若实际右绕，仍有 20% 的机会误报向左。

$$
p_\theta(x)=0.5\times0.8+0.5\times0.2=0.5,\qquad
p_\theta(z=\text{左}\mid x)=\frac{0.5\times0.8}{0.5}=0.8.
$$

<iframe src="../../assets/elbo.html" title="ELBO Gap 与 Posterior KL" loading="lazy" style="width:100%;height:295px;border:0;border-radius:12px"></iframe>

图中使用 Negative ELBO，数值越小越好。先把左绕的权重设为 0.5，此时 Approximate Posterior 与 Prior 完全一致，KL Regularization 为零，但 ELBO Gap 仍约为 0.223。再点「Match Posterior」，差距降到零，KL Regularization 反而约为 0.193。

### 4.5 VAE Architecture

在常见的 Gaussian VAE 中，Encoder 为每个输入输出 $\mu_\phi(x)$ 和 $\log\sigma_\phi^2(x)$。Decoder 根据采样得到的 $z$ 给出 Reconstruction Distribution。

```mermaid
flowchart LR
    A[Input x] --> B[Encoder]
    B --> C[Mean]
    B --> D[Log Variance]
    C --> E[Reparameterization]
    D --> E
    F[Gaussian Noise] --> E
    E --> G[Latent z]
    P[Prior Sampling] --> G
    G --> H[Decoder]
    H --> I[Reconstruction or New Sample]
    style B fill:#285477,color:#fff
    style E fill:#875622,color:#fff
    style H fill:#246347,color:#fff
```

训练时走 Encoder 分支。生成新图片时直接从 Prior 抽取 $z$，不需要输入原图。

### 4.6 Reparameterization Trick

下面是对课件中 VAE 训练细节的补充。若直接把随机抽样当作一个不可微的黑盒，Reconstruction Loss 的 Gradient 就无法通过抽样操作传回 Encoder。对于对角 Gaussian，可以把随机性移到与 $\phi$ 无关的 $\epsilon$ 上：

$$
\epsilon\sim\mathcal N(0,I),\qquad
z=\mu_\phi(x)+\sigma_\phi(x)\odot\epsilon.
$$

固定本次抽到的 $\epsilon$，就有 $\partial z_j/\partial\mu_j=1$、$\partial z_j/\partial\sigma_j=\epsilon_j$。Backpropagation 可以沿这两条路径更新 Encoder。

```python
import torch

def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps
```

这里乘以 0.5 是因为网络输出 Log Variance，而乘在 $\epsilon$ 前的系数是 Standard Deviation。

### 4.7 Limitations

- **Variational Gap**：若 $q_\phi$ 无法表达真实的 Posterior，ELBO 与 Log-Likelihood 之间仍有差距。
- **Reconstruction Blur**：若同一个 $z$ 对应多种合理细节，使用固定方差的 Gaussian Decoder 并显示其 Mean 时，细节可能被平均掉。
- **Posterior Collapse**：强大的 Decoder 可能忽略 $z$。若不同输入的 $q_\phi(z\mid x)$ 都接近 Prior，就要检查改变 $z$ 是否还影响输出。

假如我们能生成图片，却很难计算它的 Likelihood，**能否让另一个网络直接比较生成图片和真实图片？**

## 5. Generative Adversarial Networks

### 5.1 Implicit Generative Modeling

从 $Z\sim\mathcal N(0,I)$ 出发，令 $\tilde X=G_\theta(Z)$。每次换一个 $Z$ 就能获得新样本。这个过程定义了 Model Distribution，即使我们没有直接计算 $p_\theta(x)$ 的公式。

### 5.2 Generator & Discriminator

```mermaid
flowchart LR
    A[Real Data] --> D[Discriminator]
    B[Noise z] --> G[Generator]
    G --> C[Generated Data]
    C --> D
    D --> E[Real or Fake]
    D -. Gradient .-> G
    style G fill:#285477,color:#fff
    style D fill:#246347,color:#fff
```

实线是数据流，虚线表示更新 Generator 时传回的 Gradient。

| 更新谁 | 固定谁 | Training Signal |
| --- | --- | --- |
| Discriminator $D_\psi$ | Generator | 提高真实图片的评分，降低生成图片的评分 |
| Generator $G_\theta$ | Discriminator | 利用 Discriminator 的 Gradient 提高生成图片的评分 |

### 5.3 Adversarial Objective

经典 GAN 的 Minimax Objective 为

$$
\min_\theta\max_\psi
\left[
\mathbb E_{X\sim p_{\mathrm{data}}}\log D_\psi(X)
+\mathbb E_{Z\sim p(z)}\log(1-D_\psi(G_\theta(Z)))
\right].
$$

第一项只涉及真实数据，训练 $D_\psi$ 给它们更高评分。第二项涉及生成数据，$D_\psi$ 倾向于给它们低分，$G_\theta$ 则试图提高这些分数。两边交替更新，每一方的训练目标都会受到另一方变化的影响。

### 5.4 Training Instability 与 Mode Collapse

若 Discriminator 很早就能轻易区分真伪，原始 Minimax Objective 给 Generator 的 Gradient 可能很弱。另一个风险是 Generator 找到少数能获得高分的输出后，反复生成相似结果。

<iframe src="../../assets/distribution.html#collapse" title="Mode Collapse · 调节 Generator 分配给左峰的概率" loading="lazy" style="width:100%;height:348px;border:0;border-radius:12px"></iframe>

点击 **Collapse**，把左峰权重从 0.5 降到 0。右峰的位置和宽度没有变，单看一条右绕动作依然合理，但左绕动作消失了。图中手动改变 Gaussian Mixture 的权重，用来说明 Mode Collapse 的结果，并未模拟 GAN 的训练过程。

对照第 2 节，单个 Gaussian 会在两条路线中间生成不合理的动作，发生 Mode Collapse 的 Generator 则可能只生成一条合理路线。只看几张漂亮的图片，很难发现第二类问题。

## 6. Why Diffusion Models?

| | Autoregressive | VAE | GAN |
| --- | --- | --- | --- |
| Training Objective | Exact NLL | Negative ELBO | Adversarial Loss |
| Density Evaluation | 可直接计算各项时精确 | 通常使用下界或估计 | 通常无法直接求值 |
| Sampling | Sequential | Prior + Decoder | Generator |
| 典型难点 | Sequential Sampling | Variational Gap | Training Instability、Mode Collapse |

Diffusion 选择另一种分解方式。Autoregressive 按位置拆开一张图，Diffusion 则在不同 Noise Level 上反复更新整张图。它保留了逐步生成的代价，换来每一步都能从真实图片构造的局部学习任务。

下一讲会把 Chain Rule 和 Latent Variables 结合起来。设 $x_0$ 是真实数据，$x_1,\ldots,x_T$ 是逐步加入 Noise 后的中间状态。把它们当作一串 Latent Variables，反向生成过程就可以写成

$$
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t).
$$

例如，给原图加入少量已知的 Gaussian Noise，可以得到一对干净图片与带噪图片。继续加噪，直到终点接近 Standard Gaussian。生成时从这个简单分布出发，沿反方向逐步恢复结构。

**既然每一步的 Noise 都由我们自己产生，能否直接把它当作 Target？** 这就是[下一讲](diffusion.md)要推导的问题。

## 7. Summary

| Problem | Solution | Mathematical Foundation |
| --- | --- | --- |
| 只有有限观测，如何近似总体平均？ | Empirical Distribution | Law of Large Numbers |
| 如何衡量两个分布的差异？ | KL Divergence | Information Theory |
| 如何从记录构造 Loss？ | MLE / NLL | Statistical Estimation |
| 如何计算长序列的 Likelihood？ | Autoregressive Models | Chain Rule |
| 怎样处理难以积分的 Latent Variables？ | VAE | Variational Inference |
| 怎样直接从两组样本获得反馈？ | GAN | Adversarial Learning |
| 怎样把生成拆成多次局部更新？ | Diffusion | Markov Process |

### Lecture 1 · Slides

下表按原课件页码排列。Gaussian Fit、ELBO 和 Mode Collapse 实验、Reparameterization Trick 以及第 6 节的过渡推导为补充内容。

| Slides | 主题 | 核心问题 |
| --- | --- | --- |
| [2–5](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=2) | Probabilistic Modeling | 如何用 Likelihood 比较参数？ |
| [6–8](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=6) | Generative Modeling | Classification、Generation 和 Density Estimation 有何区别？ |
| [9–11](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=9) | Maximum Likelihood 与 Autoregression | 为什么 Next-token Prediction 可以用 Cross Entropy？ |
| [12–14](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=12) | Latent Variables 与 VAE | 怎样描述照片背后看不见的因素？ |
| [15–17](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=15) | KL Divergence 与 ELBO | 如何衡量 Posterior Approximation Error？ |
| [18–20](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=18) | ELBO 的两种推导 | ELBO 何时等于 Log-Likelihood？ |
| [21–23](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=21) | GAN 与下一讲 | 不计算 Likelihood，也能训练 Generator 吗？ |

---

[课程首页](../index.md) · 下一篇 [DDPM](diffusion.md)
