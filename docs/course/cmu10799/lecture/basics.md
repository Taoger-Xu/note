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

我们想让 $p_\theta$ 接近 $p_{\mathrm{data}}$，但手里只有 $N$ 条记录。**怎样把这个目标变成一个可以用数据算出来的 Loss？**

### 2.1 KL Divergence：怎样衡量差距？

假设机器人绕开障碍物时，一半从左走，一半从右走。如果模型几乎从不选择左边，它就很难解释一半的真实记录。我们可以用 KL Divergence 衡量这种差距：

$$
\min_\theta D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta).
$$

KL Divergence 非负，两个分布相同时为零。问题是，连 $p_{\mathrm{data}}$ 的表达式都不知道，怎么优化它？

### 2.2 Maximum Likelihood Estimation：怎样用已有数据？

把 KL Divergence 展开：

$$
\begin{aligned}
D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta)
&=\underbrace{\mathbb E_{p_{\mathrm{data}}}[\log p_{\mathrm{data}}(X)]}_{\text{Constant w.r.t. }\theta}\\
&\quad-\mathbb E_{p_{\mathrm{data}}}[\log p_\theta(X)].
\end{aligned}
$$

第一项不随 $\theta$ 改变，可以在优化时忽略。要让差距变小，只需让第二行中被减去的 **Expected Log-Likelihood** 变大。

虽然不知道真实分布，但我们可以用手头 $N$ 条独立采集的记录来估计这个平均值：

$$
\mathbb E_{p_{\mathrm{data}}}[\log p_\theta(X)]
\approx \frac1N\sum_{i=1}^N\log p_\theta(x_i).
$$

选择让右侧最大的一组参数，就是 **Maximum Likelihood Estimation（MLE）**。例如，只考虑方向时，如果 100 条记录里有 53 条左绕，MLE 给出的左绕概率就是 0.53。

### 2.3 Negative Log-Likelihood：怎样训练模型？

为了用 Gradient Descent 最小化 Loss，给平均 Log-Likelihood 加一个负号，得到 **Negative Log-Likelihood（NLL）**：

$$
\boxed{\mathcal L_{\mathrm{NLL}}(\theta)
=-\frac1N\sum_{i=1}^N\log p_\theta(x_i).}
$$

现在只需计算模型给每条记录的 $p_\theta(x_i)$，就能更新 $\theta$。但即使 NLL 已经最小，模型也可能学不到两条路线。

#### Gaussian Fit 交互实验 {#gaussian-fit}

把方向换成具体的横向位移。假设左右两条路线分别集中在 $-2$ 和 $+2$ 附近，各占一半，Standard Deviation 都是 $0.3$。下图用一个 Gaussian 拟合这个双峰分布。

<iframe src="../../assets/distribution.html" title="Gaussian Fit · 调整 Mean 和 Standard Deviation，比较 Expected NLL" loading="lazy" style="width:100%;height:386px;border:0;border-radius:12px"></iframe>

先把 $\mu$ 移到左峰，再减小 $\sigma$。左侧拟合得更好，右侧却越来越难解释，Expected NLL 随之升高。点击 **Fit Gaussian** 查看最优解。即使此时 Expected NLL 最低，模型仍把最可能的位置放在了两条路线中间。

这说明，**NLL 告诉我们怎样选参数，模型结构决定了能表示哪些分布。** 接下来先看 Autoregressive Models 怎样把复杂的 $p_\theta(x)$ 拆成容易计算的小问题。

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

回到第 2 节。一个 Gaussian 装不下左右两条路线，但如果提前知道机器人选了哪一侧，描述它在这一侧的位置就容易多了。

这就是 Latent Variable Model 的出发点。先用 $z$ 表示一次看不见的选择，再描述给定 $z$ 后会看到什么。理解 VAE 需要区分两个方向：

| 方向 | 已知什么？ | 想得到什么？ |
| --- | --- | --- |
| Generation · $z\to x$ | 给定一种可能的原因 | Decoder 给出观测的分布 $p_\theta(x\mid z)$ |
| Inference · $x\to z$ | 给定一条真实记录 | Encoder 估计哪些原因可能产生它，即 $q_\phi(z\mid x)$ |

**生成时可以先选原因，再生成结果。训练时手里通常只有结果，怎样知道应该让 Decoder 从哪个 $z$ 学着还原它？**

### 4.1 Latent Variable：先选方向，再决定偏移量

假设我们只记录了横向位移 $x$，没有记录机器人原本打算从哪边绕。用 $z=-1$ 和 $z=+1$ 表示左右两种意图。一个能生成第 2 节双峰的模型是

$$
\underbrace{p(z=-1)=p(z=+1)=\tfrac12}_{\text{Prior}},
\qquad
\underbrace{p_\theta(x\mid z)=\mathcal N(x;2z,0.3^2)}_{\text{Decoder}}.
$$

例如，先抽到 $z=-1$，再从中心为 $-2$ 的 Gaussian 中抽到 $x=-1.8$。记录里只有 $-1.8$，看不到产生它的 $z$。这就是这里的 **Latent Variable**。

先选一侧再抽取位置，可以生成左右两条路线。若想知道模型给某个指定位置分配了多大的 Density，就必须考虑两侧都可能产生它：

$$
p_\theta(x)=
\underbrace{\tfrac12 p_\theta(x\mid z=-1)}_{\text{Left}}
+\underbrace{\tfrac12 p_\theta(x\mid z=+1)}_{\text{Right}}.
$$

这里手工指定了两侧的中心和宽度，以便核对结果。实际训练时，我们希望从记录中学到 Decoder 的参数 $\theta$。

### 4.2 Prior 与 Posterior：看到记录后，判断如何改变？

为了能手算，暂时把精确位移换成一个传感器读数。下文的 $x$ 表示传感器报告「向左」，$z$ 仍表示机器人的真实意图。假设传感器有 80% 的机会报告正确方向。

| $z$ | Prior $p(z)$ | Decoder $p_\theta(x\mid z)$ | Joint $p_\theta(x,z)$ |
| --- | --- | --- | --- |
| 左绕 | 0.5 | 0.8 | 0.4 |
| 右绕 | 0.5 | 0.2 | 0.1 |

同一张表可以回答三个问题。

1. **Prior**：还没看传感器时，左绕的可能性是 $0.5$。
2. **Evidence**：看到「向左」这条报告的可能性是 $p_\theta(x)=0.4+0.1=0.5$。
3. **Posterior**：已经看到「向左」后，真实意图是左绕的可能性变为 $0.4/0.5=0.8$。

这一步用到 Bayes’ Rule：

$$
p_\theta(z\mid x)=
\frac{\overbrace{p(z)p_\theta(x\mid z)}^{\text{Joint}}}
{\underbrace{p_\theta(x)}_{\text{Evidence}}}.
$$

即使知道报告是什么，也不能确定真实方向。一个好的 Encoder 应该保留这种不确定性，例如给左右两种解释分别分配 80% 和 20% 的权重。

### 4.3 Variational Inference：为什么需要单独训练 Encoder？

把传感器读数换成一张卧室照片。用连续向量 $z$ 表示影响画面的隐藏因素。给定一个 $z$，Decoder 可以生成一张图片。要评价一张指定的图片，则要把所有可能的解释加起来：

$$
p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz.
$$

这就是上一节表格里「把最后一列相加」的连续版本。当 $z$ 维度很高、Decoder 又是复杂的 Neural Network 时，这个积分通常难以精确计算。于是两个问题同时出现：

- **训练 Decoder** 需要最大化 $\log p_\theta(x)$，这里包含难算的积分。
- **推断 $z$** 需要计算 $p_\theta(z\mid x)$，分母恰好也是这个积分。

VAE 引入另一个网络 **Encoder**，让它读入 $x$，直接输出一个容易采样、容易计算密度的分布 $q_\phi(z\mid x)$。它的任务是近似由当前 Decoder 和 Prior 共同决定的 $p_\theta(z\mid x)$。

| 对象 | 谁决定它？ | 用途 |
| --- | --- | --- |
| $p(z)$ · Prior | 通常预先指定为 Standard Gaussian | 生成新样本时提供起点 |
| $p_\theta(x\mid z)$ · Decoder | 参数 $\theta$ | 给定 $z$，生成或评价一张图片 |
| $p_\theta(z\mid x)$ · True Posterior | 由前两项通过 Bayes’ Rule 决定 | 表示当前模型对 $x$ 的各种解释及其权重 |
| $q_\phi(z\mid x)$ · Approximate Posterior | 参数 $\phi$ | 训练时为当前图片提供候选 $z$ |

这里还有一个难点。**既然 True Posterior 算不出来，Encoder 又该拿什么当训练标签？**

### 4.4 Evidence Lower Bound（ELBO） {#elbo}

#### 先看网络实际优化什么

VAE 不需要为每张图片标注正确的 $z$。给定训练图片 $x$，Encoder 提出候选 $z$，Decoder 评价这个 $z$ 能否解释原图。训练时最小化

$$
\begin{aligned}
\mathcal L_{\rm VAE}(x)
={}&\underbrace{-\mathbb E_{q_\phi(z\mid x)}
\log p_\theta(x\mid z)}_{\text{Reconstruction Loss}}\\
&+\underbrace{D_{\rm KL}(q_\phi(z\mid x)\Vert p(z))}_{\text{KL Regularization}}.
\end{aligned}
$$

第一项鼓励 Encoder 给能解释原图的 $z$ 更高权重，也训练 Decoder 根据这些 $z$ 还原图片。第二项让 Encoder 偏离 Prior 时付出代价。生成新图片时没有原图可供编码，必须从 Prior 出发，因此这种约束很重要。

两项只用到 Encoder、Decoder 和已经指定的 Prior。下面解释为什么把它们相加，就能同时学习 $\theta$ 和 $\phi$。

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

#### 为什么正好得到开头的两项 Loss？

将 $p_\theta(x,z)=p(z)p_\theta(x\mid z)$ 代入 ELBO，整理得到

$$
\boxed{
\mathrm{ELBO}(x)=
\underbrace{\mathbb E_q\log p_\theta(x\mid z)}_{\text{Reconstruction}}
-\underbrace{D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))}_{\text{KL Regularization}}.
}
$$

因此 $\mathcal L_{\rm VAE}(x)=-\mathrm{ELBO}(x)$。把第一个推导中的等式取负，又可以从另一个角度看同一个 Loss：

$$
\mathcal L_{\rm VAE}(x)=
-\log p_\theta(x)+
\underbrace{D_{\rm KL}(q_\phi(z\mid x)\Vert p_\theta(z\mid x))}_{\text{ELBO Gap}}.
$$

固定 Decoder 时，第一项不随 $\phi$ 改变。于是，即使拿不到真实的 $z$ 标签，最小化可计算的 Loss 也会推动 Encoder 缩小 ELBO Gap。联合训练时，Decoder 在变化，对应的 True Posterior 也在变化。

| 两个 KL 的区别 | 比较对象 | 能否直接用于训练？ |
| --- | --- | --- |
| KL Regularization | Encoder 与 Prior | 可以，两者都已知 |
| ELBO Gap | Encoder 与 True Posterior | 通常无法直接计算，用于解释下界有多紧 |

#### 交互实验：让 Encoder 自己找到 0.8

回到第 4.2 节的传感器。令 $r=q_\phi(z=\text{左}\mid x)$。从表中读取 Decoder 给出的 0.8、0.2 和 Prior 给出的 0.5，就能算出

$$
\begin{aligned}
\mathcal L_{\rm VAE}(r)
={}&-r\log 0.8-(1-r)\log 0.2\\
&+r\log(2r)+(1-r)\log(2(1-r)).
\end{aligned}
$$

第一行单独看会把 $r$ 推向 1，第二行单独看会把 $r$ 拉回 0.5。拖动滑块，观察两项相加后在哪里最小。

<iframe src="../../assets/elbo.html" title="ELBO Gap 与 Posterior KL" loading="lazy" style="width:100%;height:355px;border:0;border-radius:12px"></iframe>

| $r$ | Reconstruction Loss | KL Regularization | 总 Loss | ELBO Gap |
| --- | --- | --- | --- | --- |
| 0.5 | 0.916 | 0 | 0.916 | 0.223 |
| **0.8** | **0.500** | **0.193** | **0.693** | **0** |
| 1.0 | 0.223 | 0.693 | 0.916 | 0.223 |

点击 **Match Posterior**，总 Loss 达到 $-\log 0.5\approx0.693$。这个最优解恰好是之前用 Bayes’ Rule 算出的 0.8。**我们没有把 0.8 当作 Encoder 的正确答案交给它，而是通过优化两项 Loss 得到了同一个答案。**

### 4.5 VAE Architecture

上面的离散例子可以枚举左右两个选项。回到图片，连续的 $z$ 无法逐个枚举，我们通常用少量采样估计 Reconstruction Loss。在常见的 Gaussian VAE 中，Encoder 为每个输入输出 $\mu_\phi(x)$ 和 $\log\sigma_\phi^2(x)$。Decoder 根据采样得到的 $z$ 给出 Reconstruction Distribution。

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

| 场景 | $z$ 从哪里来？ | Decoder 做什么？ |
| --- | --- | --- |
| Training | $z\sim q_\phi(z\mid x)$ | 评价原图 $x$，通过 Loss 更新两个网络 |
| Reconstruction | $z\sim q_\phi(z\mid x)$ 或取其 Mean | 观察还原结果保留了哪些细节 |
| Generation | $z\sim p(z)$ | 不提供原图，直接生成一张新图 |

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
