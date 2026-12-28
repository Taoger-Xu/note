---
title: 01 · Generative Modeling
topics: [aigc]
comments: false
---

# 01 · Generative Modeling

[CMU 10-799 · Lecture 1 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

假设我们收集了 $N$ 张卧室照片。把同一批照片交给两个模型，一个判断照片里的卧室是否豪华，另一个生成一张新的卧室照片。前者可以拿到待判断的图片，后者得自己生成图片的每一个细节。

**如果我们只有有限样本，连真实数据分布 $p_{\mathrm{data}}$ 的表达式都不知道，该用什么信号训练生成模型？**

这节课给出三种思路。自回归模型把样本拆开，逐项计算概率。VAE 引入潜变量，优化对数似然的下界。GAN 让判别器比较真实样本和生成样本，为生成器提供反馈。

```mermaid
flowchart TD
    A[有限样本] --> B[学习模型分布]
    B --> C[能计算样本似然吗？]
    C --> D[链式法则]
    D --> E[自回归模型 · 逐项预测]
    C --> F[潜变量积分难算]
    F --> G[VAE · 优化 ELBO]
    B --> H[能直接比较两组样本吗？]
    H --> I[GAN · 判别器提供反馈]
    style A fill:#285477,color:#fff
    style B fill:#285477,color:#fff
    style C fill:#875622,color:#fff
    style H fill:#875622,color:#fff
    style G fill:#246347,color:#fff
```

| Slides | 主题 | 核心问题 |
| --- | --- | --- |
| [2–5](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=2) | Probabilistic Modeling | 如何用概率描述不确定性？似然是什么？ |
| [6–8](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=6) | Generative Modeling | 分类、生成和密度估计分别需要什么信息？ |
| [9–11](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=9) | Maximum Likelihood 与 Autoregression | 为什么预测下一个 Token 用交叉熵？ |
| [12–14](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=12) | Latent Variables 与 VAE | 如何描述图片背后看不见的因素？ |
| [15–17](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=15) | KL Divergence 与 ELBO | 怎样衡量近似后验的误差？ |
| [18–20](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=18) | ELBO 的两种推导 | 下界从哪里来？什么时候取等？ |
| [21–23](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture1_Basics.pdf#page=21) | GAN 与下一讲 | 不计算样本密度，也能训练生成器吗？ |

## 1. 概率建模：已知什么，想知道什么？

### 1.1 同一批照片，三个不同的问题

用 $X$ 表示照片，$Y$ 表示是否豪华。沿用课件的卧室例子，先区分联合、边缘和条件分布。

| 分布 | 数学表示 | 回答的问题 |
| --- | --- | --- |
| 联合分布 | $p(x,y)$ | 哪些照片和标签组合更常见？ |
| 边缘分布 | $p(x)=\sum_y p(x,y)$ | 忽略标签，照片整体怎样分布？ |
| 条件分布 | $p(y\mid x)$ | 给定照片，标签是什么？ |
| 条件分布 | $p(x\mid y)$ | 指定标签，可能出现哪些照片？ |

由 $p(x,y)=p(y\mid x)p(x)=p(x\mid y)p(y)$ 可知，给定联合分布就能得到这两个条件分布。反过来，只有分类器 $p(y\mid x)$ 时，还缺少 $p(x)$。两个数据集完全可以遵循同一套豪华程度判定规则，却分别以酒店套房和普通住宅为主。

### 1.2 为什么要学习参数？

如果 $X$ 是房间面积，可以先尝试高斯模型，参数是均值和方差。若 $X$ 是整张照片，还要描述床、窗户和光照之间的关系。我们可以用神经网络参数 $\theta$ 表示这些依赖。

固定 $\theta$，$p_\theta(x)$ 描述哪些观测更可能出现。固定已经看到的 $x$，把同一个式子看作 $\theta$ 的函数，就得到了**似然**。连续情形下，$p_\theta(x)$ 表示概率密度，某个区间的概率要通过积分得到。

## 2. 从有限样本学习未知分布

### 2.1 生成和密度估计

- **生成（Generation）**：从 $p_\theta$ 抽取新样本。输入可以只是随机噪声，也可以附加文本等条件。
- **密度估计（Density Estimation）**：给定一个样本，计算或估计模型给它的概率或密度。

两种能力可以分开。一个程序可能很容易生成图片，却很难算出某张指定图片的密度。无条件建模 $p_\theta(x)$ 时，训练信号可以来自数据本身，不要求每张图片都有人为类别标签。

### 2.2 真实分布、经验分布与模型分布

设 $X_1,\ldots,X_N$ 独立同分布于 $p_{\mathrm{data}}$，观测值为 $x_1,\ldots,x_N$。训练时要区分三个分布。

| 分布 | 含义 | 如何获得样本？ |
| --- | --- | --- |
| $p_{\mathrm{data}}$ | 产生观测数据的真实分布，通常未知 | 按原来的采集方式收集新数据 |
| $\hat p_N$ | 由这批观测定义的经验分布 | 从数据集中有放回地随机抽取 |
| $p_\theta$ | 当前生成模型诱导的分布 | 运行模型的采样过程 |

经验分布给每条观测分配 $1/N$ 的权重。用 $\delta_{x_i}$ 表示集中在 $x_i$ 上的单位概率质量，就有

$$
\hat p_N=\frac1N\sum_{i=1}^N\delta_{x_i},
\qquad
\mathbb E_{\hat p_N}[f(X)]=\frac1N\sum_{i=1}^N f(x_i).
$$

例如，100 条绕行记录中有 53 条向左。取 $f(x)=\mathbf 1\{x < 0\}$，经验平均值就是 0.53。它给出了真实左绕概率的估计。即使真实概率恰好是 0.5，一批有限样本中也可能出现这样的偏差。

有限样本通常无法唯一确定真实分布。为了看清模型到底学到了什么，下面设定一个已知的双峰分布作为参照。学习时只给模型样本，评估时再拿生成结果与已知分布比较。

### 2.3 为什么预测均值不够？

下面的双峰例子是贯穿六篇笔记的补充示例。它把复杂的图像压缩成一个容易检查的标量。

用 $X$ 表示推杆绕过障碍物时的横向位移。把向左和向右的示范分别近似成均值为 $-2$ 和 $2$、标准差为 $0.3$ 的高斯分布。两边各占一半。

$$
p_{\rm data}(x)=\tfrac12\mathcal N(x;-2,0.3^2)
+\tfrac12\mathcal N(x;2,0.3^2).
$$

如果相机画面固定，模型只能给出一个数 $u$，平方误差满足

$$
\mathbb E[(X-u)^2]=\operatorname{Var}(X)+(u-\mathbb E[X])^2=4.09+u^2.
$$

损失最低的位置是零，那里几乎没有示范。即使允许输出单个高斯，最大似然拟合也会得到均值为零、方差为 4.09 的宽峰。它覆盖两侧的代价是给中间危险区域分配了过多概率。

## 3. 最大似然如何变成可训练的损失？

### 3.1 从数据集的似然到负对数似然

假设观测独立同分布，整个数据集的似然是每条样本似然的乘积。取对数保持最大值的位置，还能把连乘变成求和。

$$
\begin{aligned}
\hat\theta
&=\arg\max_\theta\prod_{i=1}^N p_\theta(x_i)\\
&=\arg\max_\theta\sum_{i=1}^N\log p_\theta(x_i)\\
&=\arg\min_\theta\left[-\frac1N\sum_{i=1}^N\log p_\theta(x_i)\right].
\end{aligned}
$$

仍以 100 条记录中有 53 条左绕为例。若只学习方向，模型用 $r$ 表示左绕概率，则似然为 $r^{53}(1-r)^{47}$。对数似然的导数为 $53/r-47/(1-r)$，令其为零得到 $\hat r=0.53$。有限样本给出了一个估计，真实概率依然未知。

### 3.2 为什么最大似然能学习分布？

训练集上的平均负对数似然估计以下总体目标。在相关期望有限时，加减同一项即可分解为

$$
\begin{aligned}
-\mathbb E_{p_{\mathrm{data}}}\log p_\theta(X)
&=-\mathbb E_{p_{\mathrm{data}}}\log p_{\mathrm{data}}(X)
+\mathbb E_{p_{\mathrm{data}}}\log\frac{p_{\mathrm{data}}(X)}{p_\theta(X)}\\
&=H(p_{\mathrm{data}})+D_{\mathrm{KL}}(p_{\mathrm{data}}\Vert p_\theta).
\end{aligned}
$$

第一项只由数据分布决定。优化总体目标会缩小真实分布到模型分布的 KL 散度。实际训练只需计算观测样本的 $\log p_\theta(x_i)$，无须先求出真实分布的熵。

**但模型能表达什么同样重要。** 双峰例子里的单高斯即使找到了最优参数，也无法长出第二个峰。接下来的三种方法都在尝试用更灵活的模型描述复杂数据。

## 4. Autoregressive Modeling：把一个难题拆成许多预测

### 4.1 链式法则

将一个样本写成序列 $x=(x_1,\ldots,x_T)$。这里的下标表示同一样本内部的位置。由条件概率的定义，

$$
p_\theta(x)=\prod_{k=1}^{T} p_\theta(x_k\mid x_{ < k}).
$$

这个分解无需假设各位置独立。相反，后面的词可以依赖前面的全部内容。假设一段指令有三个 Token，模型为正确 Token 分配的概率如下。

| 已知前缀 | 要预测的 Token | 模型概率 |
| --- | --- | --- |
| 起始符 | 向 | 0.8 |
| 向 | 左 | 0.5 |
| 向左 | 走 | 0.9 |

这段固定长度序列的概率是 $0.8\times0.5\times0.9=0.36$，负对数似然为 $-\log 0.36\approx1.02$。若要建模可变长度的完整句子，还要考虑结束符。

### 4.2 为什么训练语言模型使用交叉熵？

令 $y_{k,v}$ 表示位置 $k$ 的真实 Token 是否为词表中的 $v$。one-hot 标签只有一项为 1，因此

$$
-\sum_{v\in\mathcal V} y_{k,v}\log p_\theta(v\mid x_{ < k})
=-\log p_\theta(x_k\mid x_{ < k}).
$$

把每个位置的交叉熵加起来，恰好是整条序列的负对数似然。训练时真实前缀已知，Transformer 可以用因果掩码并行计算各位置的损失。生成时还没有未来的前缀，通常要逐个采样。

## 5. Latent Variables：能不能先决定绕哪边？

### 5.1 一个知道答案的生成器

抛硬币得到等概率的方向 $C\in\{-1,+1\}$，再采样独立噪声 $Z\sim\mathcal N(0,1)$。

$$
X=2C+0.3Z.
$$

$C$ 决定绕哪边，$Z$ 决定在这一侧偏多远。这里我们亲手写出了生成机制。换成图像，哪些变量决定物体类别、姿态和光照往往未知，我们只能拿到最终样本。

| 观察生成结果 | 为什么要检查？ |
| --- | --- |
| 均值约为 0 | 只能说明整体平衡，恒定输出 0 也能通过 |
| 左右各约一半 | 检查是否只学会了一侧 |
| 两峰分别靠近 $\pm2$，峰内标准差约 0.3 | 检查是否把每一侧都压缩成固定动作 |

当隐变量只有左右两种取值时，直接求和就能算出 $p(x)$。面对图片，若用连续潜变量 $z$ 表示隐藏因素，模型需要对所有可能的解释积分：

$$
p_\theta(x,z)=p(z)p_\theta(x\mid z),\qquad
p_\theta(x)=\int p(z)p_\theta(x\mid z)\,dz.
$$

生成一张图只需抽一次 $z$，再从解码器采样。计算指定图片的似然却要综合所有可能生成它的 $z$。高维非线性解码器通常让这个积分难以精确计算。

### 5.2 VAE 的编码器在近似什么？

由 Bayes 公式，看到图片以后，潜变量的真实模型后验为

$$
p_\theta(z\mid x)=\frac{p(z)p_\theta(x\mid z)}{p_\theta(x)}.
$$

分母恰好是难算的积分。变分自编码器（VAE）引入编码器 $q_\phi(z\mid x)$ 近似这个后验。

```mermaid
flowchart LR
    A[训练样本 x] --> B[编码器]
    B --> C[从近似后验采样 z]
    C --> D[解码器]
    D --> E[评估原样本的重建似然]
    F[生成时从先验采样 z] --> D
    D --> G[生成新样本]
    style B fill:#285477,color:#fff
    style D fill:#246347,color:#fff
    style F fill:#875622,color:#fff
```

| 符号 | 含义 | 使用场景 |
| --- | --- | --- |
| $p(z)$ | 先验，常取标准高斯 | 没有输入图片时提供采样起点 |
| $p_\theta(x\mid z)$ | 解码器定义的观测分布 | 从潜变量生成数据或评价重建 |
| $p_\theta(z\mid x)$ | 模型后验 | 给定样本后，哪些潜变量可能生成它？ |
| $q_\phi(z\mid x)$ | 编码器给出的近似后验 | 训练时高效地提出潜变量候选 |

## 6. KL Divergence 怎样衡量分布差异？

对两个离散分布 $P,Q$，定义

$$
D_{\mathrm{KL}}(P\Vert Q)=\sum_z P(z)\log\frac{P(z)}{Q(z)}.
$$

它是按 $P$ 抽样时，使用 $Q$ 代替 $P$ 所增加的平均负对数损失。连续情形把求和换成积分。KL 非负，两个分布几乎处处相等时为零，交换顺序通常会改变结果。

例如 $P=(0.8,0.2)$、$Q=(0.5,0.5)$。使用自然对数，$D_{\mathrm{KL}}(P\Vert Q)\approx0.193$，反过来则约为 $0.223$。方向不同，决定了哪些事件的误差权重更高。

第 3 节的 KL 比较的是**数据空间**中的真实分布和模型分布。接下来两个 KL 都作用于**潜变量空间**，但一个衡量后验近似误差，另一个约束编码分布与先验的偏离。

## 7. 为什么优化 ELBO？ {#elbo}

### 7.1 推导一：从后验误差出发

固定观测 $x$，简记 $q=q_\phi(z\mid x)$。展开近似后验到模型后验的 KL，用 Bayes 公式代入：

$$
\begin{aligned}
D_{\mathrm{KL}}(q\Vert p_\theta(z\mid x))
&=\mathbb E_q\left[\log q_\phi(z\mid x)-\log p_\theta(z\mid x)\right]\\
&=\log p_\theta(x)-\mathbb E_q\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}.
\end{aligned}
$$

将最后的期望记为证据下界（Evidence Lower Bound，ELBO），就得到

$$
\boxed{\log p_\theta(x)=\mathrm{ELBO}(x)
+D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p_\theta(z\mid x)).}
$$

KL 非负，所以下界不会超过真实的模型对数似然。固定生成模型时，编码器越接近模型后验，下界就越紧。

### 7.2 推导二：从 Jensen 不等式出发

这次直接处理难算的积分。假设 $q$ 覆盖联合密度非零的区域，在积分中乘除 $q$，再利用对数函数的凹性：

$$
\begin{aligned}
\log p_\theta(x)
&=\log\int q_\phi(z\mid x)\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\,dz\\
&=\log\mathbb E_q\left[\frac{p_\theta(x,z)}{q_\phi(z\mid x)}\right]\\
&\ge\mathbb E_q\log\frac{p_\theta(x,z)}{q_\phi(z\mid x)}
=\mathrm{ELBO}(x).
\end{aligned}
$$

第一种推导告诉我们差距是多少。第二种推导说明怎样把对数里面的积分，换成可以通过采样估计的期望。

### 7.3 训练中真正计算哪两项？

将 $p_\theta(x,z)=p(z)p_\theta(x\mid z)$ 代入下界，整理得到

$$
\boxed{
\mathrm{ELBO}(x)=
\underbrace{\mathbb E_q\log p_\theta(x\mid z)}_{\text{重建项}}
-\underbrace{D_{\mathrm{KL}}(q_\phi(z\mid x)\Vert p(z))}_{\text{先验正则项}}.
}
$$

重建项鼓励编码器保留足够的信息，让解码器能解释输入。正则项惩罚编码分布过度偏离先验。注意这里右侧的 KL 比较的是 $q_\phi$ 和**先验**，它与第 7.1 节下界差距中的**模型后验**不同。训练可以计算前者，无需显式求出后者。

### 7.4 交互实验：后验猜错了多少？

为了能手算真实后验，设潜变量 $z$ 是左绕或右绕，先验各占一半。观测 $x$ 表示传感器报告「向左」。给定实际左绕，传感器以 0.8 的概率报告向左。实际右绕时，误报概率为 0.2。

$$
p_\theta(x)=0.5\times0.8+0.5\times0.2=0.5,\qquad
p_\theta(z=\text{左}\mid x)=\frac{0.5\times0.8}{0.5}=0.8.
$$

<iframe src="../../assets/elbo.html" title="调节近似后验，比较负对数似然与负 ELBO" loading="lazy" style="width:100%;height:295px;border:0;border-radius:12px"></iframe>

图中使用损失形式，数值越小越好。先把近似后验设为 0.5，此时它与先验完全一致，先验正则项为零，但下界差距仍有约 0.223。再点「匹配后验」，差距降到零，先验正则项反而约为 0.193。**把编码器拉回先验，和让它准确解释当前观测，是两件不同的事。**

## 8. GAN：只有样本，没有似然怎么办？

假设我们能从标准高斯采样 $z$，也能运行生成器 $G_\theta(z)$ 得到一张图，却没有方便的方式计算 $p_\theta(x)$。第 21–22 页引入另一个网络 $D_\psi(x)$，预测输入来自真实数据的概率。

| 更新谁 | 固定谁 | 本轮学习信号 |
| --- | --- | --- |
| 判别器 $D_\psi$ | 生成器 | 提高真实图片的评分，降低生成图片的评分 |
| 生成器 $G_\theta$ | 判别器参数 | 沿判别器对生成图片的梯度，提高生成图片的评分 |

用经典 GAN 的极小极大目标写出这种对抗关系：

$$
\min_\theta\max_\psi
\left[
\mathbb E_{X\sim p_{\mathrm{data}}}\log D_\psi(X)
+\mathbb E_{Z\sim p(z)}\log(1-D_\psi(G_\theta(Z)))
\right].
$$

回到双峰例子。假如生成器只输出右峰，单看每条动作都可能合理，但左峰在生成数据中完全缺失。检查两侧占比可以发现这种模式坍塌。判别器的输出表示来源判断，不能当作模型对该动作的概率密度。

## 9. 这节课与 Diffusion 有什么关系？

| 路线 | 训练信号 | 生成时怎么做？ |
| --- | --- | --- |
| Autoregressive | 精确分解后的逐项负对数似然 | 按前缀逐个采样 |
| VAE | 重建项与先验正则项组成的 ELBO | 从先验采样，再解码 |
| GAN | 判别器对真实与生成样本的反馈 | 将噪声输入生成器 |

下一讲会把这些思路中的链式分解和潜变量建模结合起来。设 $x_0$ 是真实数据，$x_1,\ldots,x_T$ 是越来越嘈杂的中间状态。将它们当作一串潜变量，反向生成模型就可以写成

$$
p_\theta(x_{0:T})=p(x_T)\prod_{t=1}^T p_\theta(x_{t-1}\mid x_t).
$$

这里使用了一阶马尔可夫假设。训练时可以提前规定一个逐步加噪的前向过程，生成这些潜变量的样本。接下来的问题是，**如果每次加进去的噪声都由我们自己采样，能否直接拿它当监督标签？**

---

[课程首页](../index.md) · 下一篇 [Diffusion & Score](diffusion.md)
