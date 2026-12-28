---
title: 03 · Flow Matching
topics: [aigc]
comments: false
---

# 03 · Flow Matching

[CMU 10-799 · Lecture 5 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

## 1. Why Flow Matching?

给定来自 $p_{\text{data}}$ 的样本，我们希望从一个容易采样的分布出发，生成服从 $p_{\text{data}}$ 的新样本。

$$
\underbrace{p_0=\mathcal N(0,I)}_{\text{Noise Distribution}}
\quad\longrightarrow\quad
\underbrace{p_1=p_{\text{data}}}_{\text{Data Distribution}}
$$

在 [DDPM](diffusion.md) 中，我们先给真实样本逐步加入 Noise，再训练网络预测 Noise，用预测结果计算每一步的 Reverse Mean。

**能否直接学习样本在每个时刻应该沿什么方向、以多大的速度移动？**

这就是 Flow Matching 的基本思想。给定当前位置 $x$ 和时间 $t$，网络输出一个 Velocity。沿着网络给出的方向不断更新位置，就可以从 Noise 生成新的样本。

| | DDPM | Flow Matching |
| --- | --- | --- |
| 网络输入 | $x_t,t$ | $x_t,t$ |
| 典型预测目标 | Noise | Velocity |
| 生成方式 | 逐步采样 Reverse Transition | 求解 ODE |

本篇统一使用 $t=0$ 表示 Noise，$t=1$ 表示 Data。这个方向与 DDPM 中的 Forward Process 相反。

## 2. Continuous Normalizing Flow

### 2.1 Probability Path：分布如何变化？ {#experiment}

沿用[第 1 篇的 Gaussian Fit 实验](basics.md#gaussian-fit)。假设目标分布有两个峰，分别位于 $-2$ 和 $2$ 附近。我们希望从一个 Standard Gaussian 出发，使样本逐渐分布到两侧。

把每个时刻的分布记为 $p_t$。从 $p_0$ 到 $p_1$ 的这一系列分布称为 **Probability Path**。

$$
p_0\longrightarrow p_{0.25}\longrightarrow p_{0.5}
\longrightarrow p_{0.75}\longrightarrow p_1
$$

<iframe src="../../assets/flow.html" title="双峰分布的流匹配与 Euler 积分实验" loading="lazy" style="width:100%;height:395px;border:0;border-radius:12px"></iframe>

先将积分步数设为 32，再把生成进度从 0% 拖到 100%。曲线表示当前时刻希望得到的 Probability Density，柱形表示实际生成的样本。可以看到，中心的一个峰逐渐分成两个峰。

### 2.2 Velocity Field：每个样本如何移动？

Probability Path 描述的是所有样本在不同时刻的分布。要让这个变化发生，还需要知道每个位置上的样本应该如何移动。

我们用 $v_t(x)$ 表示时刻 $t$、位置 $x$ 处的 Velocity。所有位置上的 Velocity 共同构成 **Velocity Field**。

例如，在一维空间中，$v_t(x)>0$ 表示样本向右移动，$v_t(x) < 0$ 表示向左移动。它的绝对值越大，相同时间内移动的距离就越大。

### 2.3 Ordinary Differential Equation：如何得到最终样本？

给定起点 $x_0$，样本的位置随时间变化，满足 Ordinary Differential Equation（ODE）：

$$
\frac{dx_t}{dt}=v_t(x_t).
$$

从 $t=0$ 到 $t=1$，将沿途的位移累加，就得到最终位置：

$$
x_1=x_0+\int_0^1 v_t(x_t)\,dt.
$$

把起点 $x_0$ 映射到时刻 $t$ 的位置 $x_t$ 的函数记为 $\phi_t$，称为 Flow Map。通过连续时间的 ODE 实现分布变换，就是 Continuous Normalizing Flow（CNF）的基本思想。

| Concept | 记号 | 回答的问题 |
| --- | --- | --- |
| Probability Path | $p_t$ | 整体分布如何变化？ |
| Velocity Field | $v_t(x)$ | 样本此刻应该如何移动？ |
| Flow Map | $\phi_t(x_0)$ | 从给定起点出发，样本会到达哪里？ |

现在，生成问题可以转化为一个学习问题：**如何训练网络，让它在任意位置和时间给出合适的 Velocity？**

## 3. Flow Matching Objective

假设我们已经选定一条 Probability Path，并且知道一个能够产生这条路径的目标 Velocity Field $u_t(x)$。我们可以用神经网络 $v_\theta(x,t)$ 拟合它。

使用 Mean Squared Error（MSE），得到 Flow Matching Objective：

$$
\boxed{
\mathcal L_{\mathrm{FM}}(\theta)=
\mathbb E_{t\sim\mathcal U(0,1),\,x_t\sim p_t}
\left[\|v_\theta(x_t,t)-u_t(x_t)\|^2\right].
}
$$

这个目标要求我们在时间 $t$ 取一个中间样本 $x_t$，并知道它对应的目标速度 $u_t(x_t)$。

但训练开始时，我们只有两类样本：

- 从 $\mathcal N(0,I)$ 中抽取的 Noise Sample $x_0$。
- 从 Dataset 中抽取的 Data Sample $x_1$。

仅凭两个端点分布，无法唯一确定中间的运动方式。**能否直接利用已有的样本对，构造中间位置和对应的速度标签？**

## 4. Conditional Flow Matching {#cfm}

### 4.1 Linear Interpolation：如何构造中间样本？

独立采样 $x_0\sim\mathcal N(0,I)$ 和 $x_1\sim p_{\text{data}}$，用一条直线连接它们：

$$
\boxed{x_t=(1-t)x_0+tx_1.}
$$

例如，取 $x_0=-1$、$x_1=2$。随着 $t$ 从 0 变到 1，样本的位置变化如下。

| $t$ | 0 | 0.25 | 0.5 | 0.75 | 1 |
| --- | --- | --- | --- | --- | --- |
| $x_t$ | $-1$ | $-0.25$ | $0.5$ | $1.25$ | $2$ |

每次重新抽取一对端点，都可以构造一条这样的直线。固定 $t$，所有样本对在该时刻产生的 $x_t$ 共同定义了第 2 节中的 $p_t$。

### 4.2 Conditional Velocity：如何获得训练标签？

对 Linear Interpolation 关于时间求导：

$$
\frac{dx_t}{dt}=\frac{d}{dt}\big[(1-t)x_0+tx_1\big]=x_1-x_0.
$$

这条直线上的速度是常数。上例在 $t=0.5$ 时，位置为 $0.5$，速度为 $2-(-1)=3$。

这里的 **Conditional** 指构造速度时已知目标端点 $x_1$。训练时，网络只看到 $x_t$ 和 $t$，不需要把 $x_1$ 作为输入。

### 4.3 Conditional Flow Matching Objective

将已知速度 $x_1-x_0$ 作为 Target，就得到了可以直接计算的 Loss：

$$
\boxed{
\mathcal L_{\mathrm{CFM}}(\theta)=
\mathbb E_{x_0,x_1,t}
\left[\|v_\theta(x_t,t)-(x_1-x_0)\|^2\right].
}
$$

| | 网络输入 | Target |
| --- | --- | --- |
| Flow Matching | $x_t,t$ | 当前位置的 Marginal Velocity $u_t(x_t)$ |
| Conditional Flow Matching | $x_t,t$ | 当前样本对的 Conditional Velocity $x_1-x_0$ |

现在可以计算 Loss 了。但同一个位置可能有多条直线经过，网络应该预测哪一条直线的速度？

### 4.4 Why Does CFM Work? {#paths}

在前面的例子中再加入一条直线。两条直线在 $t=0.5$ 时经过同一个位置。

| $x_0$ | $x_1$ | $x_{0.5}$ | Target Velocity |
| --- | --- | --- | --- |
| $-1$ | $2$ | $0.5$ | $3$ |
| $3$ | $-2$ | $0.5$ | $-5$ |

如果只考虑这两条等可能的路径，网络两次看到的输入都是 $(0.5,0.5)$，但标签分别是 $3$ 和 $-5$。此时，预测两者的平均值 $-1$ 可以使 MSE 最小。

推广到所有样本对，网络学到的是**给定位置和时间后，经过这里的样本的平均速度**：

$$
\boxed{u_t(x)=\mathbb E[X_1-X_0\mid X_t=x].}
$$

这就是当前插值方式对应的 Marginal Velocity。这里用大写 $X$ 表示随机抽取的样本。

为什么取平均仍然能得到正确的分布？考虑一个很小的区域。在短时间内，区域内样本数量的变化取决于有多少样本流入、多少样本流出。按当前位置的样本比例对速度加权平均，可以保留相同的净流量。因此，每个时刻的整体分布可以保持一致，即使单个样本经过的路径不同。

<iframe src="../../assets/paths.html" title="示例训练直线与双峰边缘速度场的生成轨迹" loading="lazy" style="width:100%;height:466px;border:0;border-radius:12px"></iframe>

两图的横轴是时间，纵轴是位置。上图是人为构造的训练直线，下图是沿 Marginal Velocity Field 求解 ODE 得到的轨迹。选中同一个起点，把滑块拖到终点，可以看到两条路径的终点可能不同。

**Flow Matching 要学习的是从一个分布到另一个分布的变换。** 训练时随机分配给某个 Noise Sample 的终点，无须在生成时一一复现。

## 5. Training and Sampling

### 5.1 Training：随机选取一个时刻

每次训练只需构造一个中间位置及其速度标签，不需要求解完整的 ODE。

| Step | Operation |
| --- | --- |
| 1 | 从 Dataset 抽取 $x_1$，独立采样 $x_0\sim\mathcal N(0,I)$ |
| 2 | 采样 $t\sim\mathcal U(0,1)$ |
| 3 | 构造 $x_t=(1-t)x_0+tx_1$ |
| 4 | 用 $x_1-x_0$ 监督 $v_\theta(x_t,t)$，最小化 MSE |

下面的 PyTorch 示例使用形状为 `[batch, dim]` 的浮点数据。每个样本独立抽取一个时间值，网络输出与输入数据同形状。

```python
import torch
import torch.nn.functional as F

def flow_loss(model, x1):
    x0 = torch.randn_like(x1)
    t = torch.rand_like(x1[:, :1])
    xt = (1 - t) * x0 + t * x1
    target = x1 - x0
    return F.mse_loss(model(xt, t), target)
```

### 5.2 Sampling：沿 Velocity Field 逐步更新

生成时，只有随机抽取的起点 $x_0$。使用 Euler Method，将时间区间分成 $K$ 步，每步长度为 $\Delta t=1/K$：

$$
\boxed{x_{t+\Delta t}=x_t+v_\theta(x_t,t)\Delta t.}
$$

每次更新位置后，重新计算当前位置的 Velocity，直到 $t=1$。

```python
@torch.no_grad()
def sample(model, z, steps=32):
    if steps < 1:
        raise ValueError("steps must be positive")
    y = z
    for k in range(steps):
        t = y.new_full((len(y), 1), k / steps)
        y = y + model(y, t) / steps
    return y
```

### 5.3 为什么训练用直线，生成轨迹却会弯曲？

一条训练直线的速度始终是 $x_1-x_0$。生成时，网络每一步估计的都是当前位置的平均速度。随着位置和时间变化，参与平均的路径及其权重也在变化，因此生成轨迹通常会弯曲。

回到[第 2 节的实验](#experiment)，保持生成进度为 100%，将积分步数从 32 改为 1。两个峰消失了，样本全部集中在 0 附近。

原因是本例的目标分布关于 0 对称，且两个端点独立。在 $t=0$ 时，给定起点 $x$，目标端点的平均值仍然是 0。因此起点的平均速度为 $0-x=-x$。若只执行一步 Euler 更新，就会得到

$$
x_{\text{Euler}}=x+1\times(-x)=0.
$$

即使速度完全准确，只看起点的速度也会错过后续的方向变化。这就引出了 [Reflow](#reflow) 和下一篇的 [Sampling Acceleration](sampling.md)。

## 6. Diffusion vs. Flow Matching

### 6.1 Probability Path：怎样连接 Noise 和 Data？

[DDPM](diffusion.md#forward) 和 Linear Flow Matching 都可以用真实数据与 Gaussian Noise 的加权和构造中间样本：

$$
x_t=a_t x_{\mathrm{data}}+b_t\epsilon,\qquad
\epsilon\sim\mathcal N(0,I).
$$

为了便于比较，下表统一从 Noise 走向 Data。DDPM 使用原来加噪时间步 $k$ 的倒序。

| Method | Data 系数 $a$ | Noise 系数 $b$ | 时间方向 |
| --- | --- | --- | --- |
| DDPM | $\sqrt{\bar\alpha_k}$ | $\sqrt{1-\bar\alpha_k}$ | $k:T\to0$ |
| Linear Flow Matching | $t$ | $1-t$ | $t:0\to1$ |

两种方法可以选择不同的 Probability Path。确定路径后，还可以选择让网络预测什么。

### 6.2 Prediction Target：Noise、Score 和 Velocity 如何换算？

以线性路径为例，记 $x_0=\epsilon$、$x_1=x_{\mathrm{data}}$，单条路径的速度为 $v=x_1-\epsilon$。将它代入插值公式：

$$
x_t=(1-t)\epsilon+tx_1=\epsilon+tv.
$$

因此，当 $t>0$ 时，已知 Noise 就能算出这条路径的 Velocity：

$$
v=\frac{x_t-\epsilon}{t}.
$$

实际网络在 MSE 下学习的是 Conditional Mean。令 $\epsilon^*(x,t)=\mathbb E[\epsilon\mid X_t=x]$，结合[上一讲的 Score 关系](score.md#dsm)，在 $0 < t < 1$ 时有

$$
u_t(x)=\frac{x-\epsilon^*(x,t)}{t}
=\frac{x+(1-t)s_t(x)}{t}.
$$

这些系数对应同一条线性路径。更换 Noise Schedule 后，需要重新计算换算关系。即使预测结果可以相互换算，对不同 Target 直接使用 MSE 也可能改变各时刻的训练权重。

**回到最初的问题。** 我们只有 Noise 和 Data 两端的样本。Linear Interpolation 给出中间位置，端点之差给出速度标签，MSE 让模型学到当前位置的平均速度。生成时从新的 Noise 出发，沿这个 Velocity Field 积分，就能得到新的样本。

---

## 补充阅读

### Reflow：怎样让生成轨迹更直？ {#reflow}

第一次训练时，Noise 与 Data 独立配对。Reflow 先用训练好的模型从 $x_0$ 生成 $\hat x_1$，再用同一起点和这个终点构造新的训练直线，速度标签变为 $\hat x_1-x_0$。

<iframe src="../../assets/paths.html#reflow" title="教师 ODE 的弯曲轨迹与 Reflow 重新配对的直线" loading="lazy" style="width:100%;height:466px;border:0;border-radius:12px"></iframe>

上图是教师模型的 ODE 轨迹，下图是重新配对后的训练直线。它们共享起点和终点。下图展示的是新训练目标，并未实际训练第二个网络。

在这一维例子中，教师 ODE 保持起点的左右顺序，因此将起点和对应终点相连，直线也不会交叉。这样可以减少相同输入对应不同速度标签的情况。在高维任务中，重新配对并不保证一步生成就能达到相同质量。

??? note "Continuity Equation · 为什么平均速度可以保持分布演化？"

    样本在给定位置的 Probability Density 乘以平均速度，得到 Probability Flux。某个区域内概率质量的变化取决于边界上的净流量：

    $$
    \partial_t p_t(x)=-\nabla\cdot(p_t(x)u_t(x)).
    $$

    将经过同一位置的速度按出现概率加权平均，保持了相同的 Probability Flux。这是第 4.4 节直观解释的数学表达。

??? note "Continuous Normalizing Flow · 如何计算 Log-Likelihood？"

    沿着 ODE 轨迹，Velocity Field 向外扩张的地方，样本会逐渐分散，Density 降低。对应的 Instantaneous Change of Variables 为

    $$
    \frac{d}{dt}\log p_t(x_t)=-\nabla\cdot v_t(x_t).
    $$

    给定终点，可以反向积分找到起点，再从已知的 Gaussian Log-Likelihood 计算终点的 Log-Likelihood。Flow Matching 直接回归速度，训练时无需逐次执行这项计算。

??? note "Conditional Probability Path · 固定终点后，样本怎样分布？"

    固定 $X_1=y$，起点 $X_0$ 仍服从 Standard Gaussian。因此在 $t < 1$ 时，

    $$
    p_t(x\mid y)=\mathcal N(x;ty,(1-t)^2I).
    $$

    这团 Gaussian 的中心逐渐移向 $y$，同时宽度逐渐缩小。对所有可能的 $y$ 按数据分布混合，就得到 $p_t$。

??? note "FM 与 CFM · 为什么可以替换训练目标？"

    记 $B=X_1-X_0$，$U=\mathbb E[B\mid X_t,t]$。给定位置和时间，单次标签相对平均速度的偏差 $B-U$ 的期望为零。因此

    $$
    \mathcal L_{\mathrm{CFM}}(\theta)=\mathcal L_{\mathrm{FM}}(\theta)
    +\mathbb E\|B-U\|^2.
    $$

    对固定的采样方式，最后一项与 $\theta$ 无关。两种 Loss 的期望梯度相同，但单个 Batch 的梯度仍有波动。即使网络已经学到正确的平均速度，CFM Loss 也可能大于零。

??? note "Probability Flow ODE · Score 如何决定速度？"

    沿用上一讲的加噪时间 $s$。对于 $dX=f(X,s)ds+g(s)dW$，相应的 Probability Flow ODE 为

    $$
    \frac{dx}{ds}=f(x,s)-\tfrac12g(s)^2\nabla_x\log p_s(x).
    $$

    使用精确 Score 并满足相应正则条件时，ODE 与原 SDE 的逐时刻分布相同。生成时沿 $s$ 递减的方向积分。

??? note "双峰实验 · 图中使用的 Velocity Field"

    交互图使用解析速度，便于单独观察积分误差。设终点的两个 Gaussian 权重相等，Mean 为 $\pm2$，Standard Deviation 为 $0.3$。记

    $$
    D=(1-t)^2+0.09t^2,\qquad m=\tanh(2tx/D).
    $$

    $D$ 是每个分量在时刻 $t$ 的 Variance，$m$ 是给定位置后右侧与左侧分量的概率之差。对应的平均速度为

    $$
    u_t(x)=2m+\frac{0.09t-(1-t)}{D}(x-2tm).
    $$

### Lecture 5 · Slides

| Slides | 主题 | 阅读时关注的问题 |
| --- | --- | --- |
| [4–9](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=4) | DDPM 与 Score SDE | 能否直接描述从噪声到数据的运动？ |
| [10–16](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=10) | Linear Interpolation | 速度标签从哪里来？ |
| [17–24](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=17) | Continuous Normalizing Flow | 运动轨迹和分布是什么关系？ |
| [25–31](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=25) | Continuity Equation 与 MLE | 怎样从速度计算似然？ |
| [32–38](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=32) | Conditional Flow Matching | 如何从单个数据点推广到整个分布？ |
| [39–43](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=39) | FM 与 CFM | 为什么两个损失的梯度相同？ |
| [44–48](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=44) | Rectified Flow 与 Reflow | 怎样让生成轨迹更直？ |
| [49–59](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=49) | Diffusion 与 Flow Matching | 什么时候能在 Score 和速度之间换算？ |

交互实验和 PyTorch 示例为补充内容。

---

[课程首页](../index.md) · 上一篇 [Score Matching](score.md) · 下一篇 [Sampling & Acceleration](sampling.md)
