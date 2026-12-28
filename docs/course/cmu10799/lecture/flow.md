---
title: 03 · Flow Matching
topics: [aigc]
comments: false
---

# 03 · Flow Matching

[CMU 10-799 · Lecture 5 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

我们有一批来自未知分布 $p_{\mathrm{data}}$ 的样本，也能随时从标准高斯分布中采样。现在随机抽一对噪声和数据，把它们连成直线，让网络预测这条线的速度。

**配对完全随机，直线还会交叉。为什么只做速度回归，就能学会生成整个数据分布？**

这节课先给出算法，再回答两个问题。第一，速度场如何改变概率密度？第二，手里只有单条路径的速度，怎样学到整个分布的速度场？

```mermaid
flowchart TD
    A[噪声与数据样本] --> B[插值构造速度标签]
    B --> C[同一位置可能有多种速度]
    C --> D[CFM · 回归条件速度]
    D --> E[学到后验平均速度]
    F[CNF · 沿速度场求解 ODE] --> G[连续性方程 · 概率质量守恒]
    E --> H[边缘速度产生目标概率路径]
    G --> H
    H --> I[Reflow · 重新配对]
    H --> J[与 Diffusion 的联系]
    style A fill:#285477,color:#fff
    style C fill:#875622,color:#fff
    style H fill:#246347,color:#fff
```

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

## 1. 从去噪到速度回归

[DDPM](diffusion.md)从真实数据出发，按预设日程逐渐加噪，再学习如何反向生成。这里把时间方向调过来，令 $t=0$ 对应噪声，$t=1$ 对应数据。下文用大写字母表示随机变量，小写字母表示它们的取值。

### 1.1 训练时，两个端点都已知

独立采样 $Z\sim\mathcal N(0,I)$ 和 $X\sim p_{\mathrm{data}}$。实际训练时从数据集抽取 $X$。在两点间构造直线：

$$
X_t=(1-t)Z+tX,\qquad \dot X_t=X-Z.
$$

例如 $Z=-1$、$X=2$，在 $t=0.5$ 时，网络看到的位置是 $0.5$，标签是 $3$。任取一个时刻就能算出输入和标签，无需先走完前半条路径。

$$
\mathcal L_{\mathrm{CFM}}(\theta)
=\mathbb E_{Z,X,t}
\left[\|v_\theta(X_t,t)-(X-Z)\|^2\right].
$$

下面两段 PyTorch 代码约定数据为浮点张量，形状为 `[batch, dim]`，每个样本对应一个时间值。模型输出与数据同形状。

```python
import torch
import torch.nn.functional as F

def flow_loss(model, data):
    z = torch.randn_like(data)
    t = torch.rand_like(data[:, :1])
    x_t = (1 - t) * z + t * data
    return F.mse_loss(model(x_t, t), data - z)
```

### 1.2 生成时，只知道起点

从新的噪声出发，求解 $dY_t/dt=v_\theta(Y_t,t)$。用 $Y_t$ 区分生成轨迹和训练时构造的 $X_t$。把区间等分成 $K$ 步，Euler 更新为

$$
Y_{(k+1)/K}=Y_{k/K}+\frac1K v_\theta(Y_{k/K},k/K).
$$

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

训练时为每条直线指定了终点。推理时只给起点，究竟会走到哪里，取决于沿途遇到的速度。

## 2. 两条直线相交，网络听谁的？ {#paths}

| 噪声 $Z$ | 数据 $X$ | 中点 $X_{0.5}$ | 速度标签 $X-Z$ |
| --- | --- | --- | --- |
| $-1$ | $2$ | $0.5$ | $3$ |
| $3$ | $-2$ | $0.5$ | $-5$ |

如果训练集只有这两条等权路径，网络在交点输出 $-1$ 时平方误差最小。真实数据里，经过同一位置的路径有许多条，它们的权重也不同。最优输出是条件均值 $\mathbb E[X-Z\mid X_t=x]$。

<iframe src="../../assets/paths.html" title="示例训练直线与双峰边缘速度场的生成轨迹" loading="lazy" style="width:100%;height:466px;border:0;border-radius:12px"></iframe>

两图横轴是时间，纵轴是位置。上图展示手选的示例配对，下图对[第 1 篇](basics.md)双峰分布的解析速度场做数值积分。高亮线从同一噪声出发。拖到 $t=1$，初始位置 $-1$ 在上图被指定去右峰，在下图却留在左侧。

**模型需要复现的是各时刻的分布。** 对于独立随机配对，某个噪声这次恰好配到哪张图片，并没有要求模型记住的语义。图中少量直线只用于说明交叉现象，理论上的分布一致性针对总体采样。

## 3. Continuous Normalizing Flow 怎样搬运概率？

### 3.1 区分三个对象

| 对象 | 记号 | 回答的问题 |
| --- | --- | --- |
| 概率路径 | $p_t(x)$ | 时刻 $t$，整群样本分布在哪里？ |
| 速度场 | $v_t(x)$ | 此刻经过位置 $x$ 的粒子往哪里走？ |
| 流映射 | $\phi_t(z)$ | 从 $z$ 出发的粒子走到了哪里？ |

给定速度场，流映射满足

$$
\frac{d}{dt}\phi_t(z)=v_t(\phi_t(z)),\qquad \phi_0(z)=z.
$$

令 $Y_t=\phi_t(Z)$。当 $Z$ 在高斯分布上取样，所有 $Y_t$ 的分布就是这个流产生的边缘分布。在速度场足够光滑、正反向解均存在且唯一时，从不同起点出发的解不能同一时刻相遇。否则从相遇点反向积分会得到两个起点，违反唯一性。

### 3.2 连续性方程（Continuity Equation）

先看一维区间 $[a,b]$。概率密度乘以速度得到概率通量 $j_t(x)=p_t(x)v_t(x)$。区间内质量的变化率等于左端流入减去右端流出。

$$
\frac{d}{dt}\int_a^b p_t(x)\,dx
=j_t(a)-j_t(b)=-\int_a^b\partial_x j_t(x)\,dx.
$$

因为任意区间都成立，可以得到局部方程。推广到多维，空间导数换成散度：

$$
\boxed{\partial_t p_t(x)=-\nabla_x\cdot(p_t(x)v_t(x)).}
$$

例如一维速度 $v(x)=x$ 让正负两侧的样本向外散开。区间长度随时间增长，原来落在其中的概率质量随之摊薄。知道速度场及初始分布后，就有了描述密度演化的方程。

### 3.3 沿轨迹计算密度

$\partial_t p_t(x)$ 固定位置看密度变化，$d p_t(Y_t)/dt$ 则跟着粒子走。使用链式法则：

$$
\begin{aligned}
\frac{d}{dt}p_t(Y_t)
&=\partial_t p_t+v_t\cdot\nabla p_t\\
&=-\nabla\cdot(p_tv_t)+v_t\cdot\nabla p_t\\
&=-p_t\nabla\cdot v_t.
\end{aligned}
$$

右侧各项都在 $Y_t$ 处求值。密度为正时，两边除以 $p_t$ 得到瞬时变量替换公式：

$$
\boxed{\frac{d}{dt}\log p_t(Y_t)=-\nabla\cdot v_t(Y_t).}
$$

对刚才的 $v(x)=x$，散度为 1，所以沿轨迹的密度会乘以 $e^{-t}$，正好抵消长度的 $e^t$ 倍扩张。

### 3.4 为什么不直接最大化似然？

给定真实样本 $x$，设 $Y_1=x$，用模型反向积分找到 $Y_0$。由于起点的高斯密度已知，可以算出模型对 $x$ 的对数密度：

$$
\log p_\theta(x)=\log p_0(Y_0)
-\int_0^1\nabla\cdot v_\theta(Y_t,t)\,dt.
$$

这样训练 CNF，通常要在每次更新中求解 ODE、计算或估计散度，并对求解过程求梯度。Flow Matching 改用速度回归，训练时只需随机访问路径上的一个点。采样和需要评估似然时仍可求解 ODE。

## 4. 从条件路径到边缘速度场

### 4.1 固定一个数据点

设数据端点为 $X=y$。由于 $Z$ 为标准高斯，线性插值给出一条已知的条件概率路径。对 $0\le t < 1$，

$$
p_t(x\mid y)=\mathcal N(x;ty,(1-t)^2I).
$$

这团高斯的中心从原点移动到 $y$，标准差逐渐缩小。给定当前位置 $x$ 和终点 $y$，可以反推出起点 $z=(x-ty)/(1-t)$，因此条件速度为

$$
u_t(x\mid y)=y-z=\frac{y-x}{1-t}.
$$

训练时直接计算 $X-Z$ 就能避免接近终点时除以很小的数。这里的 **Conditional** 指推导速度标签时固定了数据端点。网络输入仍然只有位置和时间，无需把答案 $y$ 交给模型。

### 4.2 对所有终点求平均

让 $y$ 来自数据分布。根据全概率公式，

$$
p_t(x)=\int p_t(x\mid y)\,p_{\mathrm{data}}(dy).
$$

这条路径从 $p_0=\mathcal N(0,I)$ 出发，随 $t\to1$ 趋向数据分布。若只有 $N$ 条观测，将积分换成 $N$ 个条件高斯的等权混合即可。

要计算某个位置的速度，还要问「看到 $x$ 之后，哪个终点更可能？」对于有限数据集，答案可以写成

$$
w_i(x,t)=\frac{p_t(x\mid x_i)}{\sum_j p_t(x\mid x_j)},
\qquad
u_t(x)=\sum_i w_i(x,t)\,u_t(x\mid x_i).
$$

当 $t$ 接近 1 且 $x$ 位于右峰时，右侧样本贡献更多。每一步都遍历完整数据集代价很高。下一节会看到，训练时甚至不需要显式计算这些权重。

### 4.3 为什么平均速度能搬运正确的分布？

对于每个固定的终点，条件密度和条件速度满足连续性方程。把这些方程按数据分布求平均，在可交换积分与微分的条件下得到

$$
\begin{aligned}
\partial_t p_t(x)
&=-\nabla\cdot\int p_t(x\mid y)u_t(x\mid y)\,p_{\mathrm{data}}(dy)\\
&=-\nabla\cdot\left(p_t(x)
\underbrace{\mathbb E[u_t(x\mid X)\mid X_t=x]}_{u_t(x)}\right).
\end{aligned}
$$

括号里的量就是所有条件路径汇总后的概率通量。边缘速度保留了这个通量，所以即使具体粒子的去向变了，整体的密度变化仍然正确。在相同初始分布和解唯一的条件下，沿该速度场积分就能复现目标概率路径。

## 5. 为什么 CFM 与 FM 给出相同的梯度？ {#cfm}

记输入为 $A=(X_t,t)$，可观测的速度标签为 $B=X-Z$，边缘速度为 $U=\mathbb E[B\mid A]$。

| 训练目标 | 回归标签 | 训练时能直接取得吗？ |
| --- | --- | --- |
| Flow Matching（FM） | 边缘速度 $U$ | 通常不能，需要对可能的终点做后验平均 |
| Conditional Flow Matching（CFM） | 单对样本的速度 $B$ | 可以，从采样结果相减得到 |

在相同且不依赖 $\theta$ 的采样方案下，把 CFM 的误差拆成两部分：

$$
\begin{aligned}
\mathcal L_{\mathrm{CFM}}
&=\mathbb E\|v_\theta(A)-U+U-B\|^2\\
&=\mathbb E\|v_\theta(A)-U\|^2+\mathbb E\|U-B\|^2\\
&\quad+2\mathbb E[(v_\theta(A)-U)^\top(U-B)].
\end{aligned}
$$

给定 $A$，第一个因子已经确定，第二个因子的条件均值为 $U-\mathbb E[B\mid A]=0$。因此交叉项为零。

$$
\boxed{\mathcal L_{\mathrm{CFM}}=\mathcal L_{\mathrm{FM}}
+\underbrace{\mathbb E\|U-B\|^2}_{\text{与模型参数无关}}}
$$

$$
\nabla_\theta\mathcal L_{\mathrm{CFM}}
=\nabla_\theta\mathcal L_{\mathrm{FM}}.
$$

回到第 2 节的交点。若两个速度标签 $3$ 和 $-5$ 等可能，网络输出 $a$ 时的条件损失为

$$
\tfrac12(a-3)^2+\tfrac12(a+5)^2=(a+1)^2+16.
$$

即使已经学到正确速度 $-1$，CFM 损失仍有 16。**相等的是期望梯度，单个批次的梯度会有波动。** 这也解释了为什么不能用训练损失是否降到零来判断生成质量。

## 6. 双峰实验：同一个速度场，少走几步会怎样？ {#experiment}

<iframe src="../../assets/flow.html" title="双峰分布的流匹配与 Euler 积分实验" loading="lazy" style="width:100%;height:395px;border:0;border-radius:12px"></iframe>

先保持生成进度为 100%，把积分步数调到 1，再调到 32。然后固定 32 步，拖动时间查看中间分布。图中曲线是目标密度，柱形是固定初始样本经过 Euler 积分得到的直方图。

这里无需训练网络。对第 1 篇的高斯混合，给定方向 $C=\pm1$，中间分布的均值为 $2tC$，方差为 $D=(1-t)^2+0.09t^2$。由两个分量的密度比可算出

$$
m=\mathbb E[C\mid X_t=x]=\tanh(2tx/D).
$$

在每个分量内对联合高斯做条件回归，再按方向概率加权，得到图中使用的精确速度

$$
v^*(x,t)=2m+\frac{0.09t-(1-t)}{D}(x-2tm).
$$

**一步生成为什么会塌到零？** 起点 $t=0$ 时，速度恰好为 $-x$。若用一个长度为 1 的 Euler 步，所有样本都变成 $x-x=0$。即使模型完全准确，求解器仍然可能丢掉两个峰。

## 7. Rectified Flow 与 Reflow {#reflow}

独立配对下的直线插值是 Rectified Flow 常用的起点。固定数据端点时，把高斯送往单个点的直线路径也称为条件最优传输路径（Cond-OT）。这并不保证独立抽取的噪声和数据构成两个分布间的全局最优配对。

### 7.1 保留终点分布，改变配对方式

第一次训练时，噪声 $Z$ 与数据 $X$ 独立。训练完一个速度场后，可以用它重新构造样本对：

1. 采样噪声 $Z$，用足够细的步长运行教师 ODE，得到终点 $\hat X=\phi_1(Z)$。
2. 固定这对端点，构造新直线 $\tilde X_t=(1-t)Z+t\hat X$。
3. 用 $\hat X-Z$ 作为新速度标签，重新训练一个速度场。

<iframe src="../../assets/paths.html#reflow" title="教师 ODE 的弯曲轨迹与 Reflow 重新配对的直线" loading="lazy" style="width:100%;height:466px;border:0;border-radius:12px"></iframe>

这次两图有相同的起点和终点。拖到中间，比较教师的弯曲轨迹与新训练直线。下图展示**重新构造的监督路径**，没有训练第二个网络。

### 7.2 为什么重新配对有助于少步生成？

在这个一维例子里，具有唯一解的教师 ODE 保持样本的左右顺序。把有序的起点和终点直接连起来，中途也不会交叉。给定位置与时间后，直线速度不再有前面那种多解冲突。若学生精确学到这个场，从起点走一个完整 Euler 步就能到达对应终点。

高维任务中没有统一的左右顺序，学生也会有拟合误差。Reflow 的新终点来自教师，教师漏掉的模式也可能被继承。比较前后效果时，应固定网络调用预算，同时检查两峰占比和峰内方差。

## 8. Diffusion 与 Flow Matching 如何联系？

### 8.1 同一条路径，可以预测不同的量

对一般的高斯插值 $X_t=\alpha_t X+\sigma_t Z$，条件速度为 $\dot\alpha_t X+\dot\sigma_t Z$。先确定路径和时间方向，再讨论换算。这里继续用线性路径 $\alpha_t=t,\ \sigma_t=1-t$。

沿本篇的直线路径，$X_t-t(X-Z)=Z$。给定 $X_t=x$ 做条件平均，在 $0 < t < 1$ 时有

$$
v^*(x,t)=\frac{x-\mathbb E[Z\mid X_t=x]}{t}
=\frac{x+(1-t)s_t(x)}{t}.
$$

第二个等号来自[上一篇的 Denoising Score Matching](score.md#dsm)。这组系数只适用于这里的插值路径。

这些公式只在对应的时间区间使用。把噪声预测误差除以 $t$ 会放大起点附近的误差，因此输出可以代数换算，并不意味着各种参数化下的未加权 MSE 会产生相同训练效果。

### 8.2 从随机扩散到确定性的 Probability Flow ODE

沿原扩散过程的**加噪时间** $s$，设 $dX_s=f(X_s,s)ds+g(s)dW_s$。当扩散系数只依赖时间时，Fokker–Planck 方程可改写为

$$
\begin{aligned}
\partial_s p_s
&=-\nabla\cdot(f p_s)+\tfrac12g(s)^2\Delta p_s\\
&=-\nabla\cdot\left[
p_s\left(f-\tfrac12g(s)^2\nabla\log p_s\right)\right].
\end{aligned}
$$

第二行正是第 3 节的连续性方程。读出速度场，就得到概率流 ODE：

$$
\frac{dY_s}{ds}=f(Y_s,s)-\tfrac12 g(s)^2\nabla\log p_s(Y_s).
$$

在精确 Score 和合适的正则条件下，这个 ODE 与原 SDE 具有相同的逐时刻边缘分布。生成时从高噪声端向低噪声端积分。若改用递增的生成时间 $t=1-s$，速度也要变号。

[课件最后几页](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=55)回到似然评估。扩散模型可以通过变分下界评估对数似然，也可以对相应的概率流 ODE 使用第 3 节的密度公式。后一种方法评估的是该 ODE 模型的密度，实际精度还取决于数值积分与散度估计。

## 9. 回到最初的问题

| 最初的疑问 | 关键结论 |
| --- | --- |
| 不知道真实密度，标签从哪里来？ | 给噪声和数据构造插值，直接相减得到速度标签 |
| 交叉路径给出冲突标签，网络学到什么？ | 平方损失学到当前位置和时间下的条件平均速度 |
| 取平均会不会破坏分布？ | 对速度做后验平均保留了概率通量，直接对最终动作取平均则会丢掉模式 |
| 速度已经很准，生成为什么仍会失败？ | 离散积分可能跨过速度变化快的区间，可以改进求解器或重新配对 |

把条件观测 $o$ 加进网络，再把标量 $X$ 换成整段动作，就得到 [CS285 的 Flow Matching Policy](../../cs285/lecture/imitation-learning.md#flow-matching)。积分中的时间表示生成进度，机器人执行动作的时间仍然停在当前帧。

---

[课程首页](../index.md) · 下一篇 [Sampling & Acceleration](sampling.md)
