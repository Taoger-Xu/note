---
title: 02B · Score Matching
topics: [aigc]
comments: false
---

# 02B · Score Matching

[CMU 10-799 · Lecture 4 原课件](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf) · [课程录像与阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

[DDPM](diffusion.md#noise-prediction) 从 ELBO 出发，最终让网络预测人为加入的 Noise。这一讲换一个起点：**如果算不出某个位置的 Probability Density，能否学会判断往哪个方向移动，附近的 Density 会增大？**

## 1. Score Function

令 $s(x)=\nabla_x\log p(x)$，这里对输入 $x$ 求导。假设我们能写出 $p(x)=e^{-E(x)}/Z$，但计算 Normalizing Constant $Z$ 需要在整个空间积分。由于 $Z$ 不依赖 $x$，

$$
s(x)=-\nabla_x E(x)-\nabla_x\log Z=-\nabla_x E(x).
$$

对一维 Gaussian，$s(x)=-(x-\mu)/\sigma^2$。若当前位置在中心右侧，Score 为负。离中心越远，指向中心的作用越强。

但在对称的双峰之间，$x=0$ 处的 Score 也为零，尽管那里可能是谷底。Score 描述的是局部变化，不能直接当作样本的 Probability Density。

## 2. Score Matching：没有真实 Score，怎样训练？

理想目标是让 $s_\theta$ 接近真实 Score：

$$
J(\theta)=\tfrac12\mathbb E_{p}\|s_\theta(X)-\nabla_x\log p(X)\|^2.
$$

展开后，交叉项包含 $\int s_\theta(x)^\top\nabla p(x)\,dx$。如果函数足够光滑，且边界项消失，Integration by Parts 可以把导数转到网络一侧：

$$
J(\theta)=\mathbb E_p\left[\tfrac12\|s_\theta(X)\|^2+
\nabla_x\cdot s_\theta(X)\right]+C.
$$

常数 $C$ 与网络参数无关。这给出了只依赖样本和网络的目标，但在高维图像上，精确计算 Divergence 仍然很贵。

## 3. Langevin Dynamics：为什么不能只沿 Score 走？

若只做 Gradient Ascent，样本会聚到峰顶，峰内的自然变化会消失。Langevin Dynamics 在每步加入随机扰动，例如取步长 $\eta$：

$$
X_{k+1}=X_k+\eta s_\theta(X_k)+\sqrt{2\eta}\,Z_k,
\qquad Z_k\sim\mathcal N(0,I).
$$

在合适的正则条件下，使用真实 Score 的连续过程以目标分布为 Stationary Distribution。有限步离散更新仍会引入误差。

双峰例子还有一个困难。两峰之间几乎没有训练数据，那个区域的 Score 容易估错。即便局部方向准确，样本也可能始终停在一侧，难以恢复两峰的相对权重。

## 4. Denoising Score Matching {#dsm}

### 4.1 从已知的 Conditional Score 构造标签

给原图加入 Gaussian Noise，统一写成

$$
X_t=a_t X_0+b_t\epsilon,\qquad
\epsilon\sim\mathcal N(0,I),\quad b_t>0.
$$

虽然不知道 $p_t(x)$，但固定原图后，$q_t(x\mid x_0)=\mathcal N(a_t x_0,b_t^2 I)$ 已知。因此

$$
\nabla_x\log q_t(x\mid x_0)
=-\frac{x-a_t x_0}{b_t^2}=-\frac{\epsilon}{b_t}.
$$

### 4.2 为什么这个标签能学到 Marginal Score？

从 $p_t(x)=\int q_t(x\mid x_0)p_{\rm data}(dx_0)$ 出发，把导数移入积分，再除以 $p_t(x)$：

$$
\begin{aligned}
\nabla_x\log p_t(x)
&=\int \nabla_x\log q_t(x\mid x_0)
\frac{q_t(x\mid x_0)}{p_t(x)}p_{\rm data}(dx_0)\\
&=\mathbb E\left[-\epsilon/b_t\mid X_t=x\right].
\end{aligned}
$$

MSE 的最优预测正是这个 Conditional Mean。于是最优 Noise Predictor 与 Score 满足

$$
\boxed{s_t(x)=-\epsilon^*(x,t)/b_t.}
$$

举例来说，若 $b_t=0.5$，网络预测 Noise 为 $0.3$，对应 Score 就是 $-0.6$。在同一条路径上，从 Noise MSE 改写成 Score MSE 会多出 $b_t^2$ 的权重。

### 4.3 为什么要用多个 Noise Level？

[DDPM 双峰实验](diffusion.md#forward)里，大量 Noise 让原本相隔很远的两个峰重叠。先在平滑的分布中移动，再逐渐恢复局部细节，可以缓解不同区域之间难以切换的问题。Annealed Langevin Dynamics 按 Noise 从大到小安排多个阶段，每个阶段执行若干次 Langevin 更新。

| 方法 | $a_t$ | $b_t$ | 学习信号 |
| --- | --- | --- | --- |
| NCSN | $1$ | $\sigma_t$ | Noise-conditioned Score |
| DDPM | $\sqrt{\bar\alpha_t}$ | $\sqrt{1-\bar\alpha_t}$ | Noise Prediction |

这两种方法采用不同的加噪路径。预测目标之间能换算，不意味着它们在同一时刻看到的样本分布相同。

## 5. 从离散时间到 Score SDE

设 Forward SDE 为 $dX=f(X,t)\,dt+g(t)\,dW$，其中扩散系数只依赖时间。令 $s_t=\nabla_x\log p_t$。下表均按原始时间从高噪声端向低噪声端积分，$dt < 0$。

| 方法 | Drift | 随机项 |
| --- | --- | --- |
| Reverse SDE | $f-g^2s_t$ | 每维 Standard Deviation 为 $g\sqrt{\lvert dt\rvert}$ |
| Probability Flow ODE | $f-\tfrac12g^2s_t$ | 无 |

在真实 Score 和精确积分等条件下，两者逐时刻的 Marginal Distribution 相同，单条轨迹可以不同。ODE 的随机性来自初始条件。既然确定性的 Velocity Field 也能实现生成，能否绕开 Score，直接回归速度？这就是下一篇的起点。

### Lecture 4 · Slides

| 原课页码 | 内容 |
| --- | --- |
| [11–20](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=11) | Score Function 与 Score Matching |
| [21–30](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=21) | Langevin Dynamics 与低密度区域的困难 |
| [31–41](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=31) | Noise Conditioning 与 Annealed Langevin Dynamics |
| [42–46](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=42) | NCSN 与 DDPM |
| [47–53](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=47) | Continuous Time 与 Score SDE |

Probability Flow ODE 的推导见 [Lecture 5 第 53–54 页](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture5_Flow.pdf#page=53)。

---

[课程首页](../index.md) · 上一篇 [DDPM](diffusion.md) · 下一篇 [Flow Matching](flow.md)
