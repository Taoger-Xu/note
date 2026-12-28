---
title: 02 · Diffusion & Score
topics: [aigc]
comments: false
---

# 02 · Diffusion & Score

[Lecture 2 · DDPM](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture2_Diffusion.pdf#page=26) · [Lecture 4 · Score Matching](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=20) · [连续噪声尺度](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture4_Score.pdf#page=47)

## 1. 两个峰怎样变成一个峰？

本篇按扩散惯例，$x_0$ 是数据，$t$ 越大噪声越强。令 $\beta_t$ 为每一步注入的噪声方差，$\alpha_t=1-\beta_t$，$\bar\alpha_t=\prod_{i=1}^t\alpha_i$。每一步都用独立高斯噪声。

$$
x_t=\sqrt{\alpha_t}x_{t-1}+\sqrt{\beta_t}\epsilon_t.
$$

展开两步，原始数据的系数是 $\sqrt{\alpha_2\alpha_1}$，两项独立噪声的总方差是 $\alpha_2\beta_1+\beta_2=1-\alpha_2\alpha_1$。递推得到

$$
x_t=a_t x_0+b_t\epsilon,\quad
a_t=\sqrt{\bar\alpha_t},\quad b_t=\sqrt{1-\bar\alpha_t}.
$$

因此训练时可以随机挑一个时刻，直接合成带噪输入。

| $\bar\alpha_t$ | 两个分量的中心 | 各自的标准差 |
| --- | --- | --- |
| 1 | $\pm 2$ | 0.30 |
| 0.25 | $\pm 1$ | 0.88 |
| 0 | 0 | 1.00 |

最后一行表示完全加噪的极限。每一侧的方差都是 $0.09a_t^2+b_t^2$，两个中心向内移动，同时峰变宽。

## 2. 为什么预测噪声能去噪？

已知加入的 $\epsilon$，就能训练

$$
\mathcal L=\mathbb E\|\epsilon-\epsilon_\theta(x_t,t)\|^2.
$$

同一个 $x_t$ 可能由不同原图加噪得到。平方损失的最优预测是条件均值 $\mathbb E[\epsilon\mid x_t]$。在 $a_t>0$ 时，可以换算出干净样本的条件均值估计

$$
\hat x_0=\frac{x_t-b_t\epsilon_\theta(x_t,t)}{a_t}.
$$

噪声很强时，单次估计仍可能落在两峰之间。DDPM 用它确定反向一步的均值，再按反向方差采样，逐步解决左右选择的不确定性。

$$
\mu_\theta(x_t,t)=\frac{1}{\sqrt{\alpha_t}}
\left(x_t-\frac{\beta_t}{b_t}\epsilon_\theta(x_t,t)\right).
$$

例如使用固定后验方差时，取 $x_{t-1}=\mu_\theta+\sqrt{\tilde\beta_t}z$，其中 $\tilde\beta_t=\beta_t(1-\bar\alpha_{t-1})/(1-\bar\alpha_t)$，$z$ 是新采的标准高斯噪声，最后一步方差为零。

## 3. Score 和噪声预测是什么关系？

对条件高斯密度取对数再求导，得到

$$
\nabla_x\log p_t(x\mid x_0)=-\frac{x-a_t x_0}{b_t^2}=-\frac{\epsilon}{b_t}.
$$

对给定 $x$ 时可能的原始样本做后验平均，得到边缘分布的 Score：

$$
s_t(x)=\nabla_x\log p_t(x)
=-\frac{\mathbb E[\epsilon\mid x_t=x]}{b_t}.
$$

所以预测噪声可以换算成预测 Score。注意 $x=0$ 时，对称双峰的 Score 为零，尽管那里可能是谷底。沿固定密度做梯度上升无法保证按正确比例生成样本。

## 4. 同一组边缘分布，两种走法

对前向过程 $dX=f(X,t)dt+g(t)dW$，下表都从高噪声向低噪声积分，$dt<0$。

| 生成过程 | 漂移项 | 每步额外随机性 |
| --- | --- | --- |
| Reverse SDE | $f-g^2s_t$ | 有，噪声尺度为 $g\sqrt{\lvert dt\rvert}$ |
| Probability Flow ODE | $f-\tfrac12g^2s_t$ | 无 |

理想 Score 和精确积分下，两者逐时刻的分布相同，单条轨迹可以不同。ODE 中的随机性来自初始噪声。既然确定性的速度也能完成生成，能否直接训练速度？

---

[课程首页](../index.md) · 下一篇 [Flow Matching](flow.md)
