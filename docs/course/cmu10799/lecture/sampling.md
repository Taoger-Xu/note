---
title: 04 · Sampling & Acceleration
topics: [aigc]
comments: false
---

# 04 · Sampling & Acceleration

[Lecture 6 · 快速采样](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture6_Fast.pdf) · [DDIM](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture6_Fast.pdf#page=14) · [Lecture 10 · 渐进蒸馏](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture10_Distillation.pdf#page=12) · [Flow Maps](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture10_Distillation.pdf#page=42)

## 1. 为什么不能把 32 步直接改成 1 步？

回到[双峰实验](flow.md#experiment)。起点 $x=1$ 的样本应当向右峰移动，但初始速度为 $-1$。最初的一小段时间里，噪声尺度缩小，样本先向中心收缩，随后两峰分开。一次 Euler 更新只利用了最初的速度。

以 $v(x,t)$ 表示上篇的精确速度，步长为 $h$。两种常见方法分别是

$$
\begin{aligned}
k_1 &= v(x,t),\
x_{\rm Euler} &= x+h k_1,\\
k_2 &= v(x+h k_1,t+h),\
x_{\rm Heun} &= x+\tfrac h2(k_1+k_2).
\end{aligned}
$$

Heun 先试走一步，用终点速度修正平均方向。对足够光滑的场，Euler 的全局误差为 $O(h)$，Heun 为 $O(h^2)$。这些阶数描述小步长下的趋势，单个大步仍可能很差。

## 2. 比步数还是比调用次数？

NFE（Number of Function Evaluations）记录速度场求值次数。假设每次求值调用一次网络，预算为 16 次。

| 方案 | 步数 | 每步求值 | 可以检验什么？ |
| --- | --- | --- | --- |
| 均匀 Euler | 16 | 1 | 基线 |
| 均匀 Heun | 8 | 2 | 端点修正是否值得减少步数？ |
| 非均匀 Euler | 16 | 1 | 在速度变化快的区间增加采样点是否有效？ |

固定同一批初始噪声，比较左右占比、峰内标准差与中间区域的样本数。实际部署还要记录耗时，批量执行和内存开销都会影响延迟。

## 3. 利用扩散过程的结构

回到[DDPM](diffusion.md) 的记号 $x_t=a_t x_0+b_t\epsilon$。对于更干净的时刻 $s < t$，确定性 DDIM 更新为

$$
\hat x_0=(x_t-b_t\hat\epsilon)/a_t,
\qquad x_s=a_s\hat x_0+b_s\hat\epsilon.
$$

一次网络预测可用于跨到更早的噪声水平。跨得太远时，当前估计可能无法代表整段变化。DPM-Solver 进一步利用扩散 ODE 的半线性结构，解析处理线性部分，集中近似随网络输出变化的积分。

## 4. 能不能直接学习终点？

设 $F_{s,t}(x)$ 表示把时刻 $s$ 的点沿 ODE 移到时刻 $t$。它满足

$$
F_{s,s}(x)=x,\qquad F_{s,u}(x)=F_{t,u}(F_{s,t}(x)).
$$

| 方法 | 训练信号 | 推理时的选择 |
| --- | --- | --- |
| Progressive Distillation | 学生一步拟合教师连续两步的结果 | 逐轮将所需步数减半 |
| Consistency Model | 同一轨迹上不同位置应预测相同的数据端点，端点映射为自身 | 直接生成或多步细化 |
| Flow Map | 输入起止时间，学习有限时间内的移动结果 | 选择一次或多次跨越区间 |

双峰例子里，一步 Euler 学到的是起点切线的效果。若用足够精细的教师轨迹监督一步学生，输入 $1$ 的标签会落在右峰附近。训练目标改变后，一次调用才有机会跨过弯曲的路径。评估时还要看教师误差是否被学生继承。

---

[课程首页](../index.md) · 下一篇 [Controllable Generation](guidance.md)
