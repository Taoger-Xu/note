---
title: CMU 10-799
topics: [aigc]
comments: false
---

# CMU 10-799 · Diffusion & Flow Matching

假设机器人遇到一块障碍物。专家一半从左绕，一半从右绕。把两种动作取平均，机器人反而会撞上去。**怎样从一团简单的随机噪声里，采出一条合理的路线？**

这组笔记按问题重组 [CMU 10-799 · Spring 2026](https://kellyyutonghe.github.io/10799S26/) 的课程内容。前五篇用横向位移的双峰分布解释连续生成，最后一篇把左右选择写成离散符号，看看哪些方法还能沿用。

## Roadmap

[![从高斯噪声到双峰分布，比较噪声、Score 与速度预测，再学习采样加速、条件控制和离散生成](assets/cmu10799-roadmap.png)](assets/cmu10799-roadmap.svg)

点击图片查看矢量图。上半部分比较网络学习的量，下半部分按生成速度、条件和数据类型选择方法。

## 为什么有这么多种预测目标？

训练时我们手里有真实动作，可以人为加噪或构造中间位置。生成时手里只有噪声，必须靠网络估计下一步怎样走。

| 方法 | 给定中间位置和时间，网络估计什么？ | 生成时怎样用？ |
| --- | --- | --- |
| DDPM | 混入样本的噪声 | 估计反向转移的均值，逐步去噪 |
| Score-Based | 对数概率密度对位置的梯度 | 结合噪声日程，构造逆向 SDE 或概率流 ODE |
| Flow Matching | 经过该位置的样本的平均速度 | 沿速度场积分，把噪声搬到数据分布 |

在相同的高斯插值路径上，这三种量可以相互换算。换了路径、损失权重或采样器，即使使用同一网络结构，训练和生成效果也可能不同。

## Lecture

| 笔记 | 核心问题 | 原课讲次 |
| --- | --- | --- |
| [01 · Generative Modeling](lecture/basics.md) | 为什么最小平方误差会把左右两条路平均掉？ | L1 |
| [02 · Diffusion & Score](lecture/diffusion.md) | 已知怎样加噪，如何学会反向生成？ | L2、L4 |
| [03 · Flow Matching](lecture/flow.md) | 单条训练路径是直线，生成轨迹为什么会弯曲？ | L5 |
| [04 · Sampling & Acceleration](lecture/sampling.md) | 怎样用更少的网络调用保住两个峰？ | L6、L10 |
| [05 · Controllable Generation](lecture/guidance.md) | 如何指定绕行方向，又保留动作多样性？ | L7–L9、L11 |
| [06 · Discrete Generation](lecture/discrete.md) | 如果只能输出左、右等符号，速度如何定义？ | L12–L13 |

想接着 [CS285 的 Flow Policies](../cs285/lecture/imitation-learning.md#flow-matching) 学习，可以先看第 3 篇的推导和交互实验。关注推理效率，可以对照第 4 篇的采样预算与第 5 篇的引导开销。

## 课程资料

[课程概览](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture0_Overview.pdf) · [完整课表、视频和阅读材料](https://kellyyutonghe.github.io/10799S26/schedule/)

六篇按主题编号。原课 L3 的 Modal 训练与部署实践可从课表单独查看。双峰例子与交互实验是为这组笔记设计的教学示例。
