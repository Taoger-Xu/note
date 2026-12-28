---
title: 05 · Controllable Generation
topics: [aigc]
comments: false
---

# 05 · Controllable Generation

[Lecture 7 · Guidance](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture7_Guidance.pdf) · [L8 机器人讨论与录像索引](https://kellyyutonghe.github.io/10799S26/schedule/) · [Lecture 9 · 文生图](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture9_SOTA.pdf) · [L11 · Luma 嘉宾课](https://kellyyutonghe.github.io/10799S26/assets/slides/luma.pdf)

## 1. 能生成两条路，怎样指定其中一条？

假设相机发现左侧被堵住，希望机器人只从右侧绕过。无条件模型学的是 $p(x)$，现在想采样 $p(x\mid c)$，其中 $c$ 表示右绕。第 1 篇中，这对应从双峰混合切换到 $\mathcal N(2,0.3^2)$。

最简单的检查是重复生成 100 次，统计右绕比例。再计算这些右绕动作的标准差。若 100 次都输出完全相同的动作，方向正确，但丢掉了专家示范里的细微变化。

## 2. 两种引导方式

对带噪样本使用 Bayes 公式并对 $x$ 求梯度。

$$
\nabla_x\log p_t(x\mid c)=
\nabla_x\log p_t(x)+\nabla_x\log p_t(c\mid x).
$$

**Classifier Guidance** 利用分类器给出的第二项，把采样方向推向更符合条件的区域。分类器需要理解不同噪声强度下的输入，只见过清晰图像的分类器在早期可能给出不可靠的梯度。

**Classifier-Free Guidance（CFG）** 在训练时随机丢弃部分条件，让同一个网络可以给出有条件和无条件预测。记两者为 $v_c$ 与 $v_\varnothing$。

$$
v_{\rm cfg}=v_\varnothing+w(v_c-v_\varnothing).
$$

| 权重 | 若某点 $v_\varnothing=-0.4$、$v_c=0.6$ | 含义 |
| --- | --- | --- |
| 0 | $-0.4$ | 忽略条件 |
| 1 | $0.6$ | 常规条件预测 |
| 2 | $1.6$ | 沿条件差异继续外推 |

放大引导有时能提高条件命中率，也可能使生成结果过于集中。上述约定下 $w=1$ 已经完整使用条件。对比代码时要注意有些实现从条件预测起算额外增量。

## 3. 条件怎样进入真实系统？

| 场景 | 输入条件 | 生成对象 | 如何检查？ |
| --- | --- | --- | --- |
| Text-to-Image | 文本编码 | 图像潜变量 | 属性、数量与空间关系是否匹配 |
| Image Editing | 原图与编辑指令 | 修改后的图像 | 编辑区域是否改变，其他区域是否保留 |
| Robotics | 视觉、关节状态、任务指令 | 未来一段动作 | 执行后是否绕过障碍并到达目标 |

[L9 的文本条件部分](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture9_SOTA.pdf#page=29)把图像压缩和条件注入分开。编码器先把图像压到潜空间，生成网络在潜空间里去噪或预测速度，文本特征通过注意力等机制参与预测，最后由解码器还原像素。如果细小文字在编码和解码后已经模糊，单纯调大 CFG 很难解决这个瓶颈。

[L7 的 SDEdit 示例](https://kellyyutonghe.github.io/10799S26/assets/slides/Lecture7_Guidance.pdf#page=38)提供了另一种控制手段。先把原图加噪到某一时刻，再反向生成。起始噪声弱，原有结构通常保留得更多。噪声强，模型有更大空间改变内容。

## 4. 控制和加速能同时实现吗？

标准 CFG 在每个采样点需要两份预测，通常可以合并成一个批次。若只比较步数，会漏掉这部分计算。一个实用对照是比较 16 步普通条件生成和 8 步双分支 CFG，记录方向命中率、峰内方差与实际延迟。

[Luma 嘉宾课](https://kellyyutonghe.github.io/10799S26/assets/slides/luma.pdf#page=14)还介绍了用最大均值差异（MMD）比较样本集合。对双峰例子，只匹配均值无法区分两个峰和全零输出。合适的核函数可以让分布差异反映在更多尺度上。

---

[课程首页](../index.md) · 下一篇 [Discrete Generation](discrete.md)
