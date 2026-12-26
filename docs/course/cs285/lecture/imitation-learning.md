---
title: Imitation Learning & Flow Policies
topics:
  - rlhf
  - aigc
  - agent
comments: false
---

# 01 · Imitation Learning & Flow Policies

[UC Berkeley CS 185/285 · Spring 2026](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/) · [Lecture 1 · Introduction][l1] · [Lecture 2 · Behavioral Cloning][l2] · [Lecture 3 · Behavioral Cloning Part 2][l3]

在 Push-T 里，机器人要用推杆把 T 形块推到目标轮廓上。看完一批成功示范后，它已经能在测试集上准确预测专家的下一步动作。可一旦让它自己操作，推杆偶尔偏一点，接下来就越推越远。

**如果每一步都学得很准，为什么整条轨迹还是会失败？**

先把两个容易混淆的问题分开。机器人偏离示范后，可能从没见过眼前的局面。即使回到熟悉的位置，专家也可能有两种合理的推法，模型却只学会了取平均。

```mermaid
flowchart TD
    A[Expert Demonstrations] --> B[Behavioral Cloning]
    B --> C[策略会走到哪些状态？]
    B --> D[同一观测下能做哪些动作？]
    C --> E[Distribution Shift]
    E --> F[Compounding Errors]
    F --> G[DAgger / 纠偏示范]
    D --> H[历史信息不足]
    D --> I[多峰动作分布]
    H --> J[History Conditioning]
    I --> K[Autoregressive / Flow Matching]
    K --> L[Action Chunking · 联合生成一段动作]
    style A fill:#285477,color:#fff
    style B fill:#285477,color:#fff
    style C fill:#875622,color:#fff
    style D fill:#875622,color:#fff
    style G fill:#246347,color:#fff
    style K fill:#246347,color:#fff
```

| Slides | 内容 | 核心问题 |
| --- | --- | --- |
| [L1 · 13–17][intro] | Sequential Decision Making | 动作为什么会影响下一次输入？ |
| [L2 · 3–12][bc] | Behavioral Cloning | 如何把一条示范变成监督学习样本？ |
| [L2 · 13–21][shift]、[23–32][bound] | Distribution Shift | 单步错误怎样影响整条轨迹？ |
| [L2 · 33–38][dagger] | DAgger | 在谁访问的状态上请专家标注？ |
| [L3 · 5–8][history] | History & Causal Confusion | 加入历史为什么可能适得其反？ |
| [L3 · 9–12][multi]、[13–15][flow] | Expressive Policies | 如何从噪声生成多种合理的动作？ |
| [L3 · 16–18][chunk] | Action Chunking | 为什么把连续动作放在一起预测？ |
| [L3 · 19–23][data]、[24–32][goal] | Pre-training & Goal-conditioned BC | 一条失败轨迹能教会策略什么？ |

下文用 HW1 的 Push-T 贯穿各节。左右绕行和数值例子用于说明原理，页码对应原课件。

---

## 1. Behavioral Cloning {#behavioral-cloning}

### 1.1 从预测标签到预测动作

[L1 的决策循环][intro]可以写成下面这条链。相机提供观测，策略选择动作，动作改变环境，环境再产生下一帧图像。

$$
s_t \longrightarrow o_t
\xrightarrow{\pi_\theta} a_t,
\qquad s_{t+1}\sim p(\cdot\mid s_t,a_t).
$$

| 符号 | 含义 | Push-T 中的例子 |
| --- | --- | --- |
| $s_t$ | 环境状态 | 推杆与方块的位置、速度和方块朝向 |
| $o_t$ | 策略可见的观测 | 一帧俯视图，可能看不出运动方向 |
| $a_t$ | 动作 | 推杆下一步的目标位置 |
| $\pi_\theta(a_t\mid o_t)$ | 给定观测的动作分布 | 推杆接下来可能移向哪些位置 |

如果能直接读到完整状态，可以用 $s_t$ 作为策略输入。只有图像时，两帧看起来相同的画面可能对应不同的速度。这个区别会在第 4 节重新出现。

### 1.2 把示范拆成训练样本

[L2 的训练流程][bc]从记录专家操作开始。一条长度为 $T$ 的示范可以拆出 $T$ 对输入和标签。将多条示范合并成数据集 $\mathcal D_E$，最大化专家动作的条件似然，等价于最小化

$$
\mathcal L_{\mathrm{BC}}(\theta)
= -\mathbb E_{(o,a)\sim\mathcal D_E}
  [\log \pi_\theta(a\mid o)].
$$

离散动作可以用交叉熵。连续动作若假设 $\pi_\theta=\mathcal N(\mu_\theta(o),\sigma^2 I)$，且方差固定，单个样本的损失就是

$$
-\log\pi_\theta(a\mid o)
=\frac{1}{2\sigma^2}\|a-\mu_\theta(o)\|^2+C.
$$

这解释了为什么 HW1 可以从 MSE 开始。训练时只需知道专家做了什么，无须为每一步设计奖励。部署时却有一个变化，**下一帧由模型刚才的动作决定**。

## 2. 一次偏差为什么会影响后面很多步？ {#distributional-shift}

### 2.1 两种测试方式

沿用 [L2 的驾驶例子][shift]。专家几乎总在车道中央，模型学会了在中央保持直行。现在车向右偏了半米，模型需要先向左修正，再回正方向盘。这两次调整在完美驾驶的数据里可能很少出现。

| 评估方式 | 下一帧来自哪里？ | 能发现什么问题？ |
| --- | --- | --- |
| Held-out loss | 预先录好的专家轨迹 | 在专家常见的输入上，动作预测是否准确 |
| Closed-loop rollout | 当前策略实际执行后的环境 | 偏离轨迹后能否恢复，最终能否完成任务 |

把专家和学习策略在第 $t$ 步的状态分布记作 $d_E^t$ 和 $d_\pi^t$。即使初始分布相同，动作上的细小差异也可能让后续的 $d_\pi^t$ 逐渐偏离 $d_E^t$。

### 2.2 二次项从哪里来？

下面用首次出错的时间解释 [L2 第 25–32 页的上界][bound]。假设状态完全可见，专家动作确定，每步与专家不一致记一次错误。在专家状态分布上，每一步的平均错误率都不超过 $\epsilon$。

让两条轨迹从同一初始状态出发，在动作相同时共享环境随机性。第一次动作分歧之前，它们访问相同的状态。因此，前 $t$ 步至少出现一次分歧的概率，至多是专家轨迹上这 $t$ 个出错事件的概率之和。

$$
P(\text{首次分歧发生在第 }t\text{ 步或之前})
\leq \min(1,t\epsilon).
$$

最坏情况下，一旦偏离，剩下每一步都可能犯错。第 1 步出错会影响至多 $T$ 步，最后一步出错只影响一步。记整条轨迹上的错误次数为 $N_T$，则

$$
\mathbb E[N_T]
\leq \sum_{t=1}^T \min(1,t\epsilon)
\leq \min\left(T,\frac{T(T+1)}{2}\epsilon\right).
$$

例如 $T=100$、$\epsilon=0.01$。始终在专家数据上测试，100 步的期望错误数至多为 1。让策略自己跑，上面的界却允许达到 50.5。**50.5 是上界，不能拿它预测实际错误次数。** 如果两步就能回到车道中央，第一次错误的影响会短得多。

这也解释了课件里的反直觉现象。有少量偏差、随后成功纠正的示范，有时比全程完美的示范更有用。前者展示了怎样回来。

## 3. DAgger 如何补上缺失的示范？

[L2 的 Dataset Aggregation][dagger] 把“谁负责走到这里”和“谁提供正确动作”分开。

```mermaid
flowchart LR
    A[已有示范] --> B[训练策略]
    B --> C[运行策略并记录观测]
    C --> D[专家为访问到的观测标注动作]
    D --> E[合并新旧样本]
    E --> B
    style C fill:#875622,color:#fff
    style D fill:#246347,color:#fff
```

假设推杆已经滑到方块背面。学习策略想继续向前推，专家建议先退开。训练集要加入的是 **背面的观测与退开动作**。如果只保存学习策略实际执行的错误动作，再训练一轮就会强化这个错误。

若最终策略在**自己实际访问的分布**上，平均每步与专家不一致的概率能控制在 $\epsilon$ 以内，那么按期望的线性性，累计错误数至多为 $T\epsilon$。这里换了评估分布。仅凭原来的 BC 验证误差，无法推出这个结论。

| 采集方式 | 专家要做什么？ | 容易遗漏什么？ |
| --- | --- | --- |
| BC | 自己完成任务 | 学习策略才会遇到的偏差 |
| DAgger | 为策略访问的状态提供参考动作 | 标注成本高，危险状态难以实际采集 |
| Human Intervention | 在需要时接管并演示恢复 | 接管前已经出现、却未被标注的小偏差 |

[L2 第 38 页][intervention]留下的问题是，接管能否获得相同保证？如果人总在快撞上时才接管，模型可能只学会紧急刹车，仍然不知道更早该怎样调整方向。

## 4. 加入历史信息就够了吗？

[L3 第 5–8 页][history]讨论了两种看似相反的情况。

- **缺少信息。** 单帧看不出方块正向左滑还是向右滑。输入最近几帧，策略就能根据位移判断运动方向。
- **因果混淆（Causal Confusion）。** 专家连续几步的动作通常很相似。若历史中包含上一动作，模型可能学会复制它。离线预测很准，到了该转向的瞬间却仍然直行。

可以做一个小实验。在相同的起点上，分别运行单帧策略和带历史的策略，专门记录接触方块、转向和松开这几个时刻。若加入历史只降低了平均损失，却让转向变迟，就值得检查模型是否过度依赖上一动作。

## 5. 为什么普通回归学不会左右绕行？ {#generative-policies}

假设推杆需要绕开障碍。把横向位移简化为一个数，向左为 $-1$，向右为 $+1$，两种示范各占一半。预测值 $u$ 的平均平方误差为

$$
\tfrac12(u+1)^2+\tfrac12(u-1)^2=u^2+1.
$$

最优解是 $u=0$，恰好朝向障碍。即使模型容量无限，最小化点预测 MSE 仍会得到条件均值。固定方差的单高斯即使改用采样，也只会围绕中间位置形成一个峰。

[L3 第 9–12 页][multi]从动作分布的表示方式入手。假设动作有 $d$ 个维度，每维分成 $B$ 个区间。

| 表示方式 | 如何产生动作？ | 代价 |
| --- | --- | --- |
| 联合离散化 | 每种动作组合对应一个类别 | 类别数为 $B^d$ |
| 自回归离散化 | 先采样第一维，再根据已选各维采样下一维 | 保留维度间依赖，但需要依次解码，仍有量化误差 |
| 连续生成策略 | 从随机噪声出发，经过多步变换生成连续动作 | 推理时需要多次调用网络 |

自回归的关键在于条件依赖。先选定从左边绕，再生成与左绕相容的纵向位移，就不容易把两条路线各取一半。

## 6. Flow Matching 怎样生成动作？ {#flow-matching}

### 6.1 构造一条已知速度的路径

跟着 [L3 第 14–15 页][flowtrain]，固定环境时刻 $t$ 的观测 $o_t$。用 $\tau\in[0,1]$ 表示生成过程的进度。积分期间机器人还没动，环境时间 $t$ 保持不变。

取一个专家动作 $x_1=a_t$，独立采样同形状的高斯噪声 $x_0\sim\mathcal N(0,I)$。连接这两个端点，得到

$$
x_\tau=(1-\tau)x_0+\tau x_1,
\qquad
\frac{d x_\tau}{d\tau}=x_1-x_0.
$$

例如 $x_0=-0.6$、$x_1=1$，在 $\tau=0.25$ 时，网络看到的位置是 $-0.2$，监督信号是速度 $1.6$。速度标签可以直接算出，训练时无需把路径完整走一遍。

### 6.2 为什么这里又能用 MSE？

$$
\mathcal L_{\mathrm{FM}}=
\mathbb E_{(o_t,x_1),x_0,\tau}
\left[\left\|v_\theta(o_t,x_\tau,\tau)-(x_1-x_0)\right\|^2\right].
$$

两种 MSE 都在学条件均值，区别在于条件和预测目标。

| | 输入 | 回归目标 |
| --- | --- | --- |
| 直接回归 | $o_t$ | 专家动作 |
| Flow Matching | $o_t,x_\tau,\tau$ | 当前生成位置上的速度 |

在左右绕行的例子里，接近终点时，位于左侧的样本更可能来自左绕示范，右侧同理。网络因此可以在两处给出不同速度。推理时从不同噪声出发，即使观测相同，也能得到不同动作。单条训练路径是直线，学到的平均速度场所产生的轨迹可以弯曲。

### 6.3 训练与采样

下面用 PyTorch 风格的伪代码对照两阶段。将动作展平为 `[batch, dim]`，每个样本独立采一个生成时间。

```python
# 训练一步，obs 和 action 来自同一批示范
x1 = action.flatten(1)
x0 = torch.randn_like(x1)
tau = torch.rand_like(x1[:, :1])
x = (1 - tau) * x0 + tau * x1
loss = ((model(obs, x, tau) - (x1 - x0)) ** 2).mean()
```

部署时没有专家终点。给定新观测，只能从噪声开始，用网络估计速度，再用 Euler 法更新位置。

$$
x_{k+1}=x_k+\frac{1}{K}v_\theta(o_t,x_k,k/K),
\qquad k=0,\ldots,K-1.
$$

这里的下标 $k$ 是离散积分步，$x_K$ 对应连续时间 $\tau=1$ 的生成结果。

```python
@torch.no_grad()
def sample(model, obs, action_dim, K):
    x = torch.randn(len(obs), action_dim, device=obs.device)
    for k in range(K):
        tau = x.new_full((len(obs), 1), k / K)
        x = x + model(obs, x, tau) / K
    return x
```

## 7. Action Chunking 为什么能让动作更连贯？ {#action-chunking}

即使每一步都能从左右两种模式里采样，重新采样也可能让推杆刚往左走一步，下一步又改向右。[L3 第 16 页][chunk]把生成对象换成一整段动作。

$$
A_t=(a_t,\ldots,a_{t+H-1})\sim\pi_\theta(\cdot\mid o_t).
$$

在上面的 Flow Matching 代码里，把 $x_1$ 换成展平的 $H\times d$ 维动作块即可。这样一次采样可以选出一条内部连贯的路线。Action Chunking 也能配合 MSE 使用，但对两条路线逐位置取平均的问题仍然存在。

下面把课件中执行完整动作块的方式扩展为只执行前 $m$ 步。以 $H=4$、$m=2$ 为例，字母表示两次不同的预测。

| 预测时刻 | $t$ | $t+1$ | $t+2$ | $t+3$ | $t+4$ | $t+5$ |
| --- | --- | --- | --- | --- | --- | --- |
| 观察 $o_t$ 后 | **A₁** | **A₂** | A₃ | A₄ | | |
| 观察 $o_{t+2}$ 后 | | | **B₁** | **B₂** | B₃ | B₄ |

粗体是实际执行的动作。如果 A₂ 已经碰到方块，新的观测会反映这次接触，B₁ 就能替代原计划中的 A₃。

**三个步数分别控制不同的事情。** $H$ 决定一次预测多远，$m$ 决定多久重新看一次环境，$K$ 决定生成一个动作块要做多少次积分。增大 $K$ 不会让机器人多执行一步。

## 8. 怎样让同一批数据教会策略更多任务？

### 8.1 从纠偏数据到预训练

[L3 第 19–23 页][data]重新讨论数据覆盖。驾驶时，可以让专家主动偏离后再回正，也可以用侧向相机模拟车辆偏离中心时的视角。后者还要配上相应的转向修正，否则模型看到偏移画面，标签却仍是直行。

更广泛的预训练数据可以提供不同物体、视角和操作方式的经验。面向具体任务的微调数据则要说明当前机器人怎样控制、怎样才算完成任务。判断还缺哪类数据，可以先回看失败轨迹，找到策略第一次做错决定时的画面。

### 8.2 Goal-conditioned BC 与目标重标注

[L3 第 26–30 页][relabel]提出一个问题。机器人想去 A，最后却到了 B。这条轨迹对“如何到 A”帮助有限，但它确实演示了一种到 B 的走法。

把轨迹终点 $s_T$ 当作实际达成的目标 $g$，给每一步都补上同一个目标标签，得到

$$
(s_0,g,a_0),\ldots,(s_{T-1},g,a_{T-1}),
\qquad g=s_T.
$$

训练 $\pi_\theta(a\mid s,g)$ 后，同一起点下通往不同终点的动作就有了区分依据。重复“采样目标、尝试执行、按实际终点重标注、重新训练”，可以利用原本会被丢弃的尝试。

课件问这里有哪两处分布偏移。一处是策略运行时访问的**状态**可能偏离示范，另一处是部署时指定的**目标**可能很少在训练中达成。若机器人从未到过 A，把去往 B 的轨迹都标成成功到达 B，也不会凭空产生到 A 的示范。

## 9. 回到 HW1，怎样定位一次失败？

| 观察到的现象 | 优先检查 | 可以做的对照 |
| --- | --- | --- |
| 同一张图上，预测动作总指向两条路线中间 | 动作分布是否多峰 | 固定观测，多次采样并画出动作终点，与 MSE 输出比较 |
| 单步方向合理，连续执行却左右摇摆 | 相邻动作是否协调 | 固定执行步数，比较单步预测和联合预测 |
| 方块被碰偏后，推杆还在执行旧计划 | 反馈是否太慢 | 固定预测长度，缩短每次执行的步数 |
| 在专家轨迹上很准，一旦偏离就无法恢复 | 示范是否覆盖偏离状态 | 从相同偏移量起步，比较加入纠偏示范前后的成功率 |

[HW1 · Imitation Learning](../lab/hw1-imitation-learning.md) 可以先对比 MSE 与 Flow Matching，再单独改变动作块的执行长度。分别记录验证损失和闭环成功率。两种训练损失的预测目标不同，数值不能直接比较。

到这里，策略的学习信号仍来自示范。假设机器人自己发现一种专家没演示过的推法，完成任务更快，该怎样提高这种行为的概率？下一节 [Policy Gradients & Actor-Critic](policy-gradients.md) 从轨迹回报出发回答这个问题。

## 延伸阅读

- [DAgger · Ross et al.](https://proceedings.mlr.press/v15/ross11a.html)
- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747)
- [Diffusion Policy](https://arxiv.org/abs/2303.04137)
- [ACT · Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware](https://arxiv.org/abs/2304.13705)

[l1]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-1.pdf
[intro]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-1.pdf#page=13
[l2]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf
[bc]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf#page=3
[shift]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf#page=13
[bound]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf#page=23
[dagger]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf#page=33
[intervention]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf#page=38
[l3]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf
[history]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=5
[multi]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=9
[flow]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=13
[flowtrain]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=14
[chunk]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=16
[data]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=19
[goal]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=24
[relabel]: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf#page=26
