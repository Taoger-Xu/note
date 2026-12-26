# 02 · Policy, Value & Model

## Policy Gradient

课程资料 · [Stanford CS224R Spring 2026 · Policy Gradients](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf)

上一节课我们学习了 Imitation Learning，其核心是通过专家提供的动作标签，将决策问题转化为 Supervised Learning。

但是，如果我们没有专家数据，或者希望模型的能力超越专家，该怎么办？

假设现在有一个机器人，我们不知道如何控制它的每个关节才能行走，但是能够测量它向前行走的距离。

类似地，对于 LLM，我们不知道一道数学题的最佳推理过程，但是能够验证最终答案是否正确。

**如果只有 Reward，没有正确的 Action Label，如何直接优化 Policy？**

这就是本节课要解决的核心问题。

---

### 0. Roadmap

整节课可以归纳为一条非常清晰的演进路线。

```mermaid
flowchart TD
    A[Imitation Learning] --> B[没有 Expert Action]
    B --> C[Maximize Expected Return]
    C --> D[Policy Gradient]

    D --> E[Log-Derivative Trick]
    E --> F[REINFORCE]

    F --> G[High Variance]
    F --> H[Low Sample Efficiency]

    G --> I[Causality]
    I --> J[Reward-to-Go]
    G --> K[Baseline]
    K --> L[Advantage]

    H --> M[Off-Policy Learning]
    M --> N[Importance Sampling]
    N --> O[Policy Ratio]
    O --> P[Policy Constraint]

    J --> Q[Actor-Critic]
    L --> Q
    Q --> R[PPO]
    P --> R

    style A fill:#285477,color:#fff
    style D fill:#285477,color:#fff
    style F fill:#285477,color:#fff
    style G fill:#875622,color:#fff
    style H fill:#875622,color:#fff
    style Q fill:#246347,color:#fff
    style R fill:#246347,color:#fff
```

| Slides | 内容 | 核心问题 |
|---|---|---|
| [3–5](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=3) | From IL to RL | 为什么需要 RL？ |
| [6–8](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=6) | Online RL | 如何利用自身采样的数据学习？ |
| [9–12](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=9) | Policy Gradient | 如何对期望奖励求导？ |
| [13–15](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=13) | Reward-to-Go | 如何避免过去的奖励干扰当前决策？ |
| [16–18](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=16) | Baseline | 如何降低梯度方差？ |
| [19–20](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=19) | Implementation | 如何使用 Autograd 实现？ |
| [21–23](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=21) | Importance Sampling | 如何复用旧策略生成的数据？ |
| [24–26](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=24) | Off-Policy PG | 为什么需要限制 Policy 更新幅度？ |
| [27–29](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=27) | Summary | 如何引出 Actor-Critic 和 PPO？ |

其中，**本节课最重要的是三个问题：如何求梯度、如何降低方差、如何复用数据。**

---

### 1. From Imitation Learning to Reinforcement Learning

#### 1.1 回顾 Behavior Cloning

上一节课中，我们拥有专家数据：

$$
\mathcal D_E=\{(s_i,a_i)\}_{i=1}^{N}
$$

通过 Maximum Likelihood Estimation 优化：

$$
J_{BC}(\theta)
=
\mathbb E_{(s,a)\sim\mathcal D_E}
[\log\pi_\theta(a|s)]
$$

其梯度为：

$$
\nabla_\theta J_{BC}(\theta)
=
\mathbb E_{\mathcal D_E}
[\nabla_\theta\log\pi_\theta(a|s)]
$$

对于每个专家动作，我们都希望提高它出现的概率。

但是 BC 存在一些限制：

- 依赖高质量 Expert Demonstrations。
- 存在 Distribution Shift。
- 缺乏直接优化任务目标的机制。
- 很难仅通过模仿实现持续的自我改进。

现在，我们希望让模型自己探索，并根据任务完成情况进行学习。

#### 1.2 Online RL

假设我们拥有一个初始化的 Policy：

$$
\pi_\theta(a|s)
$$

初始化可以来自：

- Random Initialization
- Behavior Cloning
- SFT
- Hand-crafted Policy

接下来进行循环。

```mermaid
flowchart LR
    A[Initialize Policy] --> B[Rollout]
    B --> C[Collect Trajectories]
    C --> D[Compute Reward]
    D --> E[Update Policy]
    E --> B

    style B fill:#285477,color:#fff
    style D fill:#875622,color:#fff
    style E fill:#246347,color:#fff
```

这实际上就是目前大部分 LLM Online RL 框架的基本执行流程。

现在的问题是，**获得 Reward 之后，如何将这个标量反馈转化为模型参数的梯度？**

---

### 2. Policy Gradient

这是整个 Lecture 最核心的数学推导，对应 Slides 9–12。

#### 2.1 定义优化目标

沿用课件的下标，$r_t$ 表示执行 $a_t$ 后获得的奖励。下一节 Actor-Critic 采用 $r_{t+1}$ 表示同一次反馈。

给定一条 Trajectory：

$$
\tau=(s_1,a_1,s_2,a_2,\ldots,s_T,a_T)
$$

定义整条轨迹的 Return：

$$
R(\tau)=\sum_{t=1}^{T}r(s_t,a_t)
$$

为了与课件保持一致，这里暂时令 $\gamma=1$，考虑有限长度的 Episode。

我们希望：

$$
\boxed{
J(\theta)=
\mathbb E_{\tau\sim p_\theta(\tau)}
[R(\tau)]
}
$$

通过 Gradient Ascent 更新参数：

$$
\theta\leftarrow
\theta+\alpha\nabla_\theta J(\theta)
$$

所以，剩下的问题就是如何计算：

$$
\nabla_\theta
\mathbb E_{\tau\sim p_\theta(\tau)}
[R(\tau)]
$$

---

#### 2.2 为什么不能直接使用 Backpropagation？

考虑如下计算过程：

```mermaid
flowchart LR
    A[Parameters θ] --> B[Policy Network]
    B --> C[Sample Action]
    C --> D[Environment]
    D --> E[Next State]
    E --> F[Reward]

    style B fill:#246347,color:#fff
    style C fill:#943737,color:#fff
    style D fill:#943737,color:#fff
    style F fill:#875622,color:#fff
```

普通 Supervised Learning 的计算图通常是：

$$
\theta\rightarrow f_\theta(x)
\rightarrow\mathcal L
$$

可以通过 Chain Rule 进行反向传播。

但是 RL 中存在两个问题：

##### 问题一：Sampling

对于离散动作：

$$
a_t\sim\pi_\theta(\cdot|s_t)
$$

例如 LLM 从 Vocabulary 中采样一个 Token。

离散采样操作无法直接进行普通的路径求导。

##### 问题二：Environment

环境可能是：

- 真实世界的机器人。
- 搜索引擎。
- Python Interpreter。
- 数学答案验证器。
- 外部 API。

这些环境通常不可微，甚至不知道其内部实现。

因此，无法直接通过环境对模型参数进行反向传播。

那么，能否绕过对环境和采样操作的求导？

---

#### 2.3 Log-Derivative Trick

首先将期望展开：

$$
J(\theta)
=
\int p_\theta(\tau)R(\tau)d\tau
$$

对参数求导：

$$
\nabla_\theta J(\theta)
=
\int\nabla_\theta p_\theta(\tau)
R(\tau)d\tau
$$

这里假设 Reward 没有对 $\theta$ 的显式依赖，并满足交换求导与积分的条件。

根据对数求导公式：

$$
\nabla_\theta\log p_\theta(\tau)
=
\frac{\nabla_\theta p_\theta(\tau)}
{p_\theta(\tau)}
$$

移项得到：

$$
\boxed{
\nabla_\theta p_\theta(\tau)
=
p_\theta(\tau)
\nabla_\theta\log p_\theta(\tau)
}
$$

这就是 **Log-Derivative Trick**，也称为 Likelihood Ratio Trick 或 Score Function Estimator。

代入原式：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=
\int p_\theta(\tau)
\nabla_\theta\log p_\theta(\tau)
R(\tau)d\tau\\
&=
\mathbb E_{\tau\sim p_\theta}
\left[
\nabla_\theta\log p_\theta(\tau)
R(\tau)
\right]
\end{aligned}
$$

得到：

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E_{\tau\sim p_\theta}
[R(\tau)\nabla_\theta\log p_\theta(\tau)]
}
$$

这一步非常关键。

我们已经将对期望奖励的求导，转化为对轨迹 Log Probability 的求导。

Reward 可以直接作为一个数值参与运算，无需对 Reward 本身求导。

---

#### 2.4 为什么可以消除 Environment？

根据 MDP 的 Markov Property：

$$
\begin{aligned}
p_\theta(\tau)
=&\ \rho_0(s_1)\\
&\cdot\prod_{t=1}^{T}
\pi_\theta(a_t|s_t)\\
&\cdot\prod_{t=1}^{T-1}
P(s_{t+1}|s_t,a_t)
\end{aligned}
$$

整条轨迹的概率由三个部分组成。

| 部分 | 含义 | 是否显式依赖 $\theta$ |
|---|---|---|
| $\rho_0(s_1)$ | Initial State Distribution | 否 |
| $\pi_\theta(a_t\mid s_t)$ | Policy | 是 |
| $P(s_{t+1}\mid s_t,a_t)$ | Environment Dynamics | 否 |

取 Log：

$$
\begin{aligned}
\log p_\theta(\tau)
=&\log\rho_0(s_1)\\
&+\sum_{t=1}^{T}
\log\pi_\theta(a_t|s_t)\\
&+\sum_{t=1}^{T-1}
\log P(s_{t+1}|s_t,a_t)
\end{aligned}
$$

对 $\theta$ 求导：

$$
\boxed{
\nabla_\theta\log p_\theta(\tau)
=
\sum_{t=1}^{T}
\nabla_\theta\log\pi_\theta(a_t|s_t)
}
$$

[![轨迹概率取对数后，初始状态和环境转移项的梯度为零](../assets/policy-gradient/slide-10.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=10)

*Slide 10 · 看红线划去的两项。固定一条轨迹后，初始状态分布和环境转移都不含策略参数。*

因为环境转移概率和初始状态分布均不显式依赖 Policy 参数，所以对应梯度为零。

注意，环境仍会通过采样得到的状态和奖励影响梯度估计。

最终得到：

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E_{\tau\sim p_\theta}
\left[
\sum_{t=1}^{T}
\nabla_\theta\log\pi_\theta(a_t|s_t)
R(\tau)
\right]
}
$$

这就是最基础的 Policy Gradient。

**即使环境完全不可微，只要能从环境获得 Reward，并计算 Policy 的 Log Probability，就可以优化 Policy。**

---

### 3. REINFORCE

#### 3.1 如何计算这个期望？

真实的轨迹分布非常复杂，通常无法枚举所有可能的轨迹。

因此采用 Monte Carlo Estimation。

使用当前 Policy 采样 $N$ 条轨迹：

$$
\tau_1,\tau_2,\ldots,\tau_N
\sim p_\theta(\tau)
$$

那么：

$$
\boxed{
\nabla_\theta J(\theta)
\approx
\frac{1}{N}
\sum_{i=1}^{N}
\sum_{t=1}^{T_i}
\nabla_\theta
\log\pi_\theta(a_{i,t}|s_{i,t})
R(\tau_i)
}
$$

这就是经典的 REINFORCE Algorithm。

##### Full Algorithm

```text
Initialize Policy πθ

for each iteration:

    1. Sample N trajectories using πθ

    2. Compute return R(τi)

    3. Compute policy gradient

    4. Update θ ← θ + α∇J(θ)

    5. Collect new trajectories
```

---

#### 3.2 Policy Gradient 与 Behavior Cloning 的关系

这是 Slides 8 和 12 想让我们建立的直觉。

##### Behavior Cloning

$$
\nabla_\theta J_{BC}
=
\mathbb E_{\mathcal D_E}
\left[
\sum_t
\nabla_\theta\log\pi_\theta(a_t|s_t)
\right]
$$

##### Policy Gradient

$$
\nabla_\theta J_{PG}
=
\mathbb E_{\tau\sim p_\theta}
\left[
\sum_t
\underbrace{R(\tau)}_{\text{Weight}}
\nabla_\theta\log\pi_\theta(a_t|s_t)
\right]
$$

两者具有非常相似的梯度形式。

| | Behavior Cloning | REINFORCE |
|---|---|---|
| 数据来源 | Expert Policy | Current Policy |
| 监督信号 | Expert Action | Reward |
| Weight | 1 | Return |
| 训练方式 | Offline | On-Policy |
| 负权重 | 通常没有 | 可以存在 |

从梯度形式上理解：

**Policy Gradient 可以看作在自身采样的数据上进行 Reward-Weighted Maximum Likelihood 更新。**

---

#### 3.3 正负 Reward 如何影响模型？

假设一个问题采样了四条 Response。

| Response | Reward | 直接更新方向 |
|---|---:|---|
| A | +2 | 提高对应动作的概率 |
| B | +1 | 提高对应动作的概率 |
| C | 0 | 不产生直接梯度 |
| D | -1 | 降低对应动作的概率 |

对于单个样本：

$$
g=R(\tau)\nabla_\theta\log\pi_\theta(a|s)
$$

当 $R>0$ 时，沿着增大 Log Probability 的方向更新。

当 $R<0$ 时，沿着减小 Log Probability 的方向更新。

实际参数由所有样本共享，最终更新还会受到其他样本梯度的影响。

---

### 4. 为什么 REINFORCE 存在 High Variance？

这是 Slides 13–18 的主要内容。

课件采用了 Humanoid Walking 的例子。

假设 Reward 是机器人的前进速度。

| Trajectory | 行为 | Return（示例） |
|---|---|---:|
| $\tau_1$ | 向前摔倒 | 2 |
| $\tau_2$ | 向后摔倒 | -1 |
| $\tau_3$ | 缓慢行走 | 3 |
| $\tau_4$ | 正常奔跑 | 8 |

最基础的 REINFORCE 存在两个问题：

1. 整条轨迹中的所有动作共享相同的 Return。
2. 即使是表现较差的动作，只要总 Return 为正，也可能得到正向更新。

例如机器人先后退一步，随后快速向前奔跑。

```text
Time       t1      t2      t3      t4

Action     后退     前进     前进     前进

Reward     -2      +2      +3      +4

Return              7
```

普通 REINFORCE 给所有动作分配的权重都是 7。

显然，这种 Credit Assignment 比较粗糙。

因此需要考虑两个改进：

- Causality
- Baseline

---

### 5. Causality & Reward-to-Go

#### 5.1 为什么可以去掉过去的 Reward？

假设：

$$
R(\tau)=r_1+r_2+\cdots+r_T
$$

对于时刻 $t$ 的动作 $a_t$，它最多只能影响当前及未来的 Reward。

```text
r1    r2    r3    r4    r5    r6
             ↑
             a3

──── Past ───┆──── Future ──────
```

当前动作无法改变已经发生的事情。

因此，过去奖励对当前梯度估计的贡献在期望下为零。

将 Return 拆开：

$$
R(\tau)
=
\underbrace{\sum_{k=1}^{t-1}r_k}_{Past}
+
\underbrace{\sum_{k=t}^{T}r_k}_{Future}
$$

定义：

$$
\boxed{
G_t=\sum_{k=t}^{T}r_k
}
$$

这就是 Reward-to-Go。

---

#### 5.2 数学证明

首先证明一个非常重要的性质：

$$
\begin{aligned}
&\mathbb E_{a\sim\pi_\theta(\cdot|s)}
[\nabla_\theta\log\pi_\theta(a|s)]\\
=&\sum_a
\pi_\theta(a|s)
\nabla_\theta\log\pi_\theta(a|s)\\
=&\sum_a\nabla_\theta\pi_\theta(a|s)\\
=&\nabla_\theta\sum_a\pi_\theta(a|s)\\
=&\nabla_\theta 1\\
=&0
\end{aligned}
$$

即：

$$
\boxed{
\mathbb E_{a\sim\pi_\theta}
[\nabla_\theta\log\pi_\theta(a|s)]=0
}
$$

这被称为 Score Function 的零均值性质。

给定当前动作采样之前的历史 $h_t$，过去的 Reward 已经确定。

因此：

$$
\begin{aligned}
&\mathbb E\left[
\nabla_\theta\log\pi_\theta(a_t|s_t)
\sum_{k=1}^{t-1}r_k
\mid h_t
\right]\\
=&
\left(\sum_{k=1}^{t-1}r_k\right)
\mathbb E_{a_t\sim\pi_\theta}
[\nabla_\theta\log\pi_\theta(a_t|s_t)]\\
=&0
\end{aligned}
$$

所以可以从原始 Policy Gradient 中移除过去的 Reward，而不改变梯度期望。

最终得到：

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_{t=1}^{T}
\nabla_\theta\log\pi_\theta(a_t|s_t)
G_t
\right]
}
$$

---

#### 5.3 直观理解

假设一条轨迹：

| Step | $r_t$ | REINFORCE | Reward-to-Go |
|---|---:|---:|---:|
| 1 | 5 | 6 | 6 |
| 2 | 3 | 6 | 1 |
| 3 | -4 | 6 | -2 |
| 4 | 2 | 6 | 2 |

[![机器人行走示例中，求和起点从轨迹开头移到当前动作](../assets/policy-gradient/slide-14.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=14)

*Slide 14 · 两行公式只改了内层求和的起点。第 3 步的权重从 6 变成 −2。*

可以看到，第三步虽然整条轨迹的 Return 为正，但从这一步开始的未来收益为负。

Reward-to-Go 能够排除过去奖励造成的干扰，通常可以降低方差。

不过，它仍然没有完全解决 Credit Assignment 问题，因为未来的收益也受到后续动作和环境随机性的影响。

##### 对于 LLM 呢？

如果只有最终答案 Reward：

$$
r_1=r_2=\cdots=r_{T-1}=0
$$

$$
r_T=R
$$

那么：

$$
G_1=G_2=\cdots=G_T=R
$$

这意味着在仅有 Terminal Reward 且 $\gamma=1$ 的情况下，Reward-to-Go 与原始 REINFORCE 完全相同。

**这也是为什么 LLM 的 Token-Level Credit Assignment 比较困难。**

---

### 6. Baseline

#### 6.1 为什么需要 Baseline？

考虑课件中机器人行走的例子。

假设我们采样四条轨迹：

| Trajectory | 行为 | Return |
|---|---|---:|
| $\tau_1$ | 向前摔倒 | 1 |
| $\tau_2$ | 蹒跚前进 | 2 |
| $\tau_3$ | 正常行走 | 5 |
| $\tau_4$ | 快速奔跑 | 8 |

所有 Return 均为正。

如果直接使用 REINFORCE，四条轨迹都获得正权重。

但我们真正关心的是：

**当前的行为相比正常水平，究竟好多少？**

因此，引入 Baseline。

假设参考平均收益为：

$$
b=4
$$

定义相对收益：

$$
\hat A=G-b
$$

| Trajectory | Return | Baseline | Relative Return |
|---|---:|---:|---:|
| 向前摔倒 | 1 | 4 | -3 |
| 蹒跚前进 | 2 | 4 | -2 |
| 正常行走 | 5 | 4 | +1 |
| 快速奔跑 | 8 | 4 | +4 |

这样，即使绝对 Reward 为正，表现低于平均水平的行为也会得到负权重。

---

[![减去固定基线后，低于参考水平的行为得到负权重](../assets/policy-gradient/slide-17.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=17)

*Slide 17 · 减去常数可以改变单条样本的更新方向，同时保持期望梯度不变。*

#### 6.2 减去什么样的 Baseline 不改变期望梯度？

根据上一节证明的性质：

$$
\mathbb E_{a\sim\pi_\theta}
[\nabla_\theta\log\pi_\theta(a|s)]=0
$$

对于不依赖当前采样动作的 Baseline $b(s)$：

$$
\begin{aligned}
&\mathbb E_{a\sim\pi_\theta}
[\nabla_\theta\log\pi_\theta(a|s)b(s)]\\
=&b(s)
\mathbb E_{a\sim\pi_\theta}
[\nabla_\theta\log\pi_\theta(a|s)]\\
=&0
\end{aligned}
$$

因此：

$$
\begin{aligned}
\nabla_\theta J(\theta)
&=
\mathbb E\left[
\sum_t
\nabla_\theta\log\pi_\theta(a_t|s_t)G_t
\right]\\
&=
\mathbb E\left[
\sum_t
\nabla_\theta\log\pi_\theta(a_t|s_t)
(G_t-b(s_t))
\right]
\end{aligned}
$$

最终：

$$
\boxed{
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_t
\nabla_\theta\log\pi_\theta(a_t|s_t)
(G_t-b(s_t))
\right]
}
$$

合适的 Baseline 可以降低方差，同时保持梯度估计无偏。

需要注意：

- Baseline 可以依赖 State。
- 在上述证明下，Baseline 不能依赖当前采样的 Action。
- 在 Actor Loss 中，需要阻断 Baseline 的梯度传播。
- 直接使用包含当前样本的 Batch Mean 会引入有限样本偏差，不能完全套用上述证明。

---

#### 6.3 如何选择更好的 Baseline？

使用一个全局常量存在问题。

例如，对 LLM 而言：

| Question | 平均正确率 |
|---|---:|
| 简单加法 | 99% |
| 高中数学 | 70% |
| 竞赛数学 | 10% |

如果全部使用统一的 Baseline，就忽略了不同问题本身的难度。

更自然的选择是：

$$
\boxed{
V^\pi(s_t)
=
\mathbb E_{\pi}[G_t|s_t]
}
$$

即在当前状态下，按照当前策略执行，预期能够获得多少 Return。

于是：

$$
\hat A_t=G_t-V^\pi(s_t)
$$

进一步定义：

$$
Q^\pi(s_t,a_t)
=
\mathbb E_\pi[G_t|s_t,a_t]
$$

得到 Advantage Function：

$$
\boxed{
A^\pi(s_t,a_t)
=
Q^\pi(s_t,a_t)-V^\pi(s_t)
}
$$

| 指标 | 含义 |
|---|---|
| $V^\pi(s)$ | 当前状态的预期收益 |
| $Q^\pi(s,a)$ | 当前状态选择特定动作后的预期收益 |
| $A^\pi(s,a)$ | 该动作相比当前策略平均水平好多少 |

这样便自然引出了 Actor-Critic。

```mermaid
flowchart TD
    S[State] --> A[Actor]
    S --> C[Critic]

    A --> P[Action Distribution]
    P --> R[Rollout Return]

    C --> V[State Value]

    R --> D[Advantage]
    V --> D

    D --> U[Update Actor]

    style A fill:#285477,color:#fff
    style C fill:#875622,color:#fff
    style D fill:#246347,color:#fff
```

这里额外补充一个细节，$V^\pi(s)$ 是实践中常用的 Baseline，但严格意义下不一定是使梯度方差最小的 Baseline。

---

### 7. 如何使用 Autograd 实现 Policy Gradient？

对应 Slide 19，这一部分对理解 PPO、GRPO 的代码非常重要。

#### 7.1 能否直接对 Reward 求导？

假设直接写：

```python
reward = environment(response)

loss = -reward.mean()

loss.backward()
```

通常无法工作。

因为 Reward 与模型参数之间缺少可微计算路径。

我们真正需要的是：

$$
\nabla_\theta J(\theta)
=
\mathbb E
\left[
\sum_t
A_t\nabla_\theta\log\pi_\theta(a_t|s_t)
\right]
$$

因此，可以构造一个 Surrogate Loss，使得它的梯度恰好等于我们需要的梯度估计的负数。

---

#### 7.2 Surrogate Loss

定义：

$$
\boxed{
\mathcal L_{PG}
=
-\frac{1}{N}
\sum_{i=1}^{N}
\sum_{t=1}^{T_i}
\log\pi_\theta(a_{i,t}|s_{i,t})
\operatorname{sg}(\hat A_{i,t})
}
$$

其中 $\operatorname{sg}$ 表示 Stop Gradient。

对它求导：

$$
\nabla_\theta\mathcal L_{PG}
=
-\frac{1}{N}
\sum_{i,t}
\hat A_{i,t}
\nabla_\theta\log\pi_\theta(a_{i,t}|s_{i,t})
$$

恰好得到我们需要的更新方向。

注意，Surrogate Loss 的数值本身并不等于负的期望 Reward。我们构造它，是为了让 Autograd 产生正确的梯度。

##### PyTorch Implementation

```python
import torch
import torch.nn.functional as F

# logits: [B, T, V]
# actions: [B, T]
# advantages: [B, T]
# mask: [B, T]

log_probs = F.log_softmax(logits, dim=-1)

action_log_probs = torch.gather(
    log_probs,
    dim=-1,
    index=actions.unsqueeze(-1)
).squeeze(-1)

loss = -(
    action_log_probs
    * advantages.detach()
    * mask
).sum(dim=-1).mean()

optimizer.zero_grad()
loss.backward()
optimizer.step()
```

这里假设 logits 和动作已经按预测步对齐。mask 只保留模型生成的 token，排除 Prompt 和 Padding。

---

#### 7.3 为什么 GRPO 的 Loss 接近 0，模型仍然能够训练？

假设采用：

$$
\rho_t(\theta)
=
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\mathrm{old}}(a_t|s_t)}
$$

代码：

```python
old_log_prob = log_prob.detach()

ratio = torch.exp(
    log_prob - old_log_prob
)
```

Forward 时：

$$
\rho_t=1
$$

但是 Backward 时：

$$
\nabla_\theta\rho_t
=
\rho_t\nabla_\theta\log\pi_\theta(a_t|s_t)
$$

当 $\rho_t=1$：

$$
\boxed{
\nabla_\theta\rho_t
=
\nabla_\theta\log\pi_\theta(a_t|s_t)
}
$$

因此：

```python
loss = -(ratio * advantages).mean()
```

如果 Advantage 在当前聚合方式下均值恰好为零：

$$
\mathcal L=0
$$

仍然可能有：

$$
\nabla_\theta\mathcal L\neq0
$$

原因在于不同动作对应的 Log Probability 梯度并不相同。

**Loss 的数值为零和 Loss 的梯度为零是两个完全不同的概念。**

这也解释了为什么在 RL 训练过程中，不能像 SFT 那样仅通过观察 Loss 是否下降来判断训练效果。

---

### 8. On-Policy vs Off-Policy

前面解决了如何计算梯度以及如何降低方差。

接下来还有一个非常重要的系统问题。

#### 8.1 为什么 Policy Gradient 的 Sample Efficiency 很低？

标准 REINFORCE 的优化目标为：

$$
\nabla_\theta J(\theta)
=
\mathbb E_{\tau\sim p_\theta}
\left[
\sum_t
\nabla_\theta\log\pi_\theta(a_t|s_t)
\hat A_t
\right]
$$

注意期望的下标：

$$
\tau\sim p_\theta
$$

意味着训练数据应当来自当前 Policy。

```text
Policy θ₀
    ↓
Rollout D₀
    ↓
Update
    ↓
Policy θ₁
    ↓
Rollout D₁
    ↓
Update
    ↓
Policy θ₂
```

假设我们使用 $\theta_0$ 采样得到数据 $\mathcal D_0$。

进行一次参数更新：

$$
\theta_0\rightarrow\theta_1
$$

此时：

$$
p_{\theta_0}(\tau)
\neq
p_{\theta_1}(\tau)
$$

如果继续直接使用旧数据进行梯度更新，就可能引入偏差。

对于 LLM RL，这个问题尤其明显，因为：

- Rollout 的计算成本很高。
- Long CoT 需要生成大量 Token。
- Agent 还涉及外部环境交互。
- 使用一次便丢弃数据，Sample Efficiency 很低。

我们自然会想到：

**能不能使用旧 Policy 生成的数据，更新当前 Policy？**

这就引出了 Importance Sampling。

---

### 9. Importance Sampling

#### 9.1 从最基本的期望变换开始

假设希望计算：

$$
\mathbb E_{x\sim p(x)}[f(x)]
$$

但是我们只有来自 $q(x)$ 的样本。

展开期望：

$$
\begin{aligned}
\mathbb E_p[f(x)]
&=
\int p(x)f(x)dx\\
&=
\int q(x)\frac{p(x)}{q(x)}f(x)dx\\
&=
\mathbb E_q
\left[
\frac{p(x)}{q(x)}f(x)
\right]
\end{aligned}
$$

因此：

$$
\boxed{
\mathbb E_p[f(x)]
=
\mathbb E_q
\left[
\frac{p(x)}{q(x)}f(x)
\right]
}
$$

其中：

$$
w(x)=\frac{p(x)}{q(x)}
$$

称为 Importance Weight。

成立条件是目标分布需要的样本，在采样分布中也必须具有非零概率。

---

#### 9.2 一个简单的例子

假设有两种动作：

| Action | Old Policy | New Policy | Reward |
|---|---:|---:|---:|
| A | 0.8 | 0.4 | 1 |
| B | 0.2 | 0.6 | 5 |

New Policy 的真实期望为：

$$
0.4\times1+0.6\times5=3.4
$$

但是使用 Old Policy 直接采样，期望为：

$$
0.8\times1+0.2\times5=1.8
$$

通过 Importance Sampling 修正：

$$
w_A=\frac{0.4}{0.8}=0.5
$$

$$
w_B=\frac{0.6}{0.2}=3
$$

最终：

$$
0.8\times0.5\times1
+
0.2\times3\times5
=
3.4
$$

我们成功使用旧分布的数据估计了新分布下的期望。

---

#### 9.3 将 Importance Sampling 应用到 Policy Gradient

设：

- $\pi_{\mathrm{old}}$：采样数据的 Policy。
- $\pi_\theta$：当前正在优化的 Policy。

则：

$$
\begin{aligned}
\nabla_\theta J(\theta)
=
\mathbb E_{\tau\sim p_{\mathrm{old}}}
\Bigg[
&\frac{p_\theta(\tau)}
{p_{\mathrm{old}}(\tau)}\\
&\sum_t
\nabla_\theta\log\pi_\theta(a_t|s_t)
\hat A_t
\Bigg]
\end{aligned}
$$

这里假设 $\hat A_t$ 是针对目标策略构造的有效估计，例如采用完整轨迹的 Reward-to-Go 减去合法 Baseline。

接下来展开轨迹概率比：

$$
\frac{p_\theta(\tau)}
{p_{\mathrm{old}}(\tau)}
=
\frac{
\rho_0(s_1)
\prod_t\pi_\theta(a_t|s_t)
\prod_tP(s_{t+1}|s_t,a_t)
}{
\rho_0(s_1)
\prod_t\pi_{\mathrm{old}}(a_t|s_t)
\prod_tP(s_{t+1}|s_t,a_t)
}
$$

在相同环境下，初始状态概率和环境转移概率可以抵消。

得到：

$$
\boxed{
\frac{p_\theta(\tau)}
{p_{\mathrm{old}}(\tau)}
=
\prod_{t=1}^{T}
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\mathrm{old}}(a_t|s_t)}
}
$$

定义：

$$
\boxed{
\rho_t(\theta)
=
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\mathrm{old}}(a_t|s_t)}
}
$$

这就是我们在 PPO、GRPO 中经常看到的 **Ratio**。

---

[![整条轨迹的概率比展开为各步动作概率比的乘积](../assets/policy-gradient/slide-23.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=23)

*Slide 23 · 绿色部分是分布修正项。序列越长，连乘带来的波动可能越大。*

### 10. 为什么不能直接使用整条 Trajectory 的 Ratio？

这是 Slides 23–26 的核心问题，也是理解 PPO 的关键。

#### 10.1 Trajectory-Level Importance Sampling

整条轨迹的 Ratio 为：

$$
\rho(\tau)=\prod_{t=1}^{T}\rho_t
$$

假设每个 Token 的概率仅发生 1% 的变化，并考虑所有 Ratio 恰好同方向变化的示例。

| Sequence Length | $1.01^T$ | $0.99^T$ |
|---:|---:|---:|
| 10 | 1.10 | 0.904 |
| 100 | 2.70 | 0.366 |
| 500 | 144.77 | 0.00657 |
| 1000 | 20959.16 | 0.000043 |
| 2000 | $4.39\times10^8$ | $1.86\times10^{-9}$ |

即使单步概率变化非常小，经过长序列连乘后，Importance Weight 也可能出现严重的爆炸或消失。

对于 LLM 来说，Response Length 动辄几千甚至几万个 Token，这个问题非常突出。

---

#### 10.2 Token-Level Importance Sampling

一种常见近似是只保留当前动作的 Ratio：

$$
\rho_t(\theta)
=
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\mathrm{old}}(a_t|s_t)}
$$

构造 Surrogate Objective：

$$
\boxed{
L(\theta)
=
\mathbb E_{\pi_{\mathrm{old}}}
\left[
\rho_t(\theta)
\hat A_t
\right]
}
$$

求导：

$$
\nabla_\theta L(\theta)
=
\mathbb E_{\pi_{\mathrm{old}}}
\left[
\rho_t(\theta)
\nabla_\theta\log\pi_\theta(a_t|s_t)
\hat A_t
\right]
$$

这正是 PPO 和 GRPO 中非常熟悉的梯度形式。

但是，这里存在一个非常重要的问题。

##### 为什么单步 Ratio 只是一种近似？

真实的 State-Action Distribution Ratio 为：

$$
\frac{
d^{\pi_\theta}_t(s_t)\pi_\theta(a_t|s_t)
}{
d^{\pi_{\mathrm{old}}}_t(s_t)
\pi_{\mathrm{old}}(a_t|s_t)
}
$$

可以拆分为：

$$
\underbrace{
\frac{d^{\pi_\theta}_t(s_t)}
{d^{\pi_{\mathrm{old}}}_t(s_t)}
}_{State\ Distribution\ Ratio}
\cdot
\underbrace{
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\mathrm{old}}(a_t|s_t)}
}_{Action\ Ratio}
$$

实际中我们通常只能方便地计算第二项。

第一项很难获得，因此常见的 Surrogate Objective 会固定旧策略的状态分布，并使用旧策略采集的 Advantage 估计。

当新旧 Policy 足够接近时，这种近似更加合理。

当两者相差很大时：

- 访问的 State Distribution 发生变化。
- 旧数据不再能够准确代表当前策略。
- Advantage 可能已经过时。
- 梯度估计的偏差和方差可能增大。

于是，一个新的问题自然产生：

**能否限制每一次 Policy Update 的幅度，使新旧 Policy 不要相差太远？**

---

### 11. 从 Policy Gradient 到 PPO

这部分是对课件最后几页的延伸，为下一讲 Actor-Critic 和后续 PPO 做准备。

#### 11.1 TRPO

一种直接的思路是引入 KL Constraint：

$$
\max_\theta
\mathbb E_{\pi_{\mathrm{old}}}
\left[
\rho_t(\theta)\hat A_t
\right]
$$

满足：

$$
\mathbb E_s
\left[
D_{\mathrm{KL}}
\left(
\pi_{\mathrm{old}}(\cdot|s)
\Vert
\pi_\theta(\cdot|s)
\right)
\right]
\leq\delta
$$

用来约束策略之间的距离。

但这种约束优化实现起来相对复杂。

#### 11.2 PPO

PPO 使用更加简单的 Clipped Surrogate Objective：

$$
\boxed{
L^{CLIP}(\theta)
=
\mathbb E_t
\left[
\min
\left(
\rho_t\hat A_t,
\operatorname{clip}
(\rho_t,1-\epsilon,1+\epsilon)\hat A_t
\right)
\right]
}
$$

| Advantage | 希望更新的方向 | Clip 的作用 |
|---|---|---|
| $A_t>0$ | 提高动作概率 | 当 Ratio 超过上界时，不再提供额外正向激励 |
| $A_t<0$ | 降低动作概率 | 当 Ratio 低于下界时，不再提供额外负向更新激励 |

注意，PPO Clip 并不能严格保证 Ratio 永远处于给定区间内，也不能严格保证 KL 小于某个阈值。

##### 到这里，整条演进路线已经非常清晰

```mermaid
flowchart TD
    A[REINFORCE] --> B[Reward-to-Go]
    B --> C[Baseline]
    C --> D[Advantage]
    D --> E[Actor-Critic]

    A --> F[Importance Sampling]
    F --> G[Policy Ratio]
    G --> H[Trust Region]

    E --> I[PPO]
    H --> I

    I --> J[GRPO]

    style A fill:#285477,color:#fff
    style E fill:#875622,color:#fff
    style I fill:#246347,color:#fff
    style J fill:#246347,color:#fff
```

这张图表示概念之间的依赖关系，并非严格的算法发表时间线。

---

### 12. 与 LLM Post-Training 的关系

下面用同一组问题比较 REINFORCE、PPO 和 GRPO。

#### 12.1 REINFORCE、PPO、GRPO 的区别

| | REINFORCE | PPO（常见实现） | GRPO |
|---|---|---|---|
| Policy Gradient | ✓ | ✓ | ✓ |
| Baseline | 可选 | Value Model | Group Mean |
| Critic | 不需要 | 通常需要 | 不需要独立 Critic |
| Advantage | Return 或相对 Return | GAE 等 | Group Relative Reward |
| Importance Ratio | 基础版本没有 | 有 | 有 |
| Ratio Clip | 没有 | 有 | 通常有 |
| 多次复用 Rollout | 基础版本不支持 | 支持有限复用 | 支持有限复用 |

三者共同围绕一个基本结构：

$$
\boxed{
\nabla_\theta J
\sim
\mathbb E
\left[
\underbrace{\rho_t}_{Distribution\ Correction}
\underbrace{A_t}_{Credit\ Assignment}
\underbrace{
\nabla_\theta\log\pi_\theta(a_t|s_t)
}_{Policy\ Gradient}
\right]
}
$$

这个表达式描述了未触发 Clip 时的典型梯度结构，省略了 KL、Entropy 等其他损失项。

---

#### 12.2 为什么 GRPO 不需要 Critic？

前面我们讲到，引入 Baseline 的目的是估计当前状态下的正常收益水平。

PPO 通常训练一个 Value Model：

$$
V_\phi(s_t)\approx\mathbb E[G_t|s_t]
$$

GRPO 则针对同一个 Prompt，采样多个 Response：

$$
o_1,o_2,\ldots,o_G
$$

获得 Reward：

$$
r_1,r_2,\ldots,r_G
$$

计算：

$$
\mu=\frac{1}{G}\sum_{i=1}^{G}r_i
$$

以及：

$$
\sigma=
\sqrt{\frac{1}{G}\sum_{i=1}^{G}(r_i-\mu)^2}
$$

构造 Group Relative Advantage：

$$
\boxed{
A_i=\frac{r_i-\mu}{\sigma+\epsilon}
}
$$

例如：

| Response | Reward | Advantage |
|---|---:|---:|
| A | 1 | +1 |
| B | 1 | +1 |
| C | 0 | -1 |
| D | 0 | -1 |

因此，GRPO 可以利用同一 Prompt 下多个 Response 的相对表现构造训练信号，省去独立的 Value Model。

不过，它估计的是 Prompt 组内的相对表现，与 PPO 的逐状态 Value Baseline 存在区别。

---

### 13. 整节课的总结

每一步改进都对应一个具体问题。

| 遇到的问题 | 引出的概念 | 解决方法 |
|---|---|---|
| 没有专家动作标签 | Reinforcement Learning | 使用 Reward 作为反馈 |
| 如何最大化期望收益 | Policy Gradient | Gradient Ascent |
| Environment 不可微 | Log-Derivative Trick | 对 Log Probability 求导 |
| 无法枚举所有 Trajectory | REINFORCE | Monte Carlo Estimation |
| 过去奖励干扰当前梯度 | Causality | Reward-to-Go |
| Gradient Variance 过大 | Baseline | 减去参考收益 |
| 不同状态的收益不同 | Value Function | State-Dependent Baseline |
| 如何评价动作的相对好坏 | Advantage | $Q-V$ |
| Reward 无法直接反向传播 | Surrogate Loss | Log Probability × Advantage |
| Rollout 成本过高 | Off-Policy Learning | 复用历史数据 |
| 新旧数据分布不同 | Importance Sampling | Probability Ratio |
| 整条轨迹 Ratio 方差过大 | Local Surrogate | 单步 Ratio |
| 新旧策略差距过大 | Trust Region | KL Constraint、Ratio Clip |
| Value Model 成本过高 | GRPO | Group Relative Advantage |

#### 最需要掌握的五个公式

**① RL Objective**

$$
J(\theta)=\mathbb E_{\tau\sim p_\theta}[R(\tau)]
$$

**② Log-Derivative Trick**

$$
\nabla_\theta p_\theta
=
p_\theta\nabla_\theta\log p_\theta
$$

**③ Policy Gradient**

$$
\nabla_\theta J
=
\mathbb E
\left[
\sum_t\nabla_\theta\log\pi_\theta(a_t|s_t)G_t
\right]
$$

**④ Baseline**

$$
\nabla_\theta J
=
\mathbb E
\left[
\sum_t\nabla_\theta\log\pi_\theta(a_t|s_t)
(G_t-b(s_t))
\right]
$$

**⑤ Importance Ratio**

$$
\rho_t=
\frac{\pi_\theta(a_t|s_t)}
{\pi_{\mathrm{old}}(a_t|s_t)}
$$

---

最后，如果用一句话串联这两节课：

**Lecture 2 解决了如何从专家行为中学习，Lecture 3 解决了如何从自身行为的结果中学习。**

下一节课 [Actor-Critic](#actor-critic) 将进一步解决一个问题：

> 既然 Monte Carlo Return 需要等待整条轨迹结束，而且方差很大，能否训练一个神经网络来预测未来收益，从而更早、更稳定地更新 Policy？

这就会自然引出 Value Function、Bellman Equation、TD Error、Bootstrapping 和 GAE。

## Actor-Critic

同样是成功，推开紧闭的门比穿过已经打开的门更能说明动作有效。用当前状态下的平均表现作参照。

$$
V^\pi(s)=\mathbb E_\pi[G_t\mid s_t=s],
\qquad A^\pi(s,a)=Q^\pi(s,a)-V^\pi(s).
$$

Critic 估计价值，Actor 根据 Advantage 调整动作概率。一步 TD 估计为

$$
\hat A_t=r_{t+1}+\gamma V_\phi(s_{t+1})-V_\phi(s_t).
$$

终止状态的价值取零。这样只需观察一步就能更新，但 Critic 的误差也会进入估计。PPO 进一步用 clipped objective 限制过大的概率比变化带来的优化收益。

## Q-Learning

如果动作只有推、拉、等待，可以为每个动作估计长期价值，执行时直接选取 $\arg\max_a Q(s,a)$。用下一状态的最优估计构造训练目标。

$$
y_t=r_{t+1}+\gamma(1-d_t)\max_{a'}Q_{\text{target}}(s_{t+1},a').
$$

$d_t$ 标记任务是否终止。DQN 用神经网络拟合这个目标。连续控制中难以枚举所有关节角度，SAC 等方法用 Actor 提出动作，再由 Critic 评价。

## Model-Based RL

如果真机试错昂贵，可以学习环境动态和奖励，预测不同动作序列的结果。MPC 每次规划一段动作，只执行第一步，再根据真实观测重新规划。

模型预测越远，误差越容易累积。MBPO 从真实状态出发生成短轨迹，用它们补充策略训练数据。可见，学习环境模型和学习策略可以同时进行。

下一步是判断 [哪些数据可以复用](data.md)。
