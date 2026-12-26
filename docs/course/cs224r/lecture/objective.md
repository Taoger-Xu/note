# 01 · MDP & Imitation Learning

[Stanford CS224R · Spring 2026 · Lecture 2 原课件](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf)

这节课的核心是回答一个问题：

**如果已经有专家的决策数据，能否直接通过 Supervised Learning 学习决策，而不需要显式设计 Reward？**

整个 Lecture 可以归纳为两条主线。

```mermaid
flowchart TD
    A[Expert Demonstrations] --> B[Behavior Cloning]
    B --> C[Distribution Expressivity]
    B --> D[Distribution Shift]

    C --> E[Multimodal Actions]
    E --> F[Gaussian Mixture Model]
    E --> G[Autoregressive Policy]
    E --> H[Diffusion / Flow Matching]
    H --> I[Action Chunking]

    D --> J[Compounding Errors]
    J --> K[DAgger]
    J --> L[Human Intervention]

    style A fill:#285477,color:#fff
    style B fill:#285477,color:#fff
    style C fill:#875622,color:#fff
    style D fill:#875622,color:#fff
    style H fill:#246347,color:#fff
    style K fill:#246347,color:#fff
```

| Slides | 内容 | 核心问题 |
|---|---|---|
| [3–4](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=3) | Behavior Cloning | 如何学习专家行为？ |
| [5–10](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=5) | Expressive Policy | 为什么普通回归不够？ |
| [11–17](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=11) | Flow Matching | 如何学习复杂的动作分布？ |
| [18–21](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=18) | Action Chunking | 为什么一次预测多个动作？ |
| [23–24](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=23) | Compounding Errors | 为什么训练效果好，部署效果差？ |
| [25–26](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=25) | DAgger | 如何解决分布偏移？ |
| [28–29](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=28) | Data Collection | 如何获得专家数据？ |

---

## 1. Behavior Cloning

### 1.1 从 RL 的目标出发

柜门关着，机器人直接伸手会撞到门。先开门虽然多花一步，却让后续放杯成为可能。评价当前动作，需要考虑它对未来的影响。

用 MDP 表示这个过程。状态 $s_t$ 包含门的开合程度、杯子位置和机械臂姿态。策略 $\pi(a_t\mid s_t)$ 选择动作，环境按 $P(s_{t+1}\mid s_t,a_t)$ 转移，并给出 $r_{t+1}$。

一次交互产生一条 Trajectory $\tau=(s_0,a_0,r_1,s_1,\ldots,s_T)$。若当前状态包含预测下一步所需的历史信息，给定动作后就有

$$
P(s_{t+1}\mid s_0,a_0,\ldots,s_t,a_t)
=P(s_{t+1}\mid s_t,a_t).
$$

这就是 Markov Property。机器人相机拍到的单帧图像是 Observation，可能看不出柜门正在打开还是关闭。下面假设策略可以获得完整状态。

RL 的目标是

$$
\max_\theta J(\theta)
=
\mathbb E_{\tau\sim\pi_\theta}
\left[\sum_{t=0}^{T-1}\gamma^t r_{t+1}\right]
$$

但是，直接优化这个目标存在三个困难：

- Reward 难以设计。
- 环境交互成本高。
- 长程决策存在 Credit Assignment 问题。

如果已经存在一个表现良好的 Expert Policy $\pi_E$，我们可以直接模仿它。

### 1.2 将决策问题转化为监督学习

给定专家数据：

$$
\mathcal D_E=
\{(s_i,a_i)\}_{i=1}^{N}
$$

学习一个 Policy：

$$
\pi_\theta(a|s)\approx\pi_E(a|s)
$$

通过 Maximum Likelihood Estimation 优化：

$$
\boxed{
\mathcal L_{BC}
=
-\mathbb E_{(s,a)\sim\mathcal D_E}
[\log\pi_\theta(a|s)]
}
$$

这就是 Behavior Cloning。

固定专家数据分布后，去掉与参数无关的专家熵，等价于最小化以下 KL Divergence。

$$
\mathbb E_{s\sim d_E}
\left[
D_{\mathrm{KL}}
\left(
\pi_E(\cdot|s)
\Vert
\pi_\theta(\cdot|s)
\right)
\right]
$$

其中 $d_E$ 表示专家访问的状态分布。

### 1.3 与 LLM 的关系

实际上，LLM 中的 SFT 可以理解为一种 Behavior Cloning。

| Robotics | LLM |
|---|---|
| State | Prompt + Previous Tokens |
| Action | Next Token |
| Expert | Human / Teacher Model |
| Demonstration | 高质量回答 |
| Policy | Language Model |
| BC | SFT |

$$
\mathcal L_{\mathrm{SFT}}
=
-\sum_t\log\pi_\theta(y_t|x,y_{\lt t})
$$

两者具有相同的监督学习目标。

---

## 2. 为什么普通的 Regression 不够？

**Slides 6–10 是这节课第一个关键转折点。**

假设自动驾驶汽车遇到一个障碍物，专家有两种合理的决策：

- 向左绕行。
- 向右绕行。

```text
              Destination
                   ↑
          ↗                 ↖
        ↗                     ↖
      Left       █████        Right
        ↖       Obstacle      ↗
          ↖                 ↗
                   🚗
```

[![驾驶示范中的方向盘转角呈双峰分布](../assets/imitation/slide-6.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=6)

*CS224R · Slide 6。看右侧的两个峰。平均转角可能恰好落在专家很少选择的区域。*

假设动作分布为

$$
p(a|s)=
\begin{cases}
0.5 & a=-1\\
0.5 & a=+1
\end{cases}
$$

采用 MSE 进行训练：

$$
\mathcal L=
\mathbb E[(a-f_\theta(s))^2]
$$

其最优解为条件期望：

$$
f^*(s)=\mathbb E[a|s]
$$

因此：

$$
f^*(s)=0.5(-1)+0.5(1)=0
$$

结果模型选择直行，撞上障碍物。

### 为什么增加模型参数也无法解决？

因为 MSE 的最优解就是条件均值。

即使模型具有无限的拟合能力，在相同目标下仍然会得到这个结果。

这里需要区分两个概念：

| 概念 | 含义 |
|---|---|
| Network Expressivity | 神经网络能够拟合多复杂的函数 |
| Distribution Expressivity | Policy 能够表示多复杂的概率分布 |

**增加网络规模可以提高函数表达能力，但不一定提高输出分布的表达能力。**

这也是为什么需要引入 Generative Model。

---

## 3. 如何表示复杂的 Policy？

根据 Action Space 的不同，可以选择不同的参数化方式。

| Policy | 表达能力 | 局限性 |
|---|---|---|
| Deterministic | 单个动作 | 无法表示多峰分布 |
| Gaussian | 单峰连续分布 | 难以表达多个决策模式 |
| Gaussian Mixture | 多峰连续分布 | 需要确定分量数量 |
| Categorical | 离散概率分布 | 连续动作需要离散化 |
| Autoregressive | 复杂联合分布 | 串行生成 |
| Diffusion | 复杂连续分布 | 多步采样 |
| Flow Matching | 复杂连续分布 | 需要数值积分 |

对于 LLM，我们通常采用 Autoregressive Policy。

$$
p(a_1,\dots,a_n|s)
=
\prod_{i=1}^{n}
p(a_i|a_{\lt i},s)
$$

对于 Robotics，动作通常是高维连续向量，因此 Diffusion Policy 和 Flow Matching 非常自然。

---

## 4. Flow Matching

这是 Slides 11–14 的数学核心。

### 4.1 为什么需要 Flow Matching？

我们希望从复杂的专家动作分布中采样：

$$
a\sim p_{\mathrm{expert}}(a|s)
$$

但是这个分布未知。

我们知道如何从简单分布采样：

$$
x_0\sim\mathcal N(0,I)
$$

因此，可以学习一个变换，将简单分布映射到复杂分布。

```text
Gaussian Noise                         Expert Actions

       • •                                 • • •
     • • • •          Learned Flow        • • • •
    • • • • •   ────────────────────→
     • • • •                              • • • •
       • •                                 • • •

      t = 0                                t = 1
```

### 4.2 构造一条路径

这一节的 $t$ 表示生成动作时的插值进度，与环境中的决策步分开计时。

从数据集中采样专家动作：

$$
x_1\sim p_{\mathrm{data}}(a|s)
$$

从 Gaussian 中采样噪声：

$$
x_0\sim\mathcal N(0,I)
$$

构造线性插值：

$$
x_t=(1-t)x_0+tx_1
$$

其中：

$$
t\sim U(0,1)
$$

对时间求导：

$$
\frac{dx_t}{dt}=x_1-x_0
$$

于是我们获得了监督学习所需要的目标速度。

### 4.3 学习 Velocity Field

训练神经网络：

$$
v_\theta(x_t,t,s)
$$

使其预测当前位置的速度。

$$
\boxed{
\mathcal L_{\mathrm{FM}}
=
\mathbb E
\left[
\left\|
v_\theta(x_t,t,s)-(x_1-x_0)
\right\|^2
\right]
}
$$

这里有一个非常值得思考的问题。

**前面说 MSE 无法解决多峰问题，为什么 Flow Matching 又可以使用 MSE？**

因为两者的预测对象不同。

| 方法 | 输入 | 预测目标 |
|---|---|---|
| Regression BC | $s$ | 最终动作 $a$ |
| Flow Matching | $s,x_t,t$ | 局部速度 $v$ |

Flow Matching 的最优预测仍然是条件均值，但它学习的是不同位置、不同时间下的条件平均速度。不同初始噪声沿速度场运动，最终可以得到不同的动作。

[![从左侧单峰噪声经过中间速度场到达右侧双峰目标分布](../assets/imitation/slide-14.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=14)

*CS224R · Slide 14。横轴是生成时间，纵轴是样本位置，中间的颜色表示速度的方向和大小。左右两侧分别是初始分布和目标分布。*

### 4.4 Inference

给定当前状态 $s$，首先采样：

$$
x_0\sim\mathcal N(0,I)
$$

然后通过 Euler Method 进行迭代：

$$
x_{t+\Delta t}
=
x_t+\Delta t\,v_\theta(x_t,t,s)
$$

最终获得动作：

$$
a=x_1
$$

整个过程可以简化为：

```python
x = torch.randn(action_dim)

for i in range(num_steps):
    t = i / num_steps
    velocity = model(x, t, state)
    x = x + velocity / num_steps

action = x
```

---

## 5. Action Chunking

Slides 18–20 引出了另一个问题。

假设机器人控制频率为 50 Hz，每隔 20 ms 就需要执行一次动作。

普通 Policy 每次预测一个动作：

$$
a_t\sim\pi_\theta(a_t|s_t)
$$

但 Diffusion 或 Flow Matching 需要多步推理，可能无法满足实时性要求。

因此，可以一次预测多个动作：

$$
\boxed{
a_{t:t+K-1}
\sim
\pi_\theta(\cdot|s_t)
}
$$

[![逐步决策与每三步生成一段动作的时间线](../assets/imitation/slide-18.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=18)

*CS224R · Slide 18。每一行是一次策略调用，每一列是一次动作执行。右图用两次调用生成了六个动作。*

### 普通 Policy

```text
Time       1    2    3    4    5    6
Observe    ✓    ✓    ✓    ✓    ✓    ✓
Inference  ✓    ✓    ✓    ✓    ✓    ✓
Action     a1   a2   a3   a4   a5   a6
```

### Action Chunking

```text
Time       1    2    3    4    5    6
Observe    ✓              ✓
Inference  ✓              ✓
Action     a1   a2   a3   a4   a5   a6
           └── Chunk ──┘  └── Chunk ──┘
```

优点：

- 降低决策频率。
- 为复杂生成模型提供更多计算时间。
- 联合建模连续动作，提高动作的一致性。

缺点：

- Chunk 内采用 Open-Loop Execution 时，无法及时利用环境反馈。
- Chunk 过长会降低纠错能力。

实际系统也可以预测较长的动作序列，只执行前面的一部分，然后重新规划。

---

## 6. Compounding Errors

**Slides 23–24 是整节课最重要的理论部分之一。**

即使我们已经解决了动作分布的表达能力问题，BC 仍然存在另一个根本缺陷。

### 6.1 Supervised Learning 与 Sequential Decision Making

普通监督学习中：

$$
x_i\rightarrow\hat y_i
$$

当前预测通常不会影响下一个输入。

而在决策任务中：

$$
s_t\rightarrow a_t\rightarrow s_{t+1}
\rightarrow a_{t+1}
$$

当前的预测会影响未来的输入。

因此，部署时可能出现以下情况。

$$
\boxed{
d_{\pi_\theta}(s)\neq d_{\pi_E}(s)
}
$$

即 Distribution Shift。

```mermaid
flowchart LR
    A[Expert State] --> B[Small Error]
    B --> C[Unseen State]
    C --> D[Larger Error]
    D --> E[Further Distribution Shift]
    E --> C

    style B fill:#855d24,color:#fff
    style D fill:#943737,color:#fff
    style E fill:#943737,color:#fff
```

### 6.2 为什么误差会累积？

假设模型在专家状态分布下，每一步的分类错误率为 $\epsilon$。

在简化的独立错误假设下，连续 $T$ 步均不犯错的概率为：

$$
P(\mathrm{no\ error})=(1-\epsilon)^T
$$

假设单步准确率为 99%。

| Horizon | 全程无错误概率 |
|---:|---:|
| 10 | 90.44% |
| 50 | 60.50% |
| 100 | 36.60% |
| 500 | 0.66% |
| 1000 | 0.0043% |

全程无误和任务成功是两个指标。机器人即使第一次抓空，也可能在第二次尝试时抓稳把手。

如果第一次错误导致后续所有动作都受到影响，在有界单步代价等经典 BC 分析假设下，累计额外代价最坏可以达到：

$$
O(T^2\epsilon)
$$

这就是 Compounding Errors。

### 6.3 与 LLM 的关系

这个问题在 LLM 中对应 **Exposure Bias**。

SFT 训练时：

$$
p_\theta(y_t|x,y_{\lt t}^{expert})
$$

Inference 时：

$$
p_\theta(y_t|x,\hat y_{\lt t})
$$

训练使用专家提供的前缀，推理使用模型自己生成的前缀。

一旦中间某一步推理错误，模型就可能进入训练数据中较少出现的状态。

对于 Long CoT 和 Multi-Turn Agent，这个问题尤其值得关注。

---

## 7. DAgger

Slides 25–26 给出了解决方案。

既然 BC 的问题在于训练数据没有覆盖模型实际访问的状态，那么就让模型自己生成这些状态，再由专家提供正确动作。

[![DAgger 让学习策略访问状态，由专家提供修正动作并合并数据](../assets/imitation/slide-25.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=25)

*CS224R · Slide 25。沿左图的轨迹看，专家对模型实际到达的位置给出动作，即使这个位置已经偏离原始示范。*

### 7.1 Dataset Aggregation

```mermaid
flowchart TD
    A[Expert Dataset] --> B[Train Policy]
    B --> C[Rollout Current Policy]
    C --> D[Collect Visited States]
    D --> E[Query Expert Actions]
    E --> F[Aggregate Dataset]
    F --> B

    style C fill:#285477,color:#fff
    style E fill:#246347,color:#fff
```

具体过程：

1. 使用专家数据训练初始 Policy。
2. 使用当前 Policy 与环境交互。
3. 收集当前 Policy 访问的状态。
4. 让专家对这些状态提供正确动作。
5. 合并数据集，重新训练。

$$
\mathcal D
\leftarrow
\mathcal D\cup
\{(s,\pi_E(s)):s\sim d_{\pi_\theta}\}
$$

### 7.2 BC 与 DAgger 的区别

| | BC | DAgger |
|---|---|---|
| 状态来源 | Expert | Current Policy 等 |
| 动作标签 | Expert | Expert |
| 训练目标 | Supervised Loss | Supervised Loss |
| Online Interaction | 不需要 | 需要 |
| 纠错数据 | 不一定存在 | 主动收集 |
| 典型累计误差界 | $O(T^2\epsilon)$ | 特定假设下 $O(T\epsilon)$ |

若上线后每一步的错误率都能控制在 $\epsilon$，且每次错误造成的后续额外代价有与 $T$ 无关的常数上界，累计额外代价才可控制在 $O(T\epsilon)$。仅仅合并数据不能保证这一点。

DAgger 虽然引入了 Online Interaction，但仍然属于 Imitation Learning，因为监督信号来自专家动作。

### 7.3 Human Intervention

实际机器人训练中，让专家标注每一步的成本很高。

因此可以让机器人自主执行，在出现错误时由专家接管，提供一段纠正轨迹，再将其加入数据集。

这也可以启发 LLM Agent 的数据构建：

```text
Model Rollout
      ↓
Incorrect Reasoning / Tool Call
      ↓
Teacher Correction
      ↓
Corrective Trajectory
      ↓
SFT
```

---

## 8. Data Collection

最后，课件讨论了专家数据如何获得。

| 方法 | 特点 |
|---|---|
| Human Demonstration | 直接记录人类操作 |
| Teleoperation | 人类远程操控机器人 |
| Kinesthetic Teaching | 人类直接引导机器人运动 |
| Human Video | 数据丰富，但存在 Embodiment Gap |
| Intervention | 收集模型失败后的纠正行为 |

其中 Embodiment Gap 指人类和机器人的身体结构、自由度、运动能力等存在差异，导致人类动作难以直接映射为机器人动作。

---

## 9. 这节课在整个 RL 体系中的位置

我认为你学习这节课时，最需要建立下面这条逻辑链。

| 遇到的问题 | 引出的解决方案 |
|---|---|
| 不知道如何设计 Reward | Imitation Learning |
| 如何学习专家的动作 | Behavior Cloning |
| MSE 导致多个合理动作被平均 | Expressive Policy |
| 如何学习复杂的连续分布 | Diffusion、Flow Matching |
| 生成模型推理开销过大 | Action Chunking |
| 部署时状态分布发生变化 | DAgger |
| 专家标注成本过高 | Human Intervention |
| 没有专家动作，只有结果反馈 | Reinforcement Learning |

最后一个问题引出下一讲 [Policy Gradient](methods.md#policy-gradient)。

把这些概念放回 LLM Post-Training，可以看到以下对应关系。

| Imitation Learning | LLM Post-Training |
|---|---|
| Behavior Cloning | SFT |
| Expert Demonstration | Teacher-generated Data |
| Distribution Shift | Exposure Bias |
| Compounding Errors | Long-CoT Error Accumulation |
| DAgger | On-Policy Distillation（思想相近） |
| Reward-based Learning | PPO、GRPO |

建议重点掌握 **BC 的优化目标、Flow Matching 的数学推导、Compounding Errors 和 DAgger**。这四个知识点构成了本节课的主体。
