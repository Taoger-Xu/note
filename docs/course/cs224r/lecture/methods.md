# 02 · Policy, Value & Model

## Policy Gradient

[Stanford CS224R · Lecture 3 · Policy Gradients](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf)

上一讲，专家可以示范机器人怎样开门、抓杯子。现在拿掉示范，只在杯子放进柜子后给 1 分，失败给 0 分。**不知道哪一步动作正确，怎样用最后的分数更新 Policy？**

```mermaid
flowchart TD
    A["最大化期望 Return"] --> B["环境不可微，如何求导？"]
    B --> C["Log-Derivative Trick → REINFORCE"]
    C --> D["梯度噪声大"]
    C --> E["Rollout 成本高"]
    D --> F["Reward-to-Go + Baseline"]
    E --> G["Importance Sampling"]
    F --> H["用什么衡量动作的相对表现？"]
    G --> I["新旧策略能相差多远？"]
    style C fill:#285477,color:#fff
    style F fill:#246347,color:#fff
    style G fill:#246347,color:#fff
```

### 1. 从 BC 到 Online RL

BC 提高专家动作的概率。Online RL 让当前策略先尝试，再根据结果调整它所选动作的概率。

| | Behavior Cloning | REINFORCE |
| --- | --- | --- |
| 谁选择动作？ | 专家 | 当前 Policy |
| 环境提供什么？ | 训练时只需已有示范 | 每次尝试的 Reward |
| 如何更新？ | 拟合专家动作 | 用 Return 给采样动作的梯度加权 |

沿用上一讲的时间下标，执行 $a_t$ 后收到 $r_{t+1}$。本节与课件一样，考虑有限长度的 Episode，令 $\\gamma=1$。

$$
R(\\tau)=\\sum_{t=0}^{T-1}r_{t+1},
\\qquad
J(\\theta)=\\mathbb E_{\\tau\\sim p_\\theta}[R(\\tau)].
$$

要最大化 $J$，需要知道参数变化时，成功轨迹出现的概率如何变化。

### 2. 环境不可微，如何求导？

机器人是否把杯子放稳、搜索引擎返回了什么，都很难直接反向传播。只要给定轨迹的奖励不显式依赖 $\\theta$，就可以把求导放在轨迹概率上。

$$
\\begin{aligned}
\\nabla_\\theta J
&=\\int R(\\tau)\\nabla_\\theta p_\\theta(\\tau)\\,d\\tau \\\\
&=\\int R(\\tau)p_\\theta(\\tau)
\\nabla_\\theta\\log p_\\theta(\\tau)\\,d\\tau \\\\
&=\\mathbb E_{\\tau\\sim p_\\theta}
\\left[R(\\tau)\\nabla_\\theta\\log p_\\theta(\\tau)\\right].
\\end{aligned}
$$

第二步用了 **Log-Derivative Trick**，即 $\\nabla p=p\\nabla\\log p$。这样就能通过采样估计期望。

接下来，把轨迹概率拆成初始状态、策略和环境转移三部分。

$$
p_\\theta(\\tau)=\\rho_0(s_0)
\\prod_{t=0}^{T-1}\\pi_\\theta(a_t\\mid s_t)
P(s_{t+1}\\mid s_t,a_t).
$$

[![轨迹概率取对数后，初始状态和环境转移项的梯度为零](../assets/policy-gradient/slide-10.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=10)

*Slide 10 · 看红线划去的两项。固定一条轨迹后，初始状态分布和环境转移都不含策略参数。*

取对数后乘积变成求和，求导时只剩下 Policy 项。代回上式得到

$$
\\boxed{
\\nabla_\\theta J=
\\mathbb E_{\\tau\\sim p_\\theta}\\left[
R(\\tau)\\sum_{t=0}^{T-1}
\\nabla_\\theta\\log\\pi_\\theta(a_t\\mid s_t)
\\right]}.
$$

环境仍然决定我们会遇到哪些状态、拿到多少分。计算梯度时，只需要模型给出已采样动作的 Log Probability。

### 3. REINFORCE

用当前策略采样 $N$ 条轨迹，把期望替换成样本平均，就得到 Monte Carlo 估计。

$$
\\hat g=\\frac1N\\sum_{i=1}^{N}
R(\\tau_i)\\sum_t
\\nabla_\\theta\\log\\pi_\\theta(a_{i,t}\\mid s_{i,t}),
\\qquad
\\theta\\leftarrow\\theta+\\alpha\\hat g.
$$

回到放杯子的例子。成功轨迹的权重为 1，失败轨迹的权重为 0。成功带来的更新会鼓励整条轨迹上的动作，包括开门前那次多余的挥手。失败轨迹里即使有一次完美的抓取，也没有直接的梯度贡献。

**整条轨迹只有一个分数，怎样让每一步得到更有用的反馈？**

### 4. Causality & Reward-to-Go

先看一个有中间奖励的例子。机器人向前走了几步，又向后退了一步。第三步决策时，前两步拿到的奖励已经无法改变。

| Step | 即时 Reward | 整条轨迹的 Return | 从当前步起的 Return |
| --- | ---: | ---: | ---: |
| 1 | +5 | 6 | 6 |
| 2 | +3 | 6 | 1 |
| 3 | −4 | 6 | −2 |
| 4 | +2 | 6 | 2 |

[![机器人行走示例中，求和起点从轨迹开头移到当前动作](../assets/policy-gradient/slide-14.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=14)

*Slide 14 · 两行公式只改了内层求和的起点。第 3 步的权重从 6 变成 −2。*

为什么可以去掉过去的奖励？关键是给定状态后，Score Function 的期望为零。

$$
\\begin{aligned}
\\mathbb E_{a\\sim\\pi_\\theta(\\cdot\\mid s)}
[\\nabla_\\theta\\log\\pi_\\theta(a\\mid s)]
&=\\sum_a\\nabla_\\theta\\pi_\\theta(a\\mid s)\\\\
&=\\nabla_\\theta 1=0.
\\end{aligned}
$$

给定采样动作前的历史，过去的奖励是常数。用它乘上零均值的 Score，期望仍为零。因此可以把 $R(\\tau)$ 换成 **Reward-to-Go**，去掉这部分噪声。

$$
G_t=\\sum_{k=t}^{T-1}r_{k+1}.
$$

如果只有最终答案得分，所有 $G_t$ 仍然相同。对只有 Terminal Reward 的 LLM 推理任务，这一步还无法区分哪个 token 起了关键作用。

### 5. Baseline & Advantage

课件里，机器人向前摔倒也能拿到正分。若正常水平是 4 分，拿到 1 分的动作还值得鼓励吗？

| 行为 | 示例 Return | 减去固定 Baseline 4 |
| --- | ---: | ---: |
| 向前摔倒 | 1 | −3 |
| 蹒跚前进 | 2 | −2 |
| 正常行走 | 5 | +1 |
| 快速奔跑 | 8 | +4 |

[![减去固定基线后，低于参考水平的行为得到负权重](../assets/policy-gradient/slide-17.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=17)

*Slide 17 · 减去常数可以改变单条样本的更新方向，同时保持期望梯度不变。*

沿用上一节的零均值性质，只要 $b(s_t)$ 在采样当前动作前已经确定，就可以减去它。合适的 Baseline 能降低梯度方差。

$$
\\boxed{
\\nabla_\\theta J=
\\mathbb E\\left[\\sum_t
\\nabla_\\theta\\log\\pi_\\theta(a_t\\mid s_t)
\\underbrace{(G_t-b(s_t))}_{\\hat A_t}
\\right]}.
$$

柜门开着和关着，放杯子的难度不同。用当前状态下的预期收益 $V^\\pi(s_t)$ 作参照，$G_t-V^\\pi(s_t)$ 就是一次采样得到的 Advantage 估计。

### 6. 用 Autograd 实现

[Slide 19](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=19) 的关键是构造一个 Surrogate Loss。让 Autograd 对选中动作的 Log Probability 求导，Advantage 只提供权重。

$$
\\mathcal L_{PG}=-\\frac1N\\sum_{i,t}
\\log\\pi_\\theta(a_{i,t}\\mid s_{i,t})
\\operatorname{stopgrad}(\\hat A_{i,t}).
$$

```python
# logits: [B, T, V]，与 actions 的时间步已对齐
# actions、returns、baseline、mask: [B, T]
log_probs = logits.log_softmax(dim=-1)
chosen = log_probs.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
advantage = (returns - baseline).detach()

loss = -(chosen * advantage * mask).sum(dim=1).mean()
optimizer.zero_grad()
loss.backward()
optimizer.step()
```

负号把 Gradient Ascent 转为优化器默认的 Gradient Descent。对于 Search Agent，只有模型生成的 token 参与 Policy Loss，Prompt、检索结果和 Padding 对应的 mask 为 0。

**Loss 接近零，梯度也接近零吗？** 两个样本的加权损失可以相互抵消，但它们对参数的导数未必抵消。判断策略是否进步，还要观察独立评测集上的任务成功率。

### 7. Importance Sampling

REINFORCE 更新一次后，下一批数据应由新策略生成。长推理、搜索和工具调用都很耗时，能否让同一批 Rollout 多训练几次？

设旧策略 $\\pi_{\\mathrm{old}}$ 负责采样，当前策略 $\\pi_\\theta$ 是优化目标。只要旧分布覆盖目标分布的支持集，就可以换一个分布计算期望。

$$
\\mathbb E_{p_\\theta}[f(\\tau)]
=\\mathbb E_{p_{\\mathrm{old}}}\\left[
\\frac{p_\\theta(\\tau)}{p_{\\mathrm{old}}(\\tau)}f(\\tau)
\\right].
$$

在相同环境下，轨迹概率中的初始分布和转移概率相消。剩下的是每一步动作概率比的乘积。

$$
\\frac{p_\\theta(\\tau)}{p_{\\mathrm{old}}(\\tau)}
=\\prod_t\\rho_t,
\\qquad
\\rho_t=\\frac{\\pi_\\theta(a_t\\mid s_t)}
{\\pi_{\\mathrm{old}}(a_t\\mid s_t)}.
$$

[![整条轨迹的概率比展开为各步动作概率比的乘积](../assets/policy-gradient/slide-23.png)](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=23)

*Slide 23 · 绿色部分是分布修正项。序列越长，连乘带来的波动可能越大。*

假设一条轨迹上每一步的 Ratio 都是 1.01，经过 1,000 步，乘积约为 20,959。少量大权重样本就可能主导一次更新。

[Slides 24–26](https://cs224r.stanford.edu/slides/03_cs224r_policy_gradients_2026.pdf#page=24) 进一步讨论了常见的局部近似。固定旧策略访问的状态和采样得到的 Advantage，只用当前步的 Ratio 构造目标。

$$
L(\\theta)=\\mathbb E_{\\mathrm{old}}
[\\rho_t(\\theta)\\hat A_t].
$$

单步 Ratio 只修正给定状态下的动作概率。例如新策略第一轮就查到了证据，旧策略却反复搜索。重新加权旧轨迹，无法补出缺失的新状态。因此复用数据时还要限制新旧策略的差距。

### 8. 从 Policy Gradient 到 PPO、GRPO

训练时可以把上面的公式拆成三个问题。

| 问题 | 对应项 | 作用 |
| --- | --- | --- |
| 优化哪一个动作？ | $\\nabla_\\theta\\log\\pi_\\theta(a_t\\mid s_t)$ | 给出提高该动作概率的方向 |
| 这个动作比预期好多少？ | $\\hat A_t$ | 决定更新方向和权重 |
| 新策略还会多大概率选它？ | $\\rho_t$ | 衡量相对旧策略的概率变化 |

PPO 用 Clip 限制继续放大概率变化所能获得的收益。常见的 GRPO 实现则用同一 Prompt 下多条回答的相对得分构造 Advantage。若组内得分全相同，组内相对奖励就无法提供更新信号。

回到放杯子的任务。用 $G_t$ 评价开门动作，得等到整次尝试结束。**能否在门刚打开时，就估计这一步让成功的希望提高了多少？**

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
