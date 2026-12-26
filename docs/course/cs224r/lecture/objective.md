# 01 · MDP & Imitation Learning

[Stanford CS224R · Spring 2026 · Lecture 2 原课件](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf)

**如果专家已经示范了如何完成任务，能否直接从示范中学会决策？** 先看两个不同的失败原因。机器人可能在熟悉的状态下选错动作，也可能因为自己的失误进入从未见过的状态。

## MDP & Objective

柜门关着，机器人直接伸手会撞到门。先开门虽然多花一步，却让后续放杯成为可能。评价当前动作，需要考虑它对未来的影响。

用 MDP 表示这个过程。状态 $s_t$ 包含门的开合程度、杯子位置和机械臂姿态。策略 $\pi(a_t\mid s_t)$ 选择动作，环境按 $P(s_{t+1}\mid s_t,a_t)$ 转移，并给出 $r_{t+1}$。

一次交互产生一条 Trajectory $\tau=(s_0,a_0,r_1,s_1,\ldots,s_T)$。若当前状态包含预测下一步所需的历史信息，给定动作后就有

$$
P(s_{t+1}\mid s_0,a_0,\ldots,s_t,a_t)
=P(s_{t+1}\mid s_t,a_t).
$$

这就是 Markov Property。机器人相机拍到的单帧图像是 Observation，可能看不出柜门正在打开还是关闭。下面假设策略可以获得完整状态。

用 $\gamma\in[0,1]$ 控制未来奖励的权重，定义 Return 和策略目标。

$$
G_t=\sum_{k=t}^{T-1}\gamma^{k-t}r_{k+1},
\qquad
J(\pi)=\mathbb E_{\tau\sim p_\pi}[G_0].
$$

$G_t$ 衡量一次尝试从当前时刻起的收益。$J(\pi)$ 对初始状态、策略采样和环境随机性取期望。RL 希望找到使 $J$ 最大的策略。

## Behavior Cloning

如果已经有专家示范，可以暂时绕开奖励设计。将每个状态下的专家动作作为监督信号。

$$
\mathcal L_{BC}(\theta)=-\mathbb E_{(s,a)\sim D_E}
[\log\pi_\theta(a\mid s)].
$$

这里的 $D_E$ 来自专家轨迹。把采样过程拆开，先从专家访问的状态分布 $d_E$ 中取出 $s$，再看专家在这个状态下如何选择 $a$。忽略与参数无关的专家分布熵，最小化上式等价于最小化

$$
\mathbb E_{s\sim d_E}
\left[D_{\mathrm{KL}}\big(
\pi_E(\cdot\mid s)\Vert\pi_\theta(\cdot\mid s)
\big)\right].
$$

这个式子给出了检查 BC 的两个角度。

- **看括号内**。在同一个状态下，模型能否表示专家可能采取的多种动作？
- **看期望外层**。部署后，模型访问的状态还在 $d_E$ 覆盖的范围内吗？

## Expressive Policy

### 为什么 MSE 会选出没人做过的动作？

[![驾驶示范中的方向盘转角呈双峰分布](../assets/imitation/slide-6.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=6)

*CS224R · Slide 6。看右侧的两个峰。平均转角可能恰好落在专家很少选择的区域。*

假设前方有障碍物，专家一半向左绕行 $a=-1$，一半向右绕行 $a=1$。如果模型只能输出一个转角 $u$，它的期望误差为

$$
\mathcal L(u)=\tfrac12(u+1)^2+\tfrac12(u-1)^2=u^2+1.
$$

最优解 $u=0$ 意味着直行。两种绕行方式都能成功，平均之后却可能撞上障碍物。

更一般地，最小化 MSE 得到 $f^*(s)=\mathbb E[a\mid s]$。即便网络能精确拟合这个函数，输出仍是均值。**加宽网络能拟合更复杂的函数，改变输出分布才能让同一个输入产生多种选择。**

| Policy | 网络预测什么 | 如何得到动作 |
| --- | --- | --- |
| Categorical | 离散动作的 logits | 从类别分布采样 |
| Gaussian | 均值和方差 | 从单峰连续分布采样 |
| Gaussian Mixture | 各分量的权重、均值和方差 | 先选分量，再采样 |
| Autoregressive | 给定前缀的下一个动作分量分布 | 逐个生成分量 |
| Flow Matching | 给定状态、时间和当前位置的速度 | 从噪声出发，沿速度场积分 |

## Flow Matching

### 为什么不能直接把噪声回归到动作？

固定状态 $s$，从专家数据中取动作 $x_1$，独立采样噪声 $x_0\sim\mathcal N(0,I)$。如果用 MSE 训练 $f_\theta(x_0,s)$ 预测 $x_1$，最优解仍然是

$$
\mathbb E[x_1\mid x_0,s]=\mathbb E[x_1\mid s].
$$

噪声与目标动作独立，模型完全可以忽略噪声。课件第 12–13 页的关键一步是改成学习**沿途每个位置应该往哪里走**。

### Training

用 $u\in[0,1]$ 表示生成过程的时间，和环境决策步 $t$ 区分开。随机采样 $u\sim U(0,1)$，在噪声与专家动作之间构造一条直线。

$$
x_u=(1-u)x_0+ux_1,
\qquad
\frac{dx_u}{du}=x_1-x_0.
$$

已知路径上任意一点的目标速度，就能构造监督学习任务。

$$
\mathcal L_{\mathrm{FM}}=
\mathbb E\left[
\left\|v_\theta(x_u,u,s)-(x_1-x_0)\right\|_2^2
\right].
$$

**为什么这里用 MSE 又可行了？** 当 $u>0$ 时，$x_u$ 已经包含目标动作的信息。模型估计的是给定当前位置和时间的平均速度。不同位置的速度可以不同，因此一批初始噪声可以逐渐分流到多个峰。

[![从左侧单峰噪声经过中间速度场到达右侧双峰目标分布](../assets/imitation/slide-14.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=14)

*CS224R · Slide 14。横轴是生成时间，纵轴是样本位置，中间的颜色表示速度的方向和大小。左右两侧分别是初始分布和目标分布。*

### Inference

推理时只有当前状态 $s$ 和新采样的噪声。将区间分成 $N$ 步，用 Euler Method 沿预测速度前进。

$$
x_{u+\Delta u}=x_u+\Delta u\,v_\theta(x_u,u,s),
\qquad \Delta u=1/N.
$$

```python
@torch.no_grad()
def sample_action(model, state, action_dim, steps=10):
    x = torch.randn(state.shape[0], action_dim, device=state.device)
    for i in range(steps):
        u = x.new_full((x.shape[0], 1), i / steps)
        x = x + model(x, u, state) / steps
    return x
```

训练时可以直接采样路径上的一点。推理时需要连续调用模型多次，这就引出了控制频率的问题。

## Action Chunking

机器人以 50 Hz 执行动作，每隔 20 ms 就需要一个新指令。如果开门需要连续地抓紧、转动和拉动把手，可以让策略一次生成一段动作。

$$
(a_t,\ldots,a_{t+K-1})\sim\pi_\theta(\cdot\mid s_t).
$$

[![逐步决策与每三步生成一段动作的时间线](../assets/imitation/slide-18.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=18)

*CS224R · Slide 18。每一行是一次策略调用，每一列是一次动作执行。右图用两次调用生成了六个动作。*

当 $K=3$ 且整段执行时，机器人仍每 20 ms 执行一个动作，策略每 60 ms 才需要给出一段新动作。联合生成还能减少前一步决定向左、后一步又向右的情况。

代价是反馈延迟。如果第二步把手滑脱，第三步仍会按原计划拉门。可以一次预测 $K$ 步，只执行前 $H$ 步就重新观察，其中 $H\le K$。**预测多远和多久纠正一次可以分开设置。**

## Compounding Errors

即使策略能完美表示多峰分布，机器人依然可能打不开柜门。专家总能抓稳把手，训练数据里就很少出现抓空后的画面。模型一旦抓空，下一步却必须从这个陌生状态继续决策。

$$
s_t\xrightarrow{\pi_\theta}a_t
\xrightarrow{P}s_{t+1}
\xrightarrow{\pi_\theta}a_{t+1}.
$$

预测动作改变下一次输入，因此部署时的状态分布 $d_{\pi_\theta}$ 可能偏离训练分布 $d_E$。

### 单步准确率 99% 意味着什么？

假设此前一直正确时，每一步仍有 $1\%$ 的概率犯错。连续 100 步无误的概率只有 $0.99^{100}\approx36.6\%$。这是**全程无误的概率**。如果允许纠错，任务成功率可以高得多。

更糟的情况是第一次错误后再也无法恢复。假设专家轨迹上每步错误率至多为 $\epsilon$，到第 $t$ 步至少犯过一次错的概率由 union bound 给出上界 $t\epsilon$。若每步额外代价至多为 1，则未折扣累计额外代价满足

$$
\mathbb E[\Delta C]\le
\sum_{t=1}^{T}\min(1,t\epsilon)
\le \frac{T(T+1)}{2}\epsilon.
$$

这就是常见的 $O(T^2\epsilon)$ 最坏情况上界。一个 $T$ 来自出错的机会，另一个来自错误可能影响的后续步数。

## DAgger & Human Intervention

如果训练集里只有成功抓取的示范，再收集一百次相似的成功示范，也未必能教会机器人抓空后怎么办。DAgger 让当前策略决定**哪些状态需要标注**，让专家决定**这些状态下应该怎么做**。

[![DAgger 让学习策略访问状态，由专家提供修正动作并合并数据](../assets/imitation/slide-25.png)](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=25)

*CS224R · Slide 25。沿左图的轨迹看，专家对模型实际到达的位置给出动作，即使这个位置已经偏离原始示范。*

1. 在专家数据 $D_0$ 上训练初始策略。
2. 执行当前策略，收集它实际访问的状态。
3. 请专家在这些状态上标注动作，得到 $D_{\mathrm{new}}$。
4. 合并 $D\leftarrow D\cup D_{\mathrm{new}}$，重新训练并重复采样。

DAgger 引入了在线交互，优化目标仍然是模仿专家动作。若上线后每一步的错误率都能控制在 $\epsilon$，且每次错误造成的后续额外代价有与 $T$ 无关的常数上界，累计额外代价才可控制在 $O(T\epsilon)$。仅仅合并数据不能保证这一点。

### Data Collection

逐步标注很昂贵。[Slide 26](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=26) 的 Human-Gated DAgger 让专家在必要时接管，示范一小段恢复动作，例如重新对准把手、抓紧、再拉开。它节省了标注，但要求专家及时发现失误。

[Slides 28–29](https://cs224r.stanford.edu/slides/02_cs224r_imitation_2026.pdf#page=28) 进一步讨论了示范的来源。遥操作能直接记录机器人指令。人类视频更易获得，但人手和机械夹爪的自由度不同，看到人如何开门，并不能直接得到机器人各关节的控制量。这就是 Embodiment Gap。

## From BC to LLM Post-Training

把状态换成 Prompt 和已有前缀，把动作换成下一个 token，就得到了 SFT 的训练目标。

$$
\mathcal L_{\mathrm{SFT}}=
-\mathbb E_{(x,y)\sim D_E}
\sum_t\log\pi_\theta(y_t\mid x,y_{\lt t}).
$$

训练时使用专家前缀，推理时使用模型自己的前缀。这种差异称为 Exposure Bias。以 Search Agent 为例，专家第一次检索就找到证据，模型却可能得到空结果。两种数据提供的监督不同。

| 数据来源 | 模型能学到什么 |
| --- | --- |
| 专家成功轨迹 | 如何构造第一次检索请求 |
| 模型检索失败后，由专家示范改写请求 | 如何在空结果之后恢复 |
| 只给最终答案打分 | 哪条轨迹获得了更高回报，仍需判断各步贡献 |

读完这一讲，可以用两个问题诊断 BC。**同一状态有多种合理动作吗？模型犯错后的状态有示范吗？** 前者关注 Policy 的表达能力，后者关注训练数据覆盖。

如果专家无法逐步给出动作，只能判断最终答案对不对，如何用结果反馈改进策略？下一讲进入 [Policy, Value & Model](methods.md)。
