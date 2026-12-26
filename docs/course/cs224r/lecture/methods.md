# 02 · Policy, Value & Model

## Policy Gradient

假设机器人反复尝试，只有杯子成功放入柜子时才得到奖励。即使环境无法求导，也能对采样动作的对数概率求导。REINFORCE 用一次尝试的 Return 给每一步加权。

$$
\nabla_\theta J =
\mathbb E\left[\sum_t \gamma^t G_t
\nabla_\theta\log\pi_\theta(a_t\mid s_t)\right].
$$

一次成功可能来自正确的开门动作，也可能只是柜门恰好没关紧。直接用 $G_t$ 更新，梯度方差很大。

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
