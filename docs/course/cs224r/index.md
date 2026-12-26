---
title: CS224R
topics: [rlhf, agent]
comments: false
---

# CS224R · Deep Reinforcement Learning

这组笔记按问题重组 [Stanford CS224R · Spring 2026](https://cs224r.stanford.edu/) 的课程内容。四讲以机器人把杯子放进柜子为例，最后把决策问题迁移到 LLM 和 Robotics。

## 为什么有这么多算法？

同样是让机器人把杯子放进柜子，在模拟器里可以反复试错，换成真机，每摔一个杯子都有代价。如果手头已有大量成功示范，先模仿人类可能更划算。

**任务目标相同，训练条件不同，算法的取舍就会不同。** 选方法时，可以先问五个问题。

- **采样成本**有多高？能让当前策略反复试错，还是只能用已有数据？
- **监督信号**从哪里来？专家演示更容易获得，还是每一步的奖励更容易定义？
- **训练稳定性**有多重要？能投入多少时间调参、排查训练失败的原因？
- **动作空间**有多大？只需选择开门或关门，还是要连续控制多个关节？
- **环境动力学**容易学吗？能否准确预测推门后门会转多少、杯子会不会滑落？

## 五类方法如何追求同一个目标？

强化学习希望找到一组策略参数 $\theta$，让策略与环境交互产生的轨迹 $\tau$ 获得尽可能高的期望累计奖励。

$$
\max_\theta\; \mathbb{E}_{\tau \sim p_\theta(\tau)}
\left[\sum_{t=1}^{T} r(s_t,a_t)\right]
$$

| 方法 | 如何改进决策？ | 代表算法 |
| --- | --- | --- |
| Imitation Learning | 模仿表现好的专家，可以不显式计算奖励 | BC、DAgger |
| Policy Gradients | 直接估计上式对策略参数的梯度，据此更新策略 | REINFORCE |
| Actor-Critic | Critic 估计当前策略的价值，Actor 据此改进策略 | A2C、PPO、SAC |
| Value-Based | 估计最优动作价值，选择预期回报最高的动作 | Q-Learning、DQN |
| Model-Based | 学习环境动力学，用预测结果规划动作或改进策略 | MBPO、Dreamer |

这五类方法可以组合。例如，MBPO 用模型生成短轨迹，再交给 SAC 更新策略。

## Roadmap

[![CS224R 路线图，从长期回报到算法选择、数据约束与应用](assets/cs224r-roadmap.png)](assets/cs224r-roadmap.svg)

点击图片查看矢量图。上半部分按学习对象区分方法，下半部分按训练约束选择工具。两者可以组合，例如 SAC 同时属于 Actor-Critic 和 Off-Policy RL。

## 遇到具体问题时，如何选择方法？

| 遇到的问题 | 引出的方向 | 解决方法 |
| --- | --- | --- |
| 如何利用专家经验？ | Imitation Learning | BC、DAgger |
| 如何降低梯度方差？ | Actor-Critic | Baseline、GAE |
| 如何限制策略更新幅度？ | Trust Region | TRPO、PPO |
| 如何复用历史数据？ | Off-Policy RL | Replay Buffer、SAC |
| 无法继续与环境交互？ | Offline RL | CQL、IQL |
| Reward 难以设计？ | Reward Learning | Preference Learning、RLHF |
| 环境交互成本过高？ | Model-Based RL | Model Rollout、Planning |
| 如何泛化到不同任务？ | Multi-Task RL | Goal Conditioning |
| 如何快速适应新任务？ | Meta-RL | Learning to Adapt |
| 如何解决长程决策问题？ | Hierarchical RL | Subgoal、Options |

## Lecture

| 笔记 | 核心问题 | 对应课堂日期 |
| --- | --- | --- |
| [01 · MDP & Imitation Learning](lecture/objective.md) | 如何评价一连串动作？只有示范时如何起步？ | 4/1、4/3 |
| [02 · Policy, Value & Model](lecture/methods.md) | 直接改进策略、估计动作价值、预测环境，各需要学什么？ | 4/8–4/17、5/6 |
| [03 · Data & Reward](lecture/data.md) | 能否复用旧数据？没有明确的奖励函数怎么办？ | 4/15、4/22、4/24 |
| [04 · Generalization & Applications](lecture/applications.md) | 换任务、换环境之后，哪些经验还能用？ | 4/29、5/1、5/8–5/27 |
