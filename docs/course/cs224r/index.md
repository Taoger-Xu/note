---
title: CS224R
topics: [rlhf, agent]
comments: false
---

# CS224R · Deep Reinforcement Learning

假设一个机器人要把杯子放进柜子。它可以模仿人类示范，可以试错，也可以先预测推门后会发生什么。**同一个任务，为什么会有不同的学习方法？**

这组笔记按问题重组 [Stanford CS224R · Spring 2026](https://cs224r.stanford.edu/) 的课程内容。四讲沿用同一个例子，最后把决策问题迁移到 LLM 和 Robotics。

## Roadmap

[![CS224R 路线图，从长期回报到算法选择、数据约束与应用](assets/cs224r-roadmap.png)](assets/cs224r-roadmap.svg)

点击图片查看矢量图。上半部分按学习对象区分方法，下半部分按训练约束选择工具。两者可以组合，例如 SAC 同时属于 Actor-Critic 和 Off-Policy RL。

## 四种方法如何改进 Policy？

| 流派 | 核心思想 | 代表算法 |
| --- | --- | --- |
| Value-Based | 学习动作的价值，再选择动作 | Q-Learning、DQN |
| Policy-Based | 直接优化 Policy 的参数 | REINFORCE |
| Actor-Critic | 利用 Value 指导 Policy 更新 | A2C、PPO、SAC |
| Model-Based | 学习环境动力学，预测未来并进行规划 | MBPO、Dreamer |

Actor-Critic 结合了 Value-Based 和 Policy-Based 的思想。Model-Based 也可以与上述方法组合，例如 MBPO 用模型生成的短轨迹补充 SAC 的训练数据。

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
