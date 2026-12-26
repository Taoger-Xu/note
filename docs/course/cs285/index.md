---
title: CS285
topics:
  - rlhf
  - post-training
  - reasoning
  - agent
comments: false
---

# CS285 · Deep Reinforcement Learning

在 Push-T 里，机器人要把一个 T 形块推到目标轮廓上。有时直接往前推，方块反而会转偏。专家会先绕到侧面，轻推一下再调整方向。**机器人怎样学会这次看似绕远、却有利于最终对齐的动作？**

这组笔记按问题梳理 [UC Berkeley CS 185/285 · Spring 2026](https://rail.eecs.berkeley.edu/deeprlcourse/) 的课程内容。从第一份作业的 Push-T 出发，先看如何模仿专家，再看如何利用回报改进策略，最后讨论只有历史数据时还能学到什么。

## Roadmap

[![CS285 路线图，从长期回报出发，比较策略梯度、价值学习和模型规划，再按训练条件选择方法，应用到 Push-T 与语言模型推理](assets/cs285-roadmap.png)](assets/cs285-roadmap.svg)

点击图片查看矢量图。上半部分看智能体要学什么，下半部分看训练时能拿到什么数据。初读可以从 HW1 的示范学习开始，沿着 Policy Gradient 读到 Actor-Critic，再回到 HW5，看看同一批示范如何用于策略改进。

## 怎样判断这一步推得好不好？

| 方法 | 在 Push-T 中怎么做？ | 代表算法 |
| --- | --- | --- |
| Imitation Learning | 看专家在相似位置怎样推，学习生成一段动作 | BC、Flow Matching |
| Policy Gradient | 多试几条轨迹，让最终对齐得更好的轨迹对策略更新产生更大影响 | REINFORCE |
| Value-Based | 比较先推侧面和直接前推的预期长期回报 | Q-Learning、DQN（离散动作） |
| Actor-Critic | 估计这一步比通常的选择好多少，据此调整策略 | PPO、SAC |
| Model-Based | 预测几种推法会让方块移到哪里，再选择动作 | MPC、MBPO |

模仿学习可以只用专家动作作为监督信号。要判断另一种推法能否做得更好，就需要评价结果。比如，先推侧面可能暂时降低重合度，却能让下一次推更容易对齐。**长期回报**能把后续收益计入这一步的评价。

## 训练条件变了，如何选择方法？

| 遇到的问题 | 对应方向 | 解决思路 |
| --- | --- | --- |
| 从左绕和从右绕都可行，平均动作却撞上方块？ | [生成式策略](lecture/imitation-learning.md#flow-matching) | 用 Flow Matching 表示多种可行的动作序列 |
| 同一动作在不同轨迹中的回报相差很大？ | [方差缩减](lecture/policy-gradients.md#actor-critic-gae) | 引入价值基线，用 GAE 估计优势 |
| 一轮更新后策略表现骤降？ | [策略更新约束](lecture/policy-gradients.md#trpo-ppo) | TRPO 约束策略变化，PPO 裁剪目标中的概率比 |
| 还能试错，怎样复用旧经验？ | [Off-Policy RL](lecture/value-functions.md#sac) | 从 Replay Buffer 采样，用 SAC 学习连续控制策略 |
| 真实交互很贵，能否用模拟补充？ | [Model-Based RL](lecture/model-based-rl.md#dyna-mbpo) | MBPO 从真实状态出发，只模拟几步以减少误差累积 |
| 只剩历史数据，如何避免高估没见过的动作？ | [Offline RL](lecture/offline-rl-exploration.md#offline-rl-challenges) | CQL 压低分布外动作的估值，IQL 从数据中的动作估计状态价值 |
| 可以自由试错，却很少得到奖励？ | [Exploration](lecture/offline-rl-exploration.md#exploration) | 用内在奖励鼓励探索新状态 |

## Lecture

| 笔记 | 核心问题 | 对应讲次 |
| --- | --- | --- |
| [01 · Imitation Learning & Flow Policies](lecture/imitation-learning.md) | 模仿误差为什么会累积？怎样一次生成多个动作？ | L1–L3 |
| [02 · Policy Gradients & Actor-Critic](lecture/policy-gradients.md) | 如何从 MDP 的长期目标推导策略梯度，再稳定地更新策略？ | L4–L6、L9–L10 |
| [03 · Value-Based RL & Q-Learning](lecture/value-functions.md) | Bellman 更新如何利用下一步的价值？从 DQN 到 SAC，连续动作带来了什么变化？ | L7–L8 |
| [04 · Control as Inference & LLM RL](lecture/vi-and-llm-rl.md) | 最大熵控制如何联系概率推断？生成答案时如何利用可验证奖励？ | L11–L14 |
| [05 · Model-Based RL](lecture/model-based-rl.md) | 有了动力学模型，何时直接规划，何时生成数据训练策略？ | L15–L16 |
| [06 · Offline RL & Exploration](lecture/offline-rl-exploration.md) | 不能交互时怎样利用已有数据？恢复交互后该探索哪里？如何把经验迁移到多个任务？ | L17–L20、L23–L24 |

## Lab

| 作业 | 实验中重点比较什么？ |
| --- | --- |
| [HW1 · Imitation Learning](lab/hw1-imitation-learning.md) | 在 Push-T 上比较 MSE 回归与 Flow Matching 生成的动作序列 |
| [HW2 · Policy Gradients](lab/hw2-policy-gradients.md) | 从 REINFORCE 开始，观察 Reward-to-Go、Value Baseline 和 GAE 对训练稳定性的影响 |
| [HW3 · Q-Learning & Actor-Critic](lab/hw3-dqn-sac.md) | 比较 DQN 与 Double DQN 的价值估计，再用 SAC 处理连续动作 |
| [HW4 · LLM Reinforcement Learning](lab/hw4-llm-rl.md) | 在 GSM8K / MATH 上用正确性奖励训练 Qwen，比较 GR-REINFORCE 与 GRPO |
| [HW5 · Offline RL](lab/hw5-offline-rl.md) | 在固定数据集上比较 SAC+BC、IQL 和 Flow Q-Learning（FQL） |

**从推方块到解数学题**，动作从移动推杆变成生成一个 token，状态从方块和推杆的位置变成题目与已有回答。两者都要从最终结果学习。HW4 的做法是为同一道题采样多份答案，用组内奖励比较它们的相对表现。

## 课程资料

- [课程官网（Spring 2026）](https://rail.eecs.berkeley.edu/deeprlcourse/)
- [课程作业 GitHub（homework_spring2026）](https://github.com/berkeleydeeprlcourse/homework_spring2026)
- [课程视频（RAIL YouTube 频道）](https://www.youtube.com/@rail7462/playlists)

**Final Project 默认赛道（Spring 2026）**：`LLM RL Track`（大模型推理强化学习）与 `Offline-to-Online RL Track`（离线预训练到在线微调）。
