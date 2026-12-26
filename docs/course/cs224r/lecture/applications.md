# 04 · Generalization & Applications

## Generalization

训练结束后，把杯子、柜子或任务目标换掉，策略还能完成任务吗？

| 变化 | 方法 | 学习对象 |
| --- | --- | --- |
| 同时学放杯、摆盘、收碗 | Multi-Task RL | 多个任务共用的表示和策略 |
| 指定不同目标位置 | Goal-Conditioned RL | 给定目标的策略 $\pi(a\mid s,g)$ |
| 新柜门的阻力未知 | Meta-RL | 根据少量交互调整行为的能力 |
| 任务扩展到整理整间厨房 | Hierarchical RL | 高层选择子目标，低层执行技能 |

Hierarchical RL 主要解决长程决策。是否能迁移到新厨房，还要看技能的训练覆盖范围。

## Robotics

Sim-to-Real 的难点在于模拟器中的摩擦、延迟和相机位置与真机存在差异。训练时随机化这些参数，测试时分别记录抓取、开门和放置的成功率，可以定位迁移失败的环节。

VLA 将视觉观测和语言指令映射到动作。示范可用于学习基本操作，后续再用任务反馈优化成功率。

## LLMs

把机器人替换成语言模型，决策框架依然适用。

| MDP | LLM |
| --- | --- |
| State | Prompt 与已生成的前缀 |
| Action | 下一个 token |
| Transition | 将 token 追加到前缀 |
| Reward | 偏好评分、答案校验或测试结果 |

**Preference Optimization** 适合难以写出判分规则的任务。RLHF 可以先学习 Reward Model，再优化策略。DPO 直接用偏好对和参考策略构造训练目标。

**Reasoning** 可以使用答案校验器提供终局奖励。即使最终答案正确，也难以判断中间哪些步骤有贡献。这又回到了第一讲的问题，如何用延迟反馈评价当前动作。

回到 [Roadmap](../index.md)。
