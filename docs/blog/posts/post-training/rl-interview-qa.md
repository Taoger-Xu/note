---
title: 强化学习面经 QA
description: 整理大模型强化学习方向的常见面试问题，覆盖 RL 基础、PPO / GRPO 系列算法、训练实践与 RL Infra。
date: 2026-11-06
authors:
  - taoger
slug: rl-interview-qa
draft: false
categories:
  - 后训练
  - 强化学习
topics:
  - rlhf
  - training-systems
tags:
  - 强化学习
  - 面经
  - PPO
  - GRPO
  - DAPO
  - GSPO
  - RL Infra
  - 异步训练
---

# 强化学习面经 QA

<!-- 在这里填写文章摘要，摘要将显示在 Blog 列表中。 -->

<!-- more -->

## 算法部分

### Q1：为什么要用 Actor-Critic 而不是纯 Critic？

**纯 Critic 指什么**

纯 Critic 就是 value-based 方法（Q-learning / DQN / SARSA）。它只学 $Q(s,a)$，策略不单独建模，而是从 Q 里取：$\pi(s)=\arg\max_a Q(s,a)$（训练时再加 ε-greedy）。Actor-Critic 则把策略 $\pi_\theta(a|s)$ 单独参数化，用 policy gradient 直接优化，Critic 只负责估计 $V$ / $Q$ / $A$，给 Actor 提供更好的梯度信号。

所以这个问题实际在问：**为什么要把策略单独参数化？光靠价值函数加 argmax 有什么不够？**

**纯 Critic 的问题**

1. **动作空间大或连续时，argmax 算不了**：连续动作下每一步都要解 $\max_a Q(s,a)$，代价太高。DDPG / SAC 加 Actor，本质就是学一个网络来近似这个 argmax。放到 LLM 上，单步动作是从约 15 万的词表里选一个 token，sequence 级的动作空间是 $|V|^T$，基本没法做 argmax 或可靠的探索。
2. **策略是确定性的，探索也很粗糙**：argmax 只能给出确定性策略，表达不了随机策略，而部分可观测环境、博弈（石头剪刀布）这类问题的最优策略本身就是随机的。探索只能靠 ε-greedy 这种外挂的启发式；Actor 输出的是分布，可以直接采样，探索是自带的，还能用 entropy 正则来控制。
3. **策略会突变，训练不稳定**：Q 值只要有一点点变化，argmax 选出的动作就可能整个换掉，策略的变化是不连续的。policy gradient 对 θ 的更新是平滑的，还能加 trust region / KL 约束（TRPO / PPO）控制每一步策略变多少。另外，value-based 方法本身就有 **deadly triad**（函数近似 + bootstrapping + off-policy 三者同时出现时容易发散），以及 max 操作带来的 **Q 值高估**。
4. **优化目标是间接的**：纯 Critic 最小化的是 Bellman error，只是间接地让策略变好，Bellman error 小不一定代表回报高。policy gradient 直接对 $J(\theta)=\mathbb{E}_{\pi_\theta}[R]$ 求梯度，优化的就是我们真正关心的东西。
5. **LLM 场景特有的原因**：预训练加 SFT 之后的模型本身就是一个很好的 Actor，用它初始化策略，能把大量先验知识直接带进 RL；纯 Critic 得从零学出一个 Q 函数再推出策略，等于把这些先验扔了。另外 reward 通常很稀疏（整条回答结束才有一个分数），序列又长，靠 TD bootstrapping 把信号一步步传回前面的 token 很慢，也不准。

**那为什么不用纯 Actor（REINFORCE）**

- REINFORCE 用 Monte Carlo 回报 $G_t$ 当梯度权重，**方差非常大**，样本效率低。
- Critic 的作用是**降方差**：用 $V(s)$ 当 baseline 得到 advantage $A=Q-V$，期望不变（无偏），方差变小；还可以用 TD / GAE 做逐步的 credit assignment，用 GAE 里的 λ 在 bias 和 variance 之间调节。

> Actor 负责“怎么表示和直接优化策略”，Critic 负责“给出低方差的梯度信号”。

**30 秒面试版**

纯 Critic 靠 argmax Q 隐式得到策略。在连续或超大动作空间（比如 LLM 的词表和序列空间）里 argmax 算不了；它只能给出确定性策略，探索靠 ε-greedy；Q 一点小误差就会让策略突变，再加上 deadly triad 和高估，训练不稳定；而且它优化的是 Bellman error，不是回报本身。Actor-Critic 直接参数化策略，用 policy gradient 优化回报，能用预训练模型初始化，更新平滑，还能加 trust region。Critic 则提供 baseline 和 advantage，解决纯 policy gradient 方差大的问题。

### Q2：KL 散度和交叉熵、MLE 的关系？

<!-- 回答 -->

### Q3：不同 RL 场景应该如何设计 Reward？

<!-- 回答 -->

### Q4：如何理解 RL 中的 importance sampling / rejection sampling 等 Monte Carlo 方法？

<!-- 回答 -->

### Q5：PPO / GRPO 的 advantage 是怎么算的，为什么要减去 baseline，这里一定要除以 std 吗？

<!-- 回答 -->

### Q6：RL training 和 test-time scaling 各自是如何 explore 的？

<!-- 回答 -->

### Q7：PPO 是如何 clip 的，为什么要取 min，不 clip 会怎么样，CISPO 是怎么做的？

<!-- 回答 -->

### Q8：GRPO 为什么加上 KL 散度，KL 散度怎么计算，为什么 DAPO、GSPO 又去掉了 KL 散度？

<!-- 回答 -->

### Q9：在 LLM 训练时，如果不小心多 All Reduce 了几次 loss，会发生什么？

<!-- 回答 -->

### Q10：DPO 的 reward 是什么，会不会 reward hacking，如何解决？

<!-- 回答 -->

### Q11：有哪些解决 MoE 训推不一致问题的算法，各自是什么原理？

<!-- 回答 -->

### Q12：RL 训练时，group size / learning rate / ppo epoch / generation length 如何设置？

<!-- 回答 -->

### Q13：相比 GRPO，Dr.GRPO / DAPO / GSPO / CISPO / SAPO / DPPO / MaxRL / SimKO 是如何改进的，各自又有什么缺点？

<!-- 回答 -->

### Q14：TRPO / DPPO / AReaL 是如何用 trust region 约束 RL objective 的？

<!-- 回答 -->

### Q15：RL 能否拓展 LLM 的能力边界？

<!-- 回答 -->

### Q16：结合 ProRL 等工作，谈谈如何 scale RL 训练边界？

<!-- 回答 -->

### Q17：OPD 相比于传统 RL / SFT 的改进，有哪些 OPD 的应用？

<!-- 回答 -->

### Q18：LLM 推理能力是在哪一个训练阶段产生的？

<!-- 回答 -->

### Q19：DeepSeek R1 到 V3.2 / V4，RL 部分有哪些改进，MoE RL 有什么不同？

<!-- 回答 -->

## Infra 部分

### Q20：不考虑 CPU offload，GRPO 训练时显存里有几个模型，考虑了能省多少显存？

<!-- 回答 -->

### Q21：分布式推理：KV cache 传输优化、多卡通信优化策略

<!-- 回答 -->

### Q22：INT8 与 FP8 优劣对比，训推分别用什么精度？

<!-- 回答 -->

### Q23：RL rollout 中的长尾问题是什么，有哪些解决方案？

<!-- 回答 -->

### Q24：continuous batching 在 RL 训练时会有什么问题，vLLM 和 SGLang 的区别？

<!-- 回答 -->

### Q25：vLLM / SGLang 怎么看利用率，KV cache 在训练里的利用率怎么看？

<!-- 回答 -->

### Q26：多机多卡 RL 训练时如何实现反向传播？

<!-- 回答 -->

### Q27：RL 训练有哪些异步框架，解决了同步训练的什么问题？

<!-- 回答 -->

### Q28：AReaL 或者其他 partial rollout 框架，在 rollout 时，会不会保存之前 policy 的 KV cache？

<!-- 回答 -->

### Q29：MoE 的 EP 对 throughput 的影响

<!-- 回答 -->

### Q30：Long context 场景下的 compute-communication overlap，Megatron 和 FSDP 各自的 parallelism

<!-- 回答 -->

### Q31：确定性模式怎么开，什么是 batch invariance，是什么导致的，有没有 atom add，atom add 能解决吗？

<!-- 回答 -->

### Q32：AReaL 和 slime 对 RL rollout bottleneck 的理解有什么不同？

<!-- 回答 -->

### Q33：full async staleness 怎么看，训练时大概是多少？

<!-- 回答 -->

### Q34：slime 里 data 怎么流，Megatron 怎么结合，loss 怎么算？

<!-- 回答 -->

### Q35：VeRL / TRL / Unsloth / AReaL / slime 你会选哪个？

<!-- 回答 -->

## 参考资料

- [知乎：大模型强化学习面经](https://zhuanlan.zhihu.com/p/2046740446353811230)

<!-- 本文配图放在 assets/rl-interview-qa/ 下，用相对路径引用。 -->
