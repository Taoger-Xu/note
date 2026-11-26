---
title: 强化学习基础之实践之 PPO / DPO / GRPO / GSPO
description: 从工程与实践视角梳理大模型后训练四大代表算法 PPO、DPO、GRPO 与 GSPO 的目标函数、模型依赖、梯度特性、常见调参陷阱与选型建议。
date: 2026-11-19
authors:
  - taoger
slug: rl-practice-ppo-dpo-grpo-gspo
draft: false
categories:
  - 后训练
  - 强化学习
topics:
  - rlhf
  - dpo
tags:
  - PPO
  - DPO
  - GRPO
  - GSPO
  - RLHF
  - 强化学习
  - 后训练
---

# 强化学习基础之实践之 PPO / DPO / GRPO / GSPO

<!-- 在这里填写文章摘要，摘要将显示在 Blog 列表中。 -->

<!-- more -->

## 概览：四种算法在后训练中的位置与演进脉络

<!-- 承接理论篇，从实践角度梳理演进路线：PPO（Actor-Critic 四模型在线 RL）→ DPO（离线偏好直接优化，去掉 RM 与采样）→ GRPO（去掉 Critic，组内采样估计相对优势，推动 RLVR 普及）→ GSPO（将重要性采样与裁剪从 Token 级提升至 Sequence 级，解决长序列与 MoE 训练失稳）。 -->

<!-- 可放一张总览对比表：优化目标粒度（Token / Sequence）、是否在线采样、是否需要 Critic / Ref / RM、显存开销与适用场景。 -->

## PPO（Proximal Policy Optimization）

### 核心思想与目标函数

<!-- Clipped Surrogate Objective（epsilon clip）、KL 惩罚项（Reward 中逐 token 加 KL vs Loss 中加 KL）、Critic Value Loss（含可选 value clipping）与 Entropy 正则。 -->

### GAE 与多模型协同流程

<!-- Actor、Critic、Reference、Reward Model 四模型角色与数据流；GAE(γ, λ) 在 LLM 稀疏句末奖励场景下的设置（通常 γ=1.0, λ=0.95）。 -->

### 实践要点与常见坑

<!-- Critic 预热（Value Warmup）、Reward 归一化与裁剪、Reward Hacking 防范、KL 系数动态调整（Adaptive KL）、多模型带来的显存与通信开销。 -->

## DPO（Direct Preference Optimization）

### 从 RLHF 目标到隐式奖励

<!-- 由带 KL 约束的 RL 目标推导最优策略闭式解，代入 Bradley-Terry 偏好模型消去配分函数，得到无需显式 Reward Model 的直接优化目标。 -->

### 损失函数与梯度直觉

<!-- DPO Loss 公式及梯度拆解：为何提升 chosen 与压低 rejected 的概率比同时受隐式 reward margin 控制；温度系数 β 的作用。 -->

### 实践要点、变体与局限

<!-- 离线数据的分布偏移问题；Chosen 与 Rejected log-prob 同时下降的现象（需配合 SFT loss / RPO / SimPO / CPO / IPO 等）；从 Offline DPO 走向 Iterative / Online DPO。 -->

## GRPO（Group Relative Policy Optimization）

### 去掉 Critic：组内相对优势估计

<!-- 对同一 Prompt 采样 G 条响应，用组内奖励均值与标准差构造相对优势；与 REINFORCE + Baseline 的本质联系，为什么可验证奖励（RLVR）场景尤其适合。 -->

### 目标函数与 KL 正则差异

<!-- Token-level importance ratio 与 clipping；KL 项通过无偏估计器（k3 estimator）直接放在 Loss 中而非混入 Reward；去掉 Critic 后的显存与吞吐收益。 -->

### 实践要点与常见改进（Dr. GRPO / DAPO 等）

<!-- 长度偏置（response length bias）、标准差归一化导致的题目难度偏置、全对/全错组梯度消失（Dynamic Sampling）、Clip-Higher（非对称裁剪防止熵崩塌）、Token-level vs Sample-level loss 聚合。 -->

## GSPO（Group Sequence Policy Optimization）

### 动机：Token 级比率在长序列与 MoE 下的失稳

<!-- GRPO 中奖励与优势是 sequence-level，但 importance ratio 与 clipping 却在 token-level 计算：长响应下方差累积、off-policy 偏移放大，以及 MoE 模型下路由波动导致的训练崩溃问题。 -->

### 序列级重要性采样与目标函数

<!-- 长度归一化的序列级重要性比率 s_i(θ)（几何平均形式）、Sequence-level clipping 与序列级梯度分析；如何保持与序列级奖励的粒度一致。 -->

### 与 GRPO 的对比及实践注意事项

<!-- 收敛稳定性与样本效率对比；MoE 模型后训练中的优势；对 Rollout 长度、裁剪阈值 ε 的敏感度变化与工程实现注意点。 -->

## 横向对比与代码实现视角

### 核心公式与梯度对照

<!-- 把四者的 Advantage、Importance Ratio、KL 处理、Loss 聚合放在同一符号体系下对照。 -->

### 从代码看实现差异（以 verl 为例）

<!-- 对应到代码模块：compute_advantage（GAE vs GRPO）、compute_policy_loss（PPO/GRPO token-level clip vs GSPO sequence-level clip）以及 DPO trainer 的双分支 forward；mask 与 loss 聚合方式。 -->

### 工程选型建议

<!-- 不同任务（通用偏好对齐 vs 数学代码 RLVR vs 长推理/MoE/Agent）、不同数据形态（成对偏好数据 vs 可验证规则奖励）与算力预算下的算法选型决策树。 -->

## 总结

## 参考资料

- [PPO: Proximal Policy Optimization Algorithms](https://arxiv.org/abs/1707.06347)
- [DPO: Direct Preference Optimization](https://arxiv.org/abs/2305.18290)
- [DeepSeekMath (GRPO)](https://arxiv.org/abs/2402.03300)
- [DAPO: An Open-Source LLM Reinforcement Learning System at Scale](https://arxiv.org/abs/2503.14476)
- [GSPO: Group Sequence Policy Optimization](https://arxiv.org/abs/2507.18071)
- [verl GitHub](https://github.com/volcengine/verl)
