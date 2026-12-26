---
title: "RL-Infra 应该如何设计：以 slime 为例"
description: 以 slime 的一次训练迭代为线索，拆解 Ray 调度、SGLang 采样、Megatron 训练与权重同步，并梳理 RL 框架的技术路线。
date: 2026-11-19
authors:
  - taoger
slug: rl-infra-design-verl  # 保留已发布的 URL
draft: false
categories:
  - 训练系统
  - 强化学习
tags:
  - RL Infra
  - slime
  - SGLang
  - Megatron-LM
  - 分布式训练
  - 推理引擎
  - 异步训练
  - 显存优化
topics:
  - training-systems
  - rlhf
---

# RL-Infra 应该如何设计：以 slime 为例

一条 prompt 经 SGLang 生成轨迹，交给 Megatron 更新策略。下一轮采样如何拿到新权重？沿着这条路径，可以看清 slime 如何调度 GPU、传递样本和同步模型。

<!-- more -->

## 为什么 RL 需要独立的 Infra

SFT 可以提前准备好下一批数据。在线 RL 的下一批轨迹取决于当前策略。等待训练完成再采样，GPU 可能空闲。提前采样，又会引入 policy lag。

## 核心设计问题

- **Control flow**　谁决定何时采样、训练和更新权重？
- **Colocate vs Disaggregated**　共卡时如何释放显存？分池时如何平衡采样和训练吞吐？
- **Resharding**　训练和推理的并行布局不同时，如何把参数送到正确的推理 rank？

## slime 的一次迭代

以 [train.py](https://github.com/THUDM/slime/blob/main/train.py) 的同步路径为例，省略初始化、评估和可选的 Critic。

```mermaid
flowchart TD
    R["RolloutManager.generate · SGLang"] -->|rollout_data_ref| T["RayTrainGroup.async_train · Megatron"]
    T -->|ray.get 等待训练完成| W["actor_model.update_weights"]
    W -->|新策略| R
```

### Ray Placement Group

从 [placement_group.py](https://github.com/THUDM/slime/blob/main/slime/ray/placement_group.py) 看训练和采样各占用哪些 GPU。共卡时，沿着 `offload` 和 `onload_kv` 追踪 KV Cache 的生命周期。

### RolloutManager

[rollout.py](https://github.com/THUDM/slime/blob/main/slime/ray/rollout.py) 负责组织一批采样任务。[sglang_rollout.py](https://github.com/THUDM/slime/blob/main/slime/rollout/sglang_rollout.py) 负责生成和打分。多轮任务还要记录哪些 token 来自工具，避免把工具返回值计入 policy loss。

### RayTrainGroup

[actor_group.py](https://github.com/THUDM/slime/blob/main/slime/ray/actor_group.py) 将训练任务分发给各个 worker。这里的 `async_train` 返回 Ray 引用，外层立即调用 `ray.get` 等待结果，因此下一轮采样仍需等待。

### Weight Sync

训练结束后，`update_weights` 将 Actor 的新权重推给 SGLang。分析这一步时，分别测量参数重排、传输和推理引擎加载的耗时。

## 从同步到异步

<!-- 对比同步、one-step off-policy 和 fully async 的时间线，分析长尾、队列深度与 policy lag。 -->

## RL Infra Roadmap

下面按工程依赖安排跟进顺序。先建立可复现的同步基线，再分别优化吞吐和训练稳定性，最后用长程 Agent 任务验证两条路径。各节点代表建议验证的能力，独立于各项目的发布时间。

```mermaid
flowchart TB
    A["01 · Sync baseline<br/>固定评测集 · 记录 reward 与 tokens/s"]
    A --> B["02A · Rollout 调度<br/>Partial rollout · 动态组批"]
    A --> C["02B · 训推一致性<br/>记录 behavior logprob · 比对训练端"]
    B --> D["03A · Async pipeline<br/>采训分池 · 增量权重同步"]
    C --> E["03B · Staleness control<br/>策略版本 · 限制滞后 · 重要性采样"]
    D --> F["04 · Agentic RL<br/>多轮工具调用 · 沙箱隔离 · 多模态反馈"]
    E --> F
    F --> G["05 · Replay & recovery<br/>回放失败轨迹 · 恢复模型和采样进度"]
    classDef base fill:#16394b,stroke:#76c6d6,color:#edfaff
    classDef perf fill:#183d33,stroke:#68cca9,color:#edfff7
    classDef quality fill:#332c52,stroke:#b5a3ef,color:#faf5ff
    classDef agent fill:#49351e,stroke:#e7b46a,color:#fff6e3
    class A,G base
    class B,D perf
    class C,E quality
    class F agent
```

### Framework Watchlist

| 框架 | 跟进方向 | 验证问题 |
| --- | --- | --- |
| [slime](https://github.com/THUDM/slime) | Async rollout、Debug replay | 固定采样预算后，长尾等待减少了多少？失败样本能否复现？ |
| [AReaL](https://github.com/inclusionAI/AReaL) | Fully async、Staleness control | 放宽版本差后，达到同一评测分数需要多久？ |
| [OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | Multi-turn VLM、Importance sampling | 图像和工具反馈是否正确排除在 loss 外？重要性权重是否集中在少数 token？ |
| [verl · RL-Insight](https://github.com/verl-project/rl-insight) | Trace、Observability | reward 突降时，能否从训练 step 追到具体轨迹和服务异常？ |

## 工程选型

<!-- 按 Dense / MoE、单轮 / 多轮、GPU 预算比较部署方案。 -->

## 参考资料

- [slime · SGLang-Native Post-Training](https://lmsys.org/blog/2025-07-09-slime/)
- [slime · Documentation](https://thudm.github.io/slime/)
