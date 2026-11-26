---
title: "RL-Infra 应该如何设计：以 verl 为例"
description: 从大模型 RL 后训练的系统瓶颈出发，探讨控制流、资源拓扑、权重重排、计算引擎解耦与异步演进等 RL-Infra 核心设计问题，并以 verl（HybridFlow）为例展开分析。
date: 2026-11-19
authors:
  - taoger
slug: rl-infra-design-verl
draft: false
categories:
  - 训练系统
  - 强化学习
tags:
  - RL Infra
  - verl
  - HybridFlow
  - 分布式训练
  - 推理引擎
  - 异步训练
  - 显存优化
topics:
  - training-systems
  - rlhf
---

# RL-Infra 应该如何设计：以 verl 为例

<!-- 在这里填写文章摘要，摘要将显示在 Blog 列表中。 -->

<!-- more -->

## LLM RL Infra 的本质挑战

<!-- 与预训练 / SFT 相比，RL 后训练为什么需要专门的 Infra：多模型多角色共存（Actor / Critic / Ref / RM / Rollout）、生成与训练截然不同的计算访存特性（Decode 访存受限 vs Training 计算受限）、长尾输出导致的同步气泡、多轮 Agent 环境交互的延迟与隔离需求。 -->

## RL Infra 的核心设计维度

### 控制流与编程模型：Single-Controller vs Multi-Controller vs Hybrid

<!-- 三种范式的对比：Single-Controller 灵活易改算法但存在控制面/数据传输瓶颈；Multi-Controller 吞吐高但数据流与算法强耦合；Hybrid（verl）如何做到算法编排集中、底层张量计算分布式执行。 -->

### 资源编排与部署拓扑：Colocate vs Disaggregated

<!-- 共卡时分复用（Actor 与 Rollout 共享 GPU，减少空闲但需切换开销） vs 分离式部署（专用推理池 + 专用训练池，适合异步但需跨节点传权重与平衡配比）。 -->

### 数据协议与并行重排（Resharding）

<!-- Rollout 侧并行策略（DP + TP）与训练侧并行策略（FSDP / TP / PP / CP）往往不一致；需要统一的数据封装（如 DataProto）与高效的跨拓扑数据分发及权重重排机制。 -->

## 以 verl 为例拆解核心子系统

### Single-Controller 与 WorkerGroup 抽象

<!-- ResourcePool、RayWorkerGroup、@register 装饰器（dispatch / collect 模式）、控制面如何只传元数据或切分后的 DataProto 来协调各分布式角色。 -->

### 3D-HybridEngine：训练与推理的无缝切换

<!-- Actor 与 Rollout 同卡部署时的权重通信路径、显存管理（KV Cache 释放、参数/优化器状态 Offload 与 sleep / wake_up）、避免冗余通信与显存峰值。 -->

### 计算引擎解耦：训练后端与推理引擎适配

<!-- 如何在不改上层 Trainer 算法逻辑的前提下，插拔 FSDP / FSDP2 / Megatron-LM 作为训练后端，以及 vLLM / SGLang 作为 Rollout 引擎；以及由此引出的训推一致性（logprob mismatch）问题。 -->

### 批处理与长尾优化

<!-- Sequence Packing（去 padding）、use_dynamic_bsz（按 token 数动态均衡 micro-batch）、Rollout 长尾处理（如 partial rollout / batch 调度）。 -->

## 从同步到异步：新一代 RL Infra 的演进

### 同步 On-Policy 的吞吐瓶颈

<!-- 同步屏障（generation 等最长样本、多轮工具调用等待、训练阶段推理卡闲置）对大规模集群 GPU 利用率的影响。 -->

### 异步与半异步架构设计

<!-- One-step off-policy、Producer-Consumer 流式解耦（如 AReaL / Fully Async 设计）；关键系统问题：异步权重同步策略、策略版本（policy version）追踪、Staleness 控制与重要性采样修正。 -->

### Agentic RL 对 Infra 的新要求

<!-- 多轮交互与长上下文：沙箱容器池化与调度、跨轮次 Prefix / KV Cache 复用、Agent Loop 异步并发与轨迹采集。 -->

## 工程权衡与选型总结

<!-- 不同模型规模（Dense vs MoE）、任务形态（单轮数学代码 vs 长程 Agent）下，部署拓扑、并行后端与同步/异步模式的设计选型建议。 -->

## 参考资料

- [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)
- [verl GitHub](https://github.com/volcengine/verl)
- [verl 架构设计文档](https://verl.readthedocs.io/en/latest/hybrid_flow.html)
