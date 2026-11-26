---
title: verl 框架入手指南
description: 从定位对比、环境安装、最小示例到核心抽象与 Hydra 配置，梳理 verl 框架的快速上手路径与常见扩展方式。
date: 2026-11-19
authors:
  - taoger
slug: verl-getting-started
draft: false
categories:
  - 训练系统
  - 强化学习
  - 后训练
topics:
  - training-systems
  - rlhf
tags:
  - verl
  - RLHF
  - PPO
  - GRPO
  - 后训练
  - 训练系统
---

# verl 框架入手指南

<!-- 在这里填写文章摘要，摘要将显示在 Blog 列表中。 -->

<!-- more -->

## 为什么选择 verl

<!-- HybridFlow 背景；Single-Controller + Multi-Controller 混合编程模型；与其他开源 RL 框架（OpenRLHF、TRL 等）的定位差异与适用场景。 -->

## 环境搭建与快速上手

### 安装与依赖环境

<!-- Docker 镜像与本地安装方式；PyTorch、Ray、FSDP / Megatron-LM、vLLM / SGLang 等依赖版本说明。 -->

### 跑通第一个示例

<!-- 以 GSM8K / Math 的 GRPO 或 PPO 示例为例：数据预处理（parquet 格式）、启动脚本关键参数、训练日志与关键监控指标（reward、response length、KL、entropy、MFU/吞吐）。 -->

## 核心概念与代码目录导览

### 仓库目录结构

<!-- verl/trainer、verl/workers、verl/single_controller、verl/protocol.py、verl/utils、recipe/ 等核心目录职责。 -->

### 核心抽象一览

<!-- DataProto（统一数据载体）、ResourcePool & RayWorkerGroup（资源与分布式进程抽象）、ActorRolloutRefWorker / CriticWorker、RayPPOTrainer、AgentLoop（多轮交互入口）。 -->

## 配置系统拆解（Hydra Config）

### 数据配置（`data`）

<!-- train_files / val_files、prompt_key / response_key、max_prompt_length / max_response_length、train_batch_size 等。 -->

### Actor / Rollout / Ref 配置（`actor_rollout_ref`）

<!-- model 路径与梯度检查点、actor 后端（FSDP / Megatron）与 micro_batch_size、rollout 引擎（vLLM / SGLang）与采样参数、ref 模型配置。 -->

### Critic 与 Reward 配置（`critic` / `reward_model` / `custom_reward_function`）

<!-- PPO 下的 Critic 配置 vs GRPO 下省去 Critic；Rule-based Reward 与自定义 Reward Function 接入方式。 -->

### 算法与 Trainer 配置（`algorithm` / `trainer`）

<!-- adv_estimator（gae / grpo / rloo 等）、kl_ctrl 与 use_kl_in_reward / use_kl_loss、n_gpus_per_node / nnodes、logger 与 checkpoint 保存恢复。 -->

## 一次训练 Step 的数据流转

<!-- 结合 RayPPOTrainer.fit() 串联一次完整迭代：Prompt Batch 采样 → Rollout 生成 → Reward 计算 → Ref / Old LogProb 前向 → Advantage 计算 → Critic / Actor 更新。 -->

## 常见扩展与调试场景

### 自定义数据集与 Reward 函数

<!-- 如何准备自定义数据集（chat template、extra_info）、编写并挂载 custom_reward_function。 -->

### 接入多轮交互与 Tool Use

<!-- Multi-turn / AgentLoop 简要接入路径，与单轮 RLVR 的差异。 -->

### 常见排错与调参技巧

<!-- OOM 定位（gpu_memory_utilization、offload、ppo_micro_batch_size_per_gpu、dynamic_bsz）、Ray 调试、Rollout 卡住或精度异常排查。 -->

## 总结

## 参考资料

- [verl GitHub](https://github.com/volcengine/verl)
- [verl 官方文档](https://verl.readthedocs.io/)
- [HybridFlow: A Flexible and Efficient RLHF Framework](https://arxiv.org/abs/2409.19256)
