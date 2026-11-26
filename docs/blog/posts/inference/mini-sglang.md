---
title: Mini-SGLang学习后记：如何设计一个轻量推理引擎
description: 以 Mini-SGLang 为线索，从零梳理一个 LLM 推理引擎的整体架构、调度、KV Cache 管理与性能优化设计。
date: 2026-11-26
authors:
  - taoger
slug: mini-sglang
draft: false
categories:
  - 推理系统
topics:
  - inference
tags:
  - SGLang
  - Mini-SGLang
  - 推理引擎
  - KV Cache
  - RadixAttention
  - 推理优化
---

# Mini-SGLang学习后记：如何设计一个轻量推理引擎

<!-- 在这里填写文章摘要，摘要将显示在 Blog 列表中。 -->

<!-- more -->

## 背景：推理引擎要解决什么问题

### LLM 推理的两个阶段：Prefill 与 Decode

### 性能指标：吞吐、TTFT、TPOT

### 为什么选 Mini-SGLang

## 整体架构

### 多进程设计：API Server、Tokenizer、Scheduler、Detokenizer

### 进程间通信

### 一个请求的完整生命周期

## 调度器

### 请求队列与批处理

### Continuous Batching

### Chunked Prefill

### Overlap Scheduling：CPU 调度与 GPU 计算重叠

## KV Cache 管理

### Paged KV Cache 与内存池

### Radix Cache：前缀复用

### 缓存淘汰策略

## 模型执行

### 模型定义与权重加载

### Attention Backend：FlashAttention 与 FlashInfer

### CUDA Graph

### 采样

## 分布式：张量并行

## 服务接口：OpenAI 兼容 API

## 与 SGLang / vLLM 的对比

## 总结

## 参考资料

- [Mini-SGLang](https://github.com/sgl-project/mini-sglang)
- [SGLang](https://github.com/sgl-project/sglang)

<!-- 配图放在 assets/mini-sglang/ 下，使用相对路径引用。 -->
