---
title: CMU Agent
topics:
  - agent
comments: false
---

# CMU Agent · AI Agents

假设你让一个 Agent 修复仓库里失败的测试。它读完报错，改了两行代码，重新运行测试，却发现另一个模块也出错了。**它该继续修改、回退补丁，还是先向你确认预期行为？**

这组笔记按问题梳理 [CMU 11-768 · AI Agents · Fall 2026](https://www.cmu-agents.com/)。从修复一个测试出发，先看 Agent 怎样利用环境反馈决定下一步，再看怎样训练它、比较不同方案，以及何时需要人来判断。

## 为什么有了 LLM，还需要 Agent？

模型可以根据报错提出补丁。要知道补丁是否有效，还得把它应用到仓库，运行测试，再把结果交给模型。**每次行动都会改变下一步可用的证据。**

| 环节 | 修复测试时发生了什么？ |
| --- | --- |
| Observation · 观察 | 读取失败断言，发现函数对空输入返回了错误类型 |
| Planning · 规划 | 先查接口约定，再定位实现，最后验证依赖它的调用方 |
| Action · 行动 | 调用工具读取文件、修改代码并执行测试 |
| Feedback · 反馈 | 原测试通过，但旧调用方失败。检查兼容性要求后再决定是否保留补丁 |

这个循环何时结束，取决于任务的验收条件。删掉失败断言也能让测试变绿，所以还要检查代码差异，确认原有行为得到保留。

## Roadmap

[![CMU Agent 路线图，从工具、上下文与规划，到训练、搜索、安全和任务验证](assets/cmu-agent-roadmap.png)](assets/cmu-agent-roadmap.svg)

点击图片查看矢量图。上半部分展示完成一次任务所需的能力，中间按失败原因选择改进方法，底部比较不同任务如何验证结果。

## 四种核心能力怎样配合？

| 能力 | 核心问题 | 在代码仓库中的做法 |
| --- | --- | --- |
| Tool Use | 如何把模型输出变成可执行的操作？ | 用参数 Schema 约束工具调用，区分命令执行失败和测试断言失败 |
| Context Management | 工具返回上千行日志，下一步该读哪些？ | 保留首个失败断言、相关代码和任务约束，完整日志按需检索 |
| Skills & Memory | 哪些经验值得带到下次任务？ | 记住项目使用的测试框架，把环境准备和回归检查写成可复用的技能 |
| Planning & Coordination | 哪些步骤能并行，哪些必须等待？ | 可同时查接口文档和调用方，先统一预期行为，再修改共享代码 |

上下文管理决定**这一步看什么**，记忆决定**下次还能找回什么**。例如，这次运行的报错只对当前补丁有效，项目的测试入口却可以跨任务复用。

## Agent 做错了，应该改哪里？

先回看执行记录，找到第一次偏离目标的步骤。同样是交付了错误补丁，缺少关键信息和拿到信息却选错方案，需要不同的处理方式。

| 遇到的问题 | 对应方向 | 可以怎么做？ |
| --- | --- | --- |
| 模型反复传错工具参数 | Tool Use / SFT | 先检查工具说明和参数校验，再用正确的调用轨迹做监督微调 |
| 每步调用都合法，却总在验证前结束 | Reinforcement Learning | 用任务结果提供反馈，并检查奖励是否鼓励了跳过验证等捷径 |
| 能生成多个补丁，却常选中有副作用的版本 | Search & Critics | 对候选补丁分别运行测试，结合评审结果排序，必要时回溯 |
| 任务中断后重复执行已完成的操作 | Orchestration | 记录步骤状态，重试前检查上次操作是否已经生效 |
| 无法解释为什么改错了文件 | Observability | 对照各步输入、工具参数和返回值，找到首次选错路径的位置 |
| 修复可能改变公开接口 | Safety & Human Interaction | 限制可写范围，列出受影响的调用方，请维护者确认兼容性要求 |

**训练和搜索可以配合使用。** SFT 和 RL 通过更新模型参数影响以后的行为。搜索则在当前任务上多试几个候选方案，以额外的时间和计算换取更多比较机会。

## Lecture

下表按主题重组 [官方课表](https://www.cmu-agents.com/#/schedule)。同一行的日期可能不连续，英文链接直达对应课件。

| 主题 | 核心问题 | 对应课堂日期 |
| --- | --- | --- |
| 01 · [Agents](https://www.cmu-agents.com/slides/lecture-01-agents.pdf) / [Tool Use](https://www.cmu-agents.com/slides/lecture-02-tool-use.pdf) | 模型怎样根据工具返回结果继续行动？ | 8/25、8/27 |
| 02 · [Long Context](https://www.cmu-agents.com/slides/lecture-03-long-context.pdf) / [Skills & Memory](https://www.cmu-agents.com/slides/lecture-04-memory-and-skills.pdf) | 如何筛选当前信息、复用过去经验？ | 9/1、9/3 |
| 03 · [Planning](https://www.cmu-agents.com/slides/lecture-05-planning.pdf) / [Multi-Agent Interaction](https://www.cmu-agents.com/slides/lecture-18-multi-agent-systems.pdf) | 如何拆解任务、共享进度并处理分歧？ | 9/8、10/29 |
| 04 · [Coding](https://www.cmu-agents.com/slides/lecture-06-coding-agents.pdf) / [Computer Use](https://www.cmu-agents.com/slides/lecture-07-computer-use-agents.pdf) / [Deep Research](https://www.cmu-agents.com/slides/lecture-10-deep-research-agents.pdf) | 代码、界面和研究报告分别如何验收？ | 9/10、9/15、9/24 |
| 05 · [SFT](https://www.cmu-agents.com/slides/lecture-08-sft.pdf) / [RL Basics](https://www.cmu-agents.com/slides/lecture-09-rl-basics.pdf) / [Advanced RL](https://www.cmu-agents.com/slides/lecture-11-rl-advanced.pdf) / [RL Systems](https://www.cmu-agents.com/slides/lecture-12-rl-systems.pdf) | 怎样从示范和任务反馈中学习？如何组织大规模交互训练？ | 9/17、9/22、9/29、10/1 |
| 06 · [OpenHands](https://www.cmu-agents.com/slides/lecture-14-openhands.pdf) / [Orchestration](https://www.cmu-agents.com/slides/lecture-15-orchestration-and-monitoring.pdf) | 如何管理工具、任务状态和执行记录？ | 10/8、10/20 |
| 07 · [Agent Safety](https://www.cmu-agents.com/slides/lecture-13-agent-safety.pdf) / [Human-Agent Interaction](https://www.cmu-agents.com/slides/2026-11-10-valerie-chen.pdf) | 如何划定权限，什么时候请人介入？ | 10/6、11/10 |
| 08 · [Reranking & Critics](https://www.cmu-agents.com/slides/lecture-20-search-basics.pdf) / [Tree Search](https://www.cmu-agents.com/slides/2026-11-17-jy-koh.pdf) | 如何比较候选路径，决定继续探索还是回退？ | 11/12、11/17 |

## 课程资料

[课程官网](https://www.cmu-agents.com/) · [完整课表、录像与阅读材料](https://www.cmu-agents.com/#/schedule) · [Assignments](https://www.cmu-agents.com/#/assignments) · [Final Project](https://www.cmu-agents.com/#/project)
