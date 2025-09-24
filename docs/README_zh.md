# 会话记忆系统（基于 mem0 + Kimi）中文说明

本项目实现一个“可控上下文预算”的会话记忆系统，结合 mem0 长期记忆与临时会话条带（stripes），在每次用户查询时构造最优上下文：保证重要事实被保留，同时总 token 数不超过阈值。

## 核心算法概览

- 6 轮归纳：每 6 个“用户-助手”消息对触发一次条带生成，目标 ~200 token。
- 检索记忆：每次 query 前检索 mem0 中最相关的 6 条长期记忆。
- 上下文构成：系统提示词 → 长期记忆 → 条带 → 压缩历史 → 原始历史 → 当前 query。
- 超限压缩：若上下文超过阈值（默认 12k token），按顺序执行：
  1. 压缩最早的 6k token 窗口为 ~500 token 段
  2. 依次丢弃最旧的压缩片段、条带、长期记忆
  3. 若发生压缩但无压缩段，额外做一次兜底压缩

## 主要参数（可调）
- stripes_per_summary：条带生成周期，默认 6
- summary_token_target：条带目标 token，默认 200
- max_context_tokens：上下文总预算，默认 12000
- compression_window_tokens：压缩窗口，默认 6000
- compression_target_tokens：压缩段目标 token，默认 500
- max_stripe_tokens：条带合计上限，默认 1200
- max_long_term_tokens：长期记忆合计上限，默认 1800

## 模块说明
- ConversationManager：负责条带生成、压缩与上下文裁剪，可加载历史状态。
- untime.create_conversation_manager()：从环境变量读取配置，构造并预加载 ConversationManager。
- untime.request_assistant_reply()：基于当前上下文调用 Kimi 并返回回复。
- ui_console：Rich 交互式终端，展示上下文来源与 token 消耗。
- ingest_conversations：重放 OpenAI 导出的 conversations.json，生成条带/压缩段。

## 快速开始

`pwsh
python3.13 -m venv .venv
.\.venv\Scripts\pip install --upgrade pip
.\.venv\Scripts\pip install -r requirements.txt
`

配置环境变量（示例）：

`pwsh
 = "your-kimi-key"
 = "https://api.moonshot.cn/v1"   # 可选
 = "your-mem0-key"                  # 可选
`

运行富文本界面：

`pwsh
.\.venv\Scripts\python -m src.ui_console
`

命令：普通文本=会话，/ltm <text> 写入长期记忆，/quit 退出。

## 导入历史对话

1. 重放 conversations.json：
   `pwsh
   .\.venv\Scripts\python ingest_conversations.py conversations.json preloaded_state.json
   `
   输出 preloaded_state.json，包含 stripes、compressed、history。

2. 调试模式（可选）：
   `pwsh
   .\.venv\Scripts\python ingest_conversations.py conversations.json temp.json --limit 10 --dry-run
   `

3. 运行时加载：
   `pwsh
    = "C:\\path\\preloaded_state.json"
   .\.venv\Scripts\python -m src.ui_console
   `

系统会在启动时自动调用 ConversationManager.load_state()，完成条带、压缩段与未压缩历史的注入。

## 常见问题

- **无 mem0 API key**：默认 MemoryClient 需 MEM0_API_KEY，可提供 Key 或替换为本地存储实现。
- **窗口不足**：提升 KIMI_MODEL（如 32k/128k）或降低上下文阈值。
- **导入过慢**：先用 --limit 部分重放确认输出，再跑全量。

更多细节请查看源代码与 README.md。
