# verilog_turtor

verilog个人助手 · Verilog Tutor

用 Python 手写 Agent Loop 的命令行课堂助手。模型沿用 DeepSeek 的 `deepseek-flash`，通过 OpenAI 兼容接口进行 Function Calling。

- 生成、修改代码时，默认要求模型只给出 Verilog 源码。可以继续追问，或粘贴多行代码让它解释。
- 只保留当前进程内最近 6 轮完整问答。退出后清空，不写对话日志。
- 基础安装使用 BM25Plus，按需启用本地 BGE-M3 与 Qdrant。无需 LangGraph 或 EDA 工具。没有编译、仿真或综合环节，输出格式和正确性由模型决定。

## 安装与启动

使用 Python 3.11 或以上版本。仓库名为 `verilog_turtor`，Python 包名为 `verilog_tutor`。

```bash
git clone https://github.com/dajnb/verilog_turtor.git
cd verilog_turtor
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
cp -n .env.example .env
```

在本地 `.env` 中填入 `LLM_API_KEY`，也可以设置同名环境变量。已有环境变量优先。默认接口为 `https://api.deepseek.com`，单次请求超时为 60 秒。不要提交密钥。

```bash
python -m verilog_tutor
```

| 交互命令 | 作用 |
| --- | --- |
| `/paste` | 进入多行模式，在单独一行输入 `/end` 提交 |
| `/clear` | 清空本次会话的历史 |
| `/exit` | 退出程序 |

也可以使用安装后的 `verilog-tutor` 命令。加入 `--trace` 可在标准错误查看工具名、命中数和 API 报告的累计 token 用量。将已有需求文件重定向到标准输入时，程序把整个文件作为一轮请求，输出回答后退出。

```bash
verilog-tutor --trace
verilog-tutor --trace < request.txt > answer.txt
```

交互内容、最近问答和本轮工具结果会发送到配置的模型服务。请勿输入密钥或未经授权的代码。

## 一轮对话如何执行

1. [命令行入口](verilog_tutor/__main__.py) 读取配置、创建模型客户端，把输入交给 `Tutor.ask()`。
2. [Agent Loop](verilog_tutor/agent.py) 拼接系统提示、最近问答和本轮原文。DeepSeek 可直接回答，也可通过 `tool_calls` 发起一个或多个函数调用。
3. [工具注册表](verilog_tutor/tools.py) 只允许执行下表中的函数。参数须为包含单个 `query` 的 JSON 对象，关键词最多 200 个字符。参数错误会作为工具结果回传，模型可以自行修正。
4. 程序保留模型的调用消息，按 `tool_call_id` 逐一返回结果，再请求模型。每次响应最多接受 4 个调用，每轮最多发出 5 次请求，最后一次关闭工具。SDK 自动重试已关闭。
5. 收到完整回答后，仅将用户原文和最终回答写入内存。失败、截断或中断不会留下半轮历史。

| 函数 | 内置参考内容 |
| --- | --- |
| `search_knowledge(query)` | 6 条知识说明，涵盖赋值、组合逻辑、复位、符号与位宽、饱和运算及握手 |
| `search_rtl(query)` | 4 个实现片段，涵盖寄存器、饱和累加、计数器及握手缓冲 |

两个工具的返回项都只含 `title` 和 `content`，供模型参考。RTL 最多两条，教学内容最多三条。接入外部 RTL 库后，外部记录替代上表中的 4 个内置片段。

## 第二阶段 P0 · 本地混合检索

基础安装即可离线进行关键词检索。以下命令均在项目根目录执行，`verilog-tutor-rag` 不读取对话历史，无需 API 密钥，也不调用生成模型。

### 复用已有数据与模型

公开仓库不包含外部 RTL、权重或数据库。若本机有权使用已有资源，在本地 `.env` 中设置以下路径。相对路径以启动命令时所在目录为准，也可使用绝对路径。

```dotenv
TUTOR_RTL_PATH=../verilog-agent/src/verilog_agent/knowledge/rtl.jsonl
TUTOR_BGE_DIR=../verilog-agent/models/bge-m3
TUTOR_RAG_MODE=auto
```

- `TUTOR_RTL_PATH` 指向 UTF-8 JSONL。每条记录需要唯一的 `id`、`topic`、`pattern`、`description`、`rtl`、`edge`、`reset_type`、`active_level` 字符串和 `tags` 字符串数组。设置了无效路径时会报错，避免悄悄切回内置片段。
- `TUTOR_BGE_DIR` 指向本机已有的 BGE-M3 ONNX 目录，包含 `model.onnx`、`model.onnx_data`、`Constant_7_attr__value` 和 `tokenizer.json`。模型需要提供 1024 维的 `sentence_embedding` 输出。程序不会下载权重。
- 建库和检索在本机完成。使用对话命令时，命中的片段会随工具结果发往配置的生成服务。请仅接入允许发送给该服务的资料。

```bash
python -m pip install -e '.[rag]'
verilog-tutor-rag init
```

初始化在 `data/tutor-qdrant/` 中创建独立的 RTL 和教学集合，不打开原工程的 Qdrant 目录。示例配置对应 500 条 RTL（125 个行为，每个行为 4 种复位版本）和已有 6 张教学卡。未设置外部数据路径时对 4 个内置片段建库。RTL 每个行为只编码一次，向量化文本来自标题和标签，包含主题和模式名，同组共用向量，源码留在本地源文件中。教学卡同时编码正文。

命令会输出集合名、点数、文档数、维度和 `reused`。集合名包含数据及权重指纹。内容变化后重新执行初始化，新集合与旧集合分开保存。Qdrant Local 有文件锁，请避免多个进程同时使用同一目录。

### 检索与排查

```bash
verilog-tutor-rag search rtl "FIFO" --mode sparse
verilog-tutor-rag search knowledge "NBA" --mode hybrid
```

| 模式 | 行为 |
| --- | --- |
| `auto` | 默认。索引可用时混合检索，向量库不可用时退回 BM25Plus |
| `sparse` | 仅关键词检索，不加载模型 |
| `hybrid` | 强制使用混合检索。索引过期或配置缺失时 CLI 报错，聊天工具返回检索错误 |

[检索层](verilog_tutor/retrieval.py) 先按时钟沿、复位条件和符号标签过滤 RTL，每个行为只选一个兼容版本。当前外部库面向带复位的时序模块，明确请求纯组合或无复位时返回空列表。没有给出复位约束时按数据源顺序选取，参考实现的复位方式不代表用户要求。

BM25Plus 使用中文双字切分、英文词和运算符，优先匹配显式主题。[向量层](verilog_tutor/vectors.py) 在相同候选集上计算余弦相似度。两路各取前 10 项，稀疏分按本次最高分归一化，仅向量命中时要求相似度至少 0.50。RTL 的稀疏与向量权重为 65% 和 35%，教学库为 40% 和 60%。分数只用于本次排序。独立检索命令会额外显示 ID、后端和分数，方便排查。

### 离线检查

```bash
python -m unittest discover -s tests -v
```

测试使用内置数据及模拟向量，无需外部资料、模型权重或密钥。安装 `rag` 扩展后还会检查临时 Qdrant 集合、重复初始化和过期索引。
