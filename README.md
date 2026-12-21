# Verilog Tutor · 课堂助手

支持单页界面和命令行，共用 Python 手写的 Agent Loop。模型沿用 DeepSeek 的 `deepseek-flash`，通过 OpenAI 兼容接口进行 Function Calling。

- 生成、修改代码时，默认要求模型只给出 Verilog 源码。可以继续追问，或粘贴多行代码让它解释。
- 默认开启临时会话。需要跨次继续学习时，可以用会话名保存最近 6 轮问答和完整模块版本。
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

模型对话需要在本地 `.env` 中填入 `LLM_API_KEY`，也可以设置同名环境变量。已有环境变量优先。默认接口为 `https://api.deepseek.com`，单次请求超时为 60 秒。不要提交密钥。

### 单页界面（可选）

从项目根目录运行以下命令。第一次使用需要安装 web 扩展。

```bash
python -m pip install -e '.[web]'
streamlit run app.py
```

本机打开 `http://127.0.0.1:8501`。在「课堂对话」粘贴需求或代码，在「知识卡片」离线查阅知识。查卡无需密钥、向量库或模型。侧栏可以打开命名会话、预览和下载代码，或者选择某一版继续。默认临时会话刷新或切换后可能丢失，需要保留时请先指定会话名。

每条新回答下方都有默认折叠的「Agent 执行流程」。展开可按顺序查看模型请求、耗时、工具名、检索词、检索方式、候选得分、选用的原文和跳过原因。Token 用量按本轮各次 API 返回值累计，缺失时单独标注。检索预算是本地估算，不能再加到总量中。展开记录不会重新调用模型或检索。

命名会话会随最近 6 轮问答保存执行详情，包括检索词和选用的知识卡或 RTL 片段。它们不会作为下一轮对话历史发给模型。旧会话没有记录的用量无法补算。失败时仅在当页展示已有步骤。

### 命令行

```bash
python -m verilog_tutor
# 使用固定会话名，下一次执行同一条命令恢复
python -m verilog_tutor --session lesson
```

| 交互命令 | 作用 |
| --- | --- |
| `/paste` | 进入多行模式，在单独一行输入 `/end` 提交 |
| `/versions` | 查看版本总数和当前版本号 |
| `/code` | 输出当前版本源码 |
| `/use 1` | 切换到 V1 继续修改，清空近期问答，保留其他代码版本 |
| `/clear` | 清空本次会话的问答及代码，命名会话需要确认 |
| `/exit` | 退出程序 |

也可以使用安装后的 `verilog-tutor` 命令。加入 `--trace` 可在标准错误查看工具名、命中数和 API 报告的累计 token 用量。将已有需求文件重定向到标准输入时，程序把整个文件作为一轮请求，输出回答后退出。

```bash
verilog-tutor --trace
verilog-tutor --trace < request.txt > answer.txt
```

### 会话和代码如何保存

- [本地会话](verilog_tutor/session.py) 仅在命名时写入 `data/sessions/<名称>.json`。按同一名称打开即可恢复。明文保存，不写入 Git。请只在可信的单用户环境中使用，不要对外开放端口或让多个进程同时写同名会话。
- 仅当回答整体为完整的 `module … endmodule` 源码且与当前版不同，才会追加一个版本。讲解中的片段不会自动覆盖当前模块。判断依据是文本外形，不做语法验证。
- 切换到其他版本会清空近期问答，避免旧指令干扰。之后继续生成会追加新版本。当前模块独立于最近 6 轮问答保留，无需再发请求生成历史摘要。
- 每次模型请求按约 8000 个输入 Token 做本地估算，优先保留当前输入和当前代码，预留工具和检索额度，剩余空间按从新到旧的顺序保留完整问答。若必要内容本身超限，提示缩短输入，不截断源码。

使用模型对话时，当前输入、选中的代码、近期问答和本轮工具结果会发送到配置的模型服务。请勿输入密钥或未经授权的代码。

## 一轮对话如何执行

1. [命令行入口](verilog_tutor/__main__.py) 读取配置、创建模型客户端，把输入交给 `Tutor.ask()`。
2. [Agent Loop](verilog_tutor/agent.py) 拼接系统提示、最近问答和本轮原文。DeepSeek 可直接回答，也可通过 `tool_calls` 发起一个或多个函数调用。
3. [工具注册表](verilog_tutor/tools.py) 只允许执行下表中的函数。参数须为包含单个 `query` 的 JSON 对象，关键词最多 200 个字符。参数错误会作为工具结果回传，模型可以自行修正。
4. 程序保留模型的调用消息，按 `tool_call_id` 逐一返回结果，再请求模型。每次响应最多接受 4 个调用，每轮最多发出 5 次请求，最后一次关闭工具。SDK 自动重试已关闭。
5. 收到完整回答后更新问答和代码版本，命名会话同步写入本地。失败、截断或中断不会留下半轮历史。

| 函数 | 内置参考内容 |
| --- | --- |
| `search_knowledge(query)` | 200 张教学卡，覆盖 11 个分类，含原理、例子和易错点 |
| `search_rtl(query)` | 4 个实现片段，涵盖寄存器、饱和累加、计数器及握手缓冲 |

两个工具的返回项都只含 `title` 和 `content`，供模型参考。RTL 最多两条，教学内容最多三条。接入外部 RTL 库后，外部记录替代上表中的 4 个内置片段。

## 本地混合检索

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

初始化在 `data/tutor-qdrant/` 中创建独立的 RTL 和教学集合，不打开原工程的 Qdrant 目录。示例配置对应 500 条 RTL（125 个行为，每个行为 4 种复位版本）和 200 张教学卡。未设置外部数据路径时对 4 个内置片段建库。RTL 每个行为只编码一次，向量化文本来自标题和标签，包含主题和模式名，同组共用向量，源码留在本地源文件中。教学卡同时编码正文。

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

## 教学知识库与单轮检索预算

[教学卡目录](verilog_tutor/cards) 随 Python 包安装。共 152 张基础卡、48 张进阶卡。每条 JSONL 包含稳定 ID、类别、标题、标签、难度、概念、示例、易错点和来源。标注 IEEE 1364-2005 的条目提供相关章节线索，正文和例子为教学归纳。设计实践类使用原创示例。代码片段只说明局部行为，默认采用经典 Verilog 语义。

| 分类 | 张数 | 关注点 |
| --- | ---: | --- |
| [基础语法](verilog_tutor/cards/syntax.jsonl) | 20 | 接口、实例、展开与作用域 |
| [数据类型](verilog_tutor/cards/types.jsonl) | 15 | 网络、四态、补码、数组 |
| [运算符](verilog_tutor/cards/ops.jsonl) | 15 | 比较、归约、移位、表达式位宽 |
| [赋值语义](verilog_tutor/cards/assign.jsonl) | 15 | 阻塞与非阻塞、事件调度 |
| [组合逻辑](verilog_tutor/cards/comb.jsonl) | 20 | 选择、完整赋值与毛刺 |
| [时序逻辑](verilog_tutor/cards/seq.jsonl) | 20 | 复位、时序约束、跨域和流水线 |
| [状态机](verilog_tutor/cards/fsm.jsonl) | 15 | 状态编码、转移、输出延迟 |
| [数字电路基础](verilog_tutor/cards/digital.jsonl) | 20 | 算术、编解码、校验与定点数 |
| [常见模块](verilog_tutor/cards/blocks.jsonl) | 20 | FIFO、UART、SPI、PWM 等 |
| [常见错误](verilog_tutor/cards/debug.jsonl) | 25 | 诊断、边界和竞争 |
| [设计规范](verilog_tutor/cards/style.jsonl) | 15 | 接口约定、参数约束和自检 |

从旧版升级请重新安装项目。启用混合检索时运行一次 `verilog-tutor-rag init` 更新教学索引。仅使用关键词检索时无需权重、数据库或生成服务。

### 预览工具实际返回的内容

```bash
TUTOR_RAG_TOKEN_BUDGET=250 verilog-tutor-rag search knowledge "NBA" --mode sparse --preview
```

普通 `search` 输出原始排名。`--preview` 走一次与 Agent 相同的预算筛选，标准输出为筛选后的内容，标准错误为一行 JSON 事件。每次预览独立计算额度，不会向生成服务发请求。

- 在 `.env` 中设置 `TUTOR_RAG_TOKEN_BUDGET`，默认 2000，若总输入空间不足将下调，设为 0 时不向模型提供工具。每次用户输入重置额度，在同一轮所有工具调用间共享。
- 依次考虑候选项。已注入的同库同 ID 不再重复。放不下的整条跳过并继续尝试较短的条目。即使同一批请求中途耗尽预算，仍为每个调用返回对应 ID。
- 对实际注入的非空检索结果按紧凑 JSON 估算，连续英文、数字和下划线每三字符向上取整计一个单位，其他字符逐个计数。预算不涵盖历史、提示、工具协议、空结果、报错、后续重复传输或模型输出。真实分词可能不同，实际请求用量以服务端 usage 为准。

### 检索日志

`verilog-tutor --trace` 会在标准错误中显示检索事件和单独的模型累计用量。默认不写文件。若需保存检索事件，在本地 `.env` 加入 `TUTOR_RAG_LOG=data/logs/retrieval.jsonl`，对话工具调用和离线预览都会向该文件追加 JSON 行。请使用专用日志路径。

- `turn` 与 `call` 标识轮次及调用序号。`mode` 和 `backend` 区分请求模式与实际后端，自动降级时可见 `fallback`。
- `returned` 是排名后的候选数，`selected` 是实际注入数。`hits` 记录 ID、稀疏分、向量分、综合分和去留原因（`selected`、`duplicate` 或 `budget`）。
- `estimated_tokens` 记录此次新增估算量，`used`、`remaining` 和 `budget` 记录整轮用量与上限。`elapsed_ms` 记录耗时。日志不写查询原文、工具参数、卡片正文、RTL 代码或密钥。

### 离线检查

```bash
python -m unittest discover -s tests -v
```

测试使用内置数据及模拟向量，无需外部资料、模型权重或密钥。安装 `rag` 扩展后还会检查临时 Qdrant 集合、重复初始化和过期索引。
