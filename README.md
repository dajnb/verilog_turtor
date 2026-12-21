# verilog_turtor

verilog个人助手 · Verilog Tutor

用 Python 手写 Agent Loop 的命令行课堂助手。模型沿用 DeepSeek 的 `deepseek-flash`，通过 OpenAI 兼容接口进行 Function Calling。

- 生成、修改代码时，默认要求模型只给出 Verilog 源码。可以继续追问，或粘贴多行代码让它解释。
- 只保留当前进程内最近 6 轮完整问答。退出后清空，不写对话日志。
- 第一阶段不依赖 LangGraph、向量库或 EDA 工具。没有编译、仿真或综合环节，输出格式和正确性由模型决定。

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

两项工具均在本地按中英文关键词匹配，最多返回两条。没有命中时返回空列表。可直接替换两个检索函数的实现，保留函数签名及返回字段即可复用现有循环。
