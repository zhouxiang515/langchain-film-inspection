<div align="center">

# 薄膜智检 POC - LangChain Agent 版

### 从固定流水线到 ReAct Agent 的改造实战

![Python](https://img.shields.io/badge/python-3.14-3776AB?logo=python&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.3-1C3C3C?logo=langchain&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-FF6B35)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

> 把原版 [film-defect-inspection-poc](https://github.com/zhouxiang515/film-defect-inspection-poc)（原生 urllib + 固定流水线）改造为 LangChain + LangGraph ReAct Agent 版本。
> LLM 自主决策调用哪个工具，不再由人写死流程。

---

## 改造动机

原版 POC 用原生 `urllib.request` 调豆包 API，流程写死：用户点按钮 → 调函数 → 返回。
本版本用 LangChain 重构调用层，把视觉检测和报告生成封装为 `@tool`，用 `create_agent` 实现 ReAct 循环。
**核心区别**：LLM 当大脑决定调用哪个工具，而非人写死 if/for 流程。

---

## 三版对比

| 维度 | 原版（urllib+流水线） | LangChain版（LCEL） | Agent版（ReAct） |
|---|---|---|---|
| **API调用** | 原生 urllib.request | ChatOpenAI + LCEL | ChatOpenAI + LCEL |
| **提示词** | 字符串 .format() | PromptTemplate | PromptTemplate |
| **输出解析** | 手工 json.loads | StrOutputParser | StrOutputParser |
| **流程决策** | 人写死（按钮触发） | 人写死（函数调用） | **LLM 自主决策** |
| **工具封装** | 普通函数 | 普通函数 | **@tool 装饰器** |
| **多工具协调** | 不支持 | 不支持 | **支持（ReAct循环）** |
| **流式输出** | 手写SSE解析 | chain.stream() | chain.stream() |
| **批量调用** | 不支持 | chain.batch() | chain.batch() |
| **代码行数** | ~150行 | ~120行 | ~180行 |
| **能力边界** | 固定单次调用 | 固定单次调用 | **开放式多轮决策** |

---

## 架构图

```mermaid
flowchart TD
    U[👤 用户提问] --> A{ReAct Agent<br/>LLM 大脑}
    A -->|图片缺陷检测| T1[🔧 inspect_defect]
    A -->|质检报告生成| T2[🔧 gen_report]
    A -->|一般问题| D[💬 直接回答]
    T1 -->|调用| V[豆包视觉API<br/>doubao-seed-2.0-pro]
    T2 -->|调用| L[豆包文本API<br/>doubao-seed-2.0-pro]
    V -->|JSON结果| T1
    L -->|Markdown报告| T2
    T1 -->|工具返回| A
    T2 -->|工具返回| A
    A -->|最终回答| R[📋 输出]

    style A fill:#FF6B35,color:#fff
    style T1 fill:#4ECDC4,color:#fff
    style T2 fill:#4ECDC4,color:#fff
```

**ReAct 循环**：观察 → 思考 → 行动 → 观察 → 思考 → ... → 最终回答

---

## 快速开始

### 1. 安装依赖

```bash
pip install langchain langchain-core langchain-openai langgraph
pip install gradio pillow  # 原版已有
```

### 2. 配置环境变量

```bash
# 必需：豆包 API Key（火山引擎方舟）
export ARK_API_KEY="ark-your-key-here"
```

### 3. 运行 Agent

```bash
python agent.py
```

会跑 3 个场景：
- 📷 图片缺陷检测（Agent 自动调 `inspect_defect`）
- 📊 质检报告生成（Agent 自动调 `gen_report`）
- 💬 一般问题（Agent 直接回答，不调工具）

---

## 文件结构

```
film_inspection_langchain/
├── README.md                       # 本文档
├── doubao_client_langchain.py      # LangChain版豆包客户端（text/text_stream/vision）
├── tools.py                        # 2个@tool（inspect_defect + gen_report）
├── agent.py                        # ReAct Agent（create_agent）
├── samples/                        # 7张测试图（合成样本）
│   ├── sample_划痕.jpg
│   ├── sample_气泡.jpg
│   ├── sample_杂质点.jpg
│   ├── sample_涂层不均.jpg
│   ├── sample_皱纹.jpg
│   ├── sample_脏污.jpg
│   └── sample_合格品.jpg
└── day1_hello_world.py             # Day1 学习脚本（在上级目录）
```

---

## 关键技术点

### 1. 豆包 API 兼容 OpenAI 接口

豆包 doubao-seed-2.0-pro 支持 OpenAI 兼容接口，但 `thinking` 是豆包特有参数，必须用 `extra_body` 透传：

```python
llm = ChatOpenAI(
    model="doubao-seed-2.0-pro",
    base_url="https://ark.cn-beijing.volces.com/api/coding/v3",
    api_key=os.environ["ARK_API_KEY"],
    extra_body={"thinking": {"type": "disabled"}},  # 关闭深度思考
)
```

### 2. LCEL 管道符

LangChain Expression Language，用 `|` 组合组件，自动支持流式/批量/异步：

```python
chain = prompt | llm | StrOutputParser()
result = chain.invoke({"question": "..."})     # 普通
for chunk in chain.stream({"question": "..."}):  # 流式
    print(chunk, end="")
results = chain.batch([{"question": "..."}, ...])  # 批量
```

### 3. @tool 装饰器

把普通函数变成 LangChain Tool，LLM 通过 description 决定何时调用：

```python
@tool
def inspect_defect(image_path: str) -> str:
    """检测薄膜图像中的表面缺陷。输入图像路径，返回缺陷类型/位置/严重度/判定结果。"""
    # 实现可以调用任何代码
    return vision(image_path, INSPECT_PROMPT)
```

**关键**：docstring = LLM 看到的工具描述，类型注解 = LLM 看到的参数 schema。

### 4. create_agent（LangChain 1.3 新 API）

```python
from langchain.agents import create_agent

agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)
result = agent.invoke({"messages": [("user", question)]})
```

内部实现 ReAct 循环：LLM 决定调工具 → 执行工具 → 结果喂回 LLM → 决定继续调还是回答。

---

## 面试话术

> "我用 LangChain + LangGraph 把薄膜智检 POC 从固定流水线改造成了 ReAct Agent。
> 原版用原生 urllib 调豆包 API，流程写死；改造后用 ChatOpenAI + LCEL Chain 重构调用层，
> 把视觉检测和报告生成封装为 2 个 @tool，用 create_agent 实现 LLM 自主决策。
> 验证了 3 个场景：图片缺陷检测自动调 inspect_defect、报告生成自动调 gen_report、
> 一般问题直接回答不调工具。豆包 doubao-seed-2.0-pro 原生支持 function calling。"

### 可能被追问的问题

**Q: 流水线和 Agent 的本质区别？**
A: 流水线是 if/for 写死流程，人决定调哪个函数；Agent 是 LLM 动态决策，根据用户问题自主决定调哪个工具、调几次、什么顺序。开放式任务用 Agent，固定流程用流水线。

**Q: 为什么要用 extra_body 传 thinking 参数？**
A: 豆包的 thinking 是非 OpenAI 标准参数，新版 openai SDK 会拒绝 model_kwargs 里的非标准字段。extra_body 是 OpenAI SDK 官方支持的透传机制，会把参数原样放到请求 body 里。

**Q: Tool 的 docstring 为什么重要？**
A: LLM 看不到函数实现，只能看到函数名、docstring 和参数类型注解。docstring 决定 LLM 何时调用这个工具，类型注解决定 LLM 怎么传参。写好 docstring = 给 LLM 装上"使用说明书"。

**Q: ReAct 循环怎么避免死循环？**
A: create_agent 内部有最大迭代次数限制（默认25次），超出会抛异常。也可以用 `interrupt_before` / `interrupt_after` 在特定节点中断。生产环境建议加超时和重试机制。

---

## License

MIT
