"""薄膜智检 POC - ReAct Agent
=========================
用 LangGraph 的 create_react_agent 实现 ReAct 循环：
  思考 -> 行动(调Tool) -> 观察(看结果) -> 再思考 -> ... -> 最终回答

对比原版 app.py:
  原版: 用户点按钮 -> 调 inspect_defect 或 gen_report（人决定调哪个）
  Agent 版: 用户提问 -> LLM 自己决定调哪个 tool -> 自动执行 -> 返回

学习要点：
  1. create_react_agent(llm, tools) 一行创建 Agent
  2. Agent 的核心是 ReAct 循环（Reasoning + Acting）
  3. LLM 看到 tool 的 description 决定调用哪个
  4. Agent 自动处理多轮 tool 调用

ReAct 循环示例：
  用户: "samples/sample_划痕.jpg 有什么缺陷？"
  Agent 思考: 用户想知道图片缺陷，应该调 inspect_defect
  Agent 行动: inspect_defect(image_path="samples/sample_划痕.jpg")
  Agent 观察: 检测到划痕，判定不合格
  Agent 思考: 已拿到结果，可以回答了
  Agent 回答: 这张薄膜图检测到划痕缺陷，判定为不合格...
"""
import os
import sys

sys.stdout = __import__("io").TextIOWrapper(
    sys.stdout.buffer, encoding="utf-8", errors="replace")

from langchain_openai import ChatOpenAI
from langchain.agents import create_agent

from tools import inspect_defect, gen_report


# ═══════════════════════════════════════════════════════════════════
# 创建 Agent
# ═══════════════════════════════════════════════════════════════════
llm = ChatOpenAI(
    model="doubao-seed-2.0-pro",
    base_url="https://ark.cn-beijing.volces.com/api/coding/v3",
    api_key=os.environ.get("ARK_API_KEY", ""),
    temperature=0.4,
    extra_body={"thinking": {"type": "disabled"}},
)

# 工具列表（LLM 会看到每个 tool 的 description 来决定调用哪个）
tools = [inspect_defect, gen_report]


# ═══════════════════════════════════════════════════════════════════
# 系统提示（给 Agent 的角色设定）
# ═══════════════════════════════════════════════════════════════════
SYSTEM_PROMPT = """你是功能性薄膜制造企业的 AI 品质助手。

你可以调用以下工具帮助用户：
1. inspect_defect: 检测薄膜图像中的缺陷（需要图片路径）
2. gen_report: 根据质检数据生成分析报告（需要CSV格式数据）

工作原则：
- 用户问到图片缺陷检测时，调用 inspect_defect
- 用户问到质检报告/批次分析时，调用 gen_report
- 用户问一般问题时，直接回答
- 调用工具后，用工具返回的结果组织最终回答（不要简单复述）
- 如果用户没有提供图片路径或数据，先询问"""


# 一行创建 Agent（LangChain 1.3 新 API）
# create_agent 内部实现了 ReAct 循环：
#   1. LLM 收到用户问题 + 工具列表 + system_prompt
#   2. LLM 决定调用哪个工具（或直接回答）
#   3. 如果调用工具，执行工具，把结果喂回 LLM
#   4. LLM 看到工具结果，决定继续调工具还是回答
#   5. 循环直到 LLM 给出最终答案
#
# 对比旧 API（langgraph.prebuilt.create_react_agent）：
#   旧: create_react_agent(llm, tools) + 手动在 messages 里传 system
#   新: create_agent(llm, tools, system_prompt=...) 更简洁
agent = create_agent(llm, tools, system_prompt=SYSTEM_PROMPT)


def chat(question: str, verbose: bool = True) -> str:
    """与 Agent 对话

    Args:
        question: 用户问题
        verbose: 是否打印中间步骤（思考/工具调用/观察）

    Returns:
        Agent 的最终回答
    """
    if verbose:
        print(f"\n🧑 用户: {question}")
        print("-" * 60)

    result = agent.invoke({
        "messages": [
            ("user", question),
        ]
    })

    # 打印中间步骤（展示 ReAct 循环）
    if verbose:
        for msg in result["messages"]:
            msg_type = msg.__class__.__name__
            if msg_type == "HumanMessage":
                continue  # 跳过用户消息（已打印）
            elif msg_type == "SystemMessage":
                continue  # 跳过系统消息
            elif msg_type == "AIMessage":
                # AI 的思考或工具调用决策
                if hasattr(msg, "tool_calls") and msg.tool_calls:
                    for tc in msg.tool_calls:
                        print(f"🤖 思考: 需要调用工具 [{tc['name']}]")
                        print(f"   参数: {tc['args']}")
                elif msg.content:
                    print(f"🤖 回答: {msg.content}")
            elif msg_type == "ToolMessage":
                # 工具执行结果
                content_preview = msg.content[:200] + "..." if len(msg.content) > 200 else msg.content
                print(f"🔧 工具返回: {content_preview}")
        print("-" * 60)

    # 返回最后一条 AI 消息
    return result["messages"][-1].content


# ═══════════════════════════════════════════════════════════════════
# 主程序：3 个测试场景
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    if not os.environ.get("ARK_API_KEY"):
        print("⚠️ 请先设置 ARK_API_KEY")
        sys.exit(1)

    SAMPLE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")

    print("=" * 60)
    print("薄膜智检 POC - ReAct Agent 演示")
    print("=" * 60)

    # 场景1: 视觉检测（Agent 应该调 inspect_defect）
    img_path = os.path.join(SAMPLE_DIR, "sample_划痕.jpg")
    chat(f"帮我看看这张薄膜图有什么缺陷：{img_path}")

    # 场景2: 报告生成（Agent 应该调 gen_report）
    csv_data = """批次号,产线,检测数,不良数,主要缺陷类型
B20260714-01,涂布1线,5000,87,涂层不均;杂质点
B20260714-02,涂布1线,5000,142,气泡;涂层不均
B20260714-03,涂布2线,4800,53,划痕;皱纹
B20260714-04,涂布2线,4800,76,杂质点;气泡"""
    chat(f"根据这批质检数据生成一份报告：\n{csv_data}")

    # 场景3: 一般问题（Agent 应该直接回答，不调工具）
    chat("薄膜涂布工艺常见的不良有哪些？")

    print("\n" + "=" * 60)
    print("✅ ReAct Agent 演示完成")
    print("=" * 60)
    print("""
对比总结：

  原版 app.py（流水线）:
    用户点"开始检测"按钮 -> 直接调 inspect_defect -> 返回
    用户点"生成报告"按钮 -> 直接调 gen_report -> 返回
    流程写死，人决定调哪个函数

  Agent 版（ReAct）:
    用户提问 -> LLM 理解意图 -> 自动决定调哪个 tool -> 执行 -> 返回
    LLM 决定流程，可以：
    - 只调一个 tool
    - 连续调多个 tool（比如先检测再生成报告）
    - 不调 tool 直接回答
    - 主动询问缺失信息

  这是"流水线"到"Agent"的本质区别：
    流水线: if/for 写死流程
    Agent: LLM 动态决策
""")
