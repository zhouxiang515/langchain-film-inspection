"""薄膜智检 POC - LangChain Tool 封装
================================
把 inspect_defect 和 gen_report 封装为 @tool

学习要点：
  1. @tool 装饰器：把普通函数变成 LangChain Tool
  2. Tool 的 docstring = LLM 看到的工具描述（决定 LLM 何时调用它）
  3. Tool 的类型注解 = LLM 看到的参数 schema（决定 LLM 怎么传参）
  4. Tool 内部实现可以调用任何代码（API/数据库/文件操作）

对比原版 app.py:
  原版: inspect_defect / gen_report 是普通函数，由按钮点击触发
  Tool 版: 同样的逻辑，但 LLM 可以自主决定何时调用

关键认知：
  Tool 不是新功能，是给 LLM 装的"手脚"
  LLM 是大脑（决定调哪个），Tool 是手脚（实际执行）
  没有Tool：LLM 只能聊天
  有Tool：LLM 能操作外部世界（查数据库/调API/读文件）
"""
import json
import re
import os
from langchain_core.tools import tool

from doubao_client_langchain import vision, text


# ═══════════════════════════════════════════════════════════════════
# 提示词（与原版 app.py 完全一致）
# ═══════════════════════════════════════════════════════════════════
INSPECT_PROMPT = """你是功能性薄膜（保护膜/涂层膜）品质检测专家。请仔细分析这张薄膜图像，识别可见的表面缺陷。

常见缺陷类型：划痕、气泡、杂质/黑点、涂层不均、皱纹/收缩纹、脏污、边缘破损等。

请严格按以下JSON格式返回（不要输出JSON以外的内容，不要markdown代码块）：
{
  "judgment": "合格"或"不合格",
  "defect_count": 缺陷总数(整数),
  "risk_level": "低"或"中"或"高",
  "defects": [
    {"type": "缺陷类型", "location": "位置描述(如左上/中部/右下)", "severity": "轻微/中等/严重", "description": "简要描述"}
  ],
  "recommendation": "处理建议一句话"
}

若图像无明显缺陷，defects为空数组，judgment为"合格"。"""

REPORT_PROMPT = """你是功能性薄膜制造企业的品质工程师。请根据以下生产质检数据，撰写一份专业、简洁、可执行的《质检分析报告》。

报告结构（用Markdown，控制在800字内）：
1. **生产概况**：总检测数、总不良数、整体良率
2. **不良柏拉图**：按缺陷类型统计数量与占比，标出TOP问题
3. **批次对比**：各批次良率对比，标注异常批次
4. **原因分析**：结合缺陷类型推测工艺/物料/设备原因
5. **改进建议**：针对主要缺陷给出具体可执行措施

质检数据（CSV格式）：
{data}"""


def _extract_json(text: str) -> dict:
    """从 LLM 返回中提取 JSON（容错：去 markdown 代码块 + 正则匹配）"""
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```\w*\n?", "", text)
        text = re.sub(r"\n?```$", "", text).strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {}


def _format_inspect_result(data: dict) -> str:
    """格式化检测结果为 markdown（与原版 app.py 逻辑一致）"""
    jdg = data.get("judgment", "未知")
    if "不合" in jdg:
        badge = "❌ **不合格**"
    elif "合" in jdg:
        badge = "✅ **合格**"
    else:
        badge = "⚠️ **未知**"
    cnt = data.get("defect_count", 0)
    risk = data.get("risk_level", "未知")
    rec = data.get("recommendation", "-")
    lines = [f"### 检测结果 {badge}", "",
             f"- **判定**：{jdg}", f"- **缺陷数量**：{cnt}", f"- **风险等级**：{risk}", "",
             "#### 缺陷明细"]
    defects = data.get("defects", [])
    if defects:
        lines.append("| 类型 | 位置 | 严重度 | 描述 |")
        lines.append("|---|---|---|---|")
        for d in defects:
            lines.append(f"| {d.get('type','')} | {d.get('location','')} | {d.get('severity','')} | {d.get('description','')} |")
    else:
        lines.append("未检出明显缺陷")
    lines += ["", "#### 处理建议", rec]
    return "\n".join(lines)


# ═══════════════════════════════════════════════════════════════════
# Tool 1: 缺陷视觉检测
# ═══════════════════════════════════════════════════════════════════
@tool
def inspect_defect(image_path: str) -> str:
    """检测薄膜图像中的表面缺陷。输入薄膜图像文件路径，返回缺陷类型、位置、严重度、判定结果和处理建议。

    适用场景：
    - 用户上传薄膜图片想知道有没有缺陷
    - 来料检验、量产品质检测
    - 缺陷类型识别（划痕/气泡/杂质/涂层不均/皱纹等）

    Args:
        image_path: 薄膜图像文件路径（jpg/png，绝对路径或相对路径）

    Returns:
        markdown 格式检测结果，含判定/缺陷数量/风险等级/缺陷明细表/处理建议
    """
    # 解析路径（支持相对路径）
    if not os.path.isabs(image_path):
        image_path = os.path.join(os.getcwd(), image_path)
    if not os.path.exists(image_path):
        return f"⚠️ 图像文件不存在: {image_path}"

    try:
        raw = vision(image_path, INSPECT_PROMPT, temperature=0.2, max_tokens=800)
    except Exception as e:
        return f"⚠️ 视觉检测调用失败: {e}"

    data = _extract_json(raw)
    if not data:
        return f"⚠️ 结果解析失败，原始返回：\n\n{raw}"
    return _format_inspect_result(data)


# ═══════════════════════════════════════════════════════════════════
# Tool 2: 质检报告生成
# ═══════════════════════════════════════════════════════════════════
@tool
def gen_report(quality_data: str) -> str:
    """根据批次质检数据生成专业的质检分析报告。输入CSV格式质检数据，返回含生产概况、不良柏拉图、批次对比、原因分析、改进建议的markdown报告。

    适用场景：
    - 用户提供了批次质检数据想生成报告
    - 品质周报/月报自动生成
    - 异常批次原因分析

    Args:
        quality_data: CSV格式质检数据，第一行为表头，后续行为数据。
                      列：批次号,产线,检测数,不良数,主要缺陷类型
                      示例：
                      批次号,产线,检测数,不良数,主要缺陷类型
                      B20260714-01,涂布1线,5000,87,涂层不均;杂质点
                      B20260714-02,涂布1线,5000,142,气泡;涂层不均

    Returns:
        markdown 格式质检分析报告
    """
    if not quality_data or not quality_data.strip():
        return "⚠️ 质检数据为空，无法生成报告"
    prompt = REPORT_PROMPT.format(data=quality_data)
    # 注意：Tool 需要返回完整结果，不能用流式
    # 用 text() 一次性返回
    try:
        return text(prompt, temperature=0.5, max_tokens=1800)
    except Exception as e:
        return f"⚠️ 报告生成失败: {e}"


# ═══════════════════════════════════════════════════════════════════
# 自测
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    sys.stdout = __import__("io").TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace")

    print("=" * 60)
    print("Tool 自测")
    print("=" * 60)

    # 查看 Tool 的 schema（LLM 会看到这个）
    print("\n【inspect_defect 的 schema】")
    print(f"名称: {inspect_defect.name}")
    print(f"描述: {inspect_defect.description[:80]}...")
    print(f"参数: {inspect_defect.args_schema.model_json_schema()['properties']}")

    print("\n【gen_report 的 schema】")
    print(f"名称: {gen_report.name}")
    print(f"描述: {gen_report.description[:80]}...")
    print(f"参数: {gen_report.args_schema.model_json_schema()['properties']}")

    print("\n" + "=" * 60)
    print("✅ Tool 定义完成，可被 Agent 调用")
    print("=" * 60)
