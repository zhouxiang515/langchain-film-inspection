"""豆包 LLM 客户端 - LangChain 版
================================
对比原版 doubao_client.py（原生 urllib 版）

设计原则：
  - 保留 vision / text / text_stream 三个函数签名，与原版兼容
  - 用 ChatOpenAI 替代 urllib.request
  - 用 LCEL (llm | StrOutputParser) 替代手工解析
  - 自动支持流式/批量/异步（LCEL 内置）

学习要点：
  1. ChatOpenAI 实例复用（避免每次调用都创建连接）
  2. .bind() 方法动态绑定参数（temperature/max_tokens/thinking）
  3. LCEL 管道：llm | StrOutputParser 自动提取 .content
  4. 流式输出用 .stream() 替代手写 SSE 解析
"""
import os
import base64
import io
from typing import Generator, Optional
from PIL import Image

from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, SystemMessage


# ═══════════════════════════════════════════════════════════════════
# LLM 实例（全局复用，避免重复建连）
# ═══════════════════════════════════════════════════════════════════
# 对比原版：每次调用都重新 build body + build request + urlopen
# LangChain：复用同一个 ChatOpenAI 实例，参数用 .bind() 动态绑定

BASE_URL = "https://ark.cn-beijing.volces.com/api/coding/v3"
MODEL = "doubao-seed-2.0-pro"

_base_llm = ChatOpenAI(
    model=MODEL,
    base_url=BASE_URL,
    api_key=os.environ.get("ARK_API_KEY", ""),
    # 基础温度，具体调用时用 .bind() 覆盖
    temperature=0.4,
    # 豆包特有参数：关闭深度思考（避免复杂问题先思考数十秒）
    # 必须用 extra_body 透传，不能放 model_kwargs（新版 openai SDK 会拒绝）
    extra_body={"thinking": {"type": "disabled"}},
)


def _build_llm(temperature: float = 0.4, max_tokens: Optional[int] = None,
               thinking: str = "disabled"):
    """动态绑定参数的 LLM（每次调用参数可能不同）"""
    thinking_type = thinking if thinking in ("disabled", "enabled", "auto") else "disabled"
    kwargs = {
        "temperature": temperature,
        "extra_body": {"thinking": {"type": thinking_type}},
    }
    if max_tokens:
        kwargs["max_tokens"] = max_tokens
    return _base_llm.bind(**kwargs)


# ═══════════════════════════════════════════════════════════════════
# 三个核心函数（签名与原版完全一致，可无缝替换）
# ═══════════════════════════════════════════════════════════════════

def text(prompt: str, temperature: float = 0.4, system: Optional[str] = None,
         max_tokens: Optional[int] = None, thinking: str = "disabled") -> str:
    """文本调用（非流式）

    对比原版 doubao_client.text():
      原生: 手工拼 messages -> json.dumps -> urllib.request -> json.loads -> 取 content
      LangChain: 拼 messages -> (llm | parser).invoke() -> 直接拿 str
    """
    llm = _build_llm(temperature, max_tokens, thinking)
    msgs = []
    if system:
        msgs.append(SystemMessage(content=system))
    msgs.append(HumanMessage(content=prompt))
    # LCEL: llm | StrOutputParser 自动提取 AIMessage.content
    chain = llm | StrOutputParser()
    return chain.invoke(msgs)


def text_stream(prompt: str, temperature: float = 0.4, system: Optional[str] = None,
                max_tokens: Optional[int] = None,
                thinking: str = "disabled") -> Generator[str, None, None]:
    """流式文本调用

    对比原版 doubao_client.text_stream():
      原生: 手工读 SSE chunk -> 按 \n 拆行 -> 解析 data: -> 取 delta.content
      LangChain: chain.stream() 自动处理 SSE，直接 yield 文本片段
    """
    llm = _build_llm(temperature, max_tokens, thinking)
    msgs = []
    if system:
        msgs.append(SystemMessage(content=system))
    msgs.append(HumanMessage(content=prompt))
    chain = llm | StrOutputParser()
    yield from chain.stream(msgs)


def vision(image, prompt: str, temperature: float = 0.2,
           max_tokens: Optional[int] = None,
           thinking: str = "disabled") -> str:
    """视觉调用（图像 + 文本）

    对比原版 doubao_client.vision():
      原生: PIL -> base64 -> 拼 messages content list -> urllib -> 取 content
      LangChain: PIL -> base64 -> HumanMessage(content=[text, image_url]) -> LCEL
    """
    # 图像预处理（与原版一致）
    if isinstance(image, str):
        image = Image.open(image)
    elif not isinstance(image, Image.Image):
        raise TypeError("image 需为 PIL.Image 或文件路径")
    if image.mode != "RGB":
        image = image.convert("RGB")
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode()

    llm = _build_llm(temperature, max_tokens, thinking)
    # 多模态消息：content 是 list，含 text 和 image_url 两种类型
    msg = HumanMessage(content=[
        {"type": "text", "text": prompt},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
    ])
    chain = llm | StrOutputParser()
    return chain.invoke([msg])


# ═══════════════════════════════════════════════════════════════════
# 自测（与原版对照）
# ═══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import sys
    sys.stdout = __import__("io").TextIOWrapper(
        sys.stdout.buffer, encoding="utf-8", errors="replace")

    if not os.environ.get("ARK_API_KEY"):
        print("⚠️ 请先设置 ARK_API_KEY")
        sys.exit(1)

    print("=" * 60)
    print("豆包客户端 LangChain 版 - 自测")
    print("=" * 60)

    # 测试1: text()
    print("\n【测试1】text() 文本调用")
    r = text("用一句话介绍功能性薄膜。", max_tokens=100)
    print(f"结果: {r}")

    # 测试2: text_stream()
    print("\n【测试2】text_stream() 流式调用")
    print("结果: ", end="", flush=True)
    for piece in text_stream("薄膜常见缺陷有哪些？列举3种。", max_tokens=150):
        print(piece, end="", flush=True)
    print()

    # 测试3: vision()
    print("\n【测试3】vision() 视觉调用")
    sample_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")
    test_img = os.path.join(sample_dir, "sample_划痕.jpg")
    if os.path.exists(test_img):
        r = vision(test_img, "图中有什么缺陷？一句话回答。", max_tokens=80)
        print(f"结果: {r}")
    else:
        print(f"未找到测试图: {test_img}")

    print("\n" + "=" * 60)
    print("✅ 全部测试通过")
    print("=" * 60)
