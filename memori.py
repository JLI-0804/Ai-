#研究报告的综合demo
import os
from dotenv import load_dotenv
import json
from tavily import TavilyClient
from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

main_model = ChatOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="MiniMax-M2.7-highspeed",
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0.1,
)

#初始化tavily客户端
tavily_client = TavilyClient(api_key=os.getenv("TAVIL_API_KEY"))

#定义搜索工具 tavily
def web_search(
    query: str,
    max_results: int = 3,
) -> str:
    """使用 Tavily 搜索互联网信息。
    Args:
        query: 需要搜索的查询词
        max_results: 返回结果最大条数
    """
    try:
        response = tavily_client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_answer=True,
            include_raw_content=False
        )
        lines = []
        if response.get("answer"):
            lines.append(f"总结：{response['answer']}\n")

        for idx, item in enumerate(response.get("results",[]), start=1):
            block = f"""
[{idx}]{item.get('title', '')}
URL:{item.get('url', '')}
内容： {item.get('content', '')}
""".strip()
            lines.append(block)
        return "\n\n".join(lines)
    except Exception as e:
        return f"搜索失败： {str(e)}"

def format_report(title: str, sections: str) -> str:
    """将研究内容整理为 Markdown 格式的报告。
    Args:
        title: 报告标题
        sections: 各章节内容，JSON字符串，格式 {"章节名":"内容"}
    """
    try:
        data = json.loads(sections)
        lines = [f"#{title}\n"]
        for section_name, content in data.items():
            lines.append(f"##{section_name}\n")
            lines.append(f"{content}\n")
        return "\n".join(lines)
    except Exception as e:
        return f"格式化失败： {str(e)}"

# 定义子AGENT
report_writer_subagent = {
    "name": "report-writer",
    "description": "专业的报告撰写助手，负责将研究资料整合为结构清晰的报告。",
    "system_prompt": "你是一位专业的报告撰写专家。接收研究资料后，请整理成包含摘要、主要内容、结论三部分的报告，语言简洁清晰。",
    "tools": [format_report],
}

#创建AGENT
checkpointer = MemorySaver()

research_instructions = """你是一位专业的研究助手，擅长深度调研和报告撰写。
当用户提供研究主题时，你应当：
1. 使用 web_search 工具搜索相关信息（至少搜索 2‑3 次，涵盖不同角度）
2. 将收集到的资料整理汇总
3. 委派 report‑writer 子 Agent 撰写最终报告
4. 输出完整报告给用户
注意：每次搜索使用不同的关键词，以获取更全面的信息。
"""

agent = create_deep_agent(
    model=main_model,
    tools=[web_search],
    system_prompt=research_instructions,
    subagents=[report_writer_subagent],
    checkpointer=checkpointer,
)

#运行入口
def main_stream():
    print("正在研究中，请稍候...\n")
    for chunk in agent.stream({
        "messages": [{"role": "user", "content": "请帮我研究 LangGraph 是什么，以及它的主要应用场景。"}]
    },
        config={"configurable": {"thread_id": "runoob-research-001"}}
        ):
        for node, state in chunk.items():
            msgs = state.get("messages") if isinstance(state, dict) else None
            if not msgs:
                continue
            msg = msgs[-1]
            content = getattr(msg, "content", None)
            if not content:
                continue
            # content 可能是 str，也可能是 list[dict]
            if isinstance(content, str):
                print(content, end="", flush=True)
            else:
                for part in content:
                    if isinstance(part, dict) and part.get("type") == "text":
                        print(part.get("text", ""), end="", flush=True)
    

if __name__ == "__main__":
    main_stream()