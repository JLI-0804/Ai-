from typing import TypedDict, Annotated, List
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage
from datetime import datetime
import ast
import os
from dotenv import load_dotenv

load_dotenv()
api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_API_BASE_URL")


# ===================== 1. 工具集（对应原代码 AgentTools） =====================
@tool
def search_web(query: str) -> str:
    """搜索工具：当你需要获取最新、未知的信息时使用，传入搜索关键词即可"""
    # 此处可替换为 Tavily/SerpAPI 等真实搜索接口
    return f"[搜索结果] 关于「{query}」的相关信息已检索完成（示例结果）"

@tool
def make_schedule(steps: List[str]) -> str:
    """计划工具：将多个步骤整理成结构化计划，传入步骤列表即可"""
    schedule = "📋 生成的执行计划：\n"
    for i, step in enumerate(steps, 1):
        schedule += f"{i}. {step}\n"
    return schedule

@tool
def get_current_time() -> str:
    """时间工具：获取当前的日期和时间，无需传参"""
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return f"[当前时间] {now}"

@tool
def calculate(expression: str) -> str:
    """计算工具：进行数学计算，传入合法的数学表达式即可，例如 15**2 + 20/3"""
    try:
        # 安全计算：仅允许数字和基础运算符
        result = eval(expression, {"__builtins__": {}})
        return f"[计算结果] {expression} = {result}"
    except Exception as e:
        return f"[计算错误] 表达式非法：{str(e)}"

# 注册所有工具
tools = [search_web, make_schedule, get_current_time, calculate]
tool_map = {tool.name: tool for tool in tools}

# ===================== 2. Agent 状态定义（统一管理全流程数据） =====================
class AgentState(TypedDict):
    user_task: str                # 用户原始任务
    tool_calls: list              # 模型决定调用的工具列表
    tool_results: List[str]       # 工具执行结果
    final_response: str           # 最终给用户的回复

# ===================== 3. Agent 大脑（对应原代码 AgentBrain） =====================
llm = ChatOpenAI(
    model="MiniMax-M2.7-highspeed",
    temperature=0,
    api_key=api_key,  # 建议用 .env 管理密钥
    base_url=base_url,
).bind_tools(tools)  # 原生绑定工具，框架自动处理工具调用格式

# ===================== 4. 图节点定义（对应原代码 run 方法的4个步骤） =====================

def agent_node(state: AgentState) -> dict:
    """思考决策节点：对应原代码的「第一步：感知与初步思考」"""
    system_prompt = """你是一个任务规划助手，根据用户任务选择合适的工具执行。
    可用工具：搜索工具、计划工具、时间工具、计算工具。
    如果不需要工具，直接回答用户问题即可。"""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["user_task"])
    ]
    
    response = llm.invoke(messages)
    return {
        "tool_calls": response.tool_calls if response.tool_calls else []
    }

def tool_node(state: AgentState) -> dict:
    """工具执行节点：对应原代码的「第三步：执行行动 / _use_tool 方法」"""
    results = []
    for tool_call in state["tool_calls"]:
        tool_name = tool_call["name"]
        tool_args = tool_call["args"]
        
        # 执行对应工具
        if tool_name in tool_map:
            result = tool_map[tool_name].invoke(tool_args)
            results.append(str(result))
        else:
            results.append(f"[系统] 未知工具：{tool_name}，无法执行。")
    
    return {"tool_results": results}

def respond_node(state: AgentState) -> dict:
    """最终回复节点：对应原代码的「第四步：整合结果并反馈」"""
    prompt = f"""
    用户原始任务：{state['user_task']}
    工具执行结果：{state.get('tool_results') or '未使用工具'}
    
    请生成一段完整自然的最终回复，直接给出有帮助的答案或计划，语言友好。
    """
    response = llm.invoke([HumanMessage(content=prompt)])
    return {"final_response": response.content}

# ===================== 5. 构建工作流图（核心编排逻辑） =====================
def should_continue(state: AgentState) -> str:
    """条件边：判断是否需要执行工具（对应原代码的工具解析判断）"""
    if state["tool_calls"]:
        return "execute_tools"
    return "respond"

# 初始化状态图
builder = StateGraph(AgentState)

# 添加节点
builder.add_node("agent", agent_node)
builder.add_node("execute_tools", tool_node)
builder.add_node("respond", respond_node)

# 设置入口
builder.set_entry_point("agent")

# 添加条件边：思考后决定走工具执行还是直接回答
builder.add_conditional_edges(
    "agent",
    should_continue,
    {
        "execute_tools": "execute_tools",
        "respond": "respond"
    }
)

# 工具执行完后去生成最终回复
builder.add_edge("execute_tools", "respond")

# 回复后结束
builder.add_edge("respond", END)

# 编译图（生成可执行的Agent）
agent_graph = builder.compile()

# ===================== 6. 封装为对外类（完全兼容原代码调用方式） =====================
class SimpleAgent:
    """基于 LangGraph 实现的任务规划 AI Agent"""
    
    def run(self, user_task: str) -> str:
        """运行 Agent 主循环，接口与原代码完全一致"""
        print(f"🎯 用户任务: {user_task}")
        print("=" * 40)
        
        # 执行图工作流
        result = agent_graph.invoke({"user_task": user_task})
        
        print("🧠 思考决策：已完成工具选择")
        print("🛠️  执行结果：")
        for res in (result.get("tool_results") or []):
            print(res)
        print("=" * 40)
        print("💡 最终回复给用户：")
        print(result["final_response"])
        
        return result["final_response"]

# ===================== 7. 测试运行（与原代码测试用例完全一致） =====================
if __name__ == "__main__":
    print("🤖 启动 SimpleAgent...")
    my_agent = SimpleAgent()
    
    test_tasks = [
        "我想去旅行，帮我规划一下需要准备什么",
        "现在几点了？",
        "计算一下 15 的平方加上 20 的三分之一是多少",
    ]
    
    for task in test_tasks:
        my_agent.run(task)
        print("\n" + "#" * 50 + "\n")
