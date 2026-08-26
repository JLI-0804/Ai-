#工具定义 和brain.py配合使用
import datetime
from langchain_core.tools import tool
from typing import List


@tool
def search_web(query:str) -> str:
    """模拟搜索互联网，查询关键词匹配返回相关结果"""
    mock_results = {
        "旅行目的地推荐": "巴黎、东京、马尔代夫、云南丽江...",
        "北京天气": "明天晴，气温 15-25°C，微风。",
        "Python 教程": "推荐菜鸟教程等网站。"
    }
    for key, value in mock_results.items():
        if key in query:
            return f"[网络搜索] 关于 '{query}' 的结果：{value}"
    return f"[网络搜索] 未找到'{query}'相关结果。"

@tool
def make_schedule(steps: List[str]) -> str:
    """根据步骤列表生成日程"""
    schedule = "生成的日程计划：\n"
    for i, step in enumerate(steps, 1):
        schedule += f"{i}. {step}\n"
    return schedule

@tool
def get_current_time() -> str:
    """获取当前系统时间并返回格式化字符串"""
    now = datetime.datetime.now()
    return f"[系统时间] 现在是：{now.strftime('%Y-%m-%d %H:%M:%S')}"

@tool
def calculate(expression: str) -> str:
    """安全简单计算机，仅支持基础四则运算，自动过滤非法表达式"""
    try:
        # 严格过滤非法字符（仅允许数字、基础运算符、括号、空格）
        allowed_chars = set("0123456789+-*/(). ")
        if not all(c in allowed_chars for c in expression):
            return "[计算器] 表达式包含非法字符，拒绝计算。"

        # 清理空格与空值检查
        clean_expr = expression.strip().replace(" ", "")
        if not clean_expr:
            return "[计算器] 表达式不能为空。"

        # 安全执行计算（限制内置函数，仅保留基础运算）
        safe_globals = {
            '__builtins__': {},
            'pow': pow,
            'abs': abs
        }
        result = eval(clean_expr, safe_globals)
        return f"[计算器] {expression} = {result}"

    except ZeroDivisionError:
        return "[计算器] 错误：除数不能为零。"
    except SyntaxError:
        return "[计算器] 表达式语法错误（如括号不匹配、运算符错误）。"
    except Exception as e:
        return f"[计算器] 计算错误: {str(e)}"

class AgentTools:
    """Agent 可以使用的工具集合（完全兼容原有调用方式）"""

    @staticmethod
    def search_web(query):
        return search_web.invoke(query)

    @staticmethod
    def make_schedule(steps):
        return make_schedule.invoke(steps)

    @staticmethod
    def get_current_time():
        return get_current_time.invoke({})

    @staticmethod
    def calculate(expression):
        return calculate.invoke(expression)


AGENT_TOOLS = [search_web, make_schedule, get_current_time, calculate]

if __name__ == "__main__":
    print(AgentTools.search_web("北京天气"))
    print(AgentTools.get_current_time())
    print(AgentTools.calculate("3 + 5 * 2"))       # 正常计算
    print(AgentTools.calculate("10 / 0"))          # 除零错误
    print(AgentTools.calculate("__import__('os').system('ls')"))  # 非法字符过滤