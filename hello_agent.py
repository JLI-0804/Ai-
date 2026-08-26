# hello_agent.py

import os
import sys
sys.stdout.reconfigure(encoding="utf-8")
from dotenv import load_dotenv
from deepagents import create_deep_agent
from langchain_openai import ChatOpenAI
from langchain_core.tools import StructuredTool

load_dotenv()

model = ChatOpenAI(
    api_key=os.getenv("OPENAI_API_KEY"),
    model="MiniMax-M2.7-highspeed",
    base_url=os.getenv("OPENAI_BASE_URL"),
    temperature=0.1,
)

def get_weather(city: str) -> str:
    """查询指定城市的天气。
    Args:
        city: 需要查询天气的城市名称
    """
    # 这里替换真实天气API
    return f"{city} 今天晴天，气温 25°C，适合出行。"

weather_tool = StructuredTool.from_function(get_weather)

agent = create_deep_agent(
    model=model,
    tools=[weather_tool],
    system_prompt="你是一个天气查询助手，只能查询城市的天气。",
)

def main():
    output = agent.invoke({
        "messages": [{"role": "user", "content": "北京天气怎么样？"}]
    })
    final_content = output["messages"][-1].content
    print(final_content)

if __name__ == "__main__":
    main()
