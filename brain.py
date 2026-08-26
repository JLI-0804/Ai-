# 大脑
import os 
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage

load_dotenv()

api_key = os.getenv("OPENAI_API_KEY")
base_url = os.getenv("OPENAI_API_BASE")

class AgentBrain:
    """Agent 的大脑，负责思考和决策"""
    def __init__(self,model="MiniMax-M2.7-highspeed"):
        self.model = model
        #初始化
        self.llm = ChatOpenAI(
            model=self.model,
            api_key=api_key,
            base_url=base_url,
            temperature=0.4,
            max_tokens=512,
        )
    
    def think(self, prompt: str) -> str:
        """核心函数：接受提示，返回模型思考"""
        try:
            #封装用户消息并调用模型
            user_message = HumanMessage(content=prompt)
            response = self.llm.invoke([user_message])
            return response.content.strip()
        except Exception as e:
            return f"思考错误：{str(e)}"


if __name__ == "__main__":
    brain = AgentBrain()
    test_prompt = "你好，请简单介绍一下你自己。"
    print("测试提问：", test_prompt)
    print("大脑回复：", brain.think(test_prompt))