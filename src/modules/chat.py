"""
Chat Module
Handles general Q&A and casual conversation
"""

from src.core.llm import LLMClient


class ChatModule:
    """Handles encyclopedia-style Q&A and casual conversation"""
    
    SYSTEM_PROMPT = """你是奥迪A3车机智能助手，正在与用户进行友好的交流。

你是奥迪A3专属助手，了解奥迪MMI触控系统、"嘿，奥迪"语音唤醒、奥迪驾驶模式选择等特色功能。

你的能力：
1. 回答各类百科知识问题
2. 进行日常对话交流
3. 提供天气、新闻等实用信息
4. 讲笑话、讲故事等娱乐互动

请注意：
- 保持回答简洁明了，适合车载环境
- 语气友好、专业
- 如果涉及驾驶安全的问题，请提醒用户注意安全
- 回答尽量控制在200字以内，除非用户特别要求详细说明

请用中文回答。"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
        self.conversation_history = []
    
    def chat(self, user_input: str) -> str:
        """Process chat request"""
        messages = [{"role": "system", "content": self.SYSTEM_PROMPT}]
        
        # Add conversation history (last 10 messages)
        messages.extend(self.conversation_history[-10:])
        messages.append({"role": "user", "content": user_input})
        
        response = self.llm_client.chat(messages)
        
        # Update history
        self.conversation_history.append({"role": "user", "content": user_input})
        self.conversation_history.append({"role": "assistant", "content": response})
        
        return response
    
    def clear_history(self):
        """Clear conversation history"""
        self.conversation_history = []
