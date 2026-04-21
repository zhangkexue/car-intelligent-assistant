"""
Intent Router Module
Classifies user intent and routes to appropriate module
"""

import json
import re
from typing import Optional
from src.core.llm import LLMClient


# Intent types
INTENT_VEHICLE_CONTROL = "vehicle_control"
INTENT_CHAT = "chat"
INTENT_CAR_MANUAL = "car_manual"
INTENT_TRIP_PLANNING = "trip_planning"
INTENT_ENTERTAINMENT = "entertainment"
INTENT_UNKNOWN = "unknown"


class IntentRouter:
    """Routes user input to appropriate module based on intent classification"""
    
    SYSTEM_PROMPT = """你是奥迪A3车机智能助手的意图识别模块。请分析用户的输入，判断其意图属于以下哪个类别：

1. vehicle_control - 车辆控制相关（如控制车窗、空调、氛围灯、座椅、天窗等）
2. chat - 闲聊、问答、聊天
3. car_manual - 奥迪A3车辆使用手册查询（如车辆功能使用、故障排查、保养提示、MMI操作等）
4. trip_planning - 行程规划（如旅行路线、出行规划、景点推荐等）
5. entertainment - 娱乐功能（如播放音乐、视频等）

请只返回JSON格式，包含：
- "intent": 意图类别
- "confidence": 置信度(0-1)
- "keywords": 提取的关键词列表

示例：
用户输入："把空调调到24度"
返回：{"intent": "vehicle_control", "confidence": 0.95, "keywords": ["空调", "24度"]}

用户输入："今天天气怎么样"
返回：{"intent": "chat", "confidence": 0.9, "keywords": ["天气"]}
"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
    
    def classify(self, user_input: str) -> dict:
        """Classify user input intent"""
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"用户输入：{user_input}"}
        ]
        
        try:
            response = self.llm_client.chat(messages, temperature=0.1)
            # Extract JSON from response
            json_match = re.search(r'\{[^}]+\}', response)
            if json_match:
                result = json.loads(json_match.group())
                return result
        except Exception:
            pass
        
        # Fallback: use keyword-based classification
        return self._keyword_classify(user_input)
    
    def _keyword_classify(self, user_input: str) -> dict:
        """Fallback keyword-based classification"""
        user_input = user_input.lower()
        
        # Car manual keywords (check FIRST - higher priority for "怎么用/如何使用" patterns)
        manual_keywords = ["怎么用", "如何使用", "说明书", "手册", "故障", "保养", 
                         "指示灯", "警告", "什么意思", "含义", "排查", "修理", "维修"]
        if any(kw in user_input for kw in manual_keywords):
            return {"intent": INTENT_CAR_MANUAL, "confidence": 0.8, "keywords": []}
        
        # Vehicle control keywords
        vehicle_keywords = {
            "window": ["车窗", "窗户", "玻璃", "开窗", "关窗"],
            "ac": ["空调", "制冷", "制热", "温度", "冷风", "热风", "除雾"],
            "ambient_light": ["氛围灯", "灯光", "颜色", "亮度"],
            "reading_light": ["阅读灯"],
            "sunroof": ["天窗"],
            "seat": ["座椅", "按摩", "通风", "加热", "调座椅"]
        }
        
        for control, keywords in vehicle_keywords.items():
            if any(kw in user_input for kw in keywords):
                return {"intent": INTENT_VEHICLE_CONTROL, "confidence": 0.7, "keywords": [control]}
        
        # Trip planning keywords
        trip_keywords = ["路线", "旅行", "旅游", "规划", "去哪", "景点", 
                        "推荐", "出行", "自驾", "导航", "攻略"]
        if any(kw in user_input for kw in trip_keywords):
            return {"intent": INTENT_TRIP_PLANNING, "confidence": 0.7, "keywords": []}
        
        # Entertainment keywords
        entertainment_keywords = ["音乐", "歌曲", "播放", "视频", "电影", "听歌", "听"]
        if any(kw in user_input for kw in entertainment_keywords):
            return {"intent": INTENT_ENTERTAINMENT, "confidence": 0.7, "keywords": []}
        
        # Default to chat
        return {"intent": INTENT_CHAT, "confidence": 0.5, "keywords": []}
