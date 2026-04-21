"""
Unified LLM Brain - Central reasoning engine for all car assistant capabilities
"""

import json
import re
from typing import Optional
from src.core.llm import LLMClient


# Master system prompt for the car assistant brain
BRAIN_SYSTEM_PROMPT = """你是奥迪A3车机智能助手。分析用户输入，返回JSON。

能力：vehicle_control | chat | car_manual | trip_planning | entertainment

data格式：
- vehicle_control: {"commands":[{"target":"目标","params":{}}]} 目标：windows/ac/ambient_light/reading_light/sunroof/seat_heating/seat_ventilation
- car_manual: {"query":"问题"}
- trip_planning: {"request":"需求"}
- entertainment: {"type":"music/video","preference":"偏好"}
- chat: {}

规则："闷"→开车窗+空调;"热"→制冷;"冷"→制热;"怎么用"→car_manual;
"旅行/规划"→trip_planning;"音乐/视频"→entertainment;其余→chat

只返回JSON。"""


class CarBrain:
    """Central reasoning engine - fully LLM-driven"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm = llm_client
        self.conversation_history = []
    
    def think(self, user_input: str) -> dict:
        """Analyze user input and return structured intent"""
        # Add recent history for context
        messages = [{"role": "system", "content": BRAIN_SYSTEM_PROMPT}]
        if self.conversation_history:
            messages.extend(self.conversation_history[-6:])
        messages.append({"role": "user", "content": f"用户：{user_input}"})
        
        result = self.llm.generate_json(BRAIN_SYSTEM_PROMPT, user_input, temperature=0.1)
        
        # Store in history
        self.conversation_history.append({"role": "user", "content": user_input})
        
        return result
    
    def respond(self, intent_result: dict, context: dict = None) -> str:
        """Generate response based on brain's analysis"""
        intent = intent_result.get("intent", "chat")
        data = intent_result.get("data", {})
        
        if intent == "chat":
            return self._chat_response(data)
        elif intent == "car_manual":
            return self._manual_response(data)
        elif intent == "trip_planning":
            return self._trip_response(data)
        elif intent == "entertainment":
            return self._entertainment_response(data)
        else:
            return "🤔 抱歉，我不太理解。请换个说法试试。"
    
    def _chat_response(self, data: dict) -> str:
        """Generate chat response"""
        system = """你是奥迪A3车机智能助手，正在与用户友好交流。
- 回答简洁（200字以内）
- 涉及驾驶安全时提醒注意安全
- 可以讲笑话、讲故事、聊天气
- 你是奥迪A3专属助手，了解奥迪MMI系统、"嘿，奥迪"语音控制等功能"""
        
        messages = [{"role": "system", "content": system}]
        messages.extend(self.conversation_history[-8:])
        
        response = self.llm.chat(messages)
        self.conversation_history.append({"role": "assistant", "content": response})
        return response
    
    def _manual_response(self, data: dict) -> str:
        """Query car manual and respond"""
        query = data.get("query", "")
        # This will be handled by the CarManualAssistant
        return f"📖 正在为您查询车辆手册：{query}"
    
    def _trip_response(self, data: dict) -> str:
        """Generate trip planning response"""
        request = data.get("request", "")
        
        system = """你是专业的行程规划助手。
请根据用户需求规划行程，包含：
📍 行程概览
🗺️ 每日行程
🍽️ 餐饮推荐
💡 实用贴士

回答控制在300字以内。"""
        
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": f"请规划行程：{request}"}
        ]
        
        response = self.llm.chat(messages)
        self.conversation_history.append({"role": "assistant", "content": response})
        return response
    
    def _entertainment_response(self, data: dict) -> str:
        """Generate entertainment response"""
        media_type = data.get("type", "")
        preference = data.get("preference", "")
        
        if media_type == "music":
            return f"🎵 正在为您查找音乐：{preference}"
        elif media_type == "video":
            return f"🎬 正在为您查找视频：{preference}"
        return f"🎵 请告诉我您想听什么音乐或看什么视频？"
    
    def clear_history(self):
        self.conversation_history = []


# --- Specialized executors ---

class VehicleExecutor:
    """Executes vehicle control commands from the brain"""
    
    def __init__(self):
        self.state = {
            "windows": {f"{pos}_{side}": {"open": False, "pct": 0} 
                       for pos in ["front", "rear"] for side in ["left", "right"]},
            "ac": {"on": False, "temp": 22, "mode": "auto", "fan": 3},
            "ambient_light": {"on": True, "color": "blue", "brightness": 70},
            "reading_light": {"front": False, "rear_left": False, "rear_right": False},
            "sunroof": {"open": False, "pct": 0},
            "seat": {
                "driver": {"heat": 0, "vent": 0, "massage": False},
                "passenger": {"heat": 0, "vent": 0, "massage": False}
            }
        }
    
    def execute(self, commands: list) -> str:
        results = []
        for cmd in commands:
            target = cmd.get("target", "")
            params = cmd.get("params", {})
            result = self._handle(target, params)
            if result:
                results.append(result)
        return "\n".join(results) if results else "✅ 指令已执行"
    
    def _handle(self, target: str, params: dict) -> str:
        handlers = {
            "windows": self._windows,
            "ac": self._ac,
            "ambient_light": self._ambient_light,
            "reading_light": self._reading_light,
            "sunroof": self._sunroof,
            "seat_heating": self._seat_heating,
            "seat_ventilation": self._seat_ventilation,
            "seat_massage": self._seat_massage,
        }
        handler = handlers.get(target)
        return handler(params) if handler else f"⚠️ 不支持: {target}"
    
    def _windows(self, p: dict) -> str:
        pos = p.get("position", "全部")
        pct = p.get("percentage", 50)
        action = p.get("action", "open")
        
        if action == "close" or pos == "关闭":
            for w in self.state["windows"].values():
                w.update({"open": False, "pct": 0})
            return f"✅ 车窗已关闭"
        
        for w in self.state["windows"].values():
            w.update({"open": True, "pct": pct})
        return f"✅ 车窗已开启至 {pct}%"
    
    def _ac(self, p: dict) -> str:
        self.state["ac"]["on"] = True
        if "temperature" in p:
            t = max(16, min(28, p["temperature"]))
            self.state["ac"]["temp"] = t
            return f"✅ 空调温度已设置为 {t}°C"
        if "mode" in p:
            self.state["ac"]["mode"] = p["mode"]
            return f"✅ 空调已切换为 {p['mode']} 模式"
        if "fan_speed" in p:
            f = max(1, min(5, p["fan_speed"]))
            self.state["ac"]["fan"] = f
            return f"✅ 空调风量已设置为 {f} 档"
        return "✅ 空调已开启"
    
    def _ambient_light(self, p: dict) -> str:
        self.state["ambient_light"]["on"] = True
        if "color" in p:
            self.state["ambient_light"]["color"] = p["color"]
            return f"✅ 氛围灯颜色已设置为 {p['color']}"
        if "brightness" in p:
            b = max(0, min(100, p["brightness"]))
            self.state["ambient_light"]["brightness"] = b
            return f"✅ 氛围灯亮度已设置为 {b}%"
        return "✅ 氛围灯已开启"
    
    def _reading_light(self, p: dict) -> str:
        action = p.get("action", "on") == "on"
        pos = p.get("position", "全部")
        if pos == "全部":
            for k in self.state["reading_light"]:
                self.state["reading_light"][k] = action
            return f"✅ 阅读灯已{'全部开启' if action else '全部关闭'}"
        if pos == "前排":
            self.state["reading_light"]["front"] = action
            return f"✅ 前排阅读灯已{'开启' if action else '关闭'}"
        if pos == "后排":
            self.state["reading_light"]["rear_left"] = action
            self.state["reading_light"]["rear_right"] = action
            return f"✅ 后排阅读灯已{'开启' if action else '关闭'}"
        return "✅ 阅读灯已执行"
    
    def _sunroof(self, p: dict) -> str:
        action = p.get("action", "open")
        pct = p.get("percentage", 50)
        if action == "close":
            self.state["sunroof"].update({"open": False, "pct": 0})
            return "✅ 天窗已关闭"
        self.state["sunroof"].update({"open": True, "pct": pct})
        return f"✅ 天窗已开启至 {pct}%"
    
    def _seat_heating(self, p: dict) -> str:
        pos = "driver" if p.get("position") == "主驾" else "passenger"
        level = max(1, min(3, p.get("level", 1)))
        self.state["seat"][pos]["heat"] = level
        name = "主驾" if pos == "driver" else "副驾"
        return f"✅ {name}座椅加热已开启至 {level} 档"
    
    def _seat_ventilation(self, p: dict) -> str:
        pos = "driver" if p.get("position") == "主驾" else "passenger"
        level = max(1, min(3, p.get("level", 1)))
        self.state["seat"][pos]["vent"] = level
        name = "主驾" if pos == "driver" else "副驾"
        return f"✅ {name}座椅通风已开启至 {level} 档"
    
    def _seat_massage(self, p: dict) -> str:
        pos = "driver" if p.get("position") == "主驾" else "passenger"
        self.state["seat"][pos]["massage"] = True
        name = "主驾" if pos == "driver" else "副驾"
        return f"✅ {name}座椅按摩已开启"
    
    def get_status(self) -> str:
        s = self.state
        lines = ["🚗 车辆当前状态:"]
        wo = any(w["open"] for w in s["windows"].values())
        lines.append(f"  🪟 车窗: {'部分开启' if wo else '全部关闭'}")
        lines.append(f"  ❄️ 空调: {'开启' if s['ac']['on'] else '关闭'} ({s['ac']['temp']}°C, {s['ac']['mode']})")
        lines.append(f"  💡 氛围灯: {'开启' if s['ambient_light']['on'] else '关闭'} ({s['ambient_light']['color']}, {s['ambient_light']['brightness']}%)")
        rl = [k for k, v in s["reading_light"].items() if v]
        lines.append(f"  💡 阅读灯: {', '.join(rl) if rl else '全部关闭'}")
        if s["sunroof"]["open"]:
            lines.append(f"  🌙 天窗: 开启 ({s['sunroof']['pct']}%)")
        else:
            lines.append("  🌙 天窗: 关闭")
        dm = "主驾" if s["seat"]["driver"]["massage"] else ""
        pm = "副驾" if s["seat"]["passenger"]["massage"] else ""
        m = ", ".join(filter(None, [dm, pm])) or "关闭"
        lines.append(f"  💺 座椅按摩: {m}")
        return "\n".join(lines)
