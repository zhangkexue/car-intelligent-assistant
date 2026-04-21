#!/usr/bin/env python3
"""
Car Intelligent Assistant v2.0
Fully LLM-driven architecture with CarBrain as central reasoning engine
"""

import sys
import os
import yaml
import time
from pathlib import Path
from copy import deepcopy
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.panel import Panel
from rich.markdown import Markdown
from rich.prompt import Prompt

from src.core.llm import LLMClient
from src.core.brain import CarBrain, VehicleExecutor
from src.modules.chat import ChatModule
from src.modules.car_manual import CarManualAssistant
from src.modules.trip_planning import EntertainmentModule


class CarAssistant:
    """Main assistant - fully LLM-driven via CarBrain"""
    
    def __init__(self, config_path: str = "config/settings.yaml", llm_overrides: Optional[dict] = None):
        self.config = self._load_config(config_path)
        
        ollama = deepcopy(self.config.get("ollama", {}))
        if llm_overrides:
            for key in ("model", "base_url", "temperature", "max_tokens"):
                if key in llm_overrides and llm_overrides[key] is not None:
                    ollama[key] = llm_overrides[key]

        self.llm = LLMClient(
            model=ollama.get("model", "qwen3.5:latest"),
            base_url=ollama.get("base_url", "http://localhost:11434"),
            temperature=ollama.get("temperature", 0.7),
            max_tokens=ollama.get("max_tokens", 2048)
        )
        
        # Core components
        self.brain = CarBrain(self.llm)
        self.vehicle = VehicleExecutor()
        self.chat = ChatModule(self.llm)
        
        manual_cfg = self.config.get("car_manual", {})
        self.car_manual = CarManualAssistant(
            self.llm, data_dir=manual_cfg.get("data_dir", "data/manual")
        )
        self.entertainment = EntertainmentModule(self.llm)
        
        self.console = Console()
    
    def _load_config(self, config_path: str) -> dict:
        full_path = Path(__file__).parent / config_path
        if full_path.exists():
            with open(full_path, 'r', encoding='utf-8') as f:
                return yaml.safe_load(f) or {}
        return {}
    
    def process(self, user_input: str) -> str:
        """Process input through CarBrain and execute"""
        reply, _ = self.process_with_debug(user_input)
        return reply

    def process_with_debug(self, user_input: str) -> tuple[str, dict]:
        """Process input and return response with timing metadata."""
        started_at = time.perf_counter()
        debug = {
            "phase_ms": {},
            "intent": None,
            "route": None,
            "special_command": None,
        }

        # Handle special commands
        special_started = time.perf_counter()
        cmd = user_input.strip().lower()
        if cmd in ['退出', 'exit', 'quit', 'q']:
            debug["special_command"] = "exit"
            debug["phase_ms"]["special_command"] = round((time.perf_counter() - special_started) * 1000, 1)
            debug["phase_ms"]["total"] = round((time.perf_counter() - started_at) * 1000, 1)
            return "__EXIT__", debug
        if cmd in ['状态', 'status']:
            debug["special_command"] = "status"
            result = self.vehicle.get_status()
            debug["phase_ms"]["special_command"] = round((time.perf_counter() - special_started) * 1000, 1)
            debug["phase_ms"]["total"] = round((time.perf_counter() - started_at) * 1000, 1)
            return result, debug
        if cmd in ['帮助', 'help', 'h']:
            debug["special_command"] = "help"
            result = self._show_help()
            debug["phase_ms"]["special_command"] = round((time.perf_counter() - special_started) * 1000, 1)
            debug["phase_ms"]["total"] = round((time.perf_counter() - started_at) * 1000, 1)
            return result, debug
        debug["phase_ms"]["special_command"] = round((time.perf_counter() - special_started) * 1000, 1)
        
        # Brain reasoning
        think_started = time.perf_counter()
        result = self.brain.think(user_input)
        debug["phase_ms"]["brain_think"] = round((time.perf_counter() - think_started) * 1000, 1)
        intent = result.get("intent", "chat")
        data = result.get("data", {})
        debug["intent"] = intent
        
        # Route & execute
        route_started = time.perf_counter()
        if intent == "vehicle_control":
            commands = data.get("commands", [])
            debug["route"] = "vehicle_control"
            response = self.vehicle.execute(commands)
        
        elif intent == "chat":
            debug["route"] = "chat"
            response = self.chat.chat(user_input)
        
        elif intent == "car_manual":
            query = data.get("query", user_input)
            debug["route"] = "car_manual"
            response = self.car_manual.query(query)
        
        elif intent == "trip_planning":
            request = data.get("request", user_input)
            debug["route"] = "trip_planning"
            response = self._plan_trip(request)
        
        elif intent == "entertainment":
            media_type = data.get("type", "")
            preference = data.get("preference", user_input)
            debug["route"] = "entertainment"
            response = self._play_entertainment(media_type, preference)
        
        else:
            debug["route"] = "fallback_chat"
            response = self.chat.chat(user_input)

        debug["phase_ms"]["route_execute"] = round((time.perf_counter() - route_started) * 1000, 1)
        debug["phase_ms"]["total"] = round((time.perf_counter() - started_at) * 1000, 1)
        return response, debug
    
    def process_stream(self, user_input: str):
        """Process input, yield streaming tokens for LLM-generated replies.
        Yields (event_type, data) tuples:
          ('meta', {intent, route, ...}) - routing metadata
          ('token', str) - each streaming token
          ('done', {debug_timing}) - completion with timing
        """
        started_at = time.perf_counter()
        debug = {"phase_ms": {}, "intent": None, "route": None}

        # Special commands - return immediately
        cmd = user_input.strip().lower()
        if cmd in ['状态', 'status']:
            yield ("done", {"reply": self.vehicle.get_status(), "debug": {"special_command": "status"}})
            return
        if cmd in ['帮助', 'help', 'h']:
            yield ("done", {"reply": self._show_help(), "debug": {"special_command": "help"}})
            return

        # Brain reasoning (non-streaming)
        think_started = time.perf_counter()
        result = self.brain.think(user_input)
        debug["phase_ms"]["brain_think"] = round((time.perf_counter() - think_started) * 1000, 1)
        intent = result.get("intent", "chat")
        data = result.get("data", {})
        debug["intent"] = intent

        # Determine route
        if intent == "vehicle_control":
            route = "vehicle_control"
            reply = self.vehicle.execute(data.get("commands", []))
            yield ("meta", {"intent": intent, "route": route})
            yield ("done", {"reply": reply, "debug": debug})
            return

        elif intent == "entertainment":
            route = "entertainment"
            reply = self._play_entertainment(data.get("type", ""), data.get("preference", user_input))
            yield ("meta", {"intent": intent, "route": route})
            yield ("done", {"reply": reply, "debug": debug})
            return

        # Routes that need LLM generation - stream them
        route_started = time.perf_counter()
        if intent == "chat":
            route = "chat"
            system = """你是奥迪A3车机智能助手，正在与用户友好交流。
- 回答简洁（200字以内）
- 涉及驾驶安全时提醒注意安全
- 可以讲笑话、讲故事、聊天气
- 你是奥迪A3专属助手，了解奥迪MMI系统、"嘿，奥迪"语音控制等功能"""
            messages = [{"role": "system", "content": system}]
            messages.extend(self.brain.conversation_history[-8:])
            messages.append({"role": "user", "content": user_input})

        elif intent == "car_manual":
            route = "car_manual"
            query = data.get("query", user_input)
            relevant_docs = self.car_manual.database.search(query, top_k=3)
            if not relevant_docs:
                reply = "抱歉，在奥迪A3使用手册中未找到相关信息。您可以描述更详细的情况，或联系奥迪客服 4008-171-666。"
                yield ("meta", {"intent": intent, "route": route})
                yield ("done", {"reply": reply, "debug": debug})
                return
            context = "\n\n---\n\n".join([
                f"【来源：{doc['filename']}】\n{doc['content']}"
                for doc in relevant_docs
            ])
            system = self.car_manual.SYSTEM_PROMPT
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": f"""请根据以下奥迪A3使用手册内容回答问题：

【手册内容】
{context}

【用户问题】
{query}

请根据手册内容回答："""}
            ]

        elif intent == "trip_planning":
            route = "trip_planning"
            request = data.get("request", user_input)
            system = """你是专业的行程规划助手。请根据需求规划行程，包含：
📍 行程概览
🗺️ 每日行程
🍽️ 餐饮推荐
💡 实用贴士
控制在300字以内。"""
            messages = [
                {"role": "system", "content": system},
                {"role": "user", "content": f"请规划行程：{request}"}
            ]

        else:
            route = "fallback_chat"
            system = """你是奥迪A3车机智能助手，正在与用户友好交流。
- 回答简洁（200字以内）
- 涉及驾驶安全时提醒注意安全"""
            messages = [{"role": "system", "content": system}]
            messages.extend(self.brain.conversation_history[-8:])
            messages.append({"role": "user", "content": user_input})

        debug["route"] = route
        yield ("meta", {"intent": intent, "route": route})

        # Stream LLM tokens
        full_reply = []
        for token in self.llm.chat_stream(messages, temperature=0.3):
            full_reply.append(token)
            yield ("token", token)

        reply = "".join(full_reply)
        self.brain.conversation_history.append({"role": "user", "content": user_input})
        self.brain.conversation_history.append({"role": "assistant", "content": reply})

        debug["phase_ms"]["route_execute"] = round((time.perf_counter() - route_started) * 1000, 1)
        debug["phase_ms"]["total"] = round((time.perf_counter() - started_at) * 1000, 1)
        yield ("done", {"reply": reply, "debug": debug})
    
    def _play_entertainment(self, media_type: str, preference: str) -> str:
        return self.entertainment.play_media(preference)
    
    def _show_help(self) -> str:
        return """🚗 **奥迪A3智能助手 - 功能说明**

**1. 车辆控制** 🎛️
   - "打开空调24度" / "氛围灯调成紫色" / "主驾座椅加热"
   - "闷" → 自动开车窗+通风 / "太热" → 自动开制冷

**2. 百科闲聊** 💬
   - "今天天气怎么样？" / "讲个笑话" / "什么是混动？"

**3. 车书助手** 📖
   - "空调怎么用？" / "保养灯亮了什么意思？" / "嘿奥迪怎么用？"

**4. 行程规划** 🗺️
   - "帮我规划周末自驾游"

**5. 娱乐功能** 🎵
   - "播放音乐" / "我想看电影" / "来点相声"

**快捷命令：** `状态` | `帮助` | `退出`"""
    
    def run(self):
        """Interactive mode with streaming"""
        if not self.llm.is_available():
            self.console.print(Panel(
                "[bold red]⚠️ 无法连接 Ollama 服务[/bold red]\n"
                "请运行: [cyan]ollama serve[/cyan]",
                title="连接失败", border_style="yellow"
            ))
            return
        
        self.console.print(Panel(
            """🚗 **奥迪A3智能助手**

🎛️ 车辆控制 | 💬 百科闲聊 | 📖 车书助手
🗺️ 行程规划 | 🎵 娱乐功能

输入 `帮助` 查看说明 | `状态` 查看车况 | `退出` 结束""",
            title="欢迎使用", border_style="blue"
        ))
        
        while True:
            try:
                user_input = Prompt.ask("\n[bold green]您[/bold green]").strip()
                if not user_input:
                    continue
                
                result = self.process(user_input)
                if result == "__EXIT__":
                    self.console.print(Panel("👋 感谢使用，一路平安！", 
                                           title="再见", border_style="green"))
                    break
                
                self.console.print()
                self.console.print(Panel(Markdown(result), border_style="cyan"))
                
            except KeyboardInterrupt:
                self.console.print("\n\n👋 感谢使用，一路平安！")
                break
            except Exception as e:
                self.console.print(f"\n[bold red]❌ 错误: {str(e)}[/bold red]")


def main():
    CarAssistant().run()

if __name__ == "__main__":
    main()
