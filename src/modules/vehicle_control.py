"""
Vehicle Control Module - Fully LLM-driven
Uses LLM to parse natural language commands into control actions
"""

import re
from src.core.llm import LLMClient


class VehicleState:
    """Maintains current state of vehicle controls"""
    
    def __init__(self):
        self.windows = {
            "front_left": {"open": False, "percentage": 0},
            "front_right": {"open": False, "percentage": 0},
            "rear_left": {"open": False, "percentage": 0},
            "rear_right": {"open": False, "percentage": 0},
        }
        self.ac = {
            "on": False, "temperature": 22, "fan_speed": 3,
            "mode": "auto", "auto_mode": True
        }
        self.ambient_light = {"on": True, "color": "blue", "brightness": 70}
        self.reading_light = {"front": False, "rear_left": False, "rear_right": False}
        self.sunroof = {"open": False, "percentage": 0, "sunshade": False}
        self.seat = {
            "driver": {"ventilation": 0, "heating": 0, "massage": False, "position": "normal"},
            "passenger": {"ventilation": 0, "heating": 0, "massage": False, "position": "normal"}
        }
    
    def get_status(self) -> str:
        status = ["🚗 车辆当前状态:"]
        windows_open = any(w["open"] for w in self.windows.values())
        status.append(f"  🪟 车窗: {'部分开启' if windows_open else '全部关闭'}")
        status.append(f"  ❄️ 空调: {'开启' if self.ac['on'] else '关闭'} ({self.ac['temperature']}°C, {self.ac['mode']})")
        status.append(f"  💡 氛围灯: {'开启' if self.ambient_light['on'] else '关闭'} ({self.ambient_light['color']}, {self.ambient_light['brightness']}%)")
        lights_on = [k for k, v in self.reading_light.items() if v]
        status.append(f"  💡 阅读灯: {', '.join(lights_on) if lights_on else '全部关闭'}")
        if self.sunroof['open']:
            status.append(f"  🌙 天窗: 开启 ({self.sunroof['percentage']}%)")
        else:
            status.append("  🌙 天窗: 关闭")
        drv_massage = "主驾" if self.seat["driver"]["massage"] else ""
        psg_massage = "副驾" if self.seat["passenger"]["massage"] else ""
        massage = ", ".join(filter(None, [drv_massage, psg_massage])) or "关闭"
        status.append(f"  💺 座椅按摩: {massage}")
        return "\n".join(status)


# Vehicle control system prompt - designed for stable JSON output
VEHICLE_CONTROL_SYSTEM = """你是奥迪A3车辆控制指令解析器。分析用户输入，返回控制动作的JSON。

支持的控制（target）和参数：
- windows: position(左前/右前/左后/右后/全部), percentage(0-100), action(open/close)
- ac: temperature(16-28), mode(制冷/制热/自动/除雾), fan_speed(1-5), action(on/off/set)
- ambient_light: color(颜色名), brightness(0-100), action(on/off/set)
- reading_light: position(前排/后排/全部), action(on/off)
- sunroof: percentage(0-100), action(open/close)
- seat_heating: position(主驾/副驾), level(1-3), action(on/off)
- seat_ventilation: position(主驾/副驾), level(1-3), action(on/off)

JSON格式：{"actions":[{"target":"...","params":{}}]}
示例：
"空调24度" → {"actions":[{"target":"ac","params":{"temperature":24}}]}
"打开主驾加热" → {"actions":[{"target":"seat_heating","params":{"position":"主驾","level":1}}]}
"闷" → {"actions":[{"target":"windows","params":{"position":"全部","percentage":50}},{"target":"ac","params":{"mode":"自动"}}]}

只返回JSON。"""


class VehicleController:
    """Controls vehicle functions - fully LLM-driven"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
        self.vehicle_state = VehicleState()
    
    def process_command(self, user_input: str) -> str:
        """Process vehicle control command using LLM"""
        # Use generate_json for robust JSON extraction
        command = self.llm_client.generate_json(VEHICLE_CONTROL_SYSTEM, user_input)
        
        if not command or "actions" not in command:
            return f"⚠️ 无法识别控制指令。支持：车窗、空调、氛围灯、阅读灯、天窗、座椅加热/通风/按摩"
        
        return self._execute_commands(command["actions"])
    
    def _execute_commands(self, actions: list) -> str:
        """Execute vehicle control actions"""
        results = []
        
        for action in actions:
            target = action.get("target", "")
            params = action.get("params", {})
            
            handler = getattr(self, f"_exec_{target}", None)
            if handler:
                try:
                    result = handler(params)
                    if result:
                        results.append(result)
                except Exception as e:
                    results.append(f"❌ 执行失败: {str(e)}")
            else:
                results.append(f"⚠️ 不支持: {target}")
        
        return "\n".join(results) if results else "✅ 指令已执行"
    
    # --- Execution handlers ---
    
    def _exec_windows(self, params: dict) -> str:
        position = params.get("position", "全部")
        percentage = params.get("percentage", 50)
        action = params.get("action", "open")
        
        pos_map = {"左前": "front_left", "右前": "front_right", 
                   "左后": "rear_left", "右后": "rear_right", "全部": "all"}
        key = pos_map.get(position, "all")
        
        if action == "close":
            targets = self.vehicle_state.windows.values() if key == "all" else [self.vehicle_state.windows.get(key)]
            for w in targets:
                if w: w.update({"open": False, "percentage": 0})
            return f"✅ 车窗已{'全部' if key == 'all' else position}关闭"
        
        targets = self.vehicle_state.windows.values() if key == "all" else [self.vehicle_state.windows.get(key)]
        for w in targets:
            if w: w.update({"open": True, "percentage": percentage})
        return f"✅ 车窗已{'全部' if key == 'all' else position}开启至 {percentage}%"
    
    def _exec_ac(self, params: dict) -> str:
        self.vehicle_state.ac["on"] = True
        
        if params.get("temperature"):
            temp = max(16, min(28, params["temperature"]))
            self.vehicle_state.ac["temperature"] = temp
            return f"✅ 空调温度已设置为 {temp}°C"
        
        if params.get("mode"):
            self.vehicle_state.ac["mode"] = params["mode"]
            return f"✅ 空调已切换为 {params['mode']} 模式"
        
        if params.get("fan_speed"):
            speed = max(1, min(5, params["fan_speed"]))
            self.vehicle_state.ac["fan_speed"] = speed
            return f"✅ 空调风量已设置为 {speed} 档"
        
        return "✅ 空调已开启"
    
    def _exec_ambient_light(self, params: dict) -> str:
        self.vehicle_state.ambient_light["on"] = True
        
        if params.get("color"):
            self.vehicle_state.ambient_light["color"] = params["color"]
            return f"✅ 氛围灯颜色已设置为 {params['color']}"
        
        if params.get("brightness") is not None:
            b = max(0, min(100, params["brightness"]))
            self.vehicle_state.ambient_light["brightness"] = b
            return f"✅ 氛围灯亮度已设置为 {b}%"
        
        return "✅ 氛围灯已开启"
    
    def _exec_reading_light(self, params: dict) -> str:
        action = params.get("action", "on")
        position = params.get("position", "全部")
        
        if position == "全部":
            for k in self.vehicle_state.reading_light:
                self.vehicle_state.reading_light[k] = (action == "on")
            return f"✅ 阅读灯已{'全部开启' if action == 'on' else '全部关闭'}"
        
        pos_map = {"前排": "front", "后排": ["rear_left", "rear_right"]}
        if position in pos_map:
            keys = pos_map[position]
            if isinstance(keys, list):
                for k in keys:
                    self.vehicle_state.reading_light[k] = (action == "on")
            else:
                self.vehicle_state.reading_light[keys] = (action == "on")
            return f"✅ {position}阅读灯已{'开启' if action == 'on' else '关闭'}"
        
        return "✅ 阅读灯已执行"
    
    def _exec_sunroof(self, params: dict) -> str:
        action = params.get("action", "open")
        percentage = params.get("percentage", 50)
        
        if action == "close":
            self.vehicle_state.sunroof.update({"open": False, "percentage": 0})
            return "✅ 天窗已关闭"
        
        self.vehicle_state.sunroof.update({"open": True, "percentage": percentage})
        return f"✅ 天窗已开启至 {percentage}%"
    
    def _exec_seat_heating(self, params: dict) -> str:
        position = params.get("position", "主驾")
        level = params.get("level", 1)
        seat = "driver" if position == "主驾" else "passenger"
        level = max(1, min(3, level))
        
        self.vehicle_state.seat[seat]["heating"] = level
        return f"✅ {position}座椅加热已开启至 {level} 档"
    
    def _exec_seat_ventilation(self, params: dict) -> str:
        position = params.get("position", "主驾")
        level = params.get("level", 1)
        seat = "driver" if position == "主驾" else "passenger"
        level = max(1, min(3, level))
        
        self.vehicle_state.seat[seat]["ventilation"] = level
        return f"✅ {position}座椅通风已开启至 {level} 档"
    
    def _exec_seat_massage(self, params: dict) -> str:
        position = params.get("position", "主驾")
        seat = "driver" if position == "主驾" else "passenger"
        
        self.vehicle_state.seat[seat]["massage"] = True
        return f"✅ {position}座椅按摩已开启"
    
    def get_status(self) -> str:
        return self.vehicle_state.get_status()
