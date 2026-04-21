#!/usr/bin/env python3
"""Quick test for vehicle control module"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.llm import LLMClient
from src.modules.vehicle_control import VehicleController
from src.core.intent_router import IntentRouter

llm = LLMClient(model="qwen3.5:latest")

print("=== 测试意图识别 ===")
router = IntentRouter(llm)
for test in ["打开空调到24度", "今天天气怎么样", "帮我规划旅行", "播放音乐", "空调怎么用"]:
    result = router.classify(test)
    print(f"  '{test}' → {result['intent']} ({result['confidence']:.2f})")

print("\n=== 测试车辆控制 ===")
controller = VehicleController(llm)
for cmd in ["打开空调调到24度", "打开主驾座椅加热", "氛围灯调成紫色"]:
    print(f"\n指令: {cmd}")
    result = controller.process_command(cmd)
    print(f"结果: {result}")

print(f"\n车辆状态:\n{controller.get_status()}")
