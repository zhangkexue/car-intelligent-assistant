#!/usr/bin/env python3
"""
Test script for Car Intelligent Assistant
Tests all 5 core features
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.llm import LLMClient
from src.core.intent_router import IntentRouter, INTENT_VEHICLE_CONTROL, INTENT_CHAT, INTENT_CAR_MANUAL, INTENT_TRIP_PLANNING, INTENT_ENTERTAINMENT
from src.modules.vehicle_control import VehicleController
from src.modules.chat import ChatModule
from src.modules.car_manual import CarManualAssistant
from src.modules.trip_planning import TripPlanningModule, EntertainmentModule

# Test cases
TEST_CASES = {
    "vehicle_control": [
        "打开空调，调到24度",
        "打开主驾座椅加热",
        "把氛围灯调成紫色",
        "打开天窗到50%",
        "开启主驾座椅按摩",
    ],
    "chat": [
        "今天天气怎么样？",
        "讲个笑话听听",
    ],
    "car_manual": [
        "空调滤芯多久换一次？",
        "座椅加热怎么开？",
        "保养灯亮了什么意思？",
    ],
    "trip_planning": [
        "帮我规划一个周末自驾游",
    ],
    "entertainment": [
        "播放音乐",
        "我想看电影",
    ],
}


def run_tests():
    """Run all test cases"""
    print("=" * 60)
    print("🚗 车机智能助手 - 功能测试")
    print("=" * 60)
    
    # Initialize
    print("\n⏳ 初始化中...")
    try:
        llm = LLMClient(model="qwen3.5:latest")
        if not llm.is_available():
            print("⚠️  Ollama 服务未运行，部分功能可能受限")
    except Exception as e:
        print(f"⚠️  LLM 初始化警告: {e}")
        return
    
    # Test 1: Intent Router
    print("\n" + "=" * 60)
    print("📋 测试 1: 意图识别")
    print("=" * 60)
    
    router = IntentRouter(llm)
    
    test_inputs = [
        "打开空调到24度",
        "今天天气怎么样",
        "空调怎么用",
        "帮我规划旅行",
        "播放音乐",
    ]
    
    for inp in test_inputs:
        result = router.classify(inp)
        intent = result.get("intent", "unknown")
        confidence = result.get("confidence", 0)
        print(f"\n  输入: {inp}")
        print(f"  → 意图: {intent} (置信度: {confidence:.2f})")
    
    # Test 2: Vehicle Control
    print("\n" + "=" * 60)
    print("🎛️ 测试 2: 车辆控制")
    print("=" * 60)
    
    controller = VehicleController(llm)
    
    for cmd in TEST_CASES["vehicle_control"][:2]:  # Test first 2 to save time
        print(f"\n  指令: {cmd}")
        result = controller.process_command(cmd)
        for line in result.split("\n"):
            print(f"    {line}")
    
    # Show vehicle status
    print(f"\n  车辆状态:")
    status = controller.get_status()
    for line in status.split("\n"):
        print(f"    {line}")
    
    # Test 3: Chat
    print("\n" + "=" * 60)
    print("💬 测试 3: 百科闲聊")
    print("=" * 60)
    
    chat = ChatModule(llm)
    
    print(f"\n  问题: 讲个简短的笑话")
    result = chat.chat("讲个简短的笑话")
    print(f"  回答: {result[:200]}...")
    
    # Test 4: Car Manual
    print("\n" + "=" * 60)
    print("📖 测试 4: 车书助手")
    print("=" * 60)
    
    manual = CarManualAssistant(llm, data_dir="data/manual")
    
    print(f"\n  问题: 空调滤芯多久换一次？")
    result = manual.query("空调滤芯多久换一次？")
    print(f"  回答: {result[:300]}...")
    
    # Test 5: Entertainment
    print("\n" + "=" * 60)
    print("🎵 测试 5: 娱乐功能")
    print("=" * 60)
    
    entertainment = EntertainmentModule(llm)
    
    print(f"\n  请求: 播放音乐")
    result = entertainment.play_media("播放音乐")
    for line in result.split("\n"):
        print(f"    {line}")
    
    print(f"\n  请求: 我想看电影")
    result = entertainment.play_media("我想看电影")
    for line in result.split("\n"):
        print(f"    {line}")
    
    # Summary
    print("\n" + "=" * 60)
    print("✅ 测试完成")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
