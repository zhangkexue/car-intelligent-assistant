"""
Trip Planning Module
Handles travel and trip planning
"""

import json
import re
from src.core.llm import LLMClient


class TripPlanningModule:
    """Handles trip planning and travel recommendations"""
    
    SYSTEM_PROMPT = """你是一个专业的行程规划助手，专门为用户规划旅行和出行路线。

你的能力：
1. 根据目的地和偏好规划行程
2. 推荐景点、餐厅、住宿地点
3. 提供路线建议和预计时间
4. 考虑天气、交通等实际因素

规划时请考虑：
- 行程合理性，避免过度紧凑
- 景点开放时间和最佳游览时间
- 餐饮推荐要结合当地特色
- 提供备选方案

请以结构化格式输出规划结果，包含：
📍 行程概览
🗺️ 每日详细行程
🍽️ 餐饮推荐
🏨 住宿建议（如需要）
💡 实用贴士

请用中文回答。"""
    
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
    
    def plan_trip(self, user_input: str) -> str:
        """Plan a trip based on user requirements"""
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"请为我规划行程：{user_input}"}
        ]
        
        response = self.llm_client.chat(messages, temperature=0.7)
        return response


class EntertainmentModule:
    """Handles entertainment functions (music, video)"""
    
    # Simulated media library
    MEDIA_LIBRARY = {
        "music": {
            "流行": ["晴天 - 周杰伦", "告白气球 - 周杰伦", "起风了 - 买辣椒也用券", "孤勇者 - 陈奕迅"],
            "摇滚": ["海阔天空 - Beyond", "光辉岁月 - Beyond", "无地自容 - 黑豹乐队"],
            "古典": ["月光奏鸣曲 - 贝多芬", "四季 - 维瓦尔第", "卡农 - 帕赫贝尔"],
            "轻音乐": ["天空之城 - 久石让", "夏日漱石 - 橙子海", "River Flows in You - Yiruma"],
            "中文经典": ["月亮代表我的心 - 邓丽君", "后来 - 刘若英", "十年 - 陈奕迅"],
            "英文": ["Shape of You - Ed Sheeran", "Perfect - Ed Sheeran", "Bohemian Rhapsody - Queen"]
        },
        "video": {
            "电影": ["流浪地球", "星际穿越", "肖申克的救赎", "阿甘正传"],
            "纪录片": ["蓝色星球", "地球脉动", "舌尖上的中国", "航拍中国"],
            "相声": ["郭德纲精选", "岳云鹏精选", "德云社跨年专场"],
            "脱口秀": ["脱口秀大会精选", "吐槽大会精选"]
        }
    }
    
    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client
        self.current_media = None
    
    def play_media(self, user_input: str) -> str:
        """Find and play media content"""
        # Try to extract media type and name
        user_input_lower = user_input.lower()
        
        # Determine media type
        if any(kw in user_input_lower for kw in ["音乐", "歌", "歌曲", "听"]):
            return self._search_music(user_input)
        elif any(kw in user_input_lower for kw in ["视频", "电影", "播放"]):
            return self._search_video(user_input)
        else:
            # Use LLM to determine intent
            return self._smart_search(user_input)
    
    def _search_music(self, query: str) -> str:
        """Search for music"""
        query_lower = query.lower()
        
        # Check for genre
        for genre in self.MEDIA_LIBRARY["music"]:
            if genre in query_lower:
                songs = self.MEDIA_LIBRARY["music"][genre]
                return f"🎵 {genre}音乐推荐：\n" + "\n".join(f"  🎶 {song}" for song in songs)
        
        # Search by artist or song name
        results = []
        for genre, songs in self.MEDIA_LIBRARY["music"].items():
            for song in songs:
                if any(word in song.lower() for word in query_lower.split() if len(word) > 1):
                    results.append((genre, song))
        
        if results:
            result_str = "🎵 为您找到以下歌曲：\n" + "\n".join(f"  🎶 {song} ({genre})" for genre, song in results)
            self.current_media = results[0][1]
            return result_str + f"\n\n▶️ 正在播放：{self.current_media}"
        
        # Default recommendation
        return f"""🎵 音乐推荐：

为您精选以下歌曲：
  🎶 晴天 - 周杰伦 (流行)
  🎶 海阔天空 - Beyond (摇滚)
  🎶 天空之城 - 久石让 (轻音乐)

💡 您可以告诉我想听的歌手或歌曲名称，我会为您精准推荐"""
    
    def _search_video(self, query: str) -> str:
        """Search for video content"""
        query_lower = query.lower()
        
        # Check for genre
        for genre in self.MEDIA_LIBRARY["video"]:
            if genre in query_lower:
                videos = self.MEDIA_LIBRARY["video"][genre]
                return f"🎬 {genre}推荐：\n" + "\n".join(f"  📺 {video}" for video in videos)
        
        # Search by title
        results = []
        for genre, videos in self.MEDIA_LIBRARY["video"].items():
            for video in videos:
                if any(word in video.lower() for word in query_lower.split() if len(word) > 1):
                    results.append((genre, video))
        
        if results:
            result_str = "🎬 为您找到以下内容：\n" + "\n".join(f"  📺 {video} ({genre})" for genre, video in results)
            self.current_media = results[0][1]
            return result_str + f"\n\n▶️ 正在播放：{self.current_media}"
        
        # Default recommendation
        return f"""🎬 视频推荐：

为您精选以下内容：
  📺 流浪地球 (电影)
  📺 蓝色星球 (纪录片)
  📺 郭德纲精选 (相声)

💡 您可以告诉我想看的类型，我会为您推荐"""
    
    def _smart_search(self, query: str) -> str:
        """Use LLM to understand and search media"""
        prompt = f"""请分析用户想要播放的媒体内容，返回JSON格式：
- "type": "music" 或 "video"
- "genre": 类型（如流行、摇滚、电影、纪录片等）
- "keywords": 关键词列表

用户输入：{query}

请只返回JSON。"""
        
        try:
            response = self.llm_client.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.1
            )
            json_match = re.search(r'\{[^}]+\}', response)
            if json_match:
                intent = json.loads(json_match.group())
                if intent.get("type") == "music":
                    return self._search_music(query)
                elif intent.get("type") == "video":
                    return self._search_video(query)
        except Exception:
            pass
        
        return "🎵 请告诉我您想听音乐还是看视频？例如：\n- 播放音乐\n- 我想看电影\n- 来点相声"
    
    def get_current_media(self) -> str:
        """Get currently playing media"""
        if self.current_media:
            return f"▶️ 当前播放：{self.current_media}"
        return "⏸️ 暂无正在播放的媒体"
    
    def stop(self) -> str:
        """Stop media playback"""
        self.current_media = None
        return "⏹️ 已停止播放"
