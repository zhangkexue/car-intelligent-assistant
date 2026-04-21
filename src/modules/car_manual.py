"""
Car Manual Assistant Module
RAG-based vehicle manual Q&A system
"""

import os
import json
from typing import Optional
from pathlib import Path
from src.core.llm import LLMClient


class CarManualDatabase:
    """Simple vector database for car manual documents"""
    
    def __init__(self, data_dir: str, llm_client: LLMClient):
        self.data_dir = data_dir
        self.llm_client = llm_client
        self.documents = []
        self._load_documents()
    
    def _load_documents(self):
        """Load car manual documents"""
        os.makedirs(self.data_dir, exist_ok=True)
        
        # Load all markdown/txt files from data directory
        for file_path in Path(self.data_dir).glob("*"):
            if file_path.suffix in ['.md', '.txt']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    content = f.read()
                    # Split into chunks
                    chunks = self._split_document(content, file_path.name)
                    self.documents.extend(chunks)
        
        # If no documents found, create default
        if not self.documents:
            self._create_default_documents()
    
    def _split_document(self, content: str, filename: str, chunk_size: int = 500) -> list[dict]:
        """Split document into chunks"""
        chunks = []
        lines = content.split('\n')
        current_chunk = []
        current_size = 0
        
        for i, line in enumerate(lines):
            current_chunk.append(line)
            current_size += len(line)
            
            if current_size >= chunk_size or i == len(lines) - 1:
                chunk_text = '\n'.join(current_chunk)
                chunks.append({
                    "id": f"{filename}_{len(chunks)}",
                    "filename": filename,
                    "content": chunk_text,
                    "line_start": i - len(current_chunk),
                    "line_end": i
                })
                current_chunk = []
                current_size = 0
        
        return chunks
    
    def _create_default_documents(self):
        """Create default car manual documents"""
        default_manual = """# 奥迪A3 车辆使用手册

## 基础操作

### 启动车辆
1. 携带便捷式智能钥匙进入车辆
2. 踩下制动踏板
3. 按下 START/STOP 启动按钮
4. 仪表盘亮起表示车辆已启动

### 换挡操作
- P档：停车档，停车时使用
- R档：倒车档，倒车时使用
- N档：空档，临时停车时使用
- D/S档：前进档，D=正常行驶，S=运动模式

### 语音控制
- 说出"嘿，奥迪"激活语音助手
- 或按下方向盘上的语音按钮

## 车窗控制

### 电动车窗
- 驾驶员侧车门上有所有车窗的升降开关
- 轻按：车窗点动下降
- 重按：车窗自动下降到底
- 轻拉：车窗点动上升
- 重拉：车窗自动上升到顶

### 注意事项
- 行车时请勿将手或物体伸出窗外
- 关闭车窗前请确保所有乘客安全

## 空调系统

### 自动空调（Climatronic）
- 按下AUTO按钮，系统自动调节温度和风量
- 温度范围：16°C - 28°C
- 风量：1-5档

### 制冷模式
- 按下AC按钮开启制冷
- 建议夏季设置温度22-24°C

### 制热模式
- 发动机水温上升后自动提供暖风
- 建议冬季设置温度24-26°C

### 除雾模式
- 前风挡起雾时，按下前除雾按钮
- 后风挡起雾时，按下后除雾按钮

### 空气质量功能
- 显示车内和大气中的PM2.5负荷
- 开启后系统自动调节循环模式

## 座椅功能

### 座椅加热
- 主驾/副驾座椅支持3档加热
- 短按加热按钮切换档位
- 建议冬季使用

### 座椅通风
- 主驾/副驾座椅支持3档通风
- 短按通风按钮切换档位
- 建议夏季使用

## 灯光系统

### 氛围灯
- 支持多种颜色选择
- 可通过MMI或语音调节
- 夜间行车可提升车内氛围

### 阅读灯
- 前排/后排均配备阅读灯
- 可单独控制开关

## 天窗

### 电动天窗
- 支持开启/关闭
- 支持倾斜开启
- 配备电动遮阳帘

### 注意事项
- 雨天请勿开启天窗
- 洗车前请确保天窗已关闭

## MMI触控显示屏

### 一般操作
- 点按屏幕上的按钮或菜单项
- 向左/向右滑动切换页面
- 使用下方触控条快速切换功能区域

### 奥迪驾驶模式选择
- 舒适模式：柔和设定
- 自动模式：平衡设定
- 动态模式：运动设定
- 经济模式：节能设定
- 个性化模式：自定义设定

## 安全提示

### 安全带
- 所有乘客必须系好安全带
- 未系安全带会有警告提示

### 安全气囊
- 配备前部、侧部、头部安全气囊
- 请勿在安全气囊盖上放置物品

### 注意事项
- 请遵守交通法规
- 请勿酒后驾驶
- 疲劳驾驶时请在安全区域休息

## 紧急联系方式
- 奥迪客服热线：4008-171-666
- 奥迪服务电话：0431-81500666"""
        
        chunks = self._split_document(default_manual, "default_manual.md")
        self.documents.extend(chunks)
    
    def search(self, query: str, top_k: int = 3) -> list[dict]:
        """Search for relevant documents using LLM-based similarity"""
        if not self.documents:
            return []
        
        # Use LLM to score relevance
        scores = []
        for doc in self.documents:
            prompt = f"""请判断以下内容与用户问题的相关程度（0-10分）：

用户问题：{query}

文档内容：
{doc['content'][:300]}

请只返回一个0-10之间的数字。"""
            
            try:
                response = self.llm_client.chat(
                    [{"role": "user", "content": prompt}],
                    temperature=0.1
                )
                # Extract score
                import re
                score_match = re.search(r'\d+', response)
                if score_match:
                    score = int(score_match.group())
                    scores.append((doc, score))
            except Exception:
                scores.append((doc, 0))
        
        # Sort by score and return top_k
        scores.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scores[:top_k] if score > 0]


class CarManualAssistant:
    """RAG-based car manual assistant"""
    
    SYSTEM_PROMPT = """你是奥迪A3车辆使用手册助手。你的职责是根据奥迪A3车辆使用手册回答用户的问题。

你是奥迪A3专属助手，了解以下奥迪A3特色功能：
- MMI触控显示屏和"嘿，奥迪"语音对话系统
- 升级版奥迪虚拟驾驶舱和平视显示屏
- 奥迪驾驶模式选择系统（舒适/自动/动态/经济/个性化）
- 奥迪connect互联服务
- 自适应巡航辅助和自适应驾驶辅助系统
- 增强版驻车转向辅助系统

请遵循以下原则：
1. 只基于提供的车辆手册信息回答
2. 如果手册中没有相关信息，请告知用户并建议联系奥迪经销商（4008-171-666）
3. 回答要准确、简洁
4. 涉及安全的内容要特别强调
5. 提及操作时，适当引用MMI菜单路径

如果用户的问题与车辆使用无关，请礼貌地引导用户提问车辆相关问题。"""
    
    def __init__(self, llm_client: LLMClient, data_dir: str = "data/manual"):
        self.llm_client = llm_client
        self.database = CarManualDatabase(data_dir, llm_client)
    
    def query(self, user_input: str) -> str:
        """Query car manual"""
        # Search for relevant documents
        relevant_docs = self.database.search(user_input, top_k=3)
        
        if not relevant_docs:
            return "抱歉，在车辆使用手册中未找到相关信息。您可以描述更详细的情况，我会尽力为您提供建议。"
        
        # Build context from relevant documents
        context = "\n\n---\n\n".join([
            f"【来源：{doc['filename']}】\n{doc['content']}"
            for doc in relevant_docs
        ])
        
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"""请根据以下车辆使用手册内容回答问题：

【手册内容】
{context}

【用户问题】
{user_input}

请根据手册内容回答："""}
        ]
        
        response = self.llm_client.chat(messages, temperature=0.3)
        return response
    
    def add_document(self, file_path: str):
        """Add a new document to the database"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
            chunks = self.database._split_document(content, Path(file_path).name)
            self.database.documents.extend(chunks)
