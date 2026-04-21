# 🚗 车机智能助手

基于本地 Ollama 大语言模型的智能车机助手，支持车辆控制、百科问答、车书查询、行程规划和娱乐功能。

## ✨ 功能特性

### 🎛️ 1. 车辆控制
- **车窗控制** - 单独/全部开启，支持百分比调节
- **空调控制** - 温度、风量、模式调节
- **氛围灯** - 颜色、亮度调节
- **阅读灯** - 前排/后排独立控制
- **天窗控制** - 开启/关闭，百分比调节
- **座椅功能** - 通风、加热、按摩，支持主驾/副驾独立控制

### 💬 2. 百科闲聊
- 回答各类知识问题
- 日常对话交流
- 讲笑话、讲故事

### 📖 3. 车书助手
- 查询车辆使用手册
- 故障排查指导
- 功能使用说明

### 🗺️ 4. 行程规划
- 旅行路线规划
- 景点、餐厅推荐
- 出行建议

### 🎵 5. 娱乐功能
- 音乐播放推荐
- 视频内容推荐

## 📦 安装

### 前置要求

1. **Python 3.10+**
2. **Ollama** - 已安装并运行
3. **本地模型** - 已下载所需的 LLM 模型

### 安装依赖

```bash
pip install -r requirements.txt
```

### 配置

编辑 `config/settings.yaml` 文件：

```yaml
ollama:
  base_url: "http://localhost:11434"
  model: "qwen2.5:latest"  # 修改为您下载的模型名称
  temperature: 0.7
  max_tokens: 2048
```

## 🚀 使用

### 启动助手

```bash
python main.py
```

### 交互命令

直接输入自然语言即可，例如：

```
# 车辆控制
打开空调，调到24度
打开氛围灯，调成紫色
开启主驾座椅加热

# 百科问答
今天天气怎么样？
什么是混合动力汽车？

# 车书查询
空调怎么用？
保养灯亮了什么意思？

# 行程规划
帮我规划一个周末自驾游

# 娱乐功能
播放音乐
我想看电影

# 其他命令
状态   - 查看车辆当前状态
帮助   - 显示功能说明
退出   - 结束对话
```

## 📁 项目结构

```
car-intelligent-assistant/
├── main.py                 # 主入口
├── requirements.txt        # 依赖
├── config/
│   └── settings.yaml       # 配置文件
├── src/
│   ├── core/
│   │   ├── llm.py          # LLM 客户端
│   │   └── intent_router.py # 意图识别
│   └── modules/
│       ├── vehicle_control.py  # 车辆控制
│       ├── chat.py             # 百科闲聊
│       ├── car_manual.py       # 车书助手
│       └── trip_planning.py    # 行程规划 & 娱乐
├── data/
│   └── manual/             # 车辆手册文档
├── docs/                   # 文档
└── tests/                  # 测试
```

## 🔧 自定义车辆手册

将 Markdown 格式的文档放入 `data/manual/` 目录，系统会自动索引并支持查询。

## ⚙️ 配置说明

### Ollama 配置

| 参数 | 说明 | 默认值 |
|------|------|--------|
| base_url | Ollama 服务地址 | http://localhost:11434 |
| model | 使用的模型名称 | qwen2.5:latest |
| temperature | 温度参数 | 0.7 |
| max_tokens | 最大输出长度 | 2048 |

## 📝 注意事项

1. 确保 Ollama 服务正在运行
2. 车辆控制功能为模拟实现，实际使用需对接车辆 CAN 总线
3. 娱乐功能的媒体库为示例数据，可自定义扩展

## 🤝 扩展开发

### 添加新的控制功能

1. 在 `src/modules/vehicle_control.py` 中添加控制逻辑
2. 更新 `VehicleState` 类维护状态
3. 在 `IntentRouter` 中添加相关关键词

### 添加新的媒体内容

在 `EntertainmentModule.MEDIA_LIBRARY` 中添加您的媒体库数据。

## 📄 License

MIT
