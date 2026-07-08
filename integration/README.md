# Integration：系统集成与对话交互

## 一、课程目标

在前三节课中，我们分别实现了导航（Navigation）、视觉识别（Vision）、机械臂操作（Manipulation）。现在是时候把所有能力整合在一起，构建一个**完整的咖啡厅送餐机器人**。

本课程的目标是将各模块串联为端到端的送餐流程，并加入**自然语言对话**能力，让用户通过聊天告诉机器人"送到几号桌"。

**完成本课程后，你将获得：**

- 一个端到端的咖啡送餐系统（对话 → 导航 → 抓取 → 送达 → 放置）
- 理解多模块集成的架构设计
- 掌握 LLM 对话与机器人控制的结合方式

---

## 二、系统架构

```
用户（遥控器聊天控件）
     │
     ▼
┌──────────────┐
│   Chat (LLM)  │  ← 提取桌号、闲聊陪伴
└──────┬───────┘
       │ 确认桌号
       ▼
┌──────────────┐     ┌──────────────┐     ┌──────────────┐
│   Navigator   │ ──→ │    Serve      │ ──→ │   Navigator   │
│  导航到吧台   │     │ 视觉检测+抓取 │     │  导航到桌位   │
│ (Navigation)  │     │(Vision+Manipulation)│ │ (Navigation)  │
└──────────────┘     └──────────────┘     └──────┬───────┘
                                                  │
                                                  ▼
                                          ┌──────────────┐
                                          │    Serve      │
                                          │   放置杯子    │
                                          │(Manipulation) │
                                          └──────┬───────┘
                                                  │
                                                  ▼
                                          ┌──────────────┐
                                          │   Navigator   │
                                          │  返回待命位置  │
                                          └──────────────┘
```

---

## 三、两个 Demo

本课程提供两个版本的送餐 Demo：

| 版本 | 脚本 | 特点 |
|------|------|------|
| **基础版** | `demo_cafe_service.py` | 硬编码目标位置，无对话交互 |
| **完整版** | `chat_delivery.py` | LLM 对话确认桌号 + 闲聊陪伴 |

---

## 四、基础版：demo_cafe_service.py

### 流程

```
1. 导航到吧台 (2.55, -3.0)
2. 视觉识别 + 抓取杯子
3. 导航到顾客桌 (-0.48, -5.8)
4. 放下杯子
5. 导航到待命位置 (5.0, -7.0)
```

### 运行

```bash
cd integration
python3 demo_cafe_service.py
```

### 代码结构

```python
# 导航能力 (Navigation)
from navigator import Navigator

# 抓取/放置能力 (Manipulation)
from serve import Serve

nav = Navigator(robot_id=..., laser_topic=..., map_path=..., mode='sim')
serve = Serve(torso_id=..., left_arm_id=..., ...)

# 1. 去吧台
nav.nav_to(2.55, -3.0, 0)

# 2. 抓杯子
serve.take_cup()

# 3. 去顾客桌
nav.nav_to(-0.48, -5.8, 0)

# 4. 放杯子
serve.place_cup()

# 5. 回待命位
nav.nav_to(5.0, -7.0, math.radians(180))
```

这个版本展示了各模块的集成方式，适合理解整体流程。

---

## 五、完整版：chat_delivery.py

### 新增能力

在基础版上增加了：

1. **遥控器聊天控件**：通过 rabo 遥控器的聊天界面与用户交互
2. **LLM 桌号提取**：用大语言模型从自然语言中提取桌号（1-6 号桌）
3. **关键词确认**：用简单关键词匹配（非 LLM）处理"对/不对"确认
4. **闲聊陪伴**：等待过程中每 30 秒主动发起话题，保持互动

### 运行

```bash
python3 chat_delivery.py
```

### 完整交互流程

```
机器人: "您好！请问您希望把咖啡送到几号桌呢？（1-6号桌）"

  [等待用户输入，期间每30秒闲聊]

用户:   "送到3号桌"
机器人: "好的，我确认一下——您要把咖啡送到 3 号桌，对吗？"
用户:   "对"
机器人: "收到！马上为您将咖啡送到 3 号桌！"

  [导航到吧台]
机器人: "正在前往吧台取咖啡..."

  [视觉检测 + 抓取]
机器人: "到达吧台，正在取咖啡..."

  [导航到3号桌]
机器人: "咖啡已取到，正在送往 3 号桌..."

  [放置杯子]
机器人: "到达 3 号桌，正在放下咖啡..."

  [返回初始位置]
机器人: "咖啡已送到 3 号桌，请慢用～"
机器人: "服务完成！祝您用餐愉快！"
```

### 目标位置配置

所有导航目标点定义在 `points.txt` 中：

```
bar:2.55,-3.0,0
table1:1.35,-5.75,180
table2:1.35,-1.85,180
table3:1.35,1.8,180
table4:-2.25,1.8,180
table5:-2.25,-1.85,180
table6:-2.25,-5.75,180
```

格式为 `名称:x坐标,y坐标,朝向角(度)`。修改此文件即可调整桌位位置。

---

## 六、对话系统设计

### 6.1 LLM 桌号提取

使用 rabo_dev_kit 的 `Chat` 类调用大语言模型，从用户的自然语言中提取桌号：

```python
from rabo_dev_kit import Chat

chat = Chat(system_prompt="""
你是咖啡厅服务机器人的语言助手。
从用户消息中提取桌号（1-6），返回 JSON：
{"table": <number>, "reply": "<回复文字>"}
""")

response = chat.chat(messages=[{"role": "user", "content": "送到3号桌"}],
                     session_id="cafe_001")
```

LLM 负责理解各种表达方式（"3号桌"、"第三桌"、"三号"等），提取出标准桌号。

### 6.2 确认机制

桌号提取后，需要用户确认。确认环节**不使用 LLM**，而是用关键词匹配：

```python
# 肯定词
_CONFIRM_WORDS = {'对', '是', '是的', '好', '好的', '没错', '确认', '嗯', '行',
                  '可以', '对的', 'yes', 'ok', 'y', '确定', '就是', '没问题'}

# 否定词
_DENY_WORDS = {'不', '不是', '不对', '错', '换', '改', 'no', '不要'}
```

**为什么不用 LLM 做确认？** 因为"对/不对"的判断是确定性的，关键词匹配更快、更可靠，不需要 LLM 的灵活性。

### 6.3 闲聊陪伴

在等待用户输入或执行任务期间，机器人每 30 秒主动发起闲聊，根据当前阶段切换话题：

| 阶段 | 话题方向 |
|------|----------|
| `ordering`（点单中） | 轻松闲聊 + 提醒用户告知桌号 |
| `preparing`（取咖啡中） | 咖啡文化小知识 |
| `delivering`（送咖啡中） | 咖啡相关趣味话题 |

用户发消息或机器人回复后，30 秒计时器自动重置。

### 6.4 遥控器通信

通过 rabo_dev_kit 的 `RemoteControl` 类与遥控器聊天控件通信：

```python
from rabo_dev_kit import RemoteControl

# 初始化，注册消息回调
rc = RemoteControl(remote_id=REMOTE_ID, callback=on_message)

# 发送消息到聊天控件
rc.send(CHAT_WIDGET_ID, "您好！请问送到几号桌？")
```

---

## 七、架构设计要点

### 7.1 异步初始化

硬件初始化（Navigator + Serve）需要较长时间（启动 Nav2 栈、加载模型等）。为了让用户不需要等待，采用**异步初始化**策略：

```
主线程:  启动聊天 → 与用户对话 → 等待确认
后台线程: 初始化 Navigator → 初始化 Serve → 就绪
```

对话可以立即开始，硬件在后台准备。等用户确认桌号时，硬件通常已经初始化完成。

### 7.2 模块依赖关系

```
config.py           ← 全局配置（话题名、设备 ID、物理参数）
    │
    ├── navigation/navigator.py    ← 导航能力
    │       └── navigation/topic_bridge.py  ← rabo↔ROS2 桥接
    │
    ├── vision/cup_detector/   ← 视觉识别能力
    │
    ├── manipulation/serve.py        ← 操作能力（内部调用 cup_detector）
    │
    └── integration/
        ├── demo_cafe_service.py  ← 集成 navigator + serve
        └── chat_delivery.py      ← 集成 navigator + serve + chat
```

### 7.3 各模块职责边界

| 模块 | 输入 | 输出 | 职责 |
|------|------|------|------|
| **Navigator** | 目标坐标 (x, y, yaw) | 到达/失败 | 路径规划、避障、精细到位 |
| **CupDetector** | 左右相机图像 | 杯子 3D 坐标 | YOLO 检测 + 双目测距 |
| **Serve** | 无（内部订阅相机） | 成功/失败 | 视觉检测 + 机械臂抓取/放置 |
| **Chat** | 用户消息 | LLM 回复 | 桌号提取、闲聊 |
| **RemoteControl** | 回调函数 | 消息收发 | 遥控器聊天控件通信 |

---

## 八、项目结构

```
integration/
├── README.md                # 本教程
├── demo_cafe_service.py     # 基础版：硬编码送餐流程
├── chat_delivery.py         # 完整版：对话 + 送餐
└── points.txt               # 导航目标点配置（吧台 + 6 张桌）
```

### 环境依赖

```bash
# 导航（Navigation）
sudo apt install ros-jazzy-navigation2 ros-jazzy-nav2-bringup ros-jazzy-slam-toolbox

# 视觉（Vision）
pip install opencv-python numpy onnxruntime

# 机械臂（Manipulation）
pip install rabo-robocap

# 对话交互
pip install rabo-dev-kit
```

---

## 九、运行指南

### 前置条件

1. 已完成 Navigation 的建图（`navigation/maps/map.yaml` 存在）
2. 已完成 Vision 的模型训练（`vision/cup_detector/config/` 下有模型和标定文件）
3. rabo 仿真环境正在运行
4. 环境变量已正确设置（`RABO_API_HOST`、`RDTP_USER_SCENE`）

### 基础版

```bash
cd integration
python3 demo_cafe_service.py
```

适合验证各模块集成是否正常。

### 完整版

```bash
python3 chat_delivery.py
```

启动后在遥控器聊天控件中与机器人对话，告知桌号即可触发送餐流程。

---

## 十、常见问题

### Q1：对话没有响应

- 检查遥控器 ID 和聊天控件 ID 是否与 `chat_delivery.py` 中的配置一致
- 确认 rabo_dev_kit 已正确安装和配置

### Q2：导航超时或失败

- 确认地图文件路径正确（`navigation/maps/map.yaml`）
- 检查目标点是否在地图可通行区域内
- 用 `points.txt` 调整目标位置

### Q3：抓取失败

- 检查杯子是否在相机视野范围内
- 确认双目相机话题有数据（`ros2 topic hz <topic>`）
- 查看 CupDetector 的置信度是否过低

### Q4：放置位置不对

- 放置使用预设关节角度，不依赖视觉
- 如需调整放置位置，修改 `serve.py` 中的 `LEFT_PLACE_JOINTS` / `RIGHT_PLACE_JOINTS`
