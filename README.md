# 咖啡厅服务机器人

一个从对话点单到自主送餐的完整机器人系统。用户通过聊天告诉机器人"送到几号桌"，机器人自主导航到吧台、用双目视觉找到咖啡杯、机械臂抓取、送到指定桌位放下。

---

## 一、端到端咖啡配送流程

```
用户: "请送到3号桌"
      │
      ▼
┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐    ┌─────────────┐
│  LLM 对话    │───→│  导航到吧台  │───→│ 视觉识别+抓取 │───→│  导航到桌位   │───→│  放置杯子    │
│  提取桌号    │    │  Nav2 规划   │    │ 双目定位+臂  │     │  Nav2 规划  │     │  机械臂放置  │
│  (Lesson 4) │    │  (Lesson 1) │    │ (Lesson 2+3)│    │  (Lesson 1) │    │  (Lesson 3) │
└─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘    └─────────────┘
```

整个系统由四项核心能力组合而成：**自主导航**、**视觉感知**、**机械臂操作**、**对话交互**。下面逐一介绍每项能力的原理。

---

## 二、快速开始

### 配置仿真场景与开发环境

1. 浏览器访问 www.rabo.cc
2. 微信扫码登录（如第一次登录需填写注册信息）
3. 广场 - 咖啡厅服务机器人 - 复制
   ![1774340473762](images/README/1774340473762.png)
4. 创建开发环境![1774340412812](images/README/1774340412812.png)

   ![1774342200468](images/README/1774342200468.png)
5. 我的场景 咖啡厅服务机器人 副本 进入

   ![1774340546937](images/README/1774340546937.png)
6. 关联开发环境

   ![1774340644181](images/README/1774340644181.png)

   ![1774340711757](images/README/1774340711757.png)

### 配置控制系统

进入刚刚与场景关联的开发环境

![1774340819058](images/README/1774340819058.png)

来到开发环境的命令行界面

![1774340861873](images/README/1774340861873.png)

接下来的操作我们将在命令行中完成。

在开发环境中，我们使用 `venv` 隔离项目依赖，避免与系统 Python 或其他项目产生冲突。

```bash

# 1. clone 控制程序项目
git clone https://gitee.com/rabo_case/cafe_service.git

# 2. 安装python虚拟环境
apt update 
apt install python3.12-venv

# 3. 创建虚拟环境
python3 -m venv venv

# 4. 激活虚拟环境。
source venv/bin/activate


# 5. 进入项目目录
cd cafe_service


# 6. 安装项目依赖（使用清华源）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

激活后终端会显示 `(venv)` 前缀，表示当前处于虚拟环境中。之后每次打开新终端都需要重新激活
退出虚拟环境使用 `deactivate` 命令。

### ROS2 依赖

```bash
# ROS2 Jazzy + Nav2（系统级安装，不在 venv 内）
sudo apt install -y ros-jazzy-navigation2 ros-jazzy-nav2-bringup \
    ros-jazzy-slam-toolbox ros-jazzy-teleop-twist-keyboard \
    ros-jazzy-cv-bridge ros-jazzy-tf2-ros \
    ros-jazzy-rabo-robocap-msgs
```

> **注意**：ROS2 包通过 apt 安装在系统级别。如果 venv 中无法 `import rclpy`，创建虚拟环境时加上 `--system-site-packages` 参数以继承系统包：
>
> ```bash
> python3 -m venv venv --system-site-packages
> ```

### 测试运行

#### 启动仿真进程

![1774342600672](images/README/1774342600672.png)

#### 开始仿真，打开聊天控件

![1774342772047](images/README/1774342772047.png)

#### 在开发环境中启动控制脚本

```bash
source /data/venv/bin/activate
python /data/cafe_service/lesson4/chat_delivery.py
```

#### 相机跟随

在机器人行进过程中，如果你觉得观察机器人要频繁切换视角，可以设置相机跟随一个机器人（推荐跟随底盘），然后通过鼠标右键和滚轮调整一个方便观察的角度，相机就会一直跟拍机器人了。

![1774349332675](images/README/1774349332675.png)

## 三、项目结构

```
cafe_service_robot/
├── config.py                    # 全局配置中心
├── requirements.txt             # Python 依赖
│
├── lesson1/                     # 环境搭建与底盘控制
│   ├── topic_bridge.py          #   rabo↔ROS2 话题桥接
│   ├── mapping.py               #   SLAM 建图
│   ├── set_goals.py             #   目标点设定
│   ├── navigator.py             #   导航封装
│   └── navigation.py            #   导航执行
│
├── lesson2/                     # 双目视觉咖啡杯识别
│   ├── create_positon_img_data/ #   数据采集
│   ├── stereo_localization/     #   标定与定位
│   ├── yolo_training/           #   YOLO 训练
│   ├── cup_detector/            #   部署模块
│   └── demo/                    #   离线测试 demo
│
├── lesson3/                     # 机械臂抓取与放置
│   ├── demo_grab_cup.py         #   视觉引导抓取
│   ├── demo_place_cup.py        #   放置
│   └── serve.py                 #   Serve 封装类
│
└── lesson4/                     # 系统集成与对话交互
    ├── demo_cafe_service.py     #   基础版送餐
    ├── chat_delivery.py         #   完整版（对话+送餐）
    └── points.txt               #   导航目标点（吧台+6桌）
```

## 后记

作为一个演示案例，这个项目还存在一些明显的不足，可以作为优化的方向。

### 1. 目标识别、定位成功率优待提升

虽然目前的双目视觉方案已经能够实现基本的咖啡杯识别和定位，但在实际操作中仍然存在一定的失败率。未来可以尝试引入更先进的视觉算法（如深度学习目标检测与分割）或者增加多模态传感器（如激光雷达、RGB-D 摄像头）来提升识别的鲁棒性和准确性。

### 2. 自然语言交互可以继续优化

目前机器人虽然可以通过自然语言和顾客进行交流，但是机器人的智商和情商都有很大的进步空间。可以继续优化代码中的提示词和交互流程。也可以，查看rabo文档中关于rabo_dev_kit中的内容，修改调用模型的类型，或者引入其他的LLM API来尝试。
Anyway，你现在已经有一个完整的开发环境和一个能力不错的机器人，尝试把项目朝着你想要的方向继续迭代吧！


### 3. 关于训练

因为rabo还没有上线高算力的开发环境，所以目前YOLO训练或这深度学习训练，需要在本地完成。推荐的操作是，将本项目clone到本地电脑，在本地完成训练后，将训好的模型文件上传到开发环境中来运行。

详见lesson2中的文档。

## 附录

### 

1. rabo的使用文档地址：[https://l11ymjc26nn.feishu.cn/wiki/FAatw1mwPiYBBvkJzxccmrEFnGe](https://)
2. 如何你想在纯原创的场景中使用这个项目，需要更新topic & ID 信息：在左侧文件列表中打开cafe_service/config.py，更新其中的 topic&ID 参数

![1774341122758](images/README/1774341122758.png)

具体操作如下图所示：

![1774341323249](images/README/1774341323249.png)

![1774341487607](images/README/1774341487607.png)

![1774341644677](images/README/1774341644677.png)

![1774341752524](images/README/1774341752524.png)
