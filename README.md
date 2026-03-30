# 🎙️ vox-catcher / 语音信息捕手

把录音文件丢进来，自动转成带说话人标签的逐字稿。全部在本地运行，不上传任何数据。

**核心特性：**

- **纯本地运行** — 基于 FunASR 离线模型，录音数据不出本机
- **声纹识别** — 自动区分"谁在说话"，支持注册和识别
- **纠错 + 热词** — 自定义词典修正 ASR 错误，热词提升专业术语识别率
- **场景化配置** — 会议、日记、隐私对话等场景各有优化参数
- **文件监控** — 录音丢进指定目录，自动转写 + macOS 通知

---

## 快速上手

### 环境要求

- macOS（Apple Silicon 推荐，Intel 也能跑）
- Python 3.10+
- ffmpeg

### 安装

```bash
# 1. 克隆项目
git clone https://github.com/你的用户名/vox-catcher.git
cd vox-catcher

# 2. 安装系统依赖
brew install ffmpeg terminal-notifier

# 3. 安装 Python 依赖（首次运行会自动下载模型，约 1-2GB）
pip3.12 install -r requirements.txt --break-system-packages
```

### 第一次转写

```bash
# 转写一段录音
python3.12 pipeline.py /path/to/your/recording.m4a

# 指定场景（会启用对应的参数和声纹库）
python3.12 pipeline.py /path/to/meeting.m4a --scene meeting

# 指定输出目录
python3.12 pipeline.py /path/to/audio.wav --output-dir ~/Desktop/
```

### 输出格式

输出是飞书妙记风格的逐字稿，直接可读：

```
2026年3月28日 下午 3:30|15分钟 22秒
转写引擎: funasr_local (paraformer-zh) | 声纹识别: 张三, 李四

文字记录:

张三 00:00
大家好，今天我们讨论一下下个版本的排期。

李四 00:08
好的，我先说一下后端这边的进度。目前接口基本开发完了，联调预计下周一开始。

张三 00:22
前端那边呢？组件库的升级会影响排期吗？
```

输出文件命名规则：`{日期}_{场景}_{原文件名}_{时长}min.txt`

---

## 场景配置

场景配置文件在 `scenes/` 目录下，每个场景一个 YAML 文件：

| 场景 | 文件 | 说话人数 | 特点 |
|------|------|----------|------|
| 工作会议 | `meeting.yaml` | 2-8 人 | 声纹识别 + post_actions |
| 非正式对话 | `chat.yaml` | 2-4 人 | 复用 meeting 声纹库 |
| 语音日记 | `diary.yaml` | 1 人 | 单人模式 + 自动降噪 |
| 隐私场景 | `private.yaml` | 2 人 | 纯本地 + 临时文件立即清理 |

### 创建自定义场景

复制一个现有场景文件，改名即可：

```bash
cp scenes/meeting.yaml scenes/interview.yaml
# 编辑 interview.yaml，调整 max_speakers、speaker_library 等参数
```

### 目录结构约定

watcher 通过目录名自动识别场景：

```
~/AudioInbox/
├── meeting/     ← 丢进来的文件自动用 meeting 场景
├── diary/       ← 自动用 diary 场景
├── private/     ← 自动用 private 场景
├── chat/        ← 自动用 chat 场景
└── other/       ← 默认场景
```

---

## 声纹识别

声纹识别让转写结果从"说话人1、说话人2"变成"张三、李四"。基于 CAM++ 模型提取 192 维声纹向量，余弦相似度匹配。

### 冷启动：从已有逐字稿批量注册

如果你已经有一段录音和对应的逐字稿（比如飞书妙记导出的），可以一键批量注册所有说话人的声纹：

```bash
python3.12 enroll_from_transcript.py \
    --audio meeting_recording.m4a \
    --transcript meeting_transcript.txt \
    --scene meeting
```

**逐字稿格式**（飞书妙记导出格式）：

```
张三 00:00
大家好，今天讨论一下排期。

李四 00:12
好的，我先说后端进度。

张三 00:35
前端那边怎么样？
```

**工作原理：**

1. 解析逐字稿，提取每个说话人的时间段
2. 用 ffmpeg 从原始录音中截取每人说话最长的 5 段
3. 用 CAM++ 提取每段的 192 维 embedding
4. 取平均值作为该说话人的声纹特征，保存为 `.npy` 文件
5. 自动验证：用未参与注册的片段反向识别，确认注册质量

**建议：** 用一段 10 分钟以上、每人都有较多发言的录音来注册，效果最好。

### 单独注册一个人

如果有一段只有某个人在说话的录音（30-60 秒即可）：

```bash
python3.12 voiceprint.py enroll 张三 zhangsan_speaking.wav meeting
```

多次注册同一人时，新旧声纹会加权平均（新 30% + 旧 70%），声纹会越来越准。

### 查看声纹库

```bash
# 列出所有场景的声纹
python3.12 voiceprint.py list

# 只看某个场景
python3.12 voiceprint.py list meeting
```

### 识别原理

- **模型：** CAM++ — 阿里达摩院开源的说话人验证模型
- **向量：** 192 维 speaker embedding，每段音频提取一个
- **匹配：** 余弦相似度，和声纹库中每个人比对
- **三级置信度：**
  - `>=0.75` — 高置信度，自动标记为该人（如"张三"）
  - `0.55-0.75` — 中置信度，标记为"疑似-张三"
  - `<0.55` — 低置信度，标记为"未知-1"
- **防重逻辑：** 同一个真实姓名不会映射到多个 spk_id

---

## 纠错与热词

### 纠错词典

ASR 总会犯一些固定的错误（比如把"机器学习"听成"即其学习"）。纠错词典可以在转写后自动替换这些错误。

```bash
# 复制示例文件，然后添加你自己的纠错规则
cp corrections/example.json corrections/my_dict.json
```

词典格式（JSON，按类别分组）：

```json
{
    "_说明": "_ 开头的字段会被忽略",
    "专业术语": {
        "即其学习": "机器学习",
        "人工只能": "人工智能"
    },
    "人名纠错": {
        "张三丰": "张三峰"
    }
}
```

在 `config.yaml` 中启用：

```yaml
correction_dict: "corrections/my_dict.json"
```

### 热词文件

热词可以提升特定词汇的识别率。格式是逗号分隔的纯文本：

```
人工智能,机器学习,深度学习,Claude,产品经理,需求评审
```

在 `config.yaml` 中启用：

```yaml
hotword_file: "hotwords/my_hotwords.txt"
```

### 自动学习机制

每次转写会同时保存一份 `.orig` 副本。如果你手动编辑了转写结果（比如修正了几个错误），下次转写同名文件时，pipeline 会自动对比 `.orig` 和你的修改，提示你把修正添加到纠错词典。

---

## 自动监控模式

### 前台运行

```bash
python3.12 watcher.py
```

把录音文件丢进 `~/AudioInbox/meeting/`（或其他场景目录），watcher 会自动检测、等待文件写入完成、调用 pipeline 转写，完成后发 macOS 通知。

### 启动时处理已有文件

```bash
python3.12 watcher.py --scan-existing
```

### 开机自启动（launchd）

创建 `~/Library/LaunchAgents/com.vox-catcher.watcher.plist`：

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN"
  "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.vox-catcher.watcher</string>

    <key>ProgramArguments</key>
    <array>
        <string>/usr/local/bin/python3.12</string>
        <string>/Users/你的用户名/Projects/vox-catcher/watcher.py</string>
    </array>

    <key>RunAtLoad</key>
    <true/>

    <key>KeepAlive</key>
    <true/>

    <key>StandardOutPath</key>
    <string>/Users/你的用户名/Projects/vox-catcher/logs/launchd.log</string>

    <key>StandardErrorPath</key>
    <string>/Users/你的用户名/Projects/vox-catcher/logs/launchd.err</string>
</dict>
</plist>
```

加载服务：

```bash
launchctl load ~/Library/LaunchAgents/com.vox-catcher.watcher.plist
```

停止服务：

```bash
launchctl unload ~/Library/LaunchAgents/com.vox-catcher.watcher.plist
```

---

## 下游处理：转写之后做什么？

转写只是第一步，拿到逐字稿后有很多玩法：

### 方案一：喂给 AI 生成会议纪要

把逐字稿丢给 Claude 或 ChatGPT，让它帮你整理：

```bash
# 用 Claude Code（命令行）
claude -p "请分析这份会议逐字稿，提取：
1. 关键议题
2. 每个议题的讨论要点和结论
3. 待办事项（标注负责人和截止时间）
4. 下次会议需要跟进的事项

逐字稿内容：
$(cat output/20260328_meeting_standup_15min.txt)"
```

### 方案二：配合 Claude Code 自动化

在场景配置中设置 `post_actions`，watcher 转写完成后会自动提示后续命令：

```yaml
# scenes/meeting.yaml
post_actions:
  - label: "生成会议纪要"
    command: "claude -p '请分析这份会议逐字稿：{transcript_path}'"
```

转写完成后，macOS 通知会显示这条命令，复制粘贴即可执行。

### 方案三：直接阅读和编辑

输出的逐字稿是纯文本文件，用任何编辑器打开即可。编辑后的修正会被自动学习（见"纠错与热词"章节）。

---

## 常见问题

**Q: 首次运行特别慢？**

A: 正常，首次运行需要下载 FunASR 模型（约 1-2GB）。下载完成后会缓存到 `~/.cache/modelscope/`，后续运行不需要再下载。如果网络不好，可以先开代理。

**Q: 说话人识别不准？**

A: 两个方向：
1. 注册声纹 — 用 `enroll_from_transcript.py` 从已有录音批量注册，让系统认识每个人的声音
2. 调整阈值 — 在 `config.yaml` 中调整 `voiceprint_threshold`，默认 0.55，调低会更宽松但可能误判

**Q: 纠错把正确的词也改了？**

A: 纠错词典的匹配是全文替换，短词容易误伤。建议用较长的词组作为纠错规则，避免一两个字的条目。

**Q: 支持英文/其他语言吗？**

A: 当前使用的 `paraformer-zh` 模型只支持中文。FunASR 也有多语言模型，但本项目暂未集成。如果你有需求，欢迎提 PR。

---

## 技术栈

| 组件 | 用途 |
|------|------|
| [FunASR](https://github.com/modelscope/FunASR) | 语音识别引擎（Paraformer-zh + FSMN-VAD + CT-Punc） |
| [CAM++](https://modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common) | 说话人声纹提取（192 维 embedding） |
| [ffmpeg](https://ffmpeg.org/) | 音频预处理（格式转换、降噪） |
| [watchdog](https://github.com/gorakhargosh/watchdog) | 文件系统监控 |
| [terminal-notifier](https://github.com/julienXX/terminal-notifier) | macOS 桌面通知 |

---

## License

MIT
