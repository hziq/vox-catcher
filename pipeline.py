#!/usr/bin/env python3
"""
vox-catcher / pipeline.py — 录音转写+声纹识别+纠错

用法：python3.12 pipeline.py /path/to/audio.wav
     python3.12 pipeline.py /path/to/audio.wav --scene meeting
     python3.12 pipeline.py /path/to/audio.wav --output-dir ~/output/

功能：音频文件 → ffmpeg预处理 → FunASR本地转写(含VAD+标点+说话人分离)
     → 声纹识别 → 纠错 → 飞书妙记格式输出

依赖：brew install ffmpeg
     pip3.12 install torch torchaudio funasr modelscope pyyaml --break-system-packages
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import yaml


# ============================================================
# 0. 配置加载：config.yaml + scenes/{scene}.yaml
# ============================================================

# 默认配置（config.yaml 找不到时用这些值）
DEFAULT_CONFIG = {
    "python": "python3.12",
    "watch_dir": "~/AudioInbox",
    "default_scene": "other",
    "correction_dict": "",
    "hotword_file": "",
    "voiceprint_threshold": 0.55,
    "output_dir": "",
    "archive_dir": "",
}

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))


def load_config() -> dict:
    """加载全局配置，找不到文件时用默认值"""
    config = dict(DEFAULT_CONFIG)
    config_path = os.path.join(PROJECT_DIR, "config.yaml")
    if os.path.isfile(config_path):
        try:
            with open(config_path, "r", encoding="utf-8") as f:
                user_config = yaml.safe_load(f) or {}
            config.update(user_config)
            print(f"[配置] 已加载 config.yaml")
        except Exception as e:
            print(f"[配置] 读取 config.yaml 失败，用默认值: {e}")
    else:
        print(f"[配置] config.yaml 不存在，用默认值")
    return config


def load_scene_config(scene: str, global_config: dict) -> dict:
    """加载场景配置，合并到全局配置上（场景覆盖全局）"""
    merged = dict(global_config)
    scene_path = os.path.join(PROJECT_DIR, "scenes", f"{scene}.yaml")
    if os.path.isfile(scene_path):
        try:
            with open(scene_path, "r", encoding="utf-8") as f:
                scene_config = yaml.safe_load(f) or {}
            # 浅合并：顶层字段直接覆盖，嵌套 dict 合并一层
            for key, val in scene_config.items():
                if isinstance(val, dict) and isinstance(merged.get(key), dict):
                    merged[key] = {**merged[key], **val}
                else:
                    merged[key] = val
            print(f"[配置] 已加载 scenes/{scene}.yaml")
        except Exception as e:
            print(f"[配置] 读取 scenes/{scene}.yaml 失败: {e}")
    return merged


def expand_path(path_str: str) -> str:
    """展开 ~ 开头的路径"""
    return os.path.expanduser(path_str) if path_str else ""


# ============================================================
# 0.5 纠错：加载 correction_dict 并替换转写文本中的错误词
# ============================================================

def load_corrections(dict_path: str) -> list[tuple[str, str]]:
    """
    加载纠错词典，合并所有类别，按长度降序排列。
    返回 [(错误词, 正确词), ...] 列表。
    """
    path = expand_path(dict_path)
    if not path or not os.path.isfile(path):
        return []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        # 合并所有类别（跳过 _ 开头的元数据字段）
        merged = {}
        for key, val in data.items():
            if not key.startswith("_") and isinstance(val, dict):
                merged.update(val)
        # 按长度降序排列，避免短词先匹配导致长词漏掉
        corrections = sorted(merged.items(), key=lambda x: len(x[0]), reverse=True)
        # 过滤掉 错误==正确 的条目
        corrections = [(w, r) for w, r in corrections if w != r]
        print(f"[纠错] 加载了 {len(corrections)} 条修正规则")
        return corrections
    except Exception as e:
        print(f"[纠错] 加载词典失败: {e}")
        return []


def apply_corrections(text: str, corrections: list[tuple[str, str]]) -> str:
    """对文本应用纠错替换"""
    for wrong, right in corrections:
        text = text.replace(wrong, right)
    return text


# ============================================================
# 0.6 热词：加载热词文件传给 FunASR
# ============================================================

def load_hotwords(hotword_path: str) -> str:
    """
    加载热词文件，逗号分隔 → 空格分隔（FunASR 要求格式）。
    返回空字符串表示无热词。
    """
    path = expand_path(hotword_path)
    if not path or not os.path.isfile(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        # 逗号分隔 → 空格分隔
        hotword_str = content.replace(",", " ").replace("，", " ")
        # 统计词数
        words = [w for w in hotword_str.split() if w]
        print(f"[热词] 加载了 {len(words)} 个热词")
        return hotword_str
    except Exception as e:
        print(f"[热词] 加载失败: {e}")
        return ""


# ============================================================
# 0.7 纠错 diff 检测：对比 .orig 和用户编辑后的文件，发现修正建议
# ============================================================

def detect_corrections_from_diff(orig_path: str, edited_path: str):
    """
    对比 .orig（原始转写）和用户编辑后的文件，提取修正建议。
    只打印建议命令，不自动写入词典。
    """
    if not os.path.isfile(orig_path) or not os.path.isfile(edited_path):
        return

    with open(orig_path, "r", encoding="utf-8") as f:
        orig_lines = f.readlines()
    with open(edited_path, "r", encoding="utf-8") as f:
        edited_lines = f.readlines()

    # 只对比正文部分（跳过头部，从"文字记录:"之后开始）
    def extract_text_lines(lines):
        """提取正文行（非空、非说话人标签行）"""
        in_body = False
        texts = []
        for line in lines:
            line = line.rstrip("\n")
            if line == "文字记录:":
                in_body = True
                continue
            if in_body and line and not line[0].isdigit() and " " not in line[:6]:
                # 这是正文行（不是"姓名 MM:SS"格式的标签行）
                texts.append(line)
        return texts

    orig_texts = extract_text_lines(orig_lines)
    edited_texts = extract_text_lines(edited_lines)

    # 简单逐行对比，找出不同的行
    suggestions = []
    for i, (orig, edited) in enumerate(zip(orig_texts, edited_texts)):
        if orig != edited:
            # 找出具体不同的词（简单做法：按字符找最长公共前后缀，提取差异部分）
            # 更实用的做法：直接输出整行差异让用户判断
            suggestions.append((orig.strip(), edited.strip()))

    if suggestions:
        print(f"\n[纠错学习] 发现 {len(suggestions)} 处用户修正：")
        for orig, edited in suggestions[:10]:  # 最多显示10条
            # 尝试找到具体差异词对
            # 简单策略：如果两行长度接近，逐词比较
            orig_words = orig
            edited_words = edited
            if len(orig) < 200 and len(edited) < 200:
                print(f"  原文: {orig[:80]}")
                print(f"  修正: {edited[:80]}")
                print(f"  建议手动添加到纠错词典: '{orig[:40]}' → '{edited[:40]}'")
                print()


# ============================================================
# 1. 音频预处理：用 ffmpeg 统一转成 16kHz 单声道 WAV
# ============================================================
# 为什么要预处理：FunASR 要求 16kHz 采样率，录音设备输出的格式五花八门
# 单声道是因为 ASR 不需要立体声信息，减少处理量

def detect_wind_noise(wav_path: str, threshold: float = 0.35) -> bool:
    """
    检测 16kHz WAV 中是否有明显风噪。
    原理：风噪能量集中在低频（<200Hz），计算低频能量占总能量的比例。
    超过阈值 → 认为有风噪，需要降噪。
    """
    try:
        import numpy as np
        import wave

        with wave.open(wav_path, "r") as wf:
            sr = wf.getframerate()
            # 只分析前 5 秒，够判断了
            n_frames = min(5 * sr, wf.getnframes())
            raw = wf.readframes(n_frames)
            samples = np.frombuffer(raw, dtype=np.int16).astype(np.float32)

        if len(samples) == 0:
            return False

        fft_mag = np.abs(np.fft.rfft(samples))
        freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)

        low_energy = np.sum(fft_mag[freqs < 200] ** 2)
        total_energy = np.sum(fft_mag ** 2)
        if total_energy == 0:
            return False

        ratio = low_energy / total_energy
        print(f"[预处理] 低频能量占比: {ratio:.0%}（阈值: {threshold:.0%}）")
        return ratio > threshold

    except Exception as e:
        print(f"[预处理] 风噪检测失败，跳过降噪: {e}")
        return False


def preprocess_audio(input_path: str, temp_dir: str, scene_config: dict = None) -> str:
    """用 ffmpeg 把任意格式音频转为 16kHz/mono/WAV，返回临时文件路径"""
    output_path = os.path.join(temp_dir, "preprocessed.wav")

    preprocessing = scene_config.get("preprocessing", {}) if scene_config else {}
    denoise_setting = preprocessing.get("denoise", False)

    # 第一步：基础格式转换（不含降噪）
    cmd = [
        "ffmpeg", "-y",           # 覆盖已有文件
        "-i", input_path,         # 输入
        "-ar", "16000",           # 采样率 16kHz
        "-ac", "1",               # 单声道
        "-sample_fmt", "s16",     # 16-bit PCM（FunASR 最稳定的格式）
        "-f", "wav",              # 输出格式
        output_path
    ]

    # denoise=true 时直接加降噪滤镜，不做检测
    if denoise_setting is True:
        denoise_db = preprocessing.get("denoise_strength", 25)
        cmd.insert(-2, "-af")
        cmd.insert(-2, f"highpass=f=80,afftdn=nf=-{denoise_db}")
        print(f"[预处理] 强制降噪（强度: -{denoise_db}dB）")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300  # 5分钟超时，够处理2小时录音
        )
        if result.returncode != 0:
            print(f"[错误] ffmpeg 预处理失败:\n{result.stderr[-500:]}")  # 只显示最后500字符
            sys.exit(1)
    except FileNotFoundError:
        print("[错误] 找不到 ffmpeg，请先安装: brew install ffmpeg")
        sys.exit(1)

    # 第二步：denoise="auto" 时，分析低频能量决定是否降噪
    if denoise_setting == "auto" and detect_wind_noise(output_path):
        denoise_db = preprocessing.get("denoise_strength", 25)
        print(f"[预处理] 检测到风噪，启用降噪（强度: -{denoise_db}dB）")
        tmp_path = output_path + ".tmp"
        subprocess.run(
            ["ffmpeg", "-y", "-i", output_path,
             "-af", f"highpass=f=80,afftdn=nf=-{denoise_db}",
             "-f", "wav", tmp_path],
            capture_output=True, text=True, timeout=60,
        )
        os.replace(tmp_path, output_path)
    elif denoise_setting == "auto":
        print("[预处理] 未检测到明显风噪，跳过降噪")

    # 用 ffprobe 获取时长（秒），后面输出要用
    duration_sec = get_audio_duration(output_path)
    print(f"[预处理] 完成 → 16kHz/mono WAV, 时长 {duration_sec // 60:.0f}分{duration_sec % 60:.0f}秒")
    return output_path


def get_audio_duration(audio_path: str) -> float:
    """用 ffprobe 获取音频时长（秒）"""
    cmd = [
        "ffprobe", "-v", "quiet",
        "-show_entries", "format=duration",
        "-of", "json",
        audio_path
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        info = json.loads(result.stdout)
        return float(info["format"]["duration"])
    except Exception:
        return 0.0


# ============================================================
# 2. FunASR 转写：Paraformer-zh + FSMN-VAD + CT-Punc + CAM++
# ============================================================
# 模型组合说明：
# - paraformer-zh: 阿里达摩院中文 ASR，离线模型，精度高
# - fsmn-vad: 语音活动检测，切分静音段，避免把沉默也"转写"出来
# - ct-punc: 标点恢复模型，自动加标点
# - cam++: 说话人分离（speaker diarization），区分不同人

def transcribe(audio_path: str, hotword_str: str = "", scene_config: dict = None) -> list[dict]:
    """
    用 FunASR 转写音频，返回结果列表。
    每个元素: {"text": "...", "timestamp": [[start_ms, end_ms], ...], "spk": 0}
    """
    speaker_config = scene_config.get("speaker", {}) if scene_config else {}
    max_speakers = speaker_config.get("max_speakers", 8)

    if max_speakers > 1:
        print(f"[转写] 加载模型中（含说话人分离，最多 {max_speakers} 人）...")
    else:
        print("[转写] 加载模型中（单人模式，跳过说话人分离）...")
    from funasr import AutoModel

    model_kwargs = {
        "model": "paraformer-zh",       # 中文 ASR
        "vad_model": "fsmn-vad",        # 语音活动检测
        "punc_model": "ct-punc",        # 标点恢复
    }
    # 单人场景不需要说话人分离，跳过 spk_model 避免误切分
    if max_speakers > 1:
        model_kwargs["spk_model"] = "cam++"

    model = AutoModel(**model_kwargs)

    print("[转写] 模型加载完成，开始转写...")
    start_time = time.time()

    # batch_size_s=300 表示每批处理 300 秒音频，Apple Silicon 上不用太大
    generate_kwargs = {"input": audio_path, "batch_size_s": 300}
    if hotword_str:
        generate_kwargs["hotword"] = hotword_str
    if max_speakers > 1:
        generate_kwargs["spk_kwargs"] = {"oracle_num": max_speakers}
    results = model.generate(**generate_kwargs)

    elapsed = time.time() - start_time
    print(f"[转写] 完成，耗时 {elapsed:.1f}秒")
    return results


# ============================================================
# 3. 结果解析 + Markdown 输出
# ============================================================
# FunASR 返回格式比较复杂，这里把它解析成飞书妙记风格的输出格式
# 重点是时间戳对齐和说话人标签

def format_timestamp_feishu(ms: int) -> str:
    """毫秒 → MM:SS 格式（飞书妙记风格），超过1小时用 H:MM:SS"""
    total_seconds = ms // 1000
    hours = total_seconds // 3600
    minutes = (total_seconds % 3600) // 60
    seconds = total_seconds % 60
    if hours > 0:
        return f"{hours}:{minutes:02d}:{seconds:02d}"
    return f"{minutes:02d}:{seconds:02d}"


def format_duration_text(duration_sec: float) -> str:
    """秒数 → '4分钟 55秒' 格式"""
    minutes = int(duration_sec // 60)
    seconds = int(duration_sec % 60)
    if minutes > 0 and seconds > 0:
        return f"{minutes}分钟 {seconds}秒"
    elif minutes > 0:
        return f"{minutes}分钟"
    else:
        return f"{seconds}秒"


def format_header_datetime() -> str:
    """生成飞书妙记头部日期格式：2026年3月28日 下午 5:45"""
    now = datetime.now()
    period = "上午" if now.hour < 12 else "下午"
    display_hour = now.hour if now.hour <= 12 else now.hour - 12
    if display_hour == 0:
        display_hour = 12
    return f"{now.year}年{now.month}月{now.day}日 {period} {display_hour}:{now.minute:02d}"


def parse_and_format(results: list[dict], audio_path: str, duration_sec: float,
                     speaker_mapping: dict[int, str] = None, scene: str = "未指定",
                     corrections: list[tuple[str, str]] = None) -> str:
    """
    把 FunASR 的原始结果转成飞书妙记格式。

    FunASR 返回的 results 是一个列表，通常只有一个元素（整段音频的结果）。
    每个元素包含:
    - "text": 完整转写文本
    - "timestamp": 每个字/词的时间戳 [[start_ms, end_ms], ...]
    - "sentence_info": 按句子切分的信息（如果有 VAD + SPK）
      每句: {"text": "...", "start": ms, "end": ms, "spk": 0}
    """
    if not results:
        return "（无转写结果）\n"

    result = results[0]  # 通常只有一个

    # 收集所有说话人标签
    speakers = set()
    sentences = []

    # FunASR 带 spk_model 时，结果在 sentence_info 里按句子分好了
    if "sentence_info" in result:
        for sent in result["sentence_info"]:
            spk_id = sent.get("spk", 0)
            if speaker_mapping and spk_id in speaker_mapping:
                spk_label = speaker_mapping[spk_id]
            else:
                spk_label = f"说话人{spk_id + 1}"
            speakers.add(spk_label)
            sentences.append({
                "start_ms": sent["start"],
                "end_ms": sent["end"],
                "speaker": spk_label,
                "text": sent["text"],
            })
    else:
        text = result.get("text", "")
        sentences.append({
            "start_ms": 0,
            "end_ms": int(duration_sec * 1000),
            "speaker": "说话人1",
            "text": text,
        })
        speakers.add("说话人1")

    # ---- 纠错：在合并之前对每段 text 做替换 ----
    if corrections:
        for sent in sentences:
            sent["text"] = apply_corrections(sent["text"], corrections)

    # ---- 合并同一说话人连续的短句 ----
    # FunASR 的 VAD 切分粒度很细，同一个人连续说的话可能被切成很多小段
    # 合并它们让阅读更自然，间隔 > 2秒 或换人时才换行
    merged = []
    for sent in sentences:
        if (merged
            and merged[-1]["speaker"] == sent["speaker"]
            and sent["start_ms"] - merged[-1]["end_ms"] < 2000):  # 2秒内算连续
            merged[-1]["text"] += sent["text"]
            merged[-1]["end_ms"] = sent["end_ms"]
        else:
            merged.append(dict(sent))  # 拷贝一份，不改原始数据

    # ---- 生成飞书妙记格式 ----
    header_datetime = format_header_datetime()
    duration_text = format_duration_text(duration_sec)
    speaker_list = ", ".join(sorted(speakers))

    # 检查是否有"疑似"说话人
    uncertain = [s for s in sorted(speakers) if s.startswith("疑似-")]

    lines = [
        f"{header_datetime}|{duration_text}",
        f"转写引擎: funasr_local (paraformer-zh) | 声纹识别: {speaker_list}",
    ]
    if uncertain:
        lines.append(f"⚠ 说话人识别存在不确定项，请核实：{', '.join(uncertain)}")
    lines += [
        "",
        "文字记录:",
    ]

    for sent in merged:
        ts = format_timestamp_feishu(sent["start_ms"])
        lines.append("")  # 段间空行
        lines.append(f"{sent['speaker']} {ts}")
        lines.append(sent["text"])

    return "\n".join(lines) + "\n"


# ============================================================
# 4. 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="vox-catcher: 音频文件 → FunASR本地转写 → 飞书妙记格式"
    )
    parser.add_argument("audio_file", help="音频文件路径（支持 wav/mp3/m4a/flac 等）")
    parser.add_argument(
        "--output-dir", "-o",
        default=None,
        help="输出目录（默认: 从配置读取）"
    )
    parser.add_argument(
        "--keep-temp",
        action="store_true",
        help="保留预处理的临时文件（调试用）"
    )
    parser.add_argument(
        "--scene", "-s",
        default=None,
        help="场景名（meeting/diary/...），自动从目录名推断，也可手动指定"
    )
    parser.add_argument(
        "--no-voiceprint",
        action="store_true",
        help="跳过声纹识别（即使声纹库不为空）"
    )
    args = parser.parse_args()

    # 检查输入文件
    audio_path = os.path.abspath(args.audio_file)
    if not os.path.isfile(audio_path):
        print(f"[错误] 找不到文件: {audio_path}")
        sys.exit(1)

    print(f"[开始] 处理: {audio_path}")

    # 加载全局配置
    config = load_config()

    # 场景检测：优先用命令行参数，否则从目录名推断
    if args.scene:
        scene = args.scene
    else:
        parent_dir = os.path.basename(os.path.dirname(audio_path))
        known_scenes = {"meeting", "chat", "diary", "private", "other"}
        scene = parent_dir if parent_dir in known_scenes else config.get("default_scene", "other")
    print(f"[场景] {scene}")

    # 加载场景配置（覆盖全局配置）
    config = load_scene_config(scene, config)

    # 加载纠错词典
    corrections = load_corrections(config.get("correction_dict", ""))

    # 加载热词
    hotword_str = load_hotwords(config.get("hotword_file", ""))

    # 确定输出目录
    if args.output_dir:
        output_dir = os.path.abspath(args.output_dir)
    else:
        output_config = config.get("output", {})
        if isinstance(output_config, dict) and "dir" in output_config:
            output_dir = expand_path(output_config["dir"])
        else:
            output_dir = expand_path(config.get("output_dir", "")) or os.path.join(PROJECT_DIR, "output")
    os.makedirs(output_dir, exist_ok=True)

    stem = Path(audio_path).stem

    # 预处理
    with tempfile.TemporaryDirectory() as temp_dir:
        preprocessed = preprocess_audio(audio_path, temp_dir, scene_config=config)
        duration_sec = get_audio_duration(preprocessed)

        # 转写（传入热词）
        results = transcribe(preprocessed, hotword_str=hotword_str, scene_config=config)

        # 如果需要调试，打印原始结果
        if args.keep_temp:
            raw_path = os.path.join(output_dir, f"{stem}_raw.json")
            with open(raw_path, "w", encoding="utf-8") as f:
                json.dump(
                    results, f, ensure_ascii=False, indent=2,
                    default=lambda o: int(o) if hasattr(o, 'item') else str(o)
                )
            print(f"[调试] 原始结果已保存: {raw_path}")

    # 声纹识别：把匿名 spk_id 映射成真实姓名
    speaker_mapping = None
    threshold = config.get("voiceprint_threshold", 0.55)
    if not args.no_voiceprint and results and "sentence_info" in results[0]:
        try:
            from voiceprint import identify as vp_identify, load_voiceprint_library
            library = load_voiceprint_library(scene)
            if library:
                print(f"[声纹] 开始识别（库中有 {len(library)} 人: {', '.join(library.keys())}）")
                speaker_mapping = vp_identify(
                    audio_path, results[0]["sentence_info"], scene,
                    threshold=threshold,
                )
                print(f"[声纹] 映射结果: {speaker_mapping}")
            else:
                print(f"[声纹] 场景 {scene} 声纹库为空，跳过")
        except Exception as e:
            print(f"[声纹] 识别失败（不影响转写）: {e}")

    # 格式化输出（飞书妙记格式，含纠错）
    transcript = parse_and_format(
        results, audio_path, duration_sec,
        speaker_mapping=speaker_mapping, scene=scene,
        corrections=corrections,
    )

    # 输出文件名：{YYYYMMDD}_{scene}_{stem}_{duration}min.txt
    date_str = datetime.now().strftime("%Y%m%d")
    duration_min = int(round(duration_sec / 60))
    output_filename = f"{date_str}_{scene}_{stem}_{duration_min}min.txt"
    output_path = os.path.join(output_dir, output_filename)
    orig_path = output_path + ".orig"

    # 纠错 diff 检测：如果 .orig 存在且输出文件被用户编辑过，提取修正建议
    if os.path.isfile(orig_path) and os.path.isfile(output_path):
        detect_corrections_from_diff(orig_path, output_path)

    # 保存 .orig 副本（原始转写，供后续 diff 对比）
    with open(orig_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    # 保存正式输出
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(transcript)

    print(f"[完成] 转写结果: {output_path}")
    print(f"       总行数: {len(transcript.splitlines())}")


if __name__ == "__main__":
    main()
