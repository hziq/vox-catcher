#!/usr/bin/env python3
"""
vox-catcher / watcher.py — 文件监控守护进程

用法：python3.12 watcher.py                    # 前台运行，Ctrl+C 停止
     python3.12 watcher.py --scan-existing     # 启动时处理已有未转写文件

功能：监控 ~/AudioInbox/ 下所有场景子目录，检测到新音频文件后：
     1. 等待文件写入完成（iCloud 同步可能有延迟）
     2. 从目录名推断场景
     3. 调用 pipeline.py 转写
     4. 发送 macOS 通知

依赖：pip3.12 install watchdog --break-system-packages
     brew install terminal-notifier
"""

import argparse
import json
import logging
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
import queue
from threading import Thread, Timer

from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler


# ============================================================
# 配置
# ============================================================

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".wma", ".opus"}

# 文件稳定性检测：连续 N 次检查文件大小不变才认为写入完成
# iCloud 同步大文件可能需要较长时间，所以间隔设长一些
STABILITY_CHECK_INTERVAL = 2.0   # 每次检查间隔（秒）
STABILITY_CHECK_COUNT = 3        # 连续不变次数

# pipeline.py 路径（和 watcher.py 同目录）
PIPELINE_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pipeline.py")
PYTHON = "python3.12"

# 已处理文件记录（避免重复处理，重启后仍然有效）
PROCESSED_RECORD_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "logs", "processed.json"
)


# 处理队列：确保同一时间只有一个 pipeline 进程在跑，避免内存爆炸
_process_queue: queue.Queue = queue.Queue()


# ============================================================
# 日志设置
# ============================================================

def setup_logging():
    log_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs")
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[
            logging.StreamHandler(),
            logging.FileHandler(os.path.join(log_dir, "watcher.log"), encoding="utf-8"),
        ],
    )
    return logging.getLogger("watcher")

logger = setup_logging()


# ============================================================
# 已处理文件记录
# ============================================================

def load_processed() -> set:
    if os.path.exists(PROCESSED_RECORD_FILE):
        try:
            with open(PROCESSED_RECORD_FILE, "r") as f:
                return set(json.load(f))
        except (json.JSONDecodeError, IOError):
            return set()
    return set()

def save_processed(processed: set):
    os.makedirs(os.path.dirname(PROCESSED_RECORD_FILE), exist_ok=True)
    with open(PROCESSED_RECORD_FILE, "w") as f:
        json.dump(sorted(processed), f, ensure_ascii=False, indent=2)


# ============================================================
# macOS 通知
# ============================================================

def notify(title: str, message: str, sound: str = "default"):
    """用 terminal-notifier 发送 macOS 通知"""
    try:
        subprocess.run(
            ["terminal-notifier", "-title", title, "-message", message,
             "-sound", sound, "-group", "vox-catcher"],
            capture_output=True, timeout=5,
        )
    except FileNotFoundError:
        logger.warning("terminal-notifier 未安装，跳过通知")
    except Exception as e:
        logger.warning(f"通知发送失败: {e}")


# ============================================================
# 文件稳定性检测
# ============================================================
# 为什么需要：iCloud 同步文件时，文件会先以 0 字节出现然后逐渐写入
# 直接处理还没写完的文件会导致转写失败或结果不完整

def wait_for_stable(filepath: str) -> bool:
    """等待文件写入完成。返回 True=稳定，False=超时或文件消失"""
    logger.info(f"等待文件写入完成: {os.path.basename(filepath)}")
    last_size = -1
    stable_count = 0
    for attempt in range(60):  # 最多等 120 秒
        if not os.path.exists(filepath):
            logger.warning(f"文件消失: {filepath}")
            return False
        current_size = os.path.getsize(filepath)
        if current_size == 0:  # iCloud 占位，还没开始写入
            time.sleep(STABILITY_CHECK_INTERVAL)
            continue
        if current_size == last_size:
            stable_count += 1
            if stable_count >= STABILITY_CHECK_COUNT:
                logger.info(f"文件稳定: {current_size} bytes")
                return True
        else:
            stable_count = 0
        last_size = current_size
        time.sleep(STABILITY_CHECK_INTERVAL)
    logger.warning(f"等待文件稳定超时: {filepath}")
    return False


def detect_scene(filepath: str) -> str:
    """从目录名推断场景：~/AudioInbox/meeting/xxx.mp3 → 'meeting'"""
    parent_dir = os.path.basename(os.path.dirname(filepath))
    known_scenes = {"meeting", "chat", "diary", "private", "other"}
    return parent_dir if parent_dir in known_scenes else "other"


# ============================================================
# 处理新音频文件
# ============================================================

def process_audio(filepath: str, processed: set):
    """处理一个新检测到的音频文件"""
    abs_path = os.path.abspath(filepath)
    if abs_path in processed:
        return

    # 跳过 iCloud 占位文件（.xxx.icloud）
    basename = os.path.basename(filepath)
    if basename.startswith(".") and basename.endswith(".icloud"):
        return

    ext = os.path.splitext(filepath)[1].lower()
    if ext not in AUDIO_EXTENSIONS:
        return

    scene = detect_scene(filepath)
    logger.info(f"检测到新音频: {basename} [场景: {scene}]")

    if not wait_for_stable(filepath):
        notify("转写失败", f"文件写入超时: {basename}")
        return

    logger.info(f"开始转写: {basename}")
    notify("开始转写", f"[{scene}] {basename}")
    start_time = time.time()

    try:
        # 不传 --output-dir，让 pipeline 从场景配置读取输出目录
        result = subprocess.run(
            [PYTHON, PIPELINE_SCRIPT, abs_path, "--scene", scene],
            capture_output=True, text=True, timeout=1800,  # 30 分钟超时
        )
        elapsed = time.time() - start_time

        if result.returncode == 0:
            # 从 pipeline 输出中提取转写结果路径
            transcript_path = ""
            for line in result.stdout.strip().split("\n"):
                if line.startswith("[完成] 转写结果:"):
                    transcript_path = line.split(":", 1)[1].strip()
                    break
            transcript_name = os.path.basename(transcript_path) if transcript_path else "unknown"
            logger.info(f"转写完成: {basename} ({elapsed:.0f}秒) → {transcript_name}")

            # 通知消息：meeting 场景追加后续命令提示
            msg = f"[{scene}] {basename}\n耗时 {elapsed:.0f}秒\n→ {transcript_name}"
            # 从场景配置读取 post_actions
            post_hint = ""
            scene_config_path = os.path.join(os.path.dirname(PIPELINE_SCRIPT), "scenes", f"{scene}.yaml")
            if transcript_path and os.path.isfile(scene_config_path):
                try:
                    import yaml
                    with open(scene_config_path, "r", encoding="utf-8") as f:
                        sc = yaml.safe_load(f) or {}
                    actions = sc.get("post_actions", [])
                    if actions:
                        post_hint = actions[0].get("command", "").replace("{transcript_path}", transcript_path)
                except Exception:
                    pass
            if post_hint:
                msg += f"\n→ {post_hint}"
                logger.info(f"后续命令: {post_hint}")
            notify("转写完成 ✓", msg)
        else:
            logger.error(f"转写失败: {basename}\n{result.stderr[-500:]}")
            notify("转写失败 ✗", f"[{scene}] {basename}")

    except subprocess.TimeoutExpired:
        logger.error(f"转写超时: {basename}")
        notify("转写超时", f"[{scene}] {basename}")
    except Exception as e:
        logger.error(f"转写异常: {basename}: {e}")
        notify("转写异常", f"[{scene}] {str(e)[:80]}")

    # 标记已处理（无论成败都标记，避免反复重试失败文件）
    processed.add(abs_path)
    save_processed(processed)


# ============================================================
# 处理队列工作线程
# ============================================================

def _queue_worker(processed: set):
    """从队列中逐个取文件处理，确保同一时间只跑一个 pipeline"""
    while True:
        filepath = _process_queue.get()
        try:
            process_audio(filepath, processed)
        except Exception as e:
            logger.error(f"处理异常: {filepath}: {e}")
        finally:
            _process_queue.task_done()


# ============================================================
# Watchdog 事件处理
# ============================================================

class AudioFileHandler(FileSystemEventHandler):
    """
    监听文件创建和移动事件。
    也监听移动是因为 iCloud 会先写临时位置再 move 到最终位置。
    用 Timer 做防抖：同一文件短时间内多次触发只处理一次。
    """
    def __init__(self, processed: set):
        super().__init__()
        self.processed = processed
        self._pending_timers: dict[str, Timer] = {}
        self._debounce_seconds = 3.0

    def _schedule_process(self, filepath: str):
        abs_path = os.path.abspath(filepath)
        if abs_path in self.processed:
            return
        ext = os.path.splitext(filepath)[1].lower()
        if ext not in AUDIO_EXTENSIONS:
            return
        # 取消之前的 timer（防抖）
        if abs_path in self._pending_timers:
            self._pending_timers[abs_path].cancel()
        timer = Timer(self._debounce_seconds, self._enqueue, args=(filepath,))
        timer.daemon = True
        timer.start()
        self._pending_timers[abs_path] = timer

    def _enqueue(self, filepath: str):
        """防抖结束后放入队列（而不是直接处理）"""
        abs_path = os.path.abspath(filepath)
        if abs_path not in self.processed:
            logger.info(f"加入处理队列: {os.path.basename(filepath)} (队列中 {_process_queue.qsize()} 个)")
            _process_queue.put(filepath)

    def on_created(self, event):
        if not event.is_directory:
            self._schedule_process(event.src_path)

    def on_moved(self, event):
        if not event.is_directory:
            self._schedule_process(event.dest_path)


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="vox-catcher: 文件监控守护进程")
    parser.add_argument("--watch-dir", default=os.path.expanduser("~/AudioInbox"),
                        help="监控目录（默认: ~/AudioInbox）")
    parser.add_argument("--scan-existing", action="store_true",
                        help="启动时扫描已有文件并处理未转写的")
    args = parser.parse_args()

    watch_dir = os.path.abspath(args.watch_dir)
    if not os.path.isdir(watch_dir):
        logger.error(f"监控目录不存在: {watch_dir}")
        sys.exit(1)
    if not os.path.isfile(PIPELINE_SCRIPT):
        logger.error(f"找不到 pipeline.py: {PIPELINE_SCRIPT}")
        sys.exit(1)

    processed = load_processed()
    logger.info(f"已处理文件数: {len(processed)}")

    # 可选：启动时扫描已有未处理文件
    if args.scan_existing:
        logger.info("扫描已有文件...")
        for root, dirs, files in os.walk(watch_dir):
            for fname in files:
                fpath = os.path.join(root, fname)
                ext = os.path.splitext(fname)[1].lower()
                if ext in AUDIO_EXTENSIONS and os.path.abspath(fpath) not in processed:
                    logger.info(f"发现未处理: {fname}")
                    process_audio(fpath, processed)

    # 启动处理队列的工作线程（daemon=True 随主进程退出）
    worker = Thread(target=_queue_worker, args=(processed,), daemon=True)
    worker.start()

    handler = AudioFileHandler(processed)
    observer = Observer()
    observer.schedule(handler, watch_dir, recursive=True)
    observer.start()

    logger.info(f"开始监控: {watch_dir}")
    logger.info("按 Ctrl+C 停止")
    notify("Vox Catcher", f"开始监控 {watch_dir}")

    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("停止监控")
        observer.stop()
    observer.join()
    logger.info("已退出")


if __name__ == "__main__":
    main()
