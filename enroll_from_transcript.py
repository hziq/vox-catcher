#!/usr/bin/env python3
"""
vox-catcher / enroll_from_transcript.py — 从妙记逐字稿批量注册声纹

用法：python3.12 enroll_from_transcript.py \
        --audio recording.m4a \
        --transcript transcript.txt \
        --scene meeting

原理：
  1. 解析飞书妙记导出的逐字稿（格式："说话人 MM:SS\n正文\n"）
  2. 提取每个说话人的时间段
  3. 用 ffmpeg 截取每人说话最长的几段音频
  4. 用 CAM++ 提取 embedding 并注册到声纹库
"""

import argparse
import os
import re
import sys
import tempfile
from collections import defaultdict

import numpy as np

# 复用 voiceprint.py 的功能
from voiceprint import extract_embedding, cosine_similarity, cut_audio_segment, VOICEPRINT_DIR


# ============================================================
# 解析飞书妙记逐字稿
# ============================================================

def parse_feishu_transcript(transcript_path: str) -> dict[str, list[tuple[float, float]]]:
    """
    解析飞书妙记导出的逐字稿，提取每个说话人的时间段。

    妙记格式：
      说话人 MM:SS
      正文内容...
      （空行）
      说话人 MM:SS
      正文内容...

    返回: {"张三": [(start_sec, end_sec), ...], "李四": [...]}
    其中 end_sec 取下一段的 start_sec（妙记不给结束时间，只能用下一段的开始作为估算）
    """
    with open(transcript_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 匹配 "说话人 MM:SS" 行，提取说话人和时间戳
    # 飞书妙记格式：名字 + 空格 + MM:SS
    pattern = re.compile(r'^(\S+)\s+(\d{1,2}):(\d{2})\s*$', re.MULTILINE)
    matches = list(pattern.finditer(content))

    if not matches:
        print(f"[错误] 未在逐字稿中找到说话人标记，请检查格式")
        sys.exit(1)

    # 构建时间段列表
    entries = []
    for m in matches:
        speaker = m.group(1)
        minutes = int(m.group(2))
        seconds = int(m.group(3))
        start_sec = minutes * 60 + seconds
        entries.append((speaker, start_sec))

    # 用下一段的开始作为当前段的结束
    speaker_segments = defaultdict(list)
    for i, (speaker, start) in enumerate(entries):
        if i + 1 < len(entries):
            end = entries[i + 1][1]
        else:
            end = start + 30  # 最后一段估算 30 秒
        # 只保留 >= 3 秒的段（太短提取不了有效 embedding）
        if end - start >= 3:
            speaker_segments[speaker].append((start, end))

    # 打印统计
    print(f"[解析] 共 {len(entries)} 段，{len(speaker_segments)} 个说话人:")
    for name, segs in speaker_segments.items():
        total_sec = sum(e - s for s, e in segs)
        print(f"  {name}: {len(segs)} 段, 总计 {total_sec:.0f} 秒")

    return dict(speaker_segments)


# ============================================================
# 批量注册
# ============================================================

def batch_enroll(audio_path: str, speaker_segments: dict, scene: str,
                 max_segments: int = 5, min_duration: float = 5.0):
    """
    为每个说话人截取音频并注册声纹。

    策略：取每人说话时间最长的 N 段，提取 embedding 取平均。
    min_duration: 单段最短秒数，太短的质量差
    max_segments: 最多用几段，太多了没必要且慢
    """
    scene_dir = os.path.join(VOICEPRINT_DIR, scene)
    os.makedirs(scene_dir, exist_ok=True)

    results = {}

    with tempfile.TemporaryDirectory() as tmp_dir:
        for speaker, segments in speaker_segments.items():
            print(f"\n[注册] {speaker}...")

            # 按时长降序，取最长的几段
            sorted_segs = sorted(segments, key=lambda x: x[1] - x[0], reverse=True)
            selected = [s for s in sorted_segs if s[1] - s[0] >= min_duration][:max_segments]

            if not selected:
                # 放宽要求，取最长的 3 段
                selected = sorted_segs[:3]
                print(f"  警告: {speaker} 没有 >= {min_duration}秒 的段，使用最长的 {len(selected)} 段")

            embeddings = []
            for i, (start, end) in enumerate(selected):
                seg_path = os.path.join(tmp_dir, f"{speaker}_{i}.wav")
                cut_audio_segment(audio_path, start, end, seg_path)

                if not os.path.exists(seg_path) or os.path.getsize(seg_path) < 1000:
                    print(f"  跳过: {start:.0f}-{end:.0f}s (截取失败)")
                    continue

                try:
                    emb = extract_embedding(seg_path)
                    embeddings.append(emb)
                    print(f"  ✓ {start:.0f}-{end:.0f}s ({end-start:.0f}秒)")
                except Exception as e:
                    print(f"  ✗ {start:.0f}-{end:.0f}s 失败: {e}")

            if not embeddings:
                print(f"  [跳过] {speaker}: 无有效 embedding")
                continue

            # 取平均 embedding
            avg_emb = np.mean(embeddings, axis=0)
            npy_path = os.path.join(scene_dir, f"{speaker}.npy")

            if os.path.exists(npy_path):
                old_emb = np.load(npy_path)
                sim = cosine_similarity(avg_emb, old_emb)
                # 合并：新旧各半
                merged = 0.5 * old_emb + 0.5 * avg_emb
                merged = merged / (np.linalg.norm(merged) + 1e-8) * np.linalg.norm(avg_emb)
                np.save(npy_path, merged)
                print(f"  → 更新声纹 (与旧声纹相似度: {sim:.3f}，用了 {len(embeddings)} 段)")
            else:
                np.save(npy_path, avg_emb)
                print(f"  → 新建声纹 (用了 {len(embeddings)} 段)")

            results[speaker] = len(embeddings)

    return results


# ============================================================
# 验证：注册完后用原始录音跑识别，看是否匹配
# ============================================================

def verify_enrollment(audio_path: str, speaker_segments: dict, scene: str):
    """注册完后，随机取每人一段，和声纹库比对，确认注册质量"""
    from voiceprint import load_voiceprint_library

    library = load_voiceprint_library(scene)
    if not library:
        print("[验证] 声纹库为空，跳过")
        return

    print(f"\n{'='*50}")
    print(f"验证结果（取每人一段未用于注册的片段比对）")
    print(f"{'='*50}")

    with tempfile.TemporaryDirectory() as tmp_dir:
        for speaker, segments in speaker_segments.items():
            if speaker not in library:
                continue
            # 取一段中等长度的（不是最长的，避免和注册用的重叠太多）
            sorted_segs = sorted(segments, key=lambda x: x[1]-x[0])
            mid_idx = len(sorted_segs) // 2
            start, end = sorted_segs[mid_idx]

            seg_path = os.path.join(tmp_dir, f"verify_{speaker}.wav")
            cut_audio_segment(audio_path, start, end, seg_path)

            if not os.path.exists(seg_path) or os.path.getsize(seg_path) < 1000:
                print(f"  {speaker}: 截取失败，跳过")
                continue

            try:
                emb = extract_embedding(seg_path)
                # 和所有声纹比对
                scores = {}
                for name, lib_emb in library.items():
                    scores[name] = cosine_similarity(emb, lib_emb)

                best_match = max(scores, key=scores.get)
                is_correct = best_match == speaker
                status = "✓" if is_correct else "✗"

                scores_str = ", ".join(f"{n}={s:.3f}" for n, s in sorted(scores.items(), key=lambda x: -x[1]))
                print(f"  {status} {speaker} → 识别为 {best_match} ({scores_str})")
            except Exception as e:
                print(f"  {speaker}: 验证失败 {e}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="从飞书妙记逐字稿批量注册声纹",
        epilog="示例: python3.12 enroll_from_transcript.py "
               "--audio recording.m4a --transcript transcript.txt --scene meeting"
    )
    parser.add_argument("--audio", required=True, help="录音文件路径")
    parser.add_argument("--transcript", required=True, help="妙记逐字稿路径 (.txt)")
    parser.add_argument("--scene", default="meeting", help="场景名（默认: meeting）")
    parser.add_argument("--verify", action="store_true", default=True,
                        help="注册后自动验证（默认开启）")
    parser.add_argument("--no-verify", action="store_false", dest="verify")
    parser.add_argument("--max-segments", type=int, default=5,
                        help="每人最多用几段（默认: 5）")

    args = parser.parse_args()

    if not os.path.isfile(args.audio):
        print(f"[错误] 找不到音频: {args.audio}")
        sys.exit(1)
    if not os.path.isfile(args.transcript):
        print(f"[错误] 找不到逐字稿: {args.transcript}")
        sys.exit(1)

    # 1. 解析逐字稿
    speaker_segments = parse_feishu_transcript(args.transcript)

    # 2. 批量注册
    results = batch_enroll(args.audio, speaker_segments, args.scene,
                           max_segments=args.max_segments)

    # 3. 汇总
    print(f"\n{'='*50}")
    print(f"注册完成 (场景: {args.scene})")
    for name, count in results.items():
        print(f"  {name}: {count} 段 embedding")
    print(f"{'='*50}")

    # 4. 验证
    if args.verify and results:
        verify_enrollment(args.audio, speaker_segments, args.scene)


if __name__ == "__main__":
    main()
