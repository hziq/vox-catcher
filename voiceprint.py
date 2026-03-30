#!/usr/bin/env python3
"""
vox-catcher / voiceprint.py — 声纹管理

用法：
  python3.12 voiceprint.py enroll 张三 audio.wav meeting     # 注册声纹
  python3.12 voiceprint.py list [scene]                       # 列出声纹库
  python3.12 voiceprint.py identify audio.wav raw.json meeting # 识别说话人
  python3.12 voiceprint.py compare a.wav b.wav                # 比较两段音频相似度

原理：用 CAM++ 提取 192 维 speaker embedding，余弦相似度比对
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import numpy as np
from pathlib import Path

# 声纹库根目录
VOICEPRINT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "voiceprints")
# 相似度阈值：高于此值认为是同一人
SIMILARITY_THRESHOLD = 0.55
# Python 解释器
PYTHON = "python3.12"


# ============================================================
# 模型加载（懒加载，只初始化一次）
# ============================================================

_sv_model = None

def _get_model():
    """懒加载 CAM++ 模型，避免每次调用都重新加载"""
    global _sv_model
    if _sv_model is None:
        from funasr import AutoModel
        _sv_model = AutoModel(model="cam++", disable_update=True)
        print("[声纹] CAM++ 模型加载完成")
    return _sv_model


def extract_embedding(audio_path: str) -> np.ndarray:
    """从音频文件提取 192 维 speaker embedding"""
    model = _get_model()
    res = model.generate(input=audio_path)
    emb = res[0]["spk_embedding"]
    # torch.Tensor → numpy, shape (1, 192) → (192,)
    return emb.numpy().flatten()


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """计算两个向量的余弦相似度"""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def cut_audio_segment(audio_path: str, start_sec: float, end_sec: float, output_path: str):
    """用 ffmpeg 截取音频片段"""
    subprocess.run(
        ["ffmpeg", "-y", "-i", audio_path,
         "-ss", str(start_sec), "-to", str(end_sec),
         "-ar", "16000", "-ac", "1", "-f", "wav", output_path],
        capture_output=True, timeout=30,
    )


# ============================================================
# 注册声纹
# ============================================================

def enroll(name: str, audio_path: str, scene: str):
    """
    注册声纹：提取 embedding 存为 .npy
    多次注册同一人时取加权平均（新样本权重更高）
    """
    scene_dir = os.path.join(VOICEPRINT_DIR, scene)
    os.makedirs(scene_dir, exist_ok=True)
    npy_path = os.path.join(scene_dir, f"{name}.npy")

    new_emb = extract_embedding(audio_path)

    if os.path.exists(npy_path):
        # 已有声纹，加权平均（新样本权重 0.3，历史权重 0.7）
        old_emb = np.load(npy_path)
        merged = 0.7 * old_emb + 0.3 * new_emb
        # 重新归一化
        merged = merged / (np.linalg.norm(merged) + 1e-8) * np.linalg.norm(new_emb)
        np.save(npy_path, merged)
        sim = cosine_similarity(old_emb, new_emb)
        print(f"[声纹] 更新 {name} (场景: {scene})，与旧声纹相似度: {sim:.3f}")
    else:
        np.save(npy_path, new_emb)
        print(f"[声纹] 注册 {name} (场景: {scene})，embedding shape: {new_emb.shape}")


# ============================================================
# 识别说话人
# ============================================================

def load_voiceprint_library(scene: str) -> dict[str, np.ndarray]:
    """加载场景声纹库，返回 {姓名: embedding}"""
    scene_dir = os.path.join(VOICEPRINT_DIR, scene)
    if not os.path.isdir(scene_dir):
        return {}
    library = {}
    for f in os.listdir(scene_dir):
        if f.endswith(".npy"):
            name = f[:-4]  # 去掉 .npy
            library[name] = np.load(os.path.join(scene_dir, f))
    return library


def identify(audio_path: str, sentence_info: list[dict], scene: str,
             threshold: float = SIMILARITY_THRESHOLD,
             high_threshold: float = 0.75) -> dict[int, str]:
    """
    识别说话人：把匿名 spk_id 映射成真实姓名。

    防重逻辑：按置信度从高到低分配，同一真实姓名不会被映射到多个 spk_id。
    置信度分层：>=0.75 高（自动映射），0.55-0.75 中（疑似），<0.55 低（未知）。
    """
    library = load_voiceprint_library(scene)
    if not library:
        print(f"[声纹] 场景 {scene} 声纹库为空，跳过识别")
        return {}

    # 按 spk_id 分组，找每人说话最长的段
    from collections import defaultdict
    spk_segments = defaultdict(list)
    for sent in sentence_info:
        spk_id = sent.get("spk", 0)
        start_ms = sent["start"]
        end_ms = sent["end"]
        duration = end_ms - start_ms
        spk_segments[spk_id].append((start_ms, end_ms, duration))

    # 第一步：提取每个 spk_id 的 embedding，计算与声纹库所有人的相似度
    # all_candidates: [(spk_id, {name: sim, ...}), ...]
    all_candidates = []

    with tempfile.TemporaryDirectory() as tmp_dir:
        for spk_id, segments in spk_segments.items():
            segments.sort(key=lambda x: x[2], reverse=True)
            top_segments = segments[:3]

            seg_files = []
            for i, (start_ms, end_ms, _) in enumerate(top_segments):
                seg_path = os.path.join(tmp_dir, f"spk{spk_id}_seg{i}.wav")
                cut_audio_segment(audio_path, start_ms / 1000, end_ms / 1000, seg_path)
                if os.path.exists(seg_path) and os.path.getsize(seg_path) > 1000:
                    seg_files.append(seg_path)

            if not seg_files:
                all_candidates.append((spk_id, {}))
                continue

            embeddings = []
            for sf in seg_files:
                try:
                    emb = extract_embedding(sf)
                    embeddings.append(emb)
                except Exception as e:
                    print(f"[声纹] 提取 spk{spk_id} embedding 失败: {e}")

            if not embeddings:
                all_candidates.append((spk_id, {}))
                continue

            avg_emb = np.mean(embeddings, axis=0)

            # 和声纹库所有人计算相似度
            scores = {}
            for name, lib_emb in library.items():
                scores[name] = cosine_similarity(avg_emb, lib_emb)
            all_candidates.append((spk_id, scores))

    # 第二步：按最高相似度降序排列，防重分配
    all_candidates.sort(
        key=lambda x: max(x[1].values()) if x[1] else -1, reverse=True
    )

    assigned_names = set()  # 已被映射的真实姓名
    mapping = {}
    unknown_counter = 0

    for spk_id, scores in all_candidates:
        if not scores:
            unknown_counter += 1
            mapping[spk_id] = f"未知-{unknown_counter}"
            print(f"[声纹] spk{spk_id} → 未知-{unknown_counter} (无法提取 embedding)")
            continue

        # 在未被占用的人中找最佳匹配
        available = {n: s for n, s in scores.items() if n not in assigned_names}
        if not available:
            unknown_counter += 1
            mapping[spk_id] = f"未知-{unknown_counter}"
            print(f"[声纹] spk{spk_id} → 未知-{unknown_counter} (所有候选已被占用)")
            continue

        best_name = max(available, key=available.get)
        best_sim = available[best_name]

        if best_sim >= high_threshold:
            # 高置信度：自动映射
            mapping[spk_id] = best_name
            assigned_names.add(best_name)
            print(f"[声纹] spk{spk_id} → {best_name} ✓ (相似度: {best_sim:.3f})")
        elif best_sim >= threshold:
            # 中置信度：疑似
            mapping[spk_id] = f"疑似-{best_name}"
            assigned_names.add(best_name)  # 疑似也占位
            print(f"[声纹] spk{spk_id} → 疑似-{best_name} (相似度: {best_sim:.3f})")
        else:
            # 低置信度：未知
            unknown_counter += 1
            mapping[spk_id] = f"未知-{unknown_counter}"
            print(f"[声纹] spk{spk_id} → 未知-{unknown_counter} (最高相似度: {best_sim:.3f} < {threshold})")

    return mapping


# ============================================================
# 列出声纹库
# ============================================================

def list_speakers(scene: str = None):
    """列出已注册的声纹"""
    if scene:
        scenes = [scene]
    else:
        if not os.path.isdir(VOICEPRINT_DIR):
            print("[声纹] 声纹库为空")
            return
        scenes = [d for d in os.listdir(VOICEPRINT_DIR)
                  if os.path.isdir(os.path.join(VOICEPRINT_DIR, d))]

    for s in sorted(scenes):
        scene_dir = os.path.join(VOICEPRINT_DIR, s)
        if not os.path.isdir(scene_dir):
            continue
        names = [f[:-4] for f in os.listdir(scene_dir) if f.endswith(".npy")]
        if names:
            print(f"[{s}] {len(names)} 人: {', '.join(sorted(names))}")
        else:
            print(f"[{s}] 空")


def compare_audio(path_a: str, path_b: str):
    """比较两段音频的说话人相似度（调试用）"""
    emb_a = extract_embedding(path_a)
    emb_b = extract_embedding(path_b)
    sim = cosine_similarity(emb_a, emb_b)
    print(f"相似度: {sim:.4f}  {'✓ 同一人' if sim >= SIMILARITY_THRESHOLD else '✗ 不同人'}")


# ============================================================
# CLI
# ============================================================

def main():
    parser = argparse.ArgumentParser(description="vox-catcher: 声纹管理")
    sub = parser.add_subparsers(dest="command")

    # enroll
    p_enroll = sub.add_parser("enroll", help="注册声纹")
    p_enroll.add_argument("name", help="说话人姓名")
    p_enroll.add_argument("audio", help="音频文件路径（建议30-60秒单人说话）")
    p_enroll.add_argument("scene", help="场景名（meeting/counseling/...）")

    # list
    p_list = sub.add_parser("list", help="列出声纹库")
    p_list.add_argument("scene", nargs="?", default=None, help="场景名（不填列出全部）")

    # identify
    p_id = sub.add_parser("identify", help="识别说话人")
    p_id.add_argument("audio", help="原始音频文件")
    p_id.add_argument("raw_json", help="pipeline 输出的 raw.json")
    p_id.add_argument("scene", help="场景名")
    p_id.add_argument("--threshold", type=float, default=SIMILARITY_THRESHOLD)

    # compare
    p_cmp = sub.add_parser("compare", help="比较两段音频相似度")
    p_cmp.add_argument("audio_a")
    p_cmp.add_argument("audio_b")

    args = parser.parse_args()

    if args.command == "enroll":
        enroll(args.name, args.audio, args.scene)

    elif args.command == "list":
        list_speakers(args.scene)

    elif args.command == "identify":
        with open(args.raw_json, "r") as f:
            raw = json.load(f)
        sentence_info = raw[0].get("sentence_info", [])
        if not sentence_info:
            print("[错误] raw.json 中没有 sentence_info")
            sys.exit(1)
        mapping = identify(args.audio, sentence_info, args.scene, args.threshold)
        print(f"\n说话人映射: {json.dumps(mapping, ensure_ascii=False)}")

    elif args.command == "compare":
        compare_audio(args.audio_a, args.audio_b)

    else:
        parser.print_help()


if __name__ == "__main__":
    main()
