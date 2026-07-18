"""Module 3: コサイン類似度で「意味の近さ」を数値化する。

似た2文と無関係な1文をベクトル化し、
(A) ライブラリで類似度を計算 → 似た文ペアが高スコアになるか確認
(B) 自分で numpy で手計算 → (A) と一致するか検証（数式の腹落ちが目的）
"""

import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# 3つの文。文0と文1は意味が近い / 文2は無関係
sentences = [
    "A cat sits on the mat.",   # 文0
    "A kitten is on the rug.",  # 文1（文0と意味が近い）
    "The stock market crashed.",# 文2（無関係）
]

# まとめてベクトル化 → 形は (3, 384) の行列（3文 × 384次元）
vectors = model.encode(sentences)
print("ベクトル行列の形:", vectors.shape)

# =========================================================
# (A) ライブラリでコサイン類似度を計算
# =========================================================
from sentence_transformers.util import cos_sim

sim_lib = cos_sim(vectors, vectors)  # 3x3 の類似度行列
print("\n--- (A) ライブラリの類似度行列 (3x3) ---")
print(np.round(sim_lib.numpy(), 4))

# =========================================================
# (B) 自分で numpy で手計算（コサイン類似度の定義そのもの）
#     cos(u, v) = (u・v) / (|u| * |v|)
# =========================================================
def cosine(u, v):
    dot = np.dot(u, v)                 # 内積（対応する要素をかけて全部足す）
    norm_u = np.linalg.norm(u)         # ベクトルの長さ |u| = sqrt(Σ u_i^2)
    norm_v = np.linalg.norm(v)         # ベクトルの長さ |v|
    return dot / (norm_u * norm_v)

print("\n--- (B) 手計算のコサイン類似度 ---")
print(f"文0 vs 文1（似てるはず）  : {cosine(vectors[0], vectors[1]):.4f}")
print(f"文0 vs 文2（無関係のはず）: {cosine(vectors[0], vectors[2]):.4f}")
print(f"文1 vs 文2（無関係のはず）: {cosine(vectors[1], vectors[2]):.4f}")

# 参考：自分自身との類似度は必ず 1.0 になる（同じ点だから）
print(f"文0 vs 文0（自分自身）    : {cosine(vectors[0], vectors[0]):.4f}")
