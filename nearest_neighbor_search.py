"""Module 4: 近傍検索 = RAG の "R"（Retrieval）。

(1) 複数の文書をベクトル化して「知識ベース」を作る
(2) 質問文をベクトル化する
(3) 知識ベースの各文書とのコサイン類似度を計算し、高い順に並べる
    → 意味が近い文書を検索する
"""

import numpy as np
from sentence_transformers import SentenceTransformer
from sentence_transformers.util import cos_sim

model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================================================
# (1) 知識ベース：検索対象の文書たち
# =========================================================
documents = [
    "Cats are small domesticated animals that like to sleep a lot.",
    "The Python programming language is popular for data science.",
    "Photosynthesis lets plants convert sunlight into energy.",
    "Kittens are baby cats and are very playful.",
    "The stock market fell sharply after the interest rate hike.",
    "NumPy is a Python library for numerical computing with arrays.",
]

# 知識ベースを一括ベクトル化 → 形は (6, 384)
doc_vectors = model.encode(documents)
print("知識ベースの形:", doc_vectors.shape, "（6文書 × 384次元）\n")

# =========================================================
# (2)(3) 質問を1つ受け取り、上位 top_k 件を検索する関数
# =========================================================
def search(query, top_k=3):
    query_vector = model.encode(query)               # 質問もベクトル化（384次元）
    scores = cos_sim(query_vector, doc_vectors)[0]   # 各文書との類似度（長さ6）
    scores = scores.numpy()

    ranked = np.argsort(scores)[::-1]                # 類似度が高い順の添字
    print(f"■ 質問: {query}")
    for rank, i in enumerate(ranked[:top_k], start=1):
        print(f"  {rank}位 (類似度 {scores[i]:.4f}): {documents[i]}")
    print()

# =========================================================
# 3種類の質問で検索してみる
# =========================================================
search("Tell me about baby cats.")          # → 猫/子猫の文書が上位に来るはず
search("How do I do math in Python?")        # → NumPy/Python の文書が上位に来るはず
search("Why did share prices drop?")         # → 株の文書が上位に来るはず
