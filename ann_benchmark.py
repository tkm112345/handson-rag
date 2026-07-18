"""ANNの「近似の代償」を実測する。

5万本の384次元ベクトルに対して:
  - 総当たり(brute force)  = 必ず正解。ただし全部計算するので遅い
  - HNSW(近似)             = 速いが、たまに本当の最近傍を取りこぼす
を比較し、Recall(正確さ) と 速度 のトレードオフを ef を変えて観察する。
"""

import time
import numpy as np
import hnswlib

rng = np.random.default_rng(42)   # 再現性のため乱数シード固定

N = 50_000     # データ数（大規模を疑似再現）
DIM = 384      # Module 0〜の埋め込みと同じ次元
N_QUERIES = 200
TOP_K = 10

# --- データと質問をランダム生成し、コサイン用に長さ1へ正規化 ---
def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)

data = normalize(rng.standard_normal((N, DIM)).astype(np.float32))
queries = normalize(rng.standard_normal((N_QUERIES, DIM)).astype(np.float32))

# =========================================================
# (A) 総当たり: 全データとの内積 → 上位TOP_K（これが「正解」）
# =========================================================
t0 = time.perf_counter()
sims = queries @ data.T                 # (200, 50000) の類似度行列
truth = np.argsort(-sims, axis=1)[:, :TOP_K]   # 各質問の正解トップK（添字）
brute_ms = (time.perf_counter() - t0) * 1000
print(f"総当たり : {brute_ms:8.1f} ms  ({N_QUERIES}クエリ合計) → 常にRecall=1.00\n")

# =========================================================
# (B) HNSWインデックスを構築（Chroma内部と同じ実装）
#     M=16, ef_construction=200 は一般的な既定値
# =========================================================
index = hnswlib.Index(space="cosine", dim=DIM)
index.init_index(max_elements=N, ef_construction=200, M=16)
t0 = time.perf_counter()
index.add_items(data, np.arange(N))     # 5万本をグラフに登録（=.binの中身を作る）
build_s = time.perf_counter() - t0
print(f"HNSW構築 : {build_s:.2f} 秒（1回だけ。検索のたびには不要）\n")

# =========================================================
# (C) ef を変えて検索し、Recall と 速度 を測る
#     ef = 検索時に同時に追いかける候補数。大きいほど正確・遅い
# =========================================================
print(f"{'ef':>5} | {'検索時間(ms)':>12} | {'総当たり比':>9} | {'Recall@10':>9}")
print("-" * 48)
for ef in [10, 20, 50, 100, 200]:
    index.set_ef(ef)                    # 検索時の探索幅（本命のツマミ）
    t0 = time.perf_counter()
    labels, _ = index.knn_query(queries, k=TOP_K)   # 近似トップK
    hnsw_ms = (time.perf_counter() - t0) * 1000

    # Recall@10 = 近似結果が正解トップKと何個一致したか（平均）
    hits = sum(len(set(labels[i]) & set(truth[i])) for i in range(N_QUERIES))
    recall = hits / (N_QUERIES * TOP_K)
    speedup = brute_ms / hnsw_ms
    print(f"{ef:>5} | {hnsw_ms:>12.1f} | {speedup:>7.1f}x | {recall:>9.3f}")
