"""ベクトルDB(Chroma)編: ベクトルを格納 → 近傍検索する。

Module 4 では手書きの総当たりで検索した。
ここでは同じことを「ベクトルDBに任せる」形に置き換える。
埋め込みは Module 0〜4 と同じ all-MiniLM-L6-v2 を自分で作って渡す。
"""

import chromadb
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")

# =========================================================
# (1) DBに入れる文書（Module 4 と同じ知識ベース）
# =========================================================
documents = [
    "Cats are small domesticated animals that like to sleep a lot.",
    "The Python programming language is popular for data science.",
    "Photosynthesis lets plants convert sunlight into energy.",
    "Kittens are baby cats and are very playful.",
    "The stock market fell sharply after the interest rate hike.",
    "NumPy is a Python library for numerical computing with arrays.",
]
ids = [f"doc{i}" for i in range(len(documents))]  # 各文書の一意なID

# =========================================================
# (2) Chroma クライアントとコレクションを用意
#     PersistentClient: ./chroma_db フォルダにファイルとして永続化される
#     コレクション = 通常DBでいう「テーブル」に相当
#     metadata の hnsw:space="cosine" → 距離の測り方をコサインに指定
# =========================================================
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(
    name="animals_and_tech",
    metadata={"hnsw:space": "cosine"},
)

# =========================================================
# (3) ベクトル化して格納
#     embeddings に自分で作った384次元ベクトルを渡す（.tolist()でリスト化）
#     documents に元テキストも一緒に保存 → 検索時にそのまま取り出せる
#     upsert: 同じIDがあれば上書き（再実行しても重複しない）
# =========================================================
doc_vectors = model.encode(documents).tolist()
collection.upsert(ids=ids, embeddings=doc_vectors, documents=documents)
print("格納済み件数:", collection.count(), "\n")

# =========================================================
# (4) 検索: 質問をベクトル化して query に渡すだけ
#     近傍探索(HNSW)・距離計算・並べ替えは Chroma が内部でやる
# =========================================================
def search(query, n_results=3):
    query_vector = model.encode(query).tolist()
    res = collection.query(query_embeddings=[query_vector], n_results=n_results)

    print(f"■ 質問: {query}")
    docs = res["documents"][0]
    dists = res["distances"][0]  # コサイン距離 = 1 - コサイン類似度
    for rank, (doc, dist) in enumerate(zip(docs, dists), start=1):
        similarity = 1 - dist
        print(f"  {rank}位 (類似度 {similarity:.4f}): {doc}")
    print()

search("Tell me about baby cats.")
search("How do I do math in Python?")
search("Why did share prices drop?")
