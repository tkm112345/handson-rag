# handson-rag

RAG（Retrieval-Augmented Generation）の **ベクトル化まわり** を、GPUなし・CPUだけで手を動かして理解するハンズオン。

「文章がどうやって数値ベクトルになり、なぜ意味で検索できるのか」「ベクトルDBは通常のDBと何が違うのか」「近似最近傍（ANN）は何を犠牲に速いのか」を、小さなスクリプトを1つずつ実行しながら体感する。

## 前提環境

- Python 3.12
- GPU 不要（埋め込みは軽量なローカルCPUモデル `all-MiniLM-L6-v2`（384次元）を使用）
- 動作確認: Ubuntu / aarch64 / RAM 15GB

## セットアップ

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

初回実行時に埋め込みモデル（約90MB）が自動ダウンロードされ、`~/.cache/` に保存される。

## モジュール構成

順に実行していく。各スクリプトは独立して動く。

| ファイル | テーマ | 学べること |
|---|---|---|
| `embed_hello.py` | 最小のベクトル化 | 文 → 384次元ベクトルへの変換を観察する |
| `cosine_similarity.py` | コサイン類似度 | 「意味の近さ」を数値化する。ライブラリ結果と手計算の一致を確認 |
| `nearest_neighbor_search.py` | 近傍検索（総当たり） | RAG の "R"。質問に意味が近い文書を検索する（キーワード一致でなく意味検索） |
| `chroma_store.py` | ベクトルDB(Chroma) | ベクトルを格納 → 検索。検索処理をDBに任せる |
| `ann_benchmark.py` | ANN（HNSW）の実測 | 「近似の代償」= Recall（正確さ）と速度のトレードオフを計測 |

実行例:

```bash
python embed_hello.py
python cosine_similarity.py
python nearest_neighbor_search.py
python chroma_store.py
python ann_benchmark.py
```

## 学びのポイント

### 1. ベクトル化はAI（ニューラルネットワーク）そのもの
`model.encode()` の中では Transformer が動いており、トークン化 → self-attention で文脈を織り込む → プーリングで1本の384次元ベクトルにまとめる。「意味が近い文は近いベクトルになる」のは、モデルが訓練で学習した結果。TF-IDF のような非AIのベクトル化と違い、単語が一致しなくても意味で近さを判定できる（例: "share prices" ↔ "stock market"）。

### 2. 384という次元数はモデル依存
384 は `all-MiniLM-L6-v2` の設計値。モデルを変えれば変わる（例: all-mpnet-base-v2=768, OpenAI text-embedding-3-large=3072）。次元が大きいほど表現力が高いが保存・計算コストも増える。**比較できるのは同じモデルで作った同じ次元のベクトル同士だけ。**

### 3. 通常DB vs ベクトルDB
- 通常DB（PostgreSQL等）: 完全一致・範囲検索。B-treeインデックス。
- ベクトルDB: 「一番近いk件」の近さ検索。ANNインデックス（HNSW / IVF）。

`chroma_db/` の中身を見ると本質が分かる:
- `chroma.sqlite3` … 格納層。文書・ID・メタデータ・ベクトルの値を保存。ここは普通のリレーショナルDBと同じ。
- `<uuid>/*.bin` … 検索層。**HNSWインデックス**の実体。この近傍検索インデックスこそがベクトルDBの本体であり、素のSQLite/Postgresには無い部分（PostgreSQL に pgvector を足すと、これに相当する機能が加わる）。

### 4. ANN（近似最近傍）は「正確さ」と引き換えに速い
`ann_benchmark.py` で HNSW の検索時パラメータ `ef` を上げると、Recall（正確さ）も検索時間も増える。この右肩上がりが「近似の代償」。

**注意（このベンチマークの読み方）**: スクリプトは *ランダムな* 384次元ベクトルを使うため、Recall が極端に低く出る。これは「次元の呪い」で一様乱数の高次元点がほぼ等距離になり、ANNにとって最悪ケースになるため。**実際の埋め込み（意味のクラスタ構造を持つ）では Recall は 0.95 以上が普通。** ここで観察したいのは Recall の絶対値ではなく、`ef` に対する「速度 ⇄ 精度」のトレードオフの傾向。

## 次のステップ（未実装）

検索結果を LLM（Claude 等）に渡して回答を生成する RAG の "G"（Generation）は本リポジトリには含めていない。
