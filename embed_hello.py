"""Module 0: 1文をベクトル化して中身を観察する最小スクリプト。"""

import numpy as np
from sentence_transformers import SentenceTransformer

# numpy が長い配列を "..." で省略しないようにする（384要素を全部見るため）
np.set_printoptions(threshold=np.inf, precision=4, suppress=True)

# ① モデルを読み込む（初回だけ約90MBを自動ダウンロード → ~/.cache に保存）
model = SentenceTransformer("all-MiniLM-L6-v2")

# ② ベクトル化したい文を1つ用意する
sentence = "A cat sits on the mat."

# ③ 文 → 数値ベクトルへ変換する（返り値は numpy 配列）
vector = model.encode(sentence)

# ④ 結果を観察する
print("入力文       :", sentence)
print("ベクトルの形 :", vector.shape)   # (384,) になるはず
print("データ型     :", vector.dtype)   # float32
print("最初の5要素  :", vector[:5])
print("--- ベクトル全体（384要素）---")
print(vector)
