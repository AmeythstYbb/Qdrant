"""
embed_to_qdrant.py
------------------
输入一句话 → OpenAI Embedding → 存入本地 Qdrant（内存模式）

使用方式：
    python embed_to_qdrant.py
    或直接 import 后调用 add_text() / search_text()

依赖安装：
    pip install openai qdrant-client python-dotenv
"""

import os
import uuid
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    ScoredPoint,
)

# ── 加载 .env 中的 OPENAI_API_KEY ──────────────────────────────────────────
load_dotenv()

# ── 常量配置 ───────────────────────────────────────────────────────────────
EMBED_MODEL     = "text-embedding-3-small"
VECTOR_DIM      = 1536
COLLECTION_NAME = "my_texts"

# ── 客户端初始化 ───────────────────────────────────────────────────────────
openai_client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))

# 本地内存模式：数据仅存活于进程生命周期，重启后清空
qdrant_client = QdrantClient(":memory:")


def _ensure_collection():
    """若 Collection 不存在则自动创建。"""
    existing = [c.name for c in qdrant_client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        qdrant_client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(
                size=VECTOR_DIM,
                distance=Distance.COSINE,
            ),
        )
        print(f"[✓] Collection 已创建：{COLLECTION_NAME}（维度={VECTOR_DIM}）")


def _embed(text: str) -> list[float]:
    """调用 OpenAI 生成 Embedding 向量。"""
    response = openai_client.embeddings.create(
        input=text,
        model=EMBED_MODEL,
    )
    return response.data[0].embedding


def add_text(text: str, extra_payload: dict = None) -> str:
    """
    将一句话 Embedding 后存入 Qdrant。

    参数：
        text          - 要存入的文本
        extra_payload - 可选，附加元数据（如 category、source 等）

    返回：
        point_id（UUID 字符串）
    """
    _ensure_collection()

    vector   = _embed(text)
    point_id = str(uuid.uuid4())

    payload = {"text": text}
    if extra_payload:
        payload.update(extra_payload)

    qdrant_client.upsert(
        collection_name=COLLECTION_NAME,
        points=[
            PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
        ],
    )

    print(f"[✓] 已存入 | id={point_id[:8]}… | text={text!r}")
    return point_id


def search_text(query: str, top_k: int = 3) -> list[ScoredPoint]:
    """
    用自然语言查询，返回最相似的 Top-K 结果。

    参数：
        query - 查询语句
        top_k - 返回条数（默认 3）

    返回：
        List[ScoredPoint]，每项含 .score / .payload['text']
    """
    _ensure_collection()

    query_vector = _embed(query)
    results = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_vector,
        limit=top_k,
        with_payload=True,
    )

    print(f"\n[🔍] 查询：{query!r}  Top-{top_k} 结果：")
    for i, r in enumerate(results, 1):
        print(f"  {i}. score={r.score:.4f} | {r.payload['text']!r}")
    return results


def show_collection_info():
    """打印当前 Collection 统计信息。"""
    _ensure_collection()
    info = qdrant_client.get_collection(COLLECTION_NAME)
    count = qdrant_client.count(COLLECTION_NAME).count
    print(f"\n[ℹ] Collection: {COLLECTION_NAME}")
    print(f"    向量维度  : {VECTOR_DIM}")
    print(f"    距离函数  : COSINE")
    print(f"    已存 Point: {count} 条")


# ── 交互式主程序 ───────────────────────────────────────────────────────────
def main():
    print("=" * 55)
    print("  OpenAI Embedding → Qdrant 本地存储工具")
    print(f"  模型：{EMBED_MODEL}  |  Collection：{COLLECTION_NAME}")
    print("=" * 55)
    print("命令：")
    print("  直接输入文本  → Embedding 并存入")
    print("  /search <查询> → 语义搜索")
    print("  /info          → 查看统计")
    print("  /quit          → 退出")
    print("-" * 55)

    while True:
        try:
            raw = input("\n请输入 > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n已退出。")
            break

        if not raw:
            continue

        if raw.lower() in ("/quit", "/exit", "q"):
            print("已退出。")
            break

        elif raw.lower() == "/info":
            show_collection_info()

        elif raw.lower().startswith("/search "):
            query = raw[8:].strip()
            if query:
                search_text(query)
            else:
                print("[!] 请在 /search 后输入查询内容")

        else:
            # 普通文本 → 存入
            add_text(raw)


if __name__ == "__main__":
    main()
