"""
embed_to_qdrant_bge.py
----------------------
输入一句话 → BGE-M3 本地 Embedding → 存入本地 Qdrant（内存模式）

首次运行会自动从 HuggingFace 下载 BGE-M3 模型（约 2.2GB），之后缓存本地。

依赖安装：
    pip install sentence-transformers qdrant-client

使用方式：
    python embed_to_qdrant_bge.py
"""

import uuid
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    ScoredPoint,
)

# ── 常量配置 ───────────────────────────────────────────────────────────────
MODEL_NAME      = "BAAI/bge-m3"
VECTOR_DIM      = 1024           # BGE-M3 输出维度
COLLECTION_NAME = "my_texts"

# BGE 系列在查询时加此前缀可显著提升检索效果（存储时不需要加）
QUERY_PREFIX = "Represent this sentence for retrieval: "

# ── 模型 & 客户端初始化 ────────────────────────────────────────────────────
print(f"[⏳] 正在加载模型 {MODEL_NAME}（首次运行需下载约 2.2GB）...")
embed_model = SentenceTransformer(MODEL_NAME)
print(f"[✓] 模型加载完成")

# 本地内存模式：进程退出后数据清空
# 如需持久化，改为：QdrantClient(path="./qdrant_data")
qdrant_client = QdrantClient(":memory:")


# ── 核心函数 ───────────────────────────────────────────────────────────────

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


def embed_document(text: str) -> list[float]:
    """文档存储用 Embedding（不加前缀）。"""
    return embed_model.encode(
        text,
        normalize_embeddings=True,
    ).tolist()


def embed_query(text: str) -> list[float]:
    """查询用 Embedding（加 BGE 推荐前缀，提升检索效果）。"""
    return embed_model.encode(
        QUERY_PREFIX + text,
        normalize_embeddings=True,
    ).tolist()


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

    vector   = embed_document(text)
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


def add_batch(texts: list[str], extra_payloads: list[dict] = None) -> list[str]:
    """
    批量存入多条文本（效率更高，推荐大量数据时使用）。

    参数：
        texts         - 文本列表
        extra_payloads - 可选，与 texts 等长的元数据列表

    返回：
        point_id 列表
    """
    _ensure_collection()

    print(f"[⏳] 批量 Embedding {len(texts)} 条文本...")
    vectors = embed_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True,
        batch_size=32,
    ).tolist()

    point_ids = [str(uuid.uuid4()) for _ in texts]
    points = []
    for i, (pid, vec, text) in enumerate(zip(point_ids, vectors, texts)):
        payload = {"text": text}
        if extra_payloads and i < len(extra_payloads):
            payload.update(extra_payloads[i])
        points.append(PointStruct(id=pid, vector=vec, payload=payload))

    qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
    print(f"[✓] 批量写入完成，共 {len(points)} 条")
    return point_ids


def search_text(query: str, top_k: int = 3) -> list[ScoredPoint]:
    """
    语义检索，返回最相似的 Top-K 结果。

    参数：
        query - 查询语句
        top_k - 返回条数（默认 3）
    """
    _ensure_collection()

    query_vector = embed_query(query)
    results = qdrant_client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        with_payload=True,
    )

    print(f"\n[🔍] 查询：{query!r}  Top-{top_k} 结果：")
    for i, r in enumerate(results.points, 1):
        print(f"  {i}. score={r.score:.4f} | {r.payload['text']!r}")
    return results


def show_collection_info():
    """打印当前 Collection 统计信息。"""
    _ensure_collection()
    count = qdrant_client.count(COLLECTION_NAME).count
    print(f"\n[ℹ] Collection : {COLLECTION_NAME}")
    print(f"    模型       : {MODEL_NAME}")
    print(f"    向量维度   : {VECTOR_DIM}")
    print(f"    距离函数   : COSINE")
    print(f"    已存 Point : {count} 条")


# ── 交互式主程序 ───────────────────────────────────────────────────────────

def main():
    print("=" * 58)
    print("  BGE-M3 本地 Embedding → Qdrant 存储工具")
    print(f"  模型：{MODEL_NAME}  |  维度：{VECTOR_DIM}")
    print("=" * 58)
    print("命令：")
    print("  直接输入文本          → Embedding 并存入")
    print("  /search <查询语句>    → 语义搜索 Top-3")
    print("  /search5 <查询语句>   → 语义搜索 Top-5")
    print("  /batch                → 批量录入示例数据")
    print("  /info                 → 查看统计信息")
    print("  /quit                 → 退出")
    print("-" * 58)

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

        elif raw.lower() == "/batch":
            # 内置示例：理赔场景批量数据
            sample_texts = [
                "理赔方案1：客户发生交通事故后可申请人身险理赔，需提供事故认定书和医疗证明。",
                "理赔方案2：因自然灾害导致财产损失，可申请财产险理赔，需提供现场照片和损失清单。",
                "理赔方案3：重大疾病确诊后可一次性领取保险金，需提供三级甲等医院诊断证明。",
                "理赔方案4：意外伤害导致残疾，按残疾程度比例理赔，需提供劳动能力鉴定报告。",
            ]
            add_batch(sample_texts, extra_payloads=[
                {"category": "人身险", "scheme_id": 1},
                {"category": "财产险", "scheme_id": 2},
                {"category": "重疾险", "scheme_id": 3},
                {"category": "意外险", "scheme_id": 4},
            ])

        elif raw.lower().startswith("/search5 "):
            query = raw[9:].strip()
            if query:
                search_text(query, top_k=5)
            else:
                print("[!] 请在 /search5 后输入查询内容")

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
