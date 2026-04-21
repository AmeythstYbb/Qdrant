from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
from .client import get_client

COLLECTION = "insurance_claims"
MODEL_NAME = "BAAI/bge-small-zh-v1.5"  # 中文 Embedding，512 维
VECTOR_SIZE = 512

_model = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def init_collection():
    client = get_client()
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION not in existing:
        client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
        )
        print(f"[Qdrant] 集合 '{COLLECTION}' 创建成功")
    else:
        print(f"[Qdrant] 集合 '{COLLECTION}' 已存在，跳过创建")


def index_claims(claims: list[dict]):
    """
    写入理赔方案数据。

    参数格式：
    [
        {"id": 1, "text": "...", "type": "人身险", "scenario": "交通事故"},
        ...
    ]
    """
    client = get_client()
    model = get_embedding_model()
    init_collection()

    points = [
        PointStruct(
            id=c["id"],
            vector=model.encode(c["text"]).tolist(),
            payload={
                "text": c["text"],
                "type": c.get("type", ""),
                "scenario": c.get("scenario", "")
            }
        )
        for c in claims
    ]

    client.upsert(collection_name=COLLECTION, points=points)
    print(f"[Qdrant] 成功写入 {len(points)} 条数据")
