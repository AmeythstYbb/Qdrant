import argparse
from pathlib import Path

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchAny,
    MatchValue,
    PointStruct,
    VectorParams,
)


COLLECTION = "demo_vector_filter_and_logic"


def print_hits(title: str, points) -> None:
    print(f"\n{title}")
    if not points:
        print("  (empty)")
        return
    for p in points:
        payload = p.payload or {}
        structured = payload.get("structured_data", {})
        print(
            f"  id={p.id}, score={p.score:.4f}, "
            f"category={structured.get('category')}, "
            f"object_type={payload.get('object_type')}, "
            f"tags={structured.get('tags')}, "
            f"language={structured.get('language')}"
        )


def build_client(mode: str) -> QdrantClient:
    if mode == "embedded":
        db_path = Path(__file__).parent / "qdrant_embedded_db"
        return QdrantClient(path=str(db_path))
    return QdrantClient(host="localhost", port=6333)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode",
        choices=["server", "embedded"],
        default="server",
        help="server: 连接 localhost:6333; embedded: 使用本地文件数据库",
    )
    args = parser.parse_args()

    client = build_client(args.mode)

    if client.collection_exists(COLLECTION):
        client.delete_collection(COLLECTION)

    client.create_collection(
        collection_name=COLLECTION,
        vectors_config=VectorParams(size=4, distance=Distance.COSINE),
    )

    points = [
        PointStruct(
            id=1,
            vector=[1.0, 0.0, 0.0, 0.0],
            payload={
                "object_type": "document",
                "structured_data": {
                    "category": "技术文档",
                    "tags": ["qdrant"],
                    "language": "zh-CN",
                },
            },
        ),
        PointStruct(
            id=2,
            vector=[0.999, 0.001, 0.0, 0.0],
            payload={
                "object_type": "image",
                "structured_data": {
                    "category": "技术文档",
                    "tags": ["qdrant"],
                    "language": "zh-CN",
                },
            },
        ),
        PointStruct(
            id=3,
            vector=[0.998, 0.002, 0.0, 0.0],
            payload={
                "object_type": "document",
                "structured_data": {
                    "category": "新闻",
                    "tags": ["qdrant"],
                    "language": "zh-CN",
                },
            },
        ),
        PointStruct(
            id=4,
            vector=[0.997, 0.003, 0.0, 0.0],
            payload={
                "object_type": "document",
                "structured_data": {
                    "category": "技术文档",
                    "tags": ["qdrant"],
                    "language": "en-US",
                },
            },
        ),
        PointStruct(
            id=5,
            vector=[0.996, 0.004, 0.0, 0.0],
            payload={
                "object_type": "document",
                "structured_data": {
                    "category": "技术文档",
                    "tags": ["milvus"],
                    "language": "zh-CN",
                },
            },
        ),
        PointStruct(
            id=6,
            vector=[0.2, 0.98, 0.0, 0.0],
            payload={
                "object_type": "document",
                "structured_data": {
                    "category": "技术文档",
                    "tags": ["qdrant", "only-filter-hit"],
                    "language": "zh-CN",
                },
            },
        ),
    ]

    client.upsert(collection_name=COLLECTION, points=points, wait=True)

    query_vector = [1.0, 0.0, 0.0, 0.0]
    common_filter = Filter(
        must=[
            FieldCondition(
                key="structured_data.category",
                match=MatchValue(value="技术文档"),
            ),
            FieldCondition(
                key="object_type",
                match=MatchValue(value="document"),
            ),
            FieldCondition(
                key="structured_data.tags",
                match=MatchAny(any=["qdrant", "milvus"]),
            ),
        ],
        should=[
            FieldCondition(
                key="structured_data.tags",
                match=MatchAny(any=["qdrant", "milvus"]),
            ),
            FieldCondition(
                key="structured_data.tags",
                match=MatchAny(any=["qdrant", "milvus"]),
            ),
        ],
        must_not=[
            FieldCondition(
                key="structured_data.language",
                match=MatchValue(value="en-US"),
            ),
            FieldCondition(
                key="structured_data.language",
                match=MatchValue(value="en-US"),
            ),
        ],
    )

    no_filter = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        limit=6,
        with_payload=True,
    ).points
    print_hits("A) 仅向量查询（无 filter）", no_filter)

    vector_and_filter = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=common_filter,
        limit=6,
        with_payload=True,
        score_threshold=0.70,
    ).points
    print_hits("B) 向量 + 你的 filter + score_threshold=0.70", vector_and_filter)

    only_far_point_filter = Filter(
        must=[
            FieldCondition(
                key="structured_data.tags",
                match=MatchValue(value="only-filter-hit"),
            )
        ]
    )
    strict_threshold = client.query_points(
        collection_name=COLLECTION,
        query=query_vector,
        query_filter=only_far_point_filter,
        limit=6,
        with_payload=True,
        score_threshold=0.99,
    ).points
    print_hits(
        "C) filter 命中 id=6 但向量阈值很高(score_threshold=0.99) -> 结果应为空",
        strict_threshold,
    )

    print(
        f"\n结论({args.mode}): 查询结果必须同时满足向量相似度与 filter 条件，即 vector AND filter。"
    )


if __name__ == "__main__":
    main()
