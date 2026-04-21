"""
Qdrant CRUD 示例（qdrant-client 1.17.1）。
"""

from __future__ import annotations

import uuid

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    PointVectors,
    VectorParams,
)

# 连接本地 Qdrant
client = QdrantClient(host="localhost", port=6333)

COLLECTION_NAME = "products"
VECTOR_DIM = 4


def create_collection() -> None:
    """创建集合，已存在则先删除，方便重复演示。"""
    if client.collection_exists(COLLECTION_NAME):
        client.delete_collection(COLLECTION_NAME)

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
    )
    print(f"[OK] Collection '{COLLECTION_NAME}' created.")


def upsert_points() -> None:
    """插入/更新点数据。"""
    points = [
        PointStruct(
            id=1,
            vector=[0.1, 0.2, 0.3, 0.4],
            payload={"name": "apple_phone", "category": "electronics", "price": 7999},
        ),
        PointStruct(
            id=2,
            vector=[0.2, 0.3, 0.4, 0.5],
            payload={"name": "laptop", "category": "electronics", "price": 12999},
        ),
        PointStruct(
            id=3,
            vector=[0.9, 0.8, 0.1, 0.2],
            payload={"name": "running_shoes", "category": "sports", "price": 599},
        ),
        PointStruct(
            id=str(uuid.uuid4()),
            vector=[0.5, 0.6, 0.7, 0.8],
            payload={"name": "wireless_headset", "category": "electronics", "price": 1299},
        ),
        # 保留你给的嵌套 payload 示例数据
        PointStruct(
            id=7,
            vector=[0.1, 0.2, 0.3, 0.6],
            payload={
                "name": "apple_phone_plus",
                "category": "electronics",
                "price": 9999,
                "nums": [1, 2, 3, 4, 5],
                "data": {"child_name": "apple_phone_plus_child"},
            },
        ),
    ]

    result = client.upsert(collection_name=COLLECTION_NAME, points=points, wait=True)
    print(f"[OK] Upsert status: {result.status}")


def get_points_by_id() -> None:
    """按 ID 查询。"""
    results = client.retrieve(
        collection_name=COLLECTION_NAME,
        ids=[1, 2, 7],
        with_vectors=True,
        with_payload=True,
    )
    print("\n[READ] Retrieve by id:")
    for point in results:
        print(f"  id={point.id} payload={point.payload} vector={point.vector}")


def search_similar() -> None:
    """向量相似检索（1.17.1 使用 query_points）。"""
    query_vector = [0.15, 0.25, 0.35, 0.45]
    response = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=5,
        with_payload=True,
    )
    print("\n[READ] Similarity search:")
    for hit in response.points:
        print(f"  id={hit.id} score={hit.score:.4f} payload={hit.payload}")

    filtered = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        query_filter=Filter(
            must=[FieldCondition(key="category", match=MatchValue(value="electronics"))]
        ),
        limit=5,
        with_payload=True,
    )
    print("\n[READ] Filtered search category=electronics:")
    for hit in filtered.points:
        print(f"  id={hit.id} score={hit.score:.4f} name={hit.payload.get('name')}")


def scroll_all_points() -> None:
    """分页遍历所有点。"""
    print("\n[READ] Scroll all points:")
    offset = None
    total = 0
    while True:
        points, next_offset = client.scroll(
            collection_name=COLLECTION_NAME,
            limit=2,
            offset=offset,
            with_payload=True,
            with_vectors=False,
        )
        for p in points:
            print(f"  id={p.id} payload={p.payload}")
        total += len(points)
        if next_offset is None:
            break
        offset = next_offset
    print(f"  total points scrolled: {total}")


def query_by_child_name(child_name: str) -> None:
    """按嵌套字段 data.child_name 查询。"""
    records, _ = client.scroll(
        collection_name=COLLECTION_NAME,
        scroll_filter=Filter(
            must=[
                FieldCondition(
                    key="data.child_name",
                    match=MatchValue(value=child_name),
                )
            ]
        ),
        limit=100,
        with_payload=True,
        with_vectors=True,
    )
    print(f"\n[READ] Query by data.child_name='{child_name}', count={len(records)}")
    for point in records:
        print(f"  id={point.id} payload={point.payload} vector={point.vector}")


def update_payload() -> None:
    """更新并删除 payload 字段。"""
    client.set_payload(
        collection_name=COLLECTION_NAME,
        payload={"price": 8499, "in_stock": True},
        points=[1],
        wait=True,
    )
    client.delete_payload(
        collection_name=COLLECTION_NAME,
        keys=["in_stock"],
        points=[1],
        wait=True,
    )
    result = client.retrieve(collection_name=COLLECTION_NAME, ids=[1], with_payload=True)
    print(f"\n[OK] Updated payload id=1: {result[0].payload}")


def update_vectors() -> None:
    """更新向量。"""
    client.update_vectors(
        collection_name=COLLECTION_NAME,
        points=[PointVectors(id=1, vector=[0.11, 0.22, 0.33, 0.44])],
        wait=True,
    )
    print("[OK] Updated vector for id=1.")


def delete_points() -> None:
    """按 ID 删除。"""
    result = client.delete(collection_name=COLLECTION_NAME, points_selector=[3], wait=True)
    print(f"\n[DEL] Delete id=3 status: {result.status}")


def delete_by_filter() -> None:
    """按过滤条件删除。"""
    result = client.delete(
        collection_name=COLLECTION_NAME,
        points_selector=Filter(
            must=[FieldCondition(key="category", match=MatchValue(value="sports"))]
        ),
        wait=True,
    )
    print(f"[DEL] Delete by filter category=sports status: {result.status}")


def collection_info() -> None:
    """打印集合统计信息。"""
    info = client.get_collection(COLLECTION_NAME)
    print(
        f"\n[INFO] points_count={getattr(info, 'points_count', None)} "
        f"indexed_vectors_count={getattr(info, 'indexed_vectors_count', None)} "
        f"status={getattr(info, 'status', None)}"
    )


if __name__ == "__main__":
    print("=" * 50)
    print("Qdrant Client 1.17.1 CRUD demo")
    print("=" * 50)

    create_collection()
    upsert_points()
    get_points_by_id()
    search_similar()
    query_by_child_name("apple_phone_plus_child")
    scroll_all_points()
    update_payload()
    update_vectors()
    collection_info()
    delete_points()
    delete_by_filter()
    collection_info()
    print("\n[DONE] All CRUD demo steps finished.")
