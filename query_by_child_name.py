"""
按嵌套 payload 字段 data.child_name 查询 Qdrant 数据。
"""

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchValue

# 连接本地 Qdrant
client = QdrantClient(host="localhost", port=6333)

COLLECTION_NAME = "products"
TARGET_CHILD_NAME = "apple_phone_plus_child"


def query_by_child_name(child_name: str) -> list:
    """
    使用 scroll + payload 过滤进行查询。
    嵌套字段使用点路径：data.child_name
    """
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
    return records


if __name__ == "__main__":
    result = query_by_child_name(TARGET_CHILD_NAME)
    print(f"query child_name='{TARGET_CHILD_NAME}', count={len(result)}")
    for point in result:
        print(f"id={point.id} payload={point.payload} vector={point.vector}")
