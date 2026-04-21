from qdrant_client.models import Filter, FieldCondition, MatchValue
from .client import get_client
from .indexer import COLLECTION, get_embedding_model


def search(query_text: str, top_k: int = 3, filter_type: str = None) -> list[dict]:
    """
    语义检索。

    参数：
        query_text:   检索文本
        top_k:        返回条数
        filter_type:  可选，按险种过滤，如 "意外险"、"人身险"
    """
    client = get_client()
    model = get_embedding_model()

    vector = model.encode(query_text).tolist()
    print(vector)

    query_filter = None
    if filter_type:
        query_filter = Filter(
            must=[FieldCondition(key="type", match=MatchValue(value=filter_type))]
        )

    results = client.query_points(
        collection_name=COLLECTION,
        query=vector,
        query_filter=query_filter,
        limit=top_k,
        with_payload=True
    )

    return [
        {
            "score": round(h.score, 4),
            "text": h.payload.get("text", ""),
            "type": h.payload.get("type", ""),
            "scenario": h.payload.get("scenario", "")
        }
        for h in results.points
    ]
