"""
查询 Qdrant 中所有 collection 的独立脚本。
不修改 crud.py，直接运行本文件即可。
"""

from qdrant_client import QdrantClient


def query_all_collections(host: str = "localhost", port: int = 6333) -> list[str]:
    """返回当前 Qdrant 实例中的所有 collection 名称。"""
    client = QdrantClient(host=host, port=port)
    response = client.get_collections()
    return [item.name for item in response.collections]


if __name__ == "__main__":
    names = query_all_collections()
    print(f"collections count={len(names)}")
    for name in names:
        print(f"- {name}")
