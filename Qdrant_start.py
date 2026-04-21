from qdrant_client import QdrantClient

# 连接本地实例
client = QdrantClient(
    host="localhost",
    port=6333
)

# 查看服务信息
print(client.get_collections())
# 输出: CollectionsResponse(collections=[])