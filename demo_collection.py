from qdrant_client import QdrantClient
from qdrant_client.grpc import HnswConfigDiff, OptimizersConfigDiff
from qdrant_client.models import Distance, VectorParams

client = QdrantClient("localhost", port=6333)

# 单向量集合（最常见）
client.create_collection(
    collection_name="articles",
    vectors_config=VectorParams(
        size=1536,               # 向量维度（OpenAI ada-002）
        distance=Distance.COSINE,  # 距离算法
        on_disk=True,             # 向量存到磁盘，节省内存
    ),
    hnsw_config=HnswConfigDiff(
        m=16,            # 连接数，越大召回率越高（默认16）
        ef_construct=100,# 构建质量，越大越慢越准（默认100）
    ),
    optimizers_config=OptimizersConfigDiff(
        indexing_threshold=20000, # 超过此数量触发HNSW构建
    ),
)
