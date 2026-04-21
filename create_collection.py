from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams

client = QdrantClient("localhost", port=6333)

client.create_collection(
    collection_name="my_docs",
    vectors_config=VectorParams(
        size=384,               # 向量维度
        distance=Distance.COSINE  # 余弦距离
    )
)

from qdrant_client.models import PointStruct
import numpy as np

# 模拟 384 维向量（实际用嵌入模型生成）
# vectors = np.random.rand(3, 384).tolist()
#
# client.upsert(
#     collection_name="my_docs",
#     points=[
#         PointStruct(
#             id=1,
#             vector=vectors[0],
#             payload={
#                 "title": "机器学习入门",
#                 "category": "AI"
#             }
#         ),
#         PointStruct(id=2, vector=vectors[1],
#             payload={"title": "深度学习实战", "category": "AI"}),
#         PointStruct(id=3, vector=vectors[2],
#             payload={"title": "Python 数据分析", "category": "Data"}),
#     ]
# )


query_vector = np.random.rand(384).tolist()

results = client.search(
    collection_name="my_docs",
    query_vector=query_vector,
    limit=3           # 返回最相似的 3 个
)

for hit in results:
    print(hit.id, hit.score, hit.payload["title"])