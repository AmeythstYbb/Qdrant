"""
查询指定 Qdrant memory collection 的脚本。

用法示例：
1) 查询 semantic 前 5 条
   python qdrant_query_memory.py --memory semantic --limit 5

2) 查询全部类型前 3 条
   python qdrant_query_memory.py --all --limit 3
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable

# 避免项目内同名目录(contextvars/)遮挡 Python 标准库 contextvars。
_SCRIPT_DIR = os.path.abspath(os.path.dirname(__file__))
sys.path = [
    p for p in sys.path if p and os.path.abspath(p) != _SCRIPT_DIR
]

from qdrant_client import QdrantClient


DEFAULT_URL = "http://192.168.110.120:31885"
DEFAULT_API_KEY = "qdrant-local"

COLLECTION_MAP = {
    "semantic": "agent_mem_kit_demo_dev_semantic",
    "episodic": "agent_mem_kit_demo_dev_episodic",
    "preference": "agent_mem_kit_demo_dev_preference",
}


def get_client(url: str, api_key: str) -> QdrantClient:
    return QdrantClient(url=url, api_key=api_key)


def query_collection(
    client: QdrantClient,
    memory_type: str,
    limit: int,
) -> None:
    collection = COLLECTION_MAP[memory_type]

    print(f"\n=== {memory_type} ===")
    print(f"collection: {collection}")

    info = client.get_collection(collection)
    points_count = getattr(info, "points_count", None)
    vectors_count = getattr(info, "vectors_count", None)
    print(f"points_count: {points_count}")
    print(f"vectors_count: {vectors_count}")

    records, _ = client.scroll(
        collection_name=collection,
        limit=limit,
        with_payload=True,
        with_vectors=False,
    )

    if not records:
        print("no records found")
        return

    for idx, point in enumerate(records, start=1):
        payload = point.payload or {}
        payload_str = json.dumps(payload, ensure_ascii=False)
        print(f"[{idx}] id={point.id}, payload={payload_str}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Query Qdrant memory collections")
    parser.add_argument("--url", default=DEFAULT_URL, help="Qdrant URL")
    parser.add_argument("--api-key", default=DEFAULT_API_KEY, help="Qdrant API key")
    parser.add_argument(
        "--memory",
        choices=tuple(COLLECTION_MAP.keys()),
        help="memory type to query",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="query all memory types",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=5,
        help="max records to print for each collection",
    )
    return parser.parse_args()


def resolve_targets(memory: str | None, query_all: bool) -> Iterable[str]:
    if query_all:
        return COLLECTION_MAP.keys()
    if memory:
        return [memory]
    raise ValueError("请指定 --memory 或 --all")


def main() -> None:
    args = parse_args()
    targets = resolve_targets(args.memory, args.all)
    client = get_client(args.url, args.api_key)

    for memory_type in targets:
        query_collection(client=client, memory_type=memory_type, limit=args.limit)


if __name__ == "__main__":
    main()
