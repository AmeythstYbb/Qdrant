#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Vector search smoke test for the _product_info collection.

What it does:
1. Connects to Qdrant.
2. Embeds natural language queries with the same local model used for import.
3. Searches the _product_info collection.
4. Prints ranked hits to the console.

Default behavior:
- Runs the two queries provided by the user.
- Generates more test queries from product_info_points.preview.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient


DEFAULT_QDRANT_URL = "http://192.168.110.120:31885"
DEFAULT_QDRANT_API_KEY = "qdrant-local"
DEFAULT_COLLECTION = "_product_info"
DEFAULT_MODEL_NAME = "text-embedding-v4"
DEFAULT_EMBEDDING_DIMENSIONS = 1536
DEFAULT_EMBEDDING_BASE_URL = os.environ.get(
    "DASHSCOPE_BASE_URL",
    os.environ.get("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
)
DEFAULT_EMBEDDING_API_KEY = os.environ.get(
    "DASHSCOPE_API_KEY",
    os.environ.get("OPENAI_API_KEY", ""),
)
DEFAULT_TOP_K = 3
DEFAULT_MAX_QUERIES = 18
DEFAULT_PREVIEW_FILE = Path(__file__).with_name("product_info_points.preview.json")

DEFAULT_TEST_QUERIES = [
    "我想查询你们相关的医疗保险",
    "我想查询保额20000.00元左右的产品",
]


def _clean_sys_path() -> None:
    """
    Prevent local folders from shadowing stdlib/site packages.
    """
    cwd = str(Path.cwd().resolve())
    script_dir = str(Path(__file__).resolve().parent)
    while "" in sys.path:
        sys.path.remove("")
    while cwd in sys.path:
        sys.path.remove(cwd)
    if cwd != script_dir:
        sys.path.append(cwd)


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def format_number(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if value.is_integer():
            return f"{value:.2f}"
        return f"{value:.2f}".rstrip("0").rstrip(".")
    return str(value)


def load_preview_points(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return []
    points = data.get("points", [])
    return points if isinstance(points, list) else []


def deduplicate_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        normalized = item.strip()
        if not normalized or normalized in seen:
            continue
        seen.add(normalized)
        result.append(normalized)
    return result


def build_generated_queries(points: list[dict[str, Any]]) -> list[str]:
    product_type_queries: list[str] = []
    product_name_queries: list[str] = []
    amount_queries: list[str] = []
    insurance_amount_queries: list[str] = []
    deductible_queries: list[str] = []
    payment_ratio_queries: list[str] = []
    keyword_queries: list[str] = []

    for point in points:
        payload = point if isinstance(point, dict) else {}
        structured = payload.get("structured_data", {})
        if not isinstance(structured, dict):
            structured = {}

        raw_data = as_text(payload.get("raw_data"))
        product_type = as_text(structured.get("product_type"))
        product_name = as_text(structured.get("insurance_product"))
        amount = structured.get("amount")
        insurance_amount = structured.get("insurance_amount")
        deductible = structured.get("deductible")
        payment_ratio = structured.get("payment_ratio")
        contents = structured.get("insurance_product_contents") or []
        if not isinstance(contents, list):
            contents = []

        if product_type:
            product_type_queries.append(f"我想查询{product_type}相关产品")
        if product_name:
            product_name_queries.append(f"我想查询{product_name}相关产品")
        if amount is not None:
            amount_queries.append(f"我想查询保额{format_number(amount)}元左右的产品")
        if insurance_amount is not None:
            insurance_amount_queries.append(f"我想查询保险金额{format_number(insurance_amount)}元左右的产品")
        if deductible is not None:
            deductible_queries.append(f"我想查询年免赔额{format_number(deductible)}元左右的产品")
        if payment_ratio is not None:
            payment_ratio_queries.append(f"我想查询赔付比例{format_number(payment_ratio)}%的产品")

        joined_contents = " ".join(as_text(item) for item in contents)
        merged_text = f"{product_name} {raw_data} {joined_contents}"
        if "补充医疗" in merged_text:
            keyword_queries.append("我想查询补充医疗相关产品")
        if "医疗" in merged_text:
            keyword_queries.append("我想查询医疗相关产品")
        if "住院津贴" in merged_text or "日津贴额" in merged_text:
            keyword_queries.append("我想查询住院津贴相关产品")
        if "门（急）诊" in merged_text or "门急诊" in merged_text:
            keyword_queries.append("我想查询门急诊相关产品")
        if "非医疗" in merged_text:
            keyword_queries.append("我想查询非医疗相关产品")
        if "扩展乙类赔付比例100%" in merged_text:
            keyword_queries.append("我想查询扩展乙类赔付比例100%的产品")
        if "扩展丙类赔付比例100%" in merged_text:
            keyword_queries.append("我想查询扩展丙类赔付比例100%的产品")
        if "赔付天数365天" in merged_text:
            keyword_queries.append("我想查询赔付天数365天的产品")

    queries = (
        product_type_queries
        + amount_queries
        + insurance_amount_queries
        + deductible_queries
        + payment_ratio_queries
        + keyword_queries
        + product_name_queries
    )
    return deduplicate_keep_order(queries)


def build_queries(preview_points: list[dict[str, Any]], max_queries: int) -> list[str]:
    queries = DEFAULT_TEST_QUERIES + build_generated_queries(preview_points)
    return deduplicate_keep_order(queries)[:max_queries]


def embed_query(
    query: str,
    model_name: str,
    dimensions: int | None,
    api_key: str,
    base_url: str,
) -> list[float]:
    if not api_key:
        raise ValueError(
            "Embedding API key is required. Set DASHSCOPE_API_KEY/OPENAI_API_KEY or pass --embedding-api-key."
        )

    request_url = base_url.rstrip("/") + "/embeddings"
    request_body: dict[str, Any] = {"input": [query], "model": model_name}
    if dimensions is not None:
        request_body["dimensions"] = dimensions
    payload = json.dumps(request_body).encode("utf-8")
    request = urllib.request.Request(
        request_url,
        data=payload,
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=120) as response:
            response_body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        error_body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Embedding request failed: status={exc.code}, body={error_body}"
        ) from exc

    data = json.loads(response_body).get("data", [])
    if not isinstance(data, list) or len(data) != 1:
        raise RuntimeError("Embedding response size mismatch.")

    vector = data[0].get("embedding")
    if not isinstance(vector, list):
        raise RuntimeError("Embedding response is missing vector data.")
    return [float(item) for item in vector]


def search_points(
    client: QdrantClient,
    collection_name: str,
    query_vector: list[float],
    top_k: int,
) -> list[Any]:
    try:
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )
        return list(response.points)
    except AttributeError:
        return client.search(
            collection_name=collection_name,
            query_vector=query_vector,
            limit=top_k,
            with_payload=True,
            with_vectors=False,
        )


def print_query_plan(queries: list[str], top_k: int) -> None:
    print("=" * 100)
    print(f"[INFO] Ready to run {len(queries)} queries, top_k={top_k}")
    for index, query in enumerate(queries, start=1):
        print(f"  {index}. {query}")
    print("=" * 100)


def print_results(query: str, results: list[Any]) -> None:
    print()
    print("-" * 100)
    print(f"[QUERY] {query}")
    if not results:
        print("[RESULT] No hits")
        return

    for index, point in enumerate(results, start=1):
        payload = getattr(point, "payload", {}) or {}
        structured = payload.get("structured_data", {})
        if not isinstance(structured, dict):
            structured = {}

        score = getattr(point, "score", None)
        data_id = as_text(payload.get("data_id"))
        product_type = as_text(structured.get("product_type"))
        product_name = as_text(structured.get("insurance_product"))
        amount = format_number(structured.get("amount"))
        insurance_amount = format_number(structured.get("insurance_amount"))
        deductible = format_number(structured.get("deductible"))
        payment_ratio = format_number(structured.get("payment_ratio"))
        raw_data = as_text(payload.get("raw_data"))

        print(
            f"[HIT {index}] score={score:.4f} | data_id={data_id} | "
            f"product_type={product_type} | product={product_name}"
        )
        print(
            f"         amount={amount} | insurance_amount={insurance_amount} | "
            f"deductible={deductible} | payment_ratio={payment_ratio}"
        )
        print(f"         raw_data={raw_data}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run vector search test scenarios for Qdrant collection _product_info."
    )
    parser.add_argument("--url", default=DEFAULT_QDRANT_URL, help="Qdrant URL")
    parser.add_argument("--api-key", default=DEFAULT_QDRANT_API_KEY, help="Qdrant API key")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="Qdrant collection name")
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, help="Embedding model name")
    parser.add_argument(
        "--embedding-dimensions",
        type=int,
        default=DEFAULT_EMBEDDING_DIMENSIONS,
        help="Embedding vector dimensions",
    )
    parser.add_argument(
        "--embedding-api-key",
        default=DEFAULT_EMBEDDING_API_KEY,
        help="DashScope/OpenAI-compatible embedding API key",
    )
    parser.add_argument(
        "--embedding-base-url",
        default=DEFAULT_EMBEDDING_BASE_URL,
        help="DashScope/OpenAI-compatible embedding base URL",
    )
    parser.add_argument("--top-k", type=int, default=DEFAULT_TOP_K, help="Top K results per query")
    parser.add_argument(
        "--query",
        action="append",
        help="Custom query. Can be passed multiple times. If set, only these queries are run.",
    )
    parser.add_argument(
        "--preview",
        type=Path,
        default=DEFAULT_PREVIEW_FILE,
        help="Preview JSON used to generate extra test queries",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=DEFAULT_MAX_QUERIES,
        help="Max number of auto-generated test queries",
    )
    return parser.parse_args()


def main() -> None:
    _clean_sys_path()
    args = parse_args()

    preview_points = load_preview_points(args.preview)
    queries = deduplicate_keep_order(args.query) if args.query else build_queries(preview_points, args.max_queries)
    if not queries:
        raise ValueError("No queries to run.")

    client = QdrantClient(url=args.url, api_key=args.api_key, timeout=60)
    count = client.count(args.collection).count
    if count == 0:
        raise ValueError(
            f"Collection '{args.collection}' is empty. "
            f"Import data first, then run this script again."
        )

    print(f"[INFO] Connected to collection={args.collection}, point_count={count}")
    print(f"[INFO] Using embedding model: {args.model}")

    print_query_plan(queries, args.top_k)
    for query in queries:
        query_vector = embed_query(
            query=query,
            model_name=args.model,
            dimensions=args.embedding_dimensions,
            api_key=args.embedding_api_key,
            base_url=args.embedding_base_url,
        )
        results = search_points(
            client=client,
            collection_name=args.collection,
            query_vector=query_vector,
            top_k=args.top_k,
        )
        print_results(query, results)


if __name__ == "__main__":
    main()
