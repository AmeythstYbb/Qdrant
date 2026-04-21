import json
from llm.base import BaseLLM
from vector_store import searcher

EXTRACT_PROMPT = """
你是保险理赔助手，请从用户输入中提取关键信息，只返回 JSON，不要多余内容。

用户输入："{user_input}"

返回格式：
{{
  "intent": "用户意图，如：查询理赔方案",
  "injury_or_event": "伤害或事件描述，如：腿部受伤",
  "insurance_type_guess": "推测险种，如：意外险、人身险",
  "rewritten_query": "改写为适合检索的简洁语句，如：腿部意外受伤理赔方案"
}}
"""


class ClaimsAgent:
    def __init__(self, llm: BaseLLM):
        self.llm = llm

    def _extract_intent(self, user_input: str) -> dict:
        prompt = EXTRACT_PROMPT.format(user_input=user_input)
        raw = self.llm.chat(prompt)
        # 兼容 LLM 返回 markdown 代码块的情况
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        return json.loads(raw.strip())

    def query(self, user_input: str, top_k: int = 3) -> dict:
        """
        主查询入口：意图拆解 + 向量检索

        返回：
        {
            "parsed": { intent, injury_or_event, insurance_type_guess, rewritten_query },
            "results": [ { score, text, type, scenario }, ... ]
        }
        """
        print(f"\n[用户输入] {user_input}")

        # Step 1: LLM 意图拆解
        parsed = self._extract_intent(user_input)
        print(f"[意图解析] {json.dumps(parsed, ensure_ascii=False)}")

        # Step 2: 用改写后的 query 做向量检索
        search_text = parsed.get("rewritten_query", user_input)
        results = searcher.search(search_text, top_k=top_k)

        return {"parsed": parsed, "results": results}
