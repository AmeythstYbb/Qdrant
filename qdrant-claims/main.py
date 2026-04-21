from vector_store.indexer import index_claims
from agent.claims_agent import ClaimsAgent

# ============================================================
# 切换 LLM：取消注释对应的一行即可
# ============================================================
# from llm.base import OpenAILLM
from llm.base import ClaudeLLM
# from llm.base import OllamaLLM   # 默认使用本地 Ollama

# 示例理赔数据
CLAIMS_DATA = [
    {
        "id": 1,
        "text": "理赔方案1：客户发生交通事故后可申请人身险理赔，需提供事故认定书和医疗证明。",
        "type": "人身险",
        "scenario": "交通事故"
    },
    {
        "id": 2,
        "text": "理赔方案2：因自然灾害导致财产损失，可申请财产险理赔，需提供现场照片和损失清单。",
        "type": "财产险",
        "scenario": "自然灾害"
    },
    {
        "id": 3,
        "text": "理赔方案3：重大疾病确诊后可一次性领取保险金，需提供三级甲等医院诊断证明。",
        "type": "重疾险",
        "scenario": "重大疾病"
    },
    {
        "id": 4,
        "text": "理赔方案4：意外伤害导致残疾，按残疾程度比例理赔，需提供劳动能力鉴定报告。",
        "type": "意外险",
        "scenario": "意外伤害"
    },
]


def main():
    # ---- Step 1: 写入数据（首次运行执行，之后可注释掉）----
    print("=" * 50)
    print("写入理赔数据到 Qdrant...")
    index_claims(CLAIMS_DATA)

    # ---- Step 2: 初始化 Agent ----
    # llm = OllamaLLM(model="qwen2.5:7b")
    # llm = OpenAILLM(model="gpt-4o-mini")
    llm = ClaudeLLM(model="claude-sonnet-4-6")
    agent = ClaimsAgent(llm=llm)

    # ---- Step 3: 查询测试 ----
    print("=" * 50)
    # result = agent.query("我腿受伤了，我想查询相关的理赔方案")
    result = agent.query("我家发生了火灾，我想查询相关的理赔方案")

    print("\n=== 匹配结果 ===")
    for i, r in enumerate(result["results"], 1):
        print(f"{i}. [相似度: {r['score']}] [{r['type']}] {r['text']}")


if __name__ == "__main__":
    main()
