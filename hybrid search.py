from typing import List , Dict, Any, Optional, Set
from langchain_core.vectorstores import VectorStore
from langchain_core.retrievers import BaseRetriever
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from pydantic import Field, ConfigDict
import asyncio
import warnings
from functools import lru_cache
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

try:
    import jieba
except ImportError:
    jieba = None

# 通用中文停用词（精简版，可通过参数自定义扩展）
_DEFAULT_STOP_WORDS = {
    "的", "了", "是", "在", "我", "有", "和", "就", "不", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "没有", "看", "好",
    "自己", "这", "那", "这个", "那个", "他", "她", "它", "们", "而", "与", "之",
    "以", "及", "等", "但", "然而", "因此", "所以", "如果", "虽然", "并且", "或者",
    "什么", "怎么", "为什么", "哪", "哪里", "哪个", "谁", "多少", "几", "吗", "呢",
    "吧", "啊", "哦", "嗯", "呀", "把", "被", "让", "给", "从", "向", "对", "过",
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "can", "shall", "of", "in", "on", "at", "to",
    "for", "with", "by", "about", "into", "through", "during", "before",
    "after", "above", "below", "between", "out", "off", "over", "under",
    "again", "further", "then", "once", "here", "there", "when", "where",
    "why", "how", "all", "both", "each", "few", "more", "most", "other",
    "some", "such", "no", "nor", "not", "only", "own", "same", "so", "than",
    "too", "very", "just", "also", "now", "i", "me", "my", "myself", "we",
    "our", "ours", "ourselves", "you", "your", "yours", "yourself", "he",
    "him", "his", "himself", "she", "her", "hers", "herself", "it", "its",
    "itself", "they", "them", "their", "theirs", "themselves", "what",
    "which", "who", "whom", "this", "that", "these", "those", "am", "or",
}


# 工具函数
@lru_cache(maxsize=1028)
def _tokenize_cached(text: str, stop_words_frozen) -> frozenset:
    """带缓存的粉刺函数，大幅度降低重复分词开销"""
    if jieba is not None:
        words = jieba.lcut(text)
        return frozenset(w for w in words if w.strip() and w not in stop_words_frozen)
    return frozenset(w for w in text.split() if w and w not in stop_words_frozen)

def _tokenize(text: str, stop_words: Optional[Set[str]] = None) -> str:
    """
    分词：中文用jieba 并过滤停用词，英文/回退用空格分隔
    内置 LRU 缓存，重复文本开销几乎为零
    """
    text = text.lower().strip()
    if not text:
        return set()
    
    sw = stop_words if stop_words is not None else _DEFAULT_STOP_WORDS
    # frozenset  可哈希，用于缓存key
    return set(_tokenize_cached(text, frozenset(sw)))

def _normalize_score(scores: List[float]) -> List[float]:
    "Min_Max 归一化到 [0,1],全零时返回全零"
    if not scores:
        return []
    min_s, max_s = min(scores), max(scores)
    if max_s - min_s < 1e-9:
        return [1.0] * len(scores) if max_s > 1e-9 else [0.0] * len(scores)
    return [(s - min_s) / (max_s - min_s) for s in scores]

def _distance_to_similarity(score: float) -> float:
    """将距离值（越小越好）转为相似度（越大越好， 值域0~1）"""
    return 1.0 / (1.0 + max(score, 0.0))

def _compute_keyword_score(query_words: set, content_words: set) -> float:
    """计算关键词匹配分数（F1),兼顾精确率和召回率， 天然值域 0~1"""
    common = query_words & content_words
    if not common:
        return 0.0
    precision = len(common) / max(len(content_words), 1)
    recall = len(common) / max(len(query_words), 1)
    if precision + recall < 1e-9:
        return 0.0
    return 2 * precision * recall / (precision + recall)

def _auto_detect_score_is_distance(vector_store: VectorStore) -> Optional[bool]:
    """自动推断向量库分数类型
    返回 True = 距离值， False = 相似度， None = 无法识别"""
    clas_name = type(vector_store).__name__.lower()
    #已知返回距离值的向量库
    if any(name in clas_name for name in ["chroma","faiss", "sklearn"]):
        return True
    #已知返回相似度的向量库（余弦/点积）
    if any(name in clas_name for name in ["pgvector", "milvus", "qdrant", "weaviate", "pinecone"]):
        return False
    return None


#  向量存全量获取

def _get_all_from_vector_store(
    vector_store: VectorStore, limit: Optional[int] = 1024
) -> List[Dict[str, Any]]:
    """
    从标准 VectorStore 安全获取全量文档
    默认 limit =1024, 防止大量数据下性能爆炸；None 表示不限制
    """
    #优先尝试chroma 内部接口
    try:
        if hasattr(vector_store, "_collection"):
            collection = vector_store._collection
            kwargs: Dict[str, Any] = {"include": ["documents", "metadatas"]}
            if limit is not None:
                kwargs["limit"] = limit
            raw_data = collection.get(**kwargs)
            metadatas = raw_data.get("metadatas") or [{}] * len(raw_data["ids"])
            return [
                {
                    "id": raw_data["ids"][i],
                    "content": raw_data["documents"][i],
                    "metadata": metadatas[i],
                }
                for i in range(len (raw_data["ids"]))
            ]
    except Exception:
        pass

    #回退：自定义扩展方法
    if hasattr(vector_store, "get_all_memories"):
        try:
            return vector_store.get_all_memories(limit=limit)
        except Exception:
            pass

    #最终回退警告
    warnings.warn(
        "当前向量存储不支持全量获取，关键词搜索将不生效。"
        "建议使用 Chroma 或实现 get_all_memories 方法。"
    )
    return []


#核心混合搜索

def hybrid_search(
    query: str,
    vector_memory,
    keyword_weight: float = 0.3,
    top_k: int = 3,
    vector_k: int = 50,
    keyword_k: int = 50,
    keyword_limit: Optional[int] = 1024,
    score_is_distance: Optional[bool] = None,
    use_normalization:bool = False,
    stop_words: Optional[Set[str]] = None,
) -> List[Dict[str, Any]]:
    """
    混合搜索：向量召回 + 关键词召回 → 加权融合重排

    核心修复说明：
    1. 两路独立召回 TopK，避免全量扫描，性能可控
    2. 统一使用向量库原生 ID，确保融合有效
    3. 默认关闭结果内归一化，权重参数语义明确
    4. 自动识别向量库分数类型，降低踩坑概率

    Args:
        query: 查询文本
        vector_memory: 向量记忆对象（自定义记忆 或 LangChain VectorStore）
        keyword_weight: 关键词匹配权重（0~1），默认 0.3
        top_k: 最终返回结果数量
        vector_k: 向量搜索召回数量（增大可提升召回率）
        keyword_k: 关键词搜索召回数量
        keyword_limit: 关键词扫描的最大文档数，默认 1024；None 表示不限制
        score_is_distance: 向量库返回的是否为距离值；None 则自动推断
        use_normalization: 是否启用结果内 Min-Max 归一化；默认关闭
        stop_words: 自定义停用词集合；None 则使用内置默认值
    """
    if not query.strip():
        return []

        #向量搜索
    if isinstance(vector_memory, VectorStore):
        #自动推断分数类型
        if score_is_distance is None:
            score_is_distance = _auto_detect_score_is_distance(vector_memory)
            if score_is_distance is None:
                #无法识别时默认按距离处理，并给出提示
                score_is_distance = True
                warnings.warn(
                    "无法自动识别向量库分数类型，默认按「距离值」处理。"
                    "若排序异常，请手动指定 score_is_distance 参数。"
                )
        docs_with_scores = vector_memory.similarity_search_with_score(query, k=vector_k)
        vector_results = []

        for doc, raw_score in docs_with_scores:
            #统一使用向量库原生ID： 优先metadata.id, 其次 doc.id
            mem_id = doc.metadata.get("id")
            if not mem_id and hasattr(doc, "id") and doc.id:
                mem_id = doc.id
            if not mem_id:
                #极端兜底：用内容哈希生成ID
                mem_id = str(hash(doc.page_content))


            similarity = _distance_to_similarity(raw_score) if score_is_distance else raw_score
            vector_results.append({
                "id": mem_id,
                "similarity": similarity,
                "raw_similarity": raw_score,
                "content": doc.page_content,
                "metadata": doc.metadata,
            })
    else:
        #自定义记忆对象：假定返回的意识相似度且ID自洽
        vector_results = vector_memory.search_memories(query, n_results=vector_k)
        for res in vector_results:
            res.setdefault("raw_similarity", res["similarity"])


    #关键词搜索
    keyword_results = []
    query_words = _tokenize(query, stop_words)

    if not query_words:
        warnings.warn("查询文本全部为停用词，关键词搜索不生效。")
    else:
        #获取候选文档
        if isinstance(vector_memory, VectorStore):
            all_memories = _get_all_from_vector_store(vector_memory, limit=keyword_limit)
        else:
            all_memories = vector_memory.get_all_memories(limit=keyword_limit)

        #计算所有命中文档的分数
        scored = []
        for memory in all_memories:
            content_words = _tokenize(memory["content"], stop_words)
            #快速粗筛：无任何交集的直接跳过
            if not query_words & content_words:
                continue
            keyword_score = _compute_keyword_score(query_words, content_words)
            if keyword_score > 0:
                memory_copy = memory.copy()
                memory_copy["keyword_score"] = keyword_score
                scored.append(memory_copy)

        #关键词侧也取topk,控制后续融合计算量
        scored.sort(key=lambda x: x["keyword_score"], reverse=True)
        scored = scored[:keyword_k]

    #检查ID一致性
    vec_ids = {r["id"] for r in vector_results}
    kw_ids = {r["id"] for r in keyword_results}
    if vec_ids and kw_ids and not (vec_ids & kw_ids):
        warnings.warn(
            "向量结果与关键词结果的 id 无交集，混合融合效果会下降。"
            "建议写入向量库时在 metadata 中显式传入 id 字段。"
        )


    #合并结果
    all_results: Dict[str, Dict[str, Any]] = {}

    for result in vector_results:
        result_id = result["id"]
        all_results[result_id ] = {
            "id": result_id,
            "vector_score": result["similarity"],
            "raw_vector_score": result["raw_similarity"],
            "keyword_score": 0,
            "content": result["content"],
            "metadata": result.get("metadata", []),
        }

# 加权融合+排序
    has_vector = any(r["vector_score"] > 0 for r in all_results.values())
    has_keyword = any(r["keyword_score"] > 0 for r in all_results.values())

    if has_vector and has_keyword:
        if use_normalization:
            #启用归一化模式
            vector_scores = [r["vector_score"] for r in all_results.values()]
            keyword_scores = [r["keyword_score"] for r in all_results.values()]
            norm_vec = _normalize_scores(vector_scores)
            norm_kw = _normalize_scores(keyword_scores)

            for idx, result in enumerate(all_results.values()):
                result["vector_score_norm"] = norm_vec[idx]
                result["keyword_score_norm"] = norm_kw[idx]
                result["combined_score"] = (
                    (1- keyword_weight) * norm_vec[idx]
                    + keyword_weight * norm_kw[idx]
                )
        else:
            # 默认模式：直接加权，语义明确
            # 向量相似度经 _distance_to_similarity 映射后值域 0~1
            # 关键词 F1 天然值域 0~1
            # 两路量纲一致，可直接加权
            for result in all_results.values():
                result["combined_score"] = (
                    (1- keyword_weight) * result["vector_score"]
                    + keyword_weight * result["keyword_score"]
                )
    else:
        #只有单一路径命中是，直接使用原始分数
        for result in all_results.values():
            result["combined_score"] = result["vector_score"] + result["keyword_score"]

    final_results = sorted(
        all_results.values(),
        key=lambda x: x["combined_score"],
        reverse=True,
    )
    return final_results[:top_k]


    #langchain表春 retriever 封装

class HybridRetriever(BaseRetriever):
    """
    langchain 标准混合检索器
    """
    model_config = ConfigDict(arbitrary_types_allowed=True)

    vector_memory: Any = Field(description="向量记忆对象，支持自定义或 langchain vectorstore")
    keyword_weight: float = Field(default=0.3, description="关键词匹配权重（0~1）")
    top_k: int = Field(default=3, description="返回结果的数量")
    vector_k: int = Field(default=50, description="向量召回数量")
    keyword_k: int = Field(default=50, description="关键词召回数量")
    score_is_distance: Optional[bool] = Field(
        default=None,
        description="向量分数是否为距离值； None 自动推断"
    )
    use_normalization: bool = Field(
        default=False,
        description="是否启用结果内归一化；默认关闭，权重语义更明确"
    )

    def _get_relevant_documents(
        self, query: str, *, config: Optional[RunnableConfig] = None
    ) -> List[Document]:
        results =hybrid_search(
            query,
            self.vector_memory,
            keyword_weight=self.keyword_weight,
            top_k=self.top_k,
            vector_k=self.vector_k,
            keyword_k=self.keyword_k,
            score_is_distance=self.score_is_distance,
            use_normalization=self.use_normalization,
        )
        return [
            Document(
                page_content=res["content"],
                metadata={
                    **res.get("metadata", {}),
                    "id": res["id"],
                    "vector_score": res["vector_score"],
                    "keyword_score": res["keyword_score"],
                    "combined_score": res["combined_score"],
                },
            )
            for res in results
        ]

    async def _agent_relevant_documents(
        self, query: str, *, config: Optional[RunnableConfig] = None
    ) -> List[Document]:
        #使用线程池执行，避免阻塞时间循环
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None,
            lambda: self._get_relevant_documents(query, config=config)
        )




if __name__ == "__main__":
    # ---------- 1. 初始化 Embedding 模型 ----------
    # 使用轻量中文向量模型，首次运行会自动下载（约80MB）
    print("正在加载 Embedding 模型...")
    embeddings = HuggingFaceEmbeddings(
        model_name="moka-ai/m3e-small",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    # ---------- 2. 初始化 Chroma 向量库（内存模式） ----------
    print("初始化 Chroma 向量库...")
    vector_store = Chroma(
        collection_name="demo_collection",
        embedding_function=embeddings,
        # persist_directory="./chroma_db"  # 取消注释可持久化到本地磁盘
    )

    # ---------- 3. 准备示例文档并写入 ----------
    # 关键规范：每个文档必须有唯一 id，同时写入 metadata 与 Chroma 原生 ids
    print("写入示例文档...")
    demo_docs = [
        Document(
            page_content="Python 是一种解释型、面向对象的编程语言，语法简洁，适合新手入门。",
            metadata={"id": "doc_001", "category": "编程"}
        ),
        Document(
            page_content="Python 教程推荐从基础语法开始，逐步学习函数、类和常用第三方库。",
            metadata={"id": "doc_002", "category": "编程"}
        ),
        Document(
            page_content="北京春季天气多变，早晚温差大，出行建议携带薄外套。",
            metadata={"id": "doc_003", "category": "生活"}
        ),
        Document(
            page_content="国内旅行推荐云南丽江、大理，风景优美，节奏舒缓，适合度假。",
            metadata={"id": "doc_004", "category": "旅行"}
        ),
        Document(
            page_content="机器学习是人工智能的核心分支，广泛应用于推荐系统、图像识别等场景。",
            metadata={"id": "doc_005", "category": "科技"}
        ),
        Document(
            page_content="每天坚持适量运动和规律作息，有助于提升免疫力和改善睡眠质量。",
            metadata={"id": "doc_006", "category": "健康"}
        ),
    ]

    # 提取 ids 与 metadata 对齐，确保混合搜索 ID 一致
    doc_ids = [doc.metadata["id"] for doc in demo_docs]
    vector_store.add_documents(documents=demo_docs, ids=doc_ids)
    print(f"成功写入 {len(demo_docs)} 条文档。\n")

    # ---------- 4. 测试 1：直接调用 hybrid_search 函数 ----------
    test_query = "Python 入门学习教程"
    print(f"=== 测试查询：{test_query} ===")

    results = hybrid_search(
        query=test_query,
        vector_memory=vector_store,
        keyword_weight=0.3,
        top_k=3
    )

    for i, res in enumerate(results, 1):
        print(f"\n第 {i} 名（综合分：{res['combined_score']:.4f}）")
        print(f"向量分：{res['vector_score']:.4f} | 关键词分：{res['keyword_score']:.4f}")
        print(f"内容：{res['content']}")
        print(f"分类：{res['metadata']['category']}")

    # ---------- 5. 测试 2：使用标准 HybridRetriever ----------
    print("\n\n=== 标准 Retriever 调用测试 ===")
    retriever = HybridRetriever(
        vector_memory=vector_store,
        keyword_weight=0.3,
        top_k=2
    )

    retrieved_docs = retriever.invoke("旅行目的地推荐")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"\n第 {i} 名（综合分：{doc.metadata['combined_score']:.4f}）")
        print(f"内容：{doc.page_content}")