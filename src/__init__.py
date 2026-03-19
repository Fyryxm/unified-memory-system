"""
Unified Memory System - Agent Memory Integration
"""

__version__ = "1.0.0"
__author__ = "OpenClaw Agent"

from .extractors.rule_extractor import RuleExtractor
from .storage.bio_memory import BioMemorySystem
from .retrieval.embedder import EmbeddingEngine
from .integration.openclaw import OpenClawMemory

__all__ = [
    "RuleExtractor",
    "BioMemorySystem",
    "EmbeddingEngine",
    "OpenClawMemory",
    "UnifiedMemorySystem",
]

class UnifiedMemorySystem:
    """
    Unified Memory System - 零成本提取 + 仿生架构 + SOTA 语义搜索
    
    Layer 1: 智能提取 (Smart Memory - 零成本)
    Layer 2: 仿生存储 (Bio Memory - 仿生架构)
    Layer 3: 语义搜索 (mxbai-embed-large - SOTA)
    """
    
    def __init__(
        self,
        storage_backend: str = "sqlite",
        embedding_model: str = "mxbai-embed-large",
        working_capacity: int = 7,
        db_path: str = None
    ):
        self.extractor = RuleExtractor()
        self.storage = BioMemorySystem(
            working_capacity=working_capacity,
            use_embedding=True,
            db_path=db_path
        )
        self.retrieval = EmbeddingEngine(model=embedding_model)
        
    def process(self, content: str, metadata: dict = None) -> dict:
        """
        处理对话内容，自动提取和存储记忆
        
        Args:
            content: 对话内容
            metadata: 可选元数据
            
        Returns:
            {
                "extracted": [...],  # 提取的记忆列表
                "stored": [...],     # 存储的记忆列表
                "skipped": [...]     # 跳过的记忆（重复/冲突）
            }
        """
        # Layer 1: 提取
        extracted = self.extractor.extract(content)
        
        # Layer 2: 存储
        stored = []
        skipped = []
        
        for mem in extracted:
            result = self.storage.process(
                content=mem.content,
                memory_type=mem.category,
                metadata=metadata
            )
            if result.get("stored"):
                stored.append(result)
            else:
                skipped.append(result)
        
        return {
            "extracted": extracted,
            "stored": stored,
            "skipped": skipped
        }
    
    def search(self, query: str, top_k: int = 5, use_semantic: bool = True) -> list:
        """
        检索相关记忆
        
        Args:
            query: 查询内容
            top_k: 返回结果数量
            use_semantic: 是否使用语义搜索
            
        Returns:
            记忆列表，按相关性排序
        """
        if use_semantic:
            # Layer 3: 语义搜索
            return self.retrieval.search(query, top_k)
        else:
            # Layer 2: 关键词搜索
            return self.storage.recall(query, top_k)
    
    def status(self) -> dict:
        """返回系统状态"""
        return {
            "storage": self.storage.status(),
            "retrieval": self.retrieval.status(),
            "extractor": self.extractor.status()
        }
    
    def close(self):
        """关闭系统，保存数据"""
        self.storage.close()