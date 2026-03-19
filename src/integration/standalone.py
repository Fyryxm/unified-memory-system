"""
Standalone Memory - Independent usage without OpenClaw
"""

from typing import List, Dict
import os
import sqlite3
from datetime import datetime

from ..extractors.rule_extractor import RuleExtractor
from ..storage.bio_memory import BioMemorySystem
from ..retrieval.embedder import EmbeddingEngine


class StandaloneMemory:
    """
    Standalone memory system
    
    Usage:
        from unified_memory import StandaloneMemory
        
        memory = StandaloneMemory()
        memory.process("我素食，对坚果过敏")
        results = memory.search("用户偏好")
    """
    
    def __init__(
        self,
        db_path: str = "memory.db",
        embedding_model: str = "mxbai-embed-large:latest"
    ):
        self.extractor = RuleExtractor()
        self.storage = BioMemorySystem(
            working_capacity=7,
            use_embedding=True,
            db_path=db_path
        )
        self.retrieval = EmbeddingEngine(model=embedding_model)
        
    def process(self, content: str, metadata: Dict = None) -> Dict:
        """
        Process content and extract memories
        
        Args:
            content: Input content
            metadata: Optional metadata
            
        Returns:
            Processing result
        """
        extracted = self.extractor.extract(content)
        
        stored = []
        for mem in extracted:
            result = self.storage.process(
                content=mem.content,
                memory_type=mem.category
            )
            stored.append(result)
        
        return {
            "extracted": len(extracted),
            "stored": len(stored)
        }
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """Search memories"""
        return self.storage.recall(query, top_k)
    
    def close(self):
        """Close and save"""
        self.storage.close()