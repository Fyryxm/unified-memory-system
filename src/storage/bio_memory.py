#!/usr/bin/env python3
"""
仿生记忆系统 - 向量检索增强版

集成语义搜索能力：
1. 使用sentence-transformers进行embedding
2. 余弦相似度检索
3. 多线索融合（关键词 + 语义）

依赖: pip install numpy sentence-transformers
"""

import sys
import json
import math
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Tuple
from dataclasses import dataclass, field
from collections import defaultdict
import hashlib

# ============================================
# 可选依赖处理
# ============================================

try:
    import numpy as np
    NUMPY_AVAILABLE = True
except ImportError:
    NUMPY_AVAILABLE = False
    print("警告: numpy未安装，使用纯Python实现")

try:
    from sentence_transformers import SentenceTransformer
    EMBEDDING_AVAILABLE = True
except ImportError:
    EMBEDDING_AVAILABLE = False
    print("警告: sentence-transformers未安装，使用关键词匹配")

# ============================================
# 核心数据结构
# ============================================

@dataclass
class MemoryItem:
    """记忆项"""
    id: str
    content: str
    memory_type: str = "episodic"
    importance: float = 0.5
    emotional_weight: float = 0.0
    access_count: int = 0
    decay_rate: float = 0.1
    last_access: datetime = field(default_factory=datetime.now)
    consolidation_level: float = 0.0
    associations: List[str] = field(default_factory=list)
    embedding: Optional[List[float]] = None
    metadata: Dict = field(default_factory=dict)
    
    def calculate_retention(self) -> float:
        """计算保持率（Ebbinghaus遗忘曲线）"""
        time_passed = (datetime.now() - self.last_access).total_seconds() / 3600
        strength = (
            self.importance * 0.4 +
            self.emotional_weight * 0.3 +
            min(self.access_count / 10, 0.3) * 0.3 +
            self.consolidation_level * 0.2
        )
        retention = math.exp(-time_passed / (strength * 100 + 1))
        return retention * self.importance
    
    def strengthen(self, amount: float = 0.1):
        """强化记忆"""
        self.access_count += 1
        self.importance = min(1.0, self.importance + amount)
        self.last_access = datetime.now()
        self.consolidation_level = min(1.0, self.consolidation_level + amount * 0.5)
    
    def to_dict(self) -> Dict:
        """序列化"""
        return {
            "id": self.id,
            "content": self.content,
            "memory_type": self.memory_type,
            "importance": self.importance,
            "emotional_weight": self.emotional_weight,
            "access_count": self.access_count,
            "decay_rate": self.decay_rate,
            "last_access": self.last_access.isoformat(),
            "consolidation_level": self.consolidation_level,
            "associations": self.associations,
            "metadata": self.metadata
        }


# ============================================
# 向量检索器
# ============================================

class VectorStore:
    """向量存储与检索"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.vectors: Dict[str, List[float]] = {}
        self.dimension = 384  # MiniLM默认维度
        
        if EMBEDDING_AVAILABLE:
            try:
                self.model = SentenceTransformer(model_name)
                self.dimension = self.model.get_sentence_embedding_dimension()
                print(f"✓ 加载embedding模型: {model_name} (维度: {self.dimension})")
            except Exception as e:
                print(f"✗ 加载embedding模型失败: {e}")
    
    def encode(self, text: str) -> List[float]:
        """编码文本为向量"""
        if self.model:
            embedding = self.model.encode(text, convert_to_numpy=True)
            return embedding.tolist()
        else:
            # Fallback: 使用简单的hash向量
            return self._hash_vector(text)
    
    def _hash_vector(self, text: str) -> List[float]:
        """简单的hash向量（fallback）"""
        # 使用hash生成伪向量
        h = int(hashlib.md5(text.encode()).hexdigest(), 16)
        vec = []
        for i in range(self.dimension):
            h = (h * 1103515245 + 12345) & 0x7fffffff
            vec.append((h / 0x7fffffff) * 2 - 1)
        return vec
    
    def add(self, id: str, text: str) -> List[float]:
        """添加向量"""
        embedding = self.encode(text)
        self.vectors[id] = embedding
        return embedding
    
    def get(self, id: str) -> Optional[List[float]]:
        """获取向量"""
        return self.vectors.get(id)
    
    def search(self, query: str, top_k: int = 5) -> List[Tuple[str, float]]:
        """语义搜索"""
        if not self.vectors:
            return []
        
        query_vec = self.encode(query)
        results = []
        
        for id, vec in self.vectors.items():
            similarity = self._cosine_similarity(query_vec, vec)
            results.append((id, similarity))
        
        # 排序
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]
    
    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:
        """计算余弦相似度"""
        if NUMPY_AVAILABLE:
            v1 = np.array(vec1)
            v2 = np.array(vec2)
            return np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        else:
            # 纯Python实现
            dot = sum(a * b for a, b in zip(vec1, vec2))
            norm1 = math.sqrt(sum(a * a for a in vec1))
            norm2 = math.sqrt(sum(b * b for b in vec2))
            return dot / (norm1 * norm2 + 1e-8)
    
    def remove(self, id: str):
        """移除向量"""
        if id in self.vectors:
            del self.vectors[id]


# ============================================
# 感觉过滤层
# ============================================

class SensoryFilter:
    """感觉过滤层 - 注意力机制"""
    
    def __init__(self):
        self.keywords_high = ["重要", "紧急", "错误", "必须", "关键", "密码", "配置"]
        self.keywords_medium = ["需要", "应该", "考虑", "尝试", "记住"]
        self.keywords_low = ["随便", "测试", "忽略", "无关"]
        self.emotion_words = ["喜欢", "讨厌", "开心", "生气", "惊讶"]
    
    def process(self, content: str) -> Dict:
        """处理输入"""
        importance = 0.5
        emotional_weight = 0.0
        
        # 重要性判断
        for kw in self.keywords_high:
            if kw in content:
                importance = min(1.0, importance + 0.25)
        
        for kw in self.keywords_medium:
            if kw in content:
                importance = min(1.0, importance + 0.1)
        
        for kw in self.keywords_low:
            if kw in content:
                importance = max(0.1, importance - 0.2)
        
        # 情绪判断
        for kw in self.emotion_words:
            if kw in content:
                emotional_weight = min(1.0, emotional_weight + 0.3)
        
        return {
            "content": content,
            "importance": importance,
            "emotional_weight": emotional_weight,
            "should_process": importance >= 0.3,
            "attention_level": "high" if importance >= 0.7 else ("medium" if importance >= 0.4 else "low")
        }


# ============================================
# 工作记忆
# ============================================

class WorkingMemory:
    """工作记忆 - 7±2容量限制"""
    
    def __init__(self, capacity: int = 7):
        self.capacity = capacity
        self.items: List[MemoryItem] = []
    
    def add(self, item: MemoryItem) -> Dict:
        """添加记忆项"""
        result = {"success": True, "action": "added", "removed_item": None}
        
        if len(self.items) >= self.capacity:
            removed = self.items.pop(0)
            result["action"] = "displaced"
            result["removed_item"] = removed.id
        
        self.items.append(item)
        result["current_size"] = len(self.items)
        result["capacity"] = self.capacity
        
        return result
    
    def get(self, index: int = -1) -> Optional[MemoryItem]:
        """获取记忆项"""
        if -len(self.items) <= index < len(self.items):
            item = self.items[index]
            item.strengthen()
            return item
        return None
    
    def search_keyword(self, query: str) -> List[MemoryItem]:
        """关键词搜索"""
        results = []
        for item in self.items:
            if query.lower() in item.content.lower():
                item.strengthen()
                results.append(item)
        return results
    
    def get_all(self) -> List[MemoryItem]:
        """获取所有项"""
        return self.items.copy()
    
    def clear(self):
        """清空"""
        self.items.clear()


# ============================================
# 海马体层
# ============================================

class Hippocampus:
    """海马体层 - 快速编码，情节记忆"""
    
    def __init__(self, max_items: int = 100, vector_store: VectorStore = None):
        self.max_items = max_items
        self.episodes: Dict[str, MemoryItem] = {}
        self.vector_store = vector_store
    
    def encode(self, content: str, importance: float = 0.5, emotional_weight: float = 0.0) -> MemoryItem:
        """编码新记忆"""
        item_id = f"hipp_{hashlib.md5(f'{content}{datetime.now().isoformat()}'.encode()).hexdigest()[:8]}"
        
        item = MemoryItem(
            id=item_id,
            content=content,
            memory_type="episodic",
            importance=importance,
            emotional_weight=emotional_weight
        )
        
        # 添加向量
        if self.vector_store:
            item.embedding = self.vector_store.add(item_id, content)
        
        # 容量限制
        if len(self.episodes) >= self.max_items:
            self._forget_least_important()
        
        self.episodes[item_id] = item
        return item
    
    def _forget_least_important(self):
        """遗忘最不重要的"""
        if not self.episodes:
            return
        
        min_retention = float('inf')
        min_id = None
        
        for id, item in self.episodes.items():
            retention = item.calculate_retention()
            if retention < min_retention:
                min_retention = retention
                min_id = id
        
        if min_id:
            del self.episodes[min_id]
            if self.vector_store:
                self.vector_store.remove(min_id)
    
    def search_keyword(self, query: str) -> List[MemoryItem]:
        """关键词搜索"""
        results = []
        for item in self.episodes.values():
            if query.lower() in item.content.lower():
                item.strengthen()
                results.append(item)
        return results
    
    def search_semantic(self, query: str, top_k: int = 5) -> List[Tuple[MemoryItem, float]]:
        """语义搜索"""
        if not self.vector_store:
            return []
        
        results = self.vector_store.search(query, top_k)
        
        memory_results = []
        for id, similarity in results:
            if id in self.episodes:
                item = self.episodes[id]
                item.strengthen()
                memory_results.append((item, similarity))
        
        return memory_results
    
    def get_all(self) -> List[MemoryItem]:
        """获取所有"""
        return list(self.episodes.values())


# ============================================
# 新皮层层
# ============================================

class Neocortex:
    """新皮层层 - 长期语义记忆"""
    
    def __init__(self, vector_store: VectorStore = None):
        self.knowledge: Dict[str, MemoryItem] = {}
        self.concepts: Dict[str, List[str]] = defaultdict(list)
        self.vector_store = vector_store
    
    def store(self, item: MemoryItem):
        """存储长期记忆"""
        # 提取概念
        words = item.content.split()
        for word in words:
            if len(word) > 1:
                self.concepts[word.lower()].append(item.id)
        
        # 添加向量
        if self.vector_store and not item.embedding:
            item.embedding = self.vector_store.add(item.id, item.content)
        
        self.knowledge[item.id] = item
    
    def search_keyword(self, query: str) -> List[MemoryItem]:
        """关键词搜索"""
        results = []
        seen = set()
        
        words = query.split()
        for word in words:
            if word.lower() in self.concepts:
                for item_id in self.concepts[word.lower()]:
                    if item_id not in seen and item_id in self.knowledge:
                        item = self.knowledge[item_id]
                        item.strengthen()
                        results.append(item)
                        seen.add(item_id)
        
        return results
    
    def search_semantic(self, query: str, top_k: int = 5) -> List[Tuple[MemoryItem, float]]:
        """语义搜索"""
        if not self.vector_store:
            return []
        
        results = self.vector_store.search(query, top_k)
        
        memory_results = []
        for id, similarity in results:
            if id in self.knowledge:
                item = self.knowledge[id]
                item.strengthen()
                memory_results.append((item, similarity))
        
        return memory_results


# ============================================
# 统一记忆系统
# ============================================

class BioMemorySystem:
    """仿生记忆系统 - 向量检索增强版"""
    
    def __init__(
        self,
        working_capacity: int = 7,
        hippocampus_capacity: int = 100,
        use_embedding: bool = True
    ):
        # 向量存储（可选）
        self.vector_store = VectorStore() if use_embedding and EMBEDDING_AVAILABLE else None
        
        # 四层记忆
        self.sensory_filter = SensoryFilter()
        self.working_memory = WorkingMemory(capacity=working_capacity)
        self.hippocampus = Hippocampus(
            max_items=hippocampus_capacity,
            vector_store=self.vector_store
        )
        self.neocortex = Neocortex(vector_store=self.vector_store)
        
        # 统计
        self.stats = {
            "total_processed": 0,
            "filtered_out": 0,
            "stored_working": 0,
            "stored_hippocampus": 0,
            "consolidated": 0
        }
        
        print(f"✓ 仿生记忆系统初始化完成")
        print(f"  - 工作记忆容量: {working_capacity}")
        print(f"  - 海马体容量: {hippocampus_capacity}")
        print(f"  - 语义搜索: {'启用' if self.vector_store else '禁用'}")
    
    def process(self, content: str, metadata: Dict = None) -> Dict:
        """处理输入"""
        result = {
            "status": "processed",
            "importance": 0.5,
            "stored_in": []
        }
        
        # Layer 0: 感觉过滤
        filtered = self.sensory_filter.process(content)
        result["importance"] = filtered["importance"]
        result["attention_level"] = filtered["attention_level"]
        
        if not filtered["should_process"]:
            self.stats["filtered_out"] += 1
            result["status"] = "filtered"
            return result
        
        # Layer 1: 工作记忆
        wm_item = MemoryItem(
            id=f"wm_{self.stats['total_processed']}",
            content=content,
            importance=filtered["importance"],
            emotional_weight=filtered["emotional_weight"],
            metadata=metadata or {}
        )
        
        wm_result = self.working_memory.add(wm_item)
        result["working_memory"] = wm_result
        result["stored_in"].append("working_memory")
        self.stats["stored_working"] += 1
        
        # Layer 2: 海马体（重要信息）
        if filtered["importance"] >= 0.6 or filtered["emotional_weight"] >= 0.3:
            hipp_item = self.hippocampus.encode(
                content=content,
                importance=filtered["importance"],
                emotional_weight=filtered["emotional_weight"]
            )
            if metadata:
                hipp_item.metadata = metadata
            result["hippocampus_id"] = hipp_item.id
            result["stored_in"].append("hippocampus")
            self.stats["stored_hippocampus"] += 1
        
        self.stats["total_processed"] += 1
        return result
    
    def recall(
        self,
        query: str,
        top_k: int = 5,
        use_semantic: bool = True
    ) -> List[Dict]:
        """检索记忆（多线索融合）"""
        results = []
        seen_ids = set()
        
        # 1. 从工作记忆检索（关键词）
        wm_results = self.working_memory.search_keyword(query)
        for item in wm_results:
            if item.id not in seen_ids:
                results.append({
                    "source": "working_memory",
                    "id": item.id,
                    "content": item.content,
                    "retention": item.calculate_retention(),
                    "similarity": 1.0,  # 关键词匹配视为完美相似度
                    "importance": item.importance
                })
                seen_ids.add(item.id)
        
        # 2. 从海马体检索
        if use_semantic and self.vector_store:
            # 语义搜索
            hipp_results = self.hippocampus.search_semantic(query, top_k)
            for item, similarity in hipp_results:
                if item.id not in seen_ids:
                    results.append({
                        "source": "hippocampus",
                        "id": item.id,
                        "content": item.content,
                        "retention": item.calculate_retention(),
                        "similarity": similarity,
                        "importance": item.importance
                    })
                    seen_ids.add(item.id)
        else:
            # 关键词搜索
            hipp_results = self.hippocampus.search_keyword(query)
            for item in hipp_results:
                if item.id not in seen_ids:
                    results.append({
                        "source": "hippocampus",
                        "id": item.id,
                        "content": item.content,
                        "retention": item.calculate_retention(),
                        "similarity": 1.0,
                        "importance": item.importance
                    })
                    seen_ids.add(item.id)
        
        # 3. 从新皮层检索
        if use_semantic and self.vector_store:
            neo_results = self.neocortex.search_semantic(query, top_k)
            for item, similarity in neo_results:
                if item.id not in seen_ids:
                    results.append({
                        "source": "neocortex",
                        "id": item.id,
                        "content": item.content,
                        "retention": item.calculate_retention(),
                        "similarity": similarity,
                        "importance": item.importance
                    })
                    seen_ids.add(item.id)
        else:
            neo_results = self.neocortex.search_keyword(query)
            for item in neo_results:
                if item.id not in seen_ids:
                    results.append({
                        "source": "neocortex",
                        "id": item.id,
                        "content": item.content,
                        "retention": item.calculate_retention(),
                        "similarity": 1.0,
                        "importance": item.importance
                    })
                    seen_ids.add(item.id)
        
        # 排序：综合分数 = 保持率 * 0.3 + 相似度 * 0.4 + 重要性 * 0.3
        for r in results:
            r["score"] = (
                r["retention"] * 0.3 +
                r["similarity"] * 0.4 +
                r["importance"] * 0.3
            )
        
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_k]
    
    def consolidate(self, retention_threshold: float = 0.5) -> Dict:
        """睡眠巩固（海马体→新皮层）"""
        consolidated = 0
        
        for item in self.hippocampus.get_all():
            if item.calculate_retention() >= retention_threshold:
                self.neocortex.store(item)
                consolidated += 1
        
        self.stats["consolidated"] += consolidated
        
        return {
            "consolidated": consolidated,
            "hippocampus_count": len(self.hippocampus.episodes),
            "neocortex_count": len(self.neocortex.knowledge)
        }
    
    def status(self) -> Dict:
        """系统状态"""
        return {
            "working_memory": {
                "size": len(self.working_memory.items),
                "capacity": self.working_memory.capacity,
                "utilization": len(self.working_memory.items) / self.working_memory.capacity
            },
            "hippocampus": {
                "count": len(self.hippocampus.episodes),
                "max_items": self.hippocampus.max_items
            },
            "neocortex": {
                "knowledge_count": len(self.neocortex.knowledge),
                "concept_count": len(self.neocortex.concepts)
            },
            "vector_store": {
                "enabled": self.vector_store is not None,
                "vectors": len(self.vector_store.vectors) if self.vector_store else 0
            },
            "stats": self.stats
        }


# ============================================
# 测试
# ============================================

def test_semantic_search():
    """测试语义搜索"""
    print("\n" + "="*60)
    print("测试: 语义搜索")
    print("="*60)
    
    memory = BioMemorySystem(use_embedding=EMBEDDING_AVAILABLE)
    
    # 添加记忆
    memories = [
        "我喜欢在周末去公园散步",
        "Python是一门优秀的编程语言",
        "机器学习可以解决很多复杂问题",
        "我偏爱意大利菜，尤其是披萨",
        "深度学习需要大量计算资源",
        "周末通常我会睡到中午"
    ]
    
    print("\n存储记忆:")
    for m in memories:
        result = memory.process(m)
        print(f"  ✓ {m[:30]}... → 重要性: {result['importance']:.2f}")
    
    # 语义搜索
    queries = [
        "休闲活动",
        "技术相关",
        "饮食习惯"
    ]
    
    print("\n语义搜索测试:")
    for query in queries:
        print(f"\n查询: '{query}'")
        results = memory.recall(query, top_k=3)
        for r in results:
            print(f"  [{r['source']}] {r['content'][:40]}... (相似度: {r['similarity']:.3f}, 分数: {r['score']:.3f})")
    
    print(f"\n✅ 语义搜索{'启用' if EMBEDDING_AVAILABLE else '降级为关键词搜索'}")


def test_full_system():
    """测试完整系统"""
    print("\n" + "="*60)
    print("测试: 完整系统")
    print("="*60)
    
    memory = BioMemorySystem(working_capacity=5, hippocampus_capacity=20)
    
    # 测试容量限制
    print("\n测试工作记忆容量（容量=5）:")
    for i in range(8):
        result = memory.process(f"测试消息 {i+1}")
        wm = result.get("working_memory", {})
        if wm.get("removed_item"):
            print(f"  [{i+1}] 添加，移除: {wm['removed_item']}")
        else:
            print(f"  [{i+1}] 添加，当前: {wm['current_size']}/{wm['capacity']}")
    
    # 测试重要性
    print("\n测试注意力过滤:")
    test_inputs = [
        ("普通消息", "普通"),
        ("重要配置！密码是123", "重要"),
        ("紧急！系统崩溃", "紧急"),
        ("随便测试一下", "低优先级")
    ]
    
    for content, desc in test_inputs:
        result = memory.process(content)
        print(f"  [{desc}] 重要性: {result['importance']:.2f}, 级别: {result['attention_level']}")
    
    # 测试巩固
    print("\n测试睡眠巩固:")
    memory.process("关键决策：使用PostgreSQL数据库")
    memory.process("重要配置：API密钥存储在环境变量")
    
    print(f"  巩固前: 海马体={len(memory.hippocampus.episodes)}, 新皮层={len(memory.neocortex.knowledge)}")
    result = memory.consolidate()
    print(f"  巩固了 {result['consolidated']} 条记忆")
    print(f"  巩固后: 海马体={len(memory.hippocampus.episodes)}, 新皮层={len(memory.neocortex.knowledge)}")
    
    # 状态
    print("\n系统状态:")
    status = memory.status()
    print(f"  工作记忆: {status['working_memory']['size']}/{status['working_memory']['capacity']}")
    print(f"  海马体: {status['hippocampus']['count']}/{status['hippocampus']['max_items']}")
    print(f"  新皮层: {status['neocortex']['knowledge_count']} 条知识")
    print(f"  统计: {status['stats']}")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("🧠 仿生记忆系统 - 向量检索增强版")
    print("="*60)
    
    test_full_system()
    test_semantic_search()
    
    print("\n" + "="*60)
    print("✅ 测试完成")
    print("="*60)