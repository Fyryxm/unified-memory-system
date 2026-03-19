#!/usr/bin/env python3
"""
仿生记忆系统 - 持久化存储

支持：
1. SQLite本地存储
2. JSON导出/导入
3. 定时保存
4. 崩溃恢复

依赖: 无（SQLite内置）
"""

import sqlite3
import json
import os
from datetime import datetime
from typing import Dict, List, Optional, Any
from pathlib import Path
import threading
import time

# 导入核心系统
from bio_memory_vector import (
    BioMemorySystem,
    MemoryItem,
    WorkingMemory,
    Hippocampus,
    Neocortex,
    VectorStore
)


# ============================================
# 持久化管理器
# ============================================

class PersistenceManager:
    """持久化管理器"""
    
    def __init__(self, db_path: str = "memory.db"):
        self.db_path = db_path
        self.conn = None
        self.lock = threading.Lock()
        self._init_db()
    
    def _init_db(self):
        """初始化数据库"""
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        
        # 创建表
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                memory_type TEXT DEFAULT 'episodic',
                importance REAL DEFAULT 0.5,
                emotional_weight REAL DEFAULT 0.0,
                access_count INTEGER DEFAULT 0,
                decay_rate REAL DEFAULT 0.1,
                last_access TEXT,
                consolidation_level REAL DEFAULT 0.0,
                associations TEXT,
                metadata TEXT,
                layer TEXT,
                created_at TEXT,
                embedding BLOB
            );
            
            CREATE INDEX IF NOT EXISTS idx_content ON memories(content);
            CREATE INDEX IF NOT EXISTS idx_importance ON memories(importance);
            CREATE INDEX IF NOT EXISTS idx_layer ON memories(layer);
            CREATE INDEX IF NOT EXISTS idx_last_access ON memories(last_access);
        """)
        
        self.conn.commit()
        print(f"✓ 数据库初始化完成: {self.db_path}")
    
    def save_memory(self, item: MemoryItem, layer: str):
        """保存单条记忆"""
        with self.lock:
            try:
                self.conn.execute("""
                    INSERT OR REPLACE INTO memories 
                    (id, content, memory_type, importance, emotional_weight,
                     access_count, decay_rate, last_access, consolidation_level,
                     associations, metadata, layer, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    item.id,
                    item.content,
                    item.memory_type,
                    item.importance,
                    item.emotional_weight,
                    item.access_count,
                    item.decay_rate,
                    item.last_access.isoformat(),
                    item.consolidation_level,
                    json.dumps(item.associations),
                    json.dumps(item.metadata),
                    layer,
                    datetime.now().isoformat()
                ))
                self.conn.commit()
                return True
            except Exception as e:
                print(f"✗ 保存失败: {e}")
                return False
    
    def load_memories(self, layer: str) -> List[MemoryItem]:
        """加载指定层的记忆"""
        with self.lock:
            cursor = self.conn.execute(
                "SELECT * FROM memories WHERE layer = ? ORDER BY last_access DESC",
                (layer,)
            )
            
            items = []
            for row in cursor.fetchall():
                item = MemoryItem(
                    id=row['id'],
                    content=row['content'],
                    memory_type=row['memory_type'],
                    importance=row['importance'],
                    emotional_weight=row['emotional_weight'],
                    access_count=row['access_count'],
                    decay_rate=row['decay_rate'],
                    last_access=datetime.fromisoformat(row['last_access']),
                    consolidation_level=row['consolidation_level'],
                    associations=json.loads(row['associations'] or '[]'),
                    metadata=json.loads(row['metadata'] or '{}')
                )
                items.append(item)
            
            return items
    
    def delete_memory(self, id: str):
        """删除记忆"""
        with self.lock:
            self.conn.execute("DELETE FROM memories WHERE id = ?", (id,))
            self.conn.commit()
    
    def clear_layer(self, layer: str):
        """清空指定层"""
        with self.lock:
            self.conn.execute("DELETE FROM memories WHERE layer = ?", (layer,))
            self.conn.commit()
    
    def get_stats(self) -> Dict:
        """获取统计"""
        with self.lock:
            cursor = self.conn.execute("""
                SELECT layer, COUNT(*) as count 
                FROM memories 
                GROUP BY layer
            """)
            
            stats = {"total": 0, "layers": {}}
            for row in cursor.fetchall():
                stats["layers"][row['layer']] = row['count']
                stats["total"] += row['count']
            
            return stats
    
    def export_json(self, filepath: str):
        """导出为JSON"""
        with self.lock:
            cursor = self.conn.execute("SELECT * FROM memories")
            
            data = []
            for row in cursor.fetchall():
                data.append({
                    "id": row['id'],
                    "content": row['content'],
                    "memory_type": row['memory_type'],
                    "importance": row['importance'],
                    "emotional_weight": row['emotional_weight'],
                    "access_count": row['access_count'],
                    "decay_rate": row['decay_rate'],
                    "last_access": row['last_access'],
                    "consolidation_level": row['consolidation_level'],
                    "associations": json.loads(row['associations'] or '[]'),
                    "metadata": json.loads(row['metadata'] or '{}'),
                    "layer": row['layer']
                })
            
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            print(f"✓ 导出完成: {filepath} ({len(data)} 条)")
    
    def import_json(self, filepath: str):
        """从JSON导入"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        for item_data in data:
            item = MemoryItem(
                id=item_data['id'],
                content=item_data['content'],
                memory_type=item_data.get('memory_type', 'episodic'),
                importance=item_data.get('importance', 0.5),
                emotional_weight=item_data.get('emotional_weight', 0.0),
                access_count=item_data.get('access_count', 0),
                decay_rate=item_data.get('decay_rate', 0.1),
                last_access=datetime.fromisoformat(item_data['last_access']),
                consolidation_level=item_data.get('consolidation_level', 0.0),
                associations=item_data.get('associations', []),
                metadata=item_data.get('metadata', {})
            )
            self.save_memory(item, item_data.get('layer', 'hippocampus'))
        
        print(f"✓ 导入完成: {filepath} ({len(data)} 条)")
    
    def close(self):
        """关闭连接"""
        if self.conn:
            self.conn.close()


# ============================================
# 持久化记忆系统
# ============================================

class PersistentMemorySystem(BioMemorySystem):
    """带持久化的记忆系统"""
    
    def __init__(
        self,
        db_path: str = "memory.db",
        auto_save: bool = True,
        save_interval: int = 60,
        **kwargs
    ):
        super().__init__(**kwargs)
        
        self.persistence = PersistenceManager(db_path)
        self.auto_save = auto_save
        self.save_interval = save_interval
        self._save_thread = None
        self._running = False
        
        # 加载已有记忆
        self._load_from_db()
        
        # 启动自动保存
        if auto_save:
            self._start_auto_save()
    
    def _load_from_db(self):
        """从数据库加载"""
        # 加载工作记忆
        wm_items = self.persistence.load_memories("working_memory")
        for item in wm_items[:self.working_memory.capacity]:
            self.working_memory.items.append(item)
        
        # 加载海马体
        hipp_items = self.persistence.load_memories("hippocampus")
        for item in hipp_items[:self.hippocampus.max_items]:
            self.hippocampus.episodes[item.id] = item
        
        # 加载新皮层
        neo_items = self.persistence.load_memories("neocortex")
        for item in neo_items:
            self.neocortex.knowledge[item.id] = item
        
        stats = self.persistence.get_stats()
        if stats["total"] > 0:
            print(f"✓ 从数据库加载 {stats['total']} 条记忆")
    
    def _start_auto_save(self):
        """启动自动保存线程"""
        self._running = True
        self._save_thread = threading.Thread(target=self._auto_save_loop, daemon=True)
        self._save_thread.start()
        print(f"✓ 自动保存已启动 (间隔: {self.save_interval}秒)")
    
    def _auto_save_loop(self):
        """自动保存循环"""
        while self._running:
            time.sleep(self.save_interval)
            self.save()
    
    def save(self):
        """保存所有记忆"""
        # 保存工作记忆
        for item in self.working_memory.items:
            self.persistence.save_memory(item, "working_memory")
        
        # 保存海马体
        for item in self.hippocampus.episodes.values():
            self.persistence.save_memory(item, "hippocampus")
        
        # 保存新皮层
        for item in self.neocortex.knowledge.values():
            self.persistence.save_memory(item, "neocortex")
        
        print(f"✓ 保存完成")
    
    def process(self, content: str, metadata: Dict = None) -> Dict:
        """处理输入（带持久化）"""
        result = super().process(content, metadata)
        
        # 保存到数据库
        if result["status"] == "processed":
            if "working_memory" in result:
                # 获取最后添加的项
                if self.working_memory.items:
                    self.persistence.save_memory(
                        self.working_memory.items[-1],
                        "working_memory"
                    )
            
            if "hippocampus_id" in result:
                item = self.hippocampus.episodes.get(result["hippocampus_id"])
                if item:
                    self.persistence.save_memory(item, "hippocampus")
        
        return result
    
    def consolidate(self, retention_threshold: float = 0.5) -> Dict:
        """巩固（带持久化）"""
        result = super().consolidate(retention_threshold)
        
        # 保存巩固的记忆
        for item in self.neocortex.knowledge.values():
            self.persistence.save_memory(item, "neocortex")
        
        return result
    
    def close(self):
        """关闭系统"""
        self._running = False
        self.save()
        self.persistence.close()
        print("✓ 记忆系统已关闭")


# ============================================
# 测试
# ============================================

def test_persistence():
    """测试持久化"""
    print("\n" + "="*60)
    print("测试: 持久化存储")
    print("="*60)
    
    db_path = "/tmp/test_memory.db"
    
    # 清理旧数据库
    if os.path.exists(db_path):
        os.remove(db_path)
    
    # 创建系统
    print("\n1. 创建新系统，添加记忆")
    memory = PersistentMemorySystem(
        db_path=db_path,
        auto_save=False,
        working_capacity=5
    )
    
    memory.process("重要的API密钥是abc123")
    memory.process("用户喜欢深色模式")
    memory.process("系统配置已完成")
    
    print(f"  工作记忆: {len(memory.working_memory.items)}")
    print(f"  海马体: {len(memory.hippocampus.episodes)}")
    
    # 手动保存
    print("\n2. 保存到数据库")
    memory.save()
    
    # 查看数据库统计
    stats = memory.persistence.get_stats()
    print(f"  数据库统计: {stats}")
    
    # 导出JSON
    print("\n3. 导出JSON")
    memory.persistence.export_json("/tmp/memory_export.json")
    
    # 关闭系统
    memory.close()
    
    # 重新加载
    print("\n4. 重新加载系统")
    memory2 = PersistentMemorySystem(
        db_path=db_path,
        auto_save=False,
        working_capacity=5
    )
    
    print(f"  工作记忆: {len(memory2.working_memory.items)}")
    print(f"  海马体: {len(memory2.hippocampus.episodes)}")
    
    # 检索
    print("\n5. 检索测试")
    results = memory2.recall("API")
    for r in results:
        print(f"  [{r['source']}] {r['content']}")
    
    # 清理
    memory2.close()
    os.remove(db_path)
    os.remove("/tmp/memory_export.json")
    
    print("\n✅ 持久化测试完成")


def test_auto_save():
    """测试自动保存"""
    print("\n" + "="*60)
    print("测试: 自动保存")
    print("="*60)
    
    db_path = "/tmp/test_auto_save.db"
    
    if os.path.exists(db_path):
        os.remove(db_path)
    
    # 创建带自动保存的系统
    memory = PersistentMemorySystem(
        db_path=db_path,
        auto_save=True,
        save_interval=5,  # 5秒
        working_capacity=5
    )
    
    print("\n添加记忆...")
    memory.process("测试自动保存功能")
    
    print("等待自动保存...")
    time.sleep(6)  # 等待自动保存
    
    # 检查数据库
    stats = memory.persistence.get_stats()
    print(f"数据库统计: {stats}")
    
    memory.close()
    os.remove(db_path)
    
    print("✅ 自动保存测试完成")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("💾 仿生记忆系统 - 持久化测试")
    print("="*60)
    
    test_persistence()
    test_auto_save()
    
    print("\n" + "="*60)
    print("✅ 所有测试完成")
    print("="*60)