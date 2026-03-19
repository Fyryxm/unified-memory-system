#!/usr/bin/env python3
"""
记忆管理工具 - 增强 AI 记忆系统
用法:
    python memory_helper.py add "内容" [--type goal|task|decision|info] [--importance high|medium|low]
    python memory_helper.py list
    python memory_helper.py summary
    python memory_helper.py search "关键词"
    python memory_helper.py capture "文本"  # 自动捕获关键词
"""

# 关键词映射表
KEYWORDS = {
    "goal": ["目标", "想要", "计划", "打算", "准备", "要做", "一定要"],
    "task": ["任务", "待办", "记得", "别忘了", "要检查", "要处理"],
    "decision": ["决定", "确定", "定了", "就用", "选择", "采用"],
    "info": ["记住", "记一下", "备注", "注意", "重要", "重点是"],
    "warning": ["不要", "别", "避免", "小心", "陷阱", "坑", "错误"]
}

import json
import sys
import os
from datetime import datetime
from pathlib import Path

MEMORY_LIST_PATH = Path.home() / ".openclaw" / "workspace" / "memory" / "memory-list.json"

def load_memory_list():
    """加载记忆清单"""
    if not MEMORY_LIST_PATH.exists():
        return {"date": datetime.now().strftime("%Y-%m-%d"), "priority_items": [], "context_anchors": []}
    
    with open(MEMORY_LIST_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def save_memory_list(data):
    """保存记忆清单"""
    data["updated_at"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S+08:00")
    with open(MEMORY_LIST_PATH, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def detect_keywords(text):
    """检测关键词，返回类型和重要性"""
    text_lower = text.lower()
    
    matches = []
    for type_, keywords in KEYWORDS.items():
        for kw in keywords:
            if kw in text_lower:
                matches.append((type_, kw))
    
    if not matches:
        return "info", "low"
    
    # 优先级：warning > goal > decision > task > info
    priority = {"warning": 5, "goal": 4, "decision": 3, "task": 2, "info": 1}
    best_match = max(matches, key=lambda x: priority.get(x[0], 0))
    
    # 包含"重要""重点"等词提升重要性
    importance = "medium"
    if any(kw in text_lower for kw in ["重要", "重点", "一定", "必须"]):
        importance = "high"
    elif best_match[0] == "warning":
        importance = "high"
    
    return best_match[0], importance

def auto_capture(text):
    """自动捕获记忆项"""
    type_, importance = detect_keywords(text)
    return add_item(text, type_, importance, tags=["auto-captured"])

def add_item(content, type="info", importance="medium", tags=None):
    """添加记忆项"""
    data = load_memory_list()
    
    item = {
        "id": f"item_{len(data['priority_items']) + 1:03d}",
        "type": type,
        "content": content,
        "importance": importance,
        "status": "active",
        "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S+08:00"),
        "tags": tags or []
    }
    
    data["priority_items"].append(item)
    save_memory_list(data)
    print(f"✅ 已添加：{content}")
    return item

def list_items():
    """列出所有记忆项"""
    data = load_memory_list()
    
    print(f"\n📋 {data['date']} 记忆清单\n")
    print("=" * 50)
    
    for item in data.get("priority_items", []):
        icon = {"goal": "🎯", "task": "📝", "decision": "✅", "info": "💡"}.get(item["type"], "📌")
        importance_icon = {"high": "🔴", "medium": "🟡", "low": "🟢"}.get(item["importance"], "⚪")
        status_icon = {"active": "⏳", "completed": "✅", "paused": "⏸️"}.get(item["status"], "❓")
        
        print(f"{icon} {importance_icon} {status_icon} [{item['id']}] {item['content']}")
        print(f"   标签：{', '.join(item['tags']) if item['tags'] else '无'}")
        print()
    
    if data.get("context_anchors"):
        print("=" * 50)
        print("📌 上下文锚点:\n")
        for anchor in data["context_anchors"]:
            print(f"🔹 {anchor['topic']}: {anchor['summary']}")
            print(f"   下一步：{anchor.get('next_action', '无')}")
            print()

def generate_summary():
    """生成记忆摘要（用于模型切换时回忆）"""
    data = load_memory_list()
    
    summary = []
    
    # 今日重点
    high_priority = [i for i in data.get("priority_items", []) if i["importance"] == "high" and i["status"] == "active"]
    if high_priority:
        summary.append("🎯 今日重点:")
        for item in high_priority[:3]:
            summary.append(f"  - {item['content']}")
    
    # 上下文锚点
    if data.get("context_anchors"):
        summary.append("\n📌 当前项目:")
        for anchor in data["context_anchors"][:3]:
            summary.append(f"  - {anchor['topic']}: {anchor['next_action']}")
    
    # 长期记忆（MEMORY.md 关键信息）
    memory_md_path = Path.home() / ".openclaw" / "workspace" / "MEMORY.md"
    if memory_md_path.exists():
        with open(memory_md_path, 'r', encoding='utf-8') as f:
            content = f.read()
            # 提取关键信息
            if "翔哥" in content:
                summary.append("\n👤 用户：翔哥")
            if "编程 0 基础" in content:
                summary.append("   偏好：编程 0 基础，需要协助")
            if "聚合兽" in content:
                summary.append("\n💼 项目：聚合兽 (通用 API 网关) + 市场追踪器 (自用)")
    
    return "\n".join(summary)

def search(keyword):
    """搜索记忆"""
    data = load_memory_list()
    
    results = []
    for item in data.get("priority_items", []):
        if keyword.lower() in item["content"].lower() or keyword in item.get("tags", []):
            results.append(item)
    
    if results:
        print(f"\n🔍 找到 {len(results)} 条相关记忆:\n")
        for item in results:
            print(f"- [{item['id']}] {item['content']}")
    else:
        print(f"❌ 未找到与 '{keyword}' 相关的记忆")

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(1)
    
    command = sys.argv[1]
    
    if command == "add" and len(sys.argv) > 2:
        content = sys.argv[2]
        type_ = "info"
        importance = "medium"
        
        if "--type" in sys.argv:
            type_idx = sys.argv.index("--type") + 1
            if type_idx < len(sys.argv):
                type_ = sys.argv[type_idx]
        
        if "--importance" in sys.argv:
            imp_idx = sys.argv.index("--importance") + 1
            if imp_idx < len(sys.argv):
                importance = sys.argv[imp_idx]
        
        add_item(content, type_, importance)
    
    elif command == "list":
        list_items()
    
    elif command == "summary":
        print(generate_summary())
    
    elif command == "search" and len(sys.argv) > 2:
        search(sys.argv[2])
    
    elif command == "capture" and len(sys.argv) > 2:
        text = sys.argv[2]
        print(f"🔍 分析：{text}")
        type_, importance = detect_keywords(text)
        print(f"📌 检测类型：{type_}, 重要性：{importance}")
        auto_capture(text)
    
    else:
        print(__doc__)
