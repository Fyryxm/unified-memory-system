# Unified Memory System

> 生产级 Agent 记忆系统 - 零成本提取 + 仿生架构 + SOTA 语义搜索

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)

## 核心特性

### 🧠 三层记忆架构

```
用户对话
    │
    ▼
┌─────────────────────────────────┐
│  Layer 1: 智能提取               │
│  - Smart Memory (零成本规则提取)  │
│  - 自动分类：偏好/项目/决策/待办   │
│  - 冲突检测与去重                 │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│  Layer 2: 仿生存储               │
│  - 工作记忆 (7±2 容量)            │
│  - 海马体 (情节记忆, 100容量)     │
│  - 新皮层 (语义记忆, 无限容量)    │
│  - 遗忘曲线 (Ebbinghaus模型)      │
└─────────────────────────────────┘
    │
    ▼
┌─────────────────────────────────┐
│  Layer 3: 语义搜索               │
│  - mxbai-embed-large (SOTA)      │
│  - 向量化索引                     │
│  - 相似度检索                     │
└─────────────────────────────────┘
```

### 📊 性能指标

| 组件 | 延迟 | 成本 |
|------|------|------|
| Smart Memory 提取 | < 1ms | 零成本 |
| 仿生存储 | < 50ms | 内存 |
| mxbai-embed-large | ~100ms | 本地免费 |

### 🔧 集成方式

**OpenClaw Agent**:
```python
# OpenClaw 内置集成
# 记忆搜索自动使用 mxbai-embed-large
# 配置: memorySearch.model = "mxbai-embed-large:latest"
```

**独立使用**:
```python
from unified_memory import UnifiedMemorySystem

# 创建系统
memory = UnifiedMemorySystem(
    storage_backend="sqlite",  # 或 "markdown"
    embedding_model="mxbai-embed-large",
    working_capacity=7
)

# 处理对话
result = memory.process("我素食，对坚果过敏。项目是聚合兽。")
print(result["extracted"])
# [{'category': '偏好', 'content': '素食'}, ...]

# 检索记忆
results = memory.search("用户偏好", top_k=5)
for r in results:
    print(f"[{r['source']}] {r['content']} (score: {r['score']})")
```

## 项目结构

```
unified-memory-system/
├── src/
│   ├── extractors/           # Layer 1: 智能提取
│   │   ├── rule_extractor.py # 规则提取器
│   │   └── llm_extractor.py  # LLM 提取器 (可选)
│   ├── storage/              # Layer 2: 仿生存储
│   │   ├── working_memory.py # 工作记忆
│   │   ├── hippocampus.py    # 海马体
│   │   ├── neocortex.py     # 新皮层
│   │   └── sqlite_backend.py
│   ├── retrieval/            # Layer 3: 语义搜索
│   │   ├── embedder.py      # mxbai-embed-large 封装
│   │   └── vector_store.py  # 向量存储
│   └── integration/          # 集成层
│       ├── openclaw.py      # OpenClaw 集成
│       └── standalone.py    # 独立使用
├── docs/
│   ├── architecture.md      # 架构文档
│   ├── api-reference.md     # API 参考
│   └── integration-guide.md # 集成指南
├── tests/
│   ├── test_extractors.py
│   ├── test_storage.py
│   └── test_retrieval.py
├── examples/
│   ├── basic_usage.py
│   ├── openclaw_integration.py
│   └── custom_config.py
├── pyproject.toml
└── LICENSE
```

## 快速开始

### 安装

```bash
pip install unified-memory-system
```

### OpenClaw 用户

已内置！配置 `mxbai-embed-large` 即可：

```json
{
  "memorySearch": {
    "enabled": true,
    "provider": "ollama",
    "model": "mxbai-embed-large:latest"
  }
}
```

### 独立使用

```python
from unified_memory import UnifiedMemorySystem

memory = UnifiedMemorySystem()
memory.process("我素食，对坚果过敏")
results = memory.search("用户偏好")
```

## 安全审查

| 检查项 | 状态 |
|--------|------|
| 无硬编码密钥 | ✅ |
| 无外部 API 调用 | ✅ |
| 本地数据存储 | ✅ |
| 输入验证 | ✅ |
| 路径遍历防护 | ✅ |

详见 [SECURITY.md](docs/SECURITY.md)

## 依赖

| 依赖 | 用途 | 大小 |
|------|------|------|
| mxbai-embed-large | Embedding | 669MB |
| sqlite3 | 存储 | 系统内置 |

## 性能优化

### Embedding 缓存

OpenClaw 内置缓存，避免重复计算：
```json
{
  "memorySearch": {
    "cache": {
      "enabled": true,
      "maxEntries": 10000
    }
  }
}
```

### 批量处理

```python
# 批量提取
memories = memory.extract_batch([
    "我素食",
    "项目叫聚合兽",
    "明天要部署"
])
```

## 来源项目

| 组件 | 原项目 | 来源 |
|------|--------|------|
| Smart Memory | github.com/Fyryxm/smart-memory | 零成本提取 |
| Bio Memory | OpenClaw workspace | 仿生架构 |
| mxbai-embed-large | ollama.com/library | SOTA Embedding |

## License

MIT License - 详见 [LICENSE](LICENSE)

## 贡献

欢迎提交 Issue 和 PR！

---

_构建时间: 2026-03-19_
_版本: v1.0.0_