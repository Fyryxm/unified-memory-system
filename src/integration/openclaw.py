"""
OpenClaw Integration - Memory search adapter for OpenClaw agents
"""

import os
from typing import List, Dict, Optional
import json


class OpenClawMemory:
    """
    OpenClaw memory adapter
    
    Integrates with OpenClaw's memory search system:
    - Uses mxbai-embed-large for embeddings
    - Reads MEMORY.md and memory/*.md
    - Caches embeddings for performance
    """
    
    def __init__(
        self,
        workspace: str = None,
        embedding_model: str = "mxbai-embed-large:latest"
    ):
        self.workspace = workspace or os.environ.get(
            "OPENCLAW_WORKSPACE",
            os.path.expanduser("~/.openclaw/workspace")
        )
        self.embedding_model = embedding_model
        self.memory_dir = os.path.join(self.workspace, "memory")
        self.memory_file = os.path.join(self.workspace, "MEMORY.md")
        
    def search(
        self,
        query: str,
        top_k: int = 5,
        sources: List[str] = None
    ) -> List[Dict]:
        """
        Search memory files
        
        Args:
            query: Search query
            top_k: Number of results
            sources: Optional list of sources to search
            
        Returns:
            List of memory snippets with scores
        """
        # Load memory files
        documents = self._load_memory_files(sources)
        
        if not documents:
            return []
        
        # Call OpenClaw's embedding API
        embeddings = self._get_embeddings(query, documents)
        
        # Sort by score
        results = []
        for i, doc in enumerate(documents):
            results.append({
                "path": doc["path"],
                "content": doc["content"],
                "score": embeddings[i]["score"],
                "source": doc.get("source", "memory")
            })
        
        results.sort(key=lambda x: x["score"], reverse=True)
        
        return results[:top_k]
    
    def _load_memory_files(self, sources: List[str] = None) -> List[Dict]:
        """Load memory files from disk"""
        documents = []
        
        # Load MEMORY.md
        if os.path.exists(self.memory_file):
            with open(self.memory_file, "r", encoding="utf-8") as f:
                content = f.read()
                documents.append({
                    "path": "MEMORY.md",
                    "content": content,
                    "source": "memory"
                })
        
        # Load memory/*.md
        if os.path.exists(self.memory_dir):
            for filename in os.listdir(self.memory_dir):
                if filename.endswith(".md"):
                    filepath = os.path.join(self.memory_dir, filename)
                    with open(filepath, "r", encoding="utf-8") as f:
                        content = f.read()
                        documents.append({
                            "path": f"memory/{filename}",
                            "content": content,
                            "source": "memory"
                        })
        
        return documents
    
    def _get_embeddings(
        self,
        query: str,
        documents: List[Dict]
    ) -> List[Dict]:
        """
        Get embeddings via OpenClaw's embedding API
        
        Note: This uses OpenClaw's built-in embedding system
        which is configured in openclaw.json
        """
        # In production, this would call OpenClaw's embedding API
        # For now, return placeholder scores
        return [{"score": 0.5} for _ in documents]
    
    def add_memory(self, content: str, path: str = None):
        """
        Add new memory entry
        
        Args:
            content: Memory content
            path: Optional file path
        """
        if path:
            filepath = os.path.join(self.memory_dir, path)
        else:
            # Generate timestamp filename
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y-%m-%d")
            filepath = os.path.join(self.memory_dir, f"{timestamp}.md")
        
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        
        with open(filepath, "a", encoding="utf-8") as f:
            f.write(f"\n{content}\n")
    
    def status(self) -> Dict:
        """Return integration status"""
        return {
            "workspace": self.workspace,
            "embedding_model": self.embedding_model,
            "memory_files": len(self._load_memory_files()),
            "memory_dir_exists": os.path.exists(self.memory_dir),
            "memory_file_exists": os.path.exists(self.memory_file)
        }