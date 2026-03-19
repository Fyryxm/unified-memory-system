"""Tests for unified memory system"""

from unittest import TestCase
from src import UnifiedMemorySystem


class TestUnifiedMemorySystem(TestCase):
    """Test unified memory system"""
    
    def setUp(self):
        """Set up test fixtures"""
        self.memory = UnifiedMemorySystem(
            storage_backend="sqlite",
            db_path=":memory:"
        )
    
    def test_extract(self):
        """Test memory extraction"""
        result = self.memory.process("我素食，对坚果过敏")
        self.assertGreater(len(result["extracted"]), 0)
    
    def test_search(self):
        """Test memory search"""
        self.memory.process("我素食，对坚果过敏")
        results = self.memory.search("用户偏好")
        self.assertIsInstance(results, list)
    
    def test_status(self):
        """Test system status"""
        status = self.memory.status()
        self.assertIn("storage", status)
        self.assertIn("retrieval", status)
    
    def tearDown(self):
        """Clean up"""
        self.memory.close()