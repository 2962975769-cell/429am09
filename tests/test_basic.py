"""基础测试模块"""

import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory


class TestConfig(unittest.TestCase):
    """配置测试"""
    
    def test_config_loading(self):
        """测试配置加载"""
        from ai_code_workshop.utils.config import Config, get_config
        
        config = get_config()
        
        self.assertIsNotNone(config)
        self.assertIsNotNone(config.llm)
        self.assertIsNotNone(config.agent)
        self.assertIsNotNone(config.knowledge)
        self.assertIsNotNone(config.reflection)
        
        self.assertEqual(config.llm.provider, "openai")
        self.assertTrue(config.agent.enable_reflection)
        self.assertTrue(config.reflection.enable_auto_reflection)
    
    def test_config_to_dict(self):
        """测试配置转字典"""
        from ai_code_workshop.utils.config import Config
        
        config = Config()
        config_dict = config.to_dict()
        
        self.assertIn("llm", config_dict)
        self.assertIn("agent", config_dict)
        self.assertIn("knowledge", config_dict)
        self.assertIn("reflection", config_dict)


class TestHelpers(unittest.TestCase):
    """辅助函数测试"""
    
    def test_extract_code_from_text(self):
        """测试代码提取"""
        from ai_code_workshop.utils.helpers import extract_code_from_text
        
        text = """
这是一些说明文字。

```python
def hello():
    print("Hello, World!")
    return 42
```

更多说明。
"""
        
        code_blocks = extract_code_from_text(text, language="python")
        
        self.assertEqual(len(code_blocks), 1)
        self.assertIn("def hello():", code_blocks[0])
        self.assertIn('print("Hello, World!")', code_blocks[0])
    
    def test_parse_json_response(self):
        """测试JSON解析"""
        from ai_code_workshop.utils.helpers import parse_json_response
        
        text = """
一些说明文字。

{
    "name": "test",
    "value": 42,
    "success": true
}

结束。
"""
        
        result, error = parse_json_response(text)
        
        self.assertIsNone(error)
        self.assertIsNotNone(result)
        self.assertEqual(result["name"], "test")
        self.assertEqual(result["value"], 42)
        self.assertTrue(result["success"])
    
    def test_generate_unique_id(self):
        """测试唯一ID生成"""
        from ai_code_workshop.utils.helpers import generate_unique_id
        
        id1 = generate_unique_id("test")
        id2 = generate_unique_id("test")
        
        self.assertNotEqual(id1, id2)
        self.assertTrue(id1.startswith("test_"))
        self.assertTrue(id2.startswith("test_"))


class TestKnowledgeBase(unittest.IsolatedAsyncioTestCase):
    """知识库测试"""
    
    async def test_in_memory_vector_store(self):
        """测试内存向量存储"""
        from ai_code_workshop.knowledge.vector_store import InMemoryVectorStore
        
        store = InMemoryVectorStore()
        
        await store.add(
            id="1",
            text="Python是一种优秀的编程语言，适合数据科学和Web开发。",
            metadata={"type": "programming"}
        )
        
        await store.add(
            id="2",
            text="JavaScript主要用于前端开发和Node.js后端。",
            metadata={"type": "programming"}
        )
        
        results = await store.search("Python 数据科学", k=2)
        
        self.assertGreater(len(results), 0)
    
    async def test_knowledge_entry_creation(self):
        """测试知识条目创建"""
        from ai_code_workshop.knowledge.knowledge_base import KnowledgeEntry, KnowledgeType
        
        entry = KnowledgeEntry(
            title="测试知识",
            content="这是测试知识内容。",
            knowledge_type=KnowledgeType.BEST_PRACTICE,
            tags=["test", "python"]
        )
        
        self.assertEqual(entry.title, "测试知识")
        self.assertEqual(entry.knowledge_type, KnowledgeType.BEST_PRACTICE)
        self.assertIn("test", entry.tags)
        
        entry_dict = entry.to_dict()
        
        self.assertEqual(entry_dict["title"], "测试知识")
        self.assertEqual(entry_dict["knowledge_type"], "best_practice")


class TestReflectionEngine(unittest.IsolatedAsyncioTestCase):
    """反思引擎测试"""
    
    async def test_principles_loading(self):
        """测试原则加载"""
        from ai_code_workshop.reflection.reflection_engine import ReflectionEngine
        
        engine = ReflectionEngine()
        
        principles = engine.get_principles()
        
        self.assertIn("code_generation", principles)
        self.assertIn("code_review", principles)
        self.assertIn("research", principles)
        self.assertIn("general", principles)
        
        code_gen_principles = engine.get_principles("code_generation")
        self.assertIn("principles", code_gen_principles)
        self.assertGreater(len(code_gen_principles["principles"]), 0)


class TestTaskModels(unittest.TestCase):
    """任务模型测试"""
    
    def test_task_creation(self):
        """测试任务创建"""
        from ai_code_workshop.core.task import Task, TaskStatus, TaskPriority, TaskFactory
        
        task = Task(
            name="测试任务",
            description="这是一个测试任务",
            task_type="test"
        )
        
        self.assertEqual(task.name, "测试任务")
        self.assertEqual(task.status, TaskStatus.PENDING)
        self.assertEqual(task.priority, TaskPriority.NORMAL)
    
    def test_task_factory(self):
        """测试任务工厂"""
        from ai_code_workshop.core.task import TaskFactory
        
        research_task = TaskFactory.create_research_task(
            query="Python最佳实践"
        )
        
        self.assertEqual(research_task.task_type, "research")
        self.assertIn("research", research_task.required_capabilities)
        
        code_task = TaskFactory.create_code_gen_task(
            requirement="创建一个Web应用"
        )
        
        self.assertEqual(code_task.task_type, "code_generation")
        self.assertIn("code_generation", code_task.required_capabilities)
        
        review_task = TaskFactory.create_review_task(
            code="print('hello')"
        )
        
        self.assertEqual(review_task.task_type, "review")
        self.assertIn("code_review", review_task.required_capabilities)


class TestMessageModels(unittest.TestCase):
    """消息模型测试"""
    
    def test_message_creation(self):
        """测试消息创建"""
        from ai_code_workshop.core.communication import Message, MessageType
        
        message = Message(
            sender="agent1",
            recipient="agent2",
            message_type=MessageType.TASK_ASSIGN,
            content={"task_id": "123"}
        )
        
        self.assertEqual(message.sender, "agent1")
        self.assertEqual(message.recipient, "agent2")
        self.assertEqual(message.message_type, MessageType.TASK_ASSIGN)
        self.assertIn("task_id", message.content)
        
        msg_dict = message.to_dict()
        
        self.assertEqual(msg_dict["sender"], "agent1")
        self.assertEqual(msg_dict["message_type"], "task_assign")


class TestWorkflowModels(unittest.TestCase):
    """工作流模型测试"""
    
    def test_workflow_step_creation(self):
        """测试工作流步骤创建"""
        from ai_code_workshop.core.workflow import WorkflowStep
        
        step = WorkflowStep(
            step_id="step1",
            name="调研",
            description="技术调研",
            task_type="research"
        )
        
        self.assertEqual(step.step_id, "step1")
        self.assertEqual(step.name, "调研")
        self.assertEqual(step.task_type, "research")
    
    def test_workflow_definition(self):
        """测试工作流定义"""
        from ai_code_workshop.core.workflow import WorkflowDefinition, WorkflowStep
        
        step1 = WorkflowStep(
            step_id="research",
            name="技术调研",
            description="进行技术调研",
            task_type="research"
        )
        
        step2 = WorkflowStep(
            step_id="code_gen",
            name="代码生成",
            description="生成代码",
            task_type="code_generation",
            depends_on=["research"]
        )
        
        workflow = WorkflowDefinition(
            name="标准开发流程",
            description="从需求到代码的标准开发流程"
        )
        
        workflow.add_step(step1)
        workflow.add_step(step2)
        
        self.assertEqual(len(workflow.steps), 2)
        
        dependencies = workflow.get_step_dependencies()
        self.assertEqual(dependencies["code_gen"], ["research"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
