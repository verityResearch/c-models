import unittest
from src.generation.topic_tree import get_all_topics, TOPIC_TREE


class TestTopicTree(unittest.TestCase):
    def test_get_all_topics_format_and_count(self):
        topics = get_all_topics()
        self.assertTrue(len(topics) > 0)
        for topic in topics:
            self.assertIn(":", topic)        # "Category: Subtopic"
        expected = sum(len(subs) for subs in TOPIC_TREE.values())
        self.assertEqual(len(topics), expected)

    def test_catalog_grounded_categories_present(self):
        # Domains named in docs/reference/catalog/C_REFS.md that the tree must cover.
        for category in ("SIMD & Vectorization", "Type System & Integer Semantics",
                         "String & I/O Safety", "Standard Library & Numerics"):
            self.assertIn(category, TOPIC_TREE)
            self.assertTrue(len(TOPIC_TREE[category]) >= 3)

    def test_verification_maximal_task_shapes_present(self):
        # Task-shape categories that maximise crisp oracle signal.
        for category in ("Diagnostic-Driven Repair", "Output Prediction & Execution Tracing",
                         "Behavior-Preserving Refactoring", "Undefined Behavior Cartography"):
            self.assertIn(category, TOPIC_TREE)
            self.assertTrue(len(TOPIC_TREE[category]) >= 3)

    def test_no_duplicate_topics(self):
        topics = get_all_topics()
        self.assertEqual(len(topics), len(set(topics)))


if __name__ == "__main__":
    unittest.main()
