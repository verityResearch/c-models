import inspect
import sys
import unittest
from pathlib import Path

from src.generation.topic_tree import get_all_topics, TOPIC_TREE


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from english_families import ENGLISH_FAMILIES  # noqa: E402


class TestTopicTree(unittest.TestCase):
    def test_get_all_topics(self):
        topics = get_all_topics()
        self.assertEqual(len(topics), 91)
        
        # Verify format
        for topic in topics:
            self.assertIn(":", topic)
            
        # Verify count matches total subtopics
        expected_count = sum(len(subtopics) for subtopics in TOPIC_TREE.values())
        self.assertEqual(len(topics), expected_count)

    def test_out_of_scope_default_topics_are_not_registered(self):
        self.assertNotIn("Philosophy & Ethics", TOPIC_TREE)
        self.assertNotIn("Semantic Parsing", TOPIC_TREE)
        self.assertNotIn("Summarization & Synthesis", TOPIC_TREE)
        self.assertNotIn("Discourse & Long-Form Coherence", TOPIC_TREE)

    def test_every_registered_family_topic_is_in_default_tree(self):
        registered_topics = set(get_all_topics())
        for family in ENGLISH_FAMILIES:
            accepts_complexity = (
                "complexity" in inspect.signature(family).parameters
            )
            for complexity in range(4):
                sample = (
                    family(0, complexity=complexity)
                    if accepts_complexity else family(0)
                )
                topic = sample.get("topic")
                with self.subTest(
                    family=family.__name__, complexity=complexity, topic=topic
                ):
                    self.assertIsInstance(topic, str)
                    self.assertIn(topic, registered_topics)

    def test_exact_c_adjacent_topics_remain_registered(self):
        protected = {
            "C Logic & Reasoning": [
                "Proving the safety of a pointer arithmetic operation",
                "Reasoning about memory-aliasing in C11",
                "Logical breakdown of a potential race condition",
                "Formalizing preconditions for a systems-level API",
                "Analyzing the edge-cases of custom free() implementations",
            ],
            "C Semantic Meaning": [
                "Explaining 'Undefined Behavior' to a novice dev",
                "Translating a technical RFC into a C implementation plan",
                "Deconstructing the semantic intent of a complex struct union",
                "Reasoning about 'Sequence Points' in C logical expressions",
                "Semantic analysis of opaque pointer abstraction patterns",
            ],
            "Technical C Documentation": [
                "Writing ISO C11 Compliant Specs",
                "Explaining Pointer Aliasing Simply",
                "Documenting C11 Memory Barriers",
                "Writing Secure C API Manuals",
                "Summarizing Kernel Logic in English",
                "Drafting a SEI CERT compliant memory ownership guide",
                "Writing rigorous READMEs for C systems libraries",
                "Documenting a complex lock-free data structure",
                "Summarizing a 1,000-line kernel module in plain English",
                "Explaining side-effects of an asynchronous signal handler",
            ],
            "C Troubleshooting Reports": [
                "Drafting a root-cause analysis for a use-after-free bug",
                "Explaining the logic of a complex Valgrind trace",
                "Writing a bug report for a compiler optimization error",
                "Documenting the fix for a subtle memory alignment bug",
                "Logic-based troubleshooting for a distributed IPC deadlock",
            ],
            "C Architectural Design Docs": [
                "High-level design for a custom C11 JIT compiler",
                "Planning the semantic layout of a micro-kernel's VFS",
                "Architecting a zero-copy packet processing framework",
                "Logic-based design of a hardware abstraction layer (HAL)",
                "Blueprint for a pluggable file-system architecture",
            ],
            "Adversarial Code Interrogation": [
                "Identifying 'Impossible States' in complex C state-machines",
                "Finding hidden architectural assumptions in legacy APIs",
                "Critiquing C design trade-offs (Cache vs O-complexity)",
                "Interrogating the logical coverage of a testbench",
                "Reasoning about 'Logical Gaps' in memory-ownership models",
            ],
            "Technical Persuasion & Synthesis": [
                "Formalizing vague human RFCs into rigorous C specs",
                "Persuasive justification for complex architectural changes",
                "Translating ambiguous 'Business Logic' into strict logic gates",
                "Drafting 'Self-Documenting' logic traces for systems code",
                "Refining abstract system requirements into hardware-aware C",
            ],
            "Architectural Diplomacy": [
                "Proving the superiority of a specific design pattern using logic",
                "Arguing for technical debt repayment in systems C",
                "Justifying the move from standard to lock-free structures",
                "Refuting incorrect architectural assumptions with evidence",
                "Building consensus for multi-disciplinary C systems",
            ],
            "Pedagogy & Mentorship": [
                "Explaining a complex memory corruption to a junior dev",
                "Writing post-mortems for systems-level logical failures",
                "Developing tutorials for strict C11 standard adoption",
                "Summarizing high-level C design principles for non-technical stakeholders",
                "Mentoring on the philosophy of the C memory model",
            ],
            "Program Behavior in English": [
                "Explaining the exact output of a short C program",
                "Describing the side effects of a pointer mutation in prose",
                "Narrating the control flow of a recursive function",
                "Explaining in plain English why a snippet is undefined behavior",
                "Predicting and justifying a struct's memory layout",
            ],
        }
        for category, exact_topics in protected.items():
            with self.subTest(category=category):
                self.assertEqual(TOPIC_TREE.get(category), exact_topics)

if __name__ == '__main__':
    unittest.main()
