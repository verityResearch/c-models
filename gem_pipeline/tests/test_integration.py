import unittest
import json
import os
import tempfile
import torch
from main import ReasoningModelTrainer, TinyLanguageModel

class TestIntegration(unittest.TestCase):
    def test_load_jsonl_dataset(self):
        # Create a mock JSONL file in our format
        sample_data = [
            {"instruction": "Task 1", "response": "<thought>Logic 1</thought>Code 1"},
            {"instruction": "Task 2", "response": "<thought>Logic 2</thought>Code 2"}
        ]
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jsonl', delete=False) as tmp:
            for entry in sample_data:
                tmp.write(json.dumps(entry) + "\n")
            tmp_path = tmp.name

        try:
            model = TinyLanguageModel(vocab_size=128, d_model=32, num_heads=4)
            trainer = ReasoningModelTrainer(model)
            
            # This method should be implemented in main.py
            if not hasattr(trainer, "load_jsonl_data"):
                self.fail("ReasoningModelTrainer should have a load_jsonl_data method")
            
            dataset = trainer.load_jsonl_data(tmp_path)
            self.assertEqual(len(dataset), 2)
            self.assertEqual(dataset[0], "Task 1\n<thought>Logic 1</thought>Code 1")
            
        finally:
            os.remove(tmp_path)

if __name__ == "__main__":
    unittest.main()
