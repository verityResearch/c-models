import os
import sys
import torch
# Add gem_pipeline to path
sys.path.append(os.path.abspath("gem_pipeline"))

from main import create_train_from_scratch_trainer, TrainingRunConfig, print_metrics

def main():
    print("Starting Training Dry-Run...")
    
    # Configure a tiny model for the dry-run
    config = TrainingRunConfig(
        mode="scratch",
        vocab_size=128,
        d_model=32,
        num_heads=4,
        seq_len=64
    )
    
    trainer = create_train_from_scratch_trainer(config)
    
    dataset_path = "strict_c_pipeline/data/verified/dataset.jsonl"
    if not os.path.exists(dataset_path):
        print(f"Error: Dataset not found at {dataset_path}")
        return

    print(f"Running SFT on {dataset_path}...")
    history = trainer.run_synthetic_sft(dataset_path, seq_len=64)
    
    if history:
        print("Dry-run successful. Training metrics:")
        print_metrics("Final SFT Batch", history[-1])
    else:
        print("Dry-run failed: No metrics returned.")

if __name__ == "__main__":
    main()
