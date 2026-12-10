"""Research phase entrypoint: build the per-category grounding cache before generation.

Run ONCE before a generation run (or when topics/standards change). The Teacher then
injects the cached briefs per sample with no tool round-trip:

    python strict_c_pipeline/run_research.py            # research the default categories
    python strict_c_pipeline/run_research.py --force    # ignore cache, re-research
    python strict_c_pipeline/run_research.py --all       # research every category

Then generation can pass grounding via:
    PipelineOrchestrator(..., grounding_lookup=grounding_for_topic)
"""
import argparse
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from dotenv import load_dotenv

from src.generation.teacher import TeacherModel
from src.generation.topic_tree import TOPIC_TREE
from src.generation.research import ResearchPhase, slug


def main():
    ap = argparse.ArgumentParser(description="Build the grounding cache for generation.")
    ap.add_argument("--cache-dir", default="strict_c_pipeline/data/grounding")
    ap.add_argument("--force", action="store_true", help="re-research even if cached")
    ap.add_argument("--all", action="store_true", help="research every category, not just the default set")
    ap.add_argument("--web", action="store_true",
                    help="web-ground briefs via API WebSearch (needs CLAUDE_ALLOWED_TOOLS=WebSearch)")
    args = ap.parse_args()

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY", "")
    teacher = TeacherModel(api_key=api_key, max_tokens=int(os.getenv("TEACHER_MAX_TOKENS", "4096")))

    categories = set(TOPIC_TREE) if args.all else None  # None -> ResearchPhase default set
    seed = None
    seed_path = "docs/reference/catalog/C_REFS.md"
    if os.path.exists(seed_path):
        with open(seed_path) as f:
            seed = f.read()

    tools = ["WebSearch"] if args.web else None
    phase = ResearchPhase(teacher, cache_dir=args.cache_dir, categories=categories, seed=seed, tools=tools)
    print(f"Researching grounding for {len(phase.categories)} categories "
          f"({'web-grounded' if tools else 'model-knowledge'}) -> {args.cache_dir}")
    grounding = asyncio.run(phase.run(TOPIC_TREE, force=args.force))

    print(f"\nGrounded {len(grounding)} categories:")
    for cat, brief in grounding.items():
        path = os.path.join(args.cache_dir, f"{slug(cat)}.md")
        print(f"  - {cat:36s} {len(brief):5d} chars -> {path}")
    missing = [c for c in phase.categories if c not in grounding]
    if missing:
        print(f"\nNot grounded (thin/curation-failed): {missing}")


if __name__ == "__main__":
    main()
