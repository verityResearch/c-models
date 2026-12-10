import asyncio
import json
import os
import sys
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine
from src.generation.orchestrator import PipelineOrchestrator
from dotenv import load_dotenv

# F2 SSOT migration (codex T02:20Z NEEDS-A-LOOK confirmed REAL): debug script
# reads verified dataset.json directly → must route through SSOT or v2 wrapper
# is read as dict + data[0] yields the wrong shape.
_ENGLISH_DIR = os.path.dirname(os.path.abspath(__file__))
_SCRIPTS_DIR = os.path.join(os.path.dirname(_ENGLISH_DIR), "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)
from verified_dataset_io import load_verified_dataset  # noqa: E402

load_dotenv()

async def debug():
    print("Starting English Evolve Debug...")
    api_key = os.getenv('OPENAI_API_KEY')
    teacher = TeacherModel(api_key=api_key)
    # Enable adversarial mode
    verifier = VerificationEngine(api_key=api_key, adversarial_mode=True)
    orchestrator = PipelineOrchestrator(teacher, verifier)

    data = load_verified_dataset('english_meaning_pipeline/data/verified/dataset.json')

    sample = data[0].get('sample', data[0])
    print(f"Evolving sample: {sample['topic']}")
    res = await orchestrator.evolve_and_verify(sample)
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    asyncio.run(debug())
