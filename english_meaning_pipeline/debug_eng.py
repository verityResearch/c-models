import asyncio
import os
import json
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine
from dotenv import load_dotenv

async def debug_eng():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    teacher = TeacherModel(api_key=api_key)
    # Using the English meaning pipeline's engine
    # I need to be in the right dir or fix imports
    import sys
    sys.path.append('.')
    from src.verification.engine import VerificationEngine as EngEngine
    
    engine = EngEngine(api_key=api_key, adversarial_mode=True)
    
    topic = "Formal Logic: Syllogisms and Deductive Reasoning"
    print(f"Generating for: {topic}...")
    
    sample = await teacher.generate_sample(topic)
    print("\n--- GENERATED THOUGHT ---")
    print(sample.get("thought"))
    
    print("\n--- GENERATED RESPONSE ---")
    print(sample.get("response"))
    
    print("\n--- VERIFYING ---")
    res = await engine.verify_english_response(sample["instruction"], sample["response"])
    
    print("\n--- VERIFICATION RESULT ---")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    asyncio.run(debug_eng())
