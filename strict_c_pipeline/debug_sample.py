import asyncio
import os
import json
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine
from dotenv import load_dotenv

async def debug_one():
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    teacher = TeacherModel(api_key=api_key, max_tokens=int(os.getenv("TEACHER_MAX_TOKENS", "4096")))
    engine = VerificationEngine(container_mode=True)  # sandbox untrusted LLM-generated C (RCE-safe)
    
    topic = "Systems & POSIX: Signal Handling"
    print(f"Generating for: {topic}...")
    
    quad = await teacher.generate_quadruplet(topic)
    print("\n--- GENERATED REASONING ---")
    print(quad.get("reasoning"))
    
    print("\n--- GENERATED CODE ---")
    print(quad.get("code"))
    
    print("\n--- GENERATED TESTBENCH ---")
    print(quad.get("testbench"))
    
    print("\n--- VERIFYING ---")
    res = engine.verify_c_code(quad["code"], quad["testbench"])
    
    print("\n--- VERIFICATION RESULT ---")
    print(json.dumps(res, indent=2))

if __name__ == "__main__":
    asyncio.run(debug_one())
