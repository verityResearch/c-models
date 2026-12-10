import asyncio
import json
from src.generation.teacher import TeacherModel
from src.verification.engine import VerificationEngine

async def debug_generation():
    teacher = TeacherModel(api_key="local", base_url="http://127.0.0.1:3000")
    verifier = VerificationEngine()
    
    topic = "Memory Management: Custom Pool Allocators"
    print(f"Requesting generation for topic: {topic}")
    
    try:
        quads = await teacher.generate_quadruplet(topic, return_all=False)
        print("--- GENERATED QUADRUPLET ---")
        print(json.dumps(quads, indent=2))
        print("----------------------------\n")
        
        print("Running Verification Oracle...")
        result = verifier.verify_c_code(quads["code"], quads["testbench"])
        
        print(f"\nVerification Success: {result['success']}")
        print("Errors:")
        for e in result.get("errors", []):
            print("  ->", e)
            
    except Exception as e:
        print(f"Pipeline error: {e}")

if __name__ == "__main__":
    asyncio.run(debug_generation())
