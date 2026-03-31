from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

def ask(system, user):
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user}
        ]
    )
    return response.choices[0].message.content

# Zero-shot
print("=== ZERO SHOT ===")
print(ask(
    "You are a helpful assistant.",
    "What is machine learning?"
))

# Few-shot
print("\n=== FEW SHOT ===")
print(ask(
    """You are a helpful assistant that explains things simply.
    
Example 1:
User: What is AI?
Assistant: AI is teaching computers to think like humans.

Example 2:
User: What is deep learning?
Assistant: Deep learning is AI that learns from huge amounts of data using layers.

Now answer the same way:""",
    "What is RAG?"
))

# Chain of Thought
print("\n=== CHAIN OF THOUGHT ===")
print(ask(
    "You are a helpful assistant. Always think step by step.",
    """A store has 10 apples. 
    They sell 3 in the morning and get 5 more delivered. 
    Then sell 4 in the evening. 
    How many apples are left? Think step by step."""
))