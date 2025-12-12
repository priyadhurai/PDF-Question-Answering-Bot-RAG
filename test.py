from huggingface_hub import InferenceClient
import os
from dotenv import load_dotenv

load_dotenv()
client = InferenceClient(token=os.getenv("HF_API_KEY"))

try:
    res = client.chat_completion(
        model="Qwen/Qwen2.5-1.5B-Instruct",
        messages=[{"role": "user", "content": "Hello, test!"}]
    )
    print("SUCCESS:", res.choices[0].message["content"])
except Exception as e:
    print("ERROR:", e)
