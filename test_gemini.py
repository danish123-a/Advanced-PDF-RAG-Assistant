import os
from google import genai

key_new = "AIzaSyB5YvLLsdyBFz9rQoDNELK0IxVQYb57dkE"

for model_name in ["gemini-2.5-flash-lite", "gemini-2.0-flash", "gemini-1.5-flash", "gemini-1.5-pro"]:
    print(f"\n================ Testing {model_name} ================")
    client = genai.Client(api_key=key_new)
    try:
        res = client.models.generate_content(model=model_name, contents="Hello")
        print(f"{model_name} SUCCESS: {res.text[:30]}")
    except Exception as e:
        print(f"{model_name} FAILED: {e}")

