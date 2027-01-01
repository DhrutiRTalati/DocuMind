
import os
from dotenv import load_dotenv
from groq import Groq

load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    print("ERROR: Groq API key not found!")
    exit()

try:
    client = Groq(api_key=api_key)

    print("Connecting to Groq...")

    response = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {
                "role": "user",
                "content": "Explain Artificial Intelligence in two sentences."
            }
        ],
        temperature=0.3,
        max_completion_tokens=150
    )

    print("\nSUCCESS! Groq API is connected.")
    print(response.choices[0].message.content)

except Exception as e:
    print("Something went wrong:", e)
