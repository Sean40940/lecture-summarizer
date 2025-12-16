import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()
client = OpenAI()
resp = client.responses.create(
    model="gpt-4o-mini",
    input="Say hello in Chinese."
)
print(resp.output_text)
