import os
from dotenv import load_dotenv
load_dotenv()
k = os.environ.get("OPENAI_API_KEY", "")
print("len:", len(k))
print("repr:", repr(k))
print("all-ascii:", all(ord(c) < 128 for c in k))
