# 保存為 check_env_ascii.py
import os, string
from dotenv import load_dotenv
load_dotenv()

def check(name):
    v = os.getenv(name, "")
    ok = all(ord(ch) < 128 for ch in v)
    print(f"{name}: {ok}  value_repr={repr(v)}")
    if not ok:
        bad = [f"{ch}(U+{ord(ch):04X})" for ch in v if ord(ch) >= 128]
        print("  Non-ASCII chars ->", ", ".join(bad))

for k in ["OPENAI_API_KEY", "OPENAI_MODEL", "OPENAI_ORGANIZATION", "OPENAI_PROJECT"]:
    check(k)
