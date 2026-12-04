"""check_api.py - 1 tiny call: is the model reachable from THIS account, and does it return a non-empty answer?"""
import argparse
import sys

from components import OpenAICompatibleGenerator

ap = argparse.ArgumentParser()
ap.add_argument("--base-url", required=True)
ap.add_argument("--model", required=True)
a = ap.parse_args()
try:
    g = OpenAICompatibleGenerator(a.model, base_url=a.base_url)
    out = g.generate("How many weeks does the summer semester last?", ["Duration of Summer Semester 08 weeks"])
except Exception as e:
    sys.exit(f"API CHECK FAILED: {e}")
print("API CHECK OK. model:", a.model, "| answer:", out)
