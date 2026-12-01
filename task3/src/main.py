
import subprocess
import sys

files = [
    "src/single_head_attention.py",
    "src/multi_head_attention.py",
    "src/positional_encoding.py",
    "src/bert_fill_mask.py",
    "src/gpt2_generation.py"
]

for file in files:
    print("\nRunning:", file)
    subprocess.run([sys.executable, file], check=True)
