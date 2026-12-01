
from transformers import pipeline, set_seed

# Set random seed
set_seed(42)

# Load GPT-2
generator = pipeline(
    "text-generation",
    model="gpt2"
)

prompt = (
    "Artificial intelligence will change "
    "the future because"
)

results = generator(
    prompt,
    max_new_tokens=50,
    num_return_sequences=1,
    do_sample=False,
    pad_token_id=50256
)

print("Input prompt:")
print(prompt)

print("\nGenerated text:")

print(results[0]["generated_text"])
