
from transformers import pipeline

# Load pretrained BERT model
fill_mask = pipeline(
    "fill-mask",
    model="bert-base-uncased"
)

text = "Artificial intelligence is [MASK]."

results = fill_mask(text)

print("Input:", text)
print("\nPredictions:")

for result in results:
    print(
        result["token_str"],
        "Score:",
        round(result["score"], 4)
    )
