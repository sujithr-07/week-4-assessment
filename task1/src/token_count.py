import tiktoken
import csv

from data.sample_texts import texts

enc = tiktoken.get_encoding("cl100k_base")

with open("results/token_results.csv", "w", newline="",
          encoding="utf-8") as file:

    writer = csv.writer(file)

    writer.writerow([
        "Text",
        "Words",
        "Tokens",
        "Words_Per_Token"
    ])

    for name, text in texts.items():

        words = len(text.split())
        tokens = len(enc.encode(text))
        ratio = words / tokens if tokens else 0

        writer.writerow([
            name, words, tokens, round(ratio, 3)
        ])

        print(name, words, tokens, round(ratio, 3))