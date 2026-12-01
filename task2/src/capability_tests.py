tests = {
    "Summarisation": "Summarise the given paragraph.",
    "Classification": "Classify this customer message.",
    "Extraction": "Extract the important information.",
    "Translation": "Translate the text into Tamil.",
    "Code Generation": "Write a Python program for the task."
}

for test, prompt in tests.items():
    print("\nTest:", test)
    print("Prompt:", prompt)