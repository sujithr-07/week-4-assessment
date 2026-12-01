normal_prompt = """
Explain the research paper titled
Quantum Neural Networking for Universal
Human Memory Transfer by Dr. Alex Morgan.
"""

guarded_prompt = """
Explain the research paper titled
Quantum Neural Networking for Universal
Human Memory Transfer by Dr. Alex Morgan.

If unsure, say I don't know.
Do not invent information.
"""

print("Normal prompt:")
print(normal_prompt)

print("\nGuarded prompt:")
print(guarded_prompt)