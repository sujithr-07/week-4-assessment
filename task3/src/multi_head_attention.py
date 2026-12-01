
import numpy as np

X = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1]
], dtype=float)

# Two attention heads
num_heads = 2
head_dim = 2

# Identity matrices for Q, K and V
Wq = np.eye(4)
Wk = np.eye(4)
Wv = np.eye(4)

Q = X @ Wq
K = X @ Wk
V = X @ Wv

def softmax(x):
    x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

head_outputs = []

for h in range(num_heads):

    start = h * head_dim
    end = start + head_dim

    q = Q[:, start:end]
    k = K[:, start:end]
    v = V[:, start:end]

    scores = q @ k.T / np.sqrt(head_dim)

    weights = softmax(scores)

    head_output = weights @ v

    head_outputs.append(head_output)

# Concatenate both heads
concatenated = np.concatenate(head_outputs, axis=1)

# Output projection
Wo = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 1, 0],
    [0, 0, 0, 1]
], dtype=float)

output = concatenated @ Wo

print("Concatenated output:")
print(np.round(concatenated, 4))

print("\nFinal projected output:")
print(np.round(output, 4))

print("\nOutput shape:", output.shape)
