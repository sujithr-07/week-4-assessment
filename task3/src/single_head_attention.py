
import numpy as np

# Four tokens, each with 4 dimensions
X = np.array([
    [1, 0, 1, 0],
    [0, 1, 0, 1],
    [1, 1, 0, 0],
    [0, 0, 1, 1]
], dtype=float)

# Weight matrices
Wq = np.eye(4)
Wk = np.eye(4)
Wv = np.eye(4)

# Query, Key and Value
Q = X @ Wq
K = X @ Wk
V = X @ Wv

d_k = K.shape[1]

# Attention scores
scores = Q @ K.T / np.sqrt(d_k)

# Stable row-wise softmax
scores = scores - np.max(scores, axis=1, keepdims=True)
exp_scores = np.exp(scores)

attention_weights = (
    exp_scores /
    np.sum(exp_scores, axis=1, keepdims=True)
)

# Final attention output
output = attention_weights @ V

print("Attention weights (4x4):")
print(np.round(attention_weights, 4))

print("\nRow sums:")
print(attention_weights.sum(axis=1))

print("\nAttention output:")
print(np.round(output, 4))

# Verification
assert np.allclose(
    attention_weights.sum(axis=1),
    np.ones(4)
)

print("\nVerification successful!")
