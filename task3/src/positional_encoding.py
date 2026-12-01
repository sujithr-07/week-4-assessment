
import numpy as np
import matplotlib.pyplot as plt

def positional_encoding(max_len, d_model):

    PE = np.zeros((max_len, d_model))

    for pos in range(max_len):

        for i in range(0, d_model, 2):

            angle = pos / (
                10000 ** (i / d_model)
            )

            PE[pos, i] = np.sin(angle)

            if i + 1 < d_model:
                PE[pos, i + 1] = np.cos(angle)

    return PE


# 10 positions and 8 dimensions
PE = positional_encoding(10, 8)

print("Positional Encoding:")
print(np.round(PE, 4))

# Plot heatmap
plt.figure(figsize=(10, 5))

plt.imshow(PE, cmap="viridis", aspect="auto")

plt.colorbar(label="Encoding Value")

plt.xlabel("Embedding Dimension")
plt.ylabel("Position")

plt.title("Sinusoidal Positional Encoding")

plt.xticks(range(8))
plt.yticks(range(10))

plt.tight_layout()

plt.savefig(
    "results/positional_encoding.png",
    dpi=150
)

plt.show()
