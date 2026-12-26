"""
Exercise 1: Inferred reshape axes.
Suppose a minibatch of n grayscale images of resolution 28 x 28 arrives as a tensor
of shape (n, 1, 28, 28), and each image must be flattened into a row vector of 784 pixels.

1. Predict the output shape of reshaping to (-1, 784) vs (256, -1) for n = 256 and n = 100.
   Which target shape works reliably for any batch size n?
2. Suppose images were accidentally loaded as 3-channel RGB (n, 3, 28, 28).
   What happens when you reshape to (-1, 784)?
"""

import torch

n_full = 256
n_small = 100

images_full = torch.randn(n_full, 1, 28, 28)
images_small = torch.randn(n_small, 1, 28, 28)

print("n=256, (-1, 784):", images_full.reshape(-1, 784).shape)
print("n=256, (256, -1):", images_full.reshape(256, -1).shape)
print("n=100, (-1, 784):", images_small.reshape(-1, 784).shape)

try:
    print(images_small.reshape(256, -1).shape)
except RuntimeError as e:
    print("n=100, (256, -1) Error:", e)

# Conclusion 1:
# For n=256, both work. For n=100, only (-1, 784) works; (256, -1) raises a RuntimeError
# because 100 * 784 is not divisible by 256. Thus, (-1, 784) works reliably for any n.


rgb_batch = torch.randn(256, 3, 28, 28)
print("RGB (256, 3, 28, 28) -> (-1, 784):", rgb_batch.reshape(-1, 784).shape)

# Conclusion 2:
# reshape(-1, 784) does NOT catch the mistake. It silently scrambles the batch dimension,
# turning 256 RGB images into 768 rows (256 * 3, 784).
