"""
Exercise 2: Code Broadcasting shapes and silent bugs. Broadcasting aligns two shape tuples
from the right.

1. Construct two 3rd‑order tensors a and b whose shapes differ along every single
   axis yet are broadcast‑compatible. Predict the shape of a + b by hand, then run
   the code to verify your prediction.
2. A regression model outputs a column of predictions y_hat of shape (5, 1) for five
   examples whose ground‑truth targets y are stored as a 1D vector of shape (5, ).
   Predict the shape of the residual y_hat - y. Next, let y hold [0.0, 1.0, 2.0, 3.0,
   4.0] and set y_hat = y.reshape(5, 1) so that every prediction equals its true label
   identically. Compute the mean of the squared entries of y_hat - y, explain why
   this “mean squared error” is nonzero even though the predictions are perfect,
   and show how to reshape y (or y_hat) so that each prediction is compared only
   against its own label.
"""

import torch


a = torch.randn(3, 1, 5)
b = torch.randn(1, 4, 1)

print("a.shape:", a.shape)
print("b.shape:", b.shape)
try:
    print("a + b shape:", (a + b).shape)
except RuntimeError as e:
    print("Error:", e)

# Conclusion: the predicted shape of a + b is (3, 4, 5) because the shapes are aligned from the right:
# max(3, 1), max(1, 4), max(5, 1)

y_hat = torch.randn(5, 1)
y = torch.randn(5)

try:
    print("y_hat - y shape:", (y_hat - y).shape)
except RuntimeError as e:
    print("Error:", e)

y = torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0])
y_hat = y.reshape(5, 1)

print("y_hat - y:", y_hat - y)
print("Mean squared error:", ((y_hat - y) ** 2).mean())
# Conclusion: the predicted shape of (y_hat - y) is (5, 5) because the shapes are aligned from the right. Each prediction is compared against all labels, resulting in a nonzero mean squared error even though the predictions are perfect.

y.unsqueeze_(
    1
)  # Reshape y to (5, 1) so that each prediction is compared only against its own label
print("y_hat - y after reshaping y:", y_hat - y)
print("Mean squared error after reshaping y:", ((y_hat - y) ** 2).mean())
