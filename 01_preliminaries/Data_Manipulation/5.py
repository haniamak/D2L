"""
Exercise 5: Code Python loops versus broadcasting. ● Given a 1D vector a of 200 elements and
a 1D vector b of 300 elements, we want to compute the 200 × 300 pairwise absolute‑
difference matrix 𝐷 with entries 𝑑𝑖𝑗 = |𝑎𝑖 − 𝑏𝑗|.
    1. Compute 𝐷 first using two nested Python for loops, and then using a single broad‑
    casted subtraction after reshaping a to (200, 1) and b to (1, 300). Verify that
    both matrices agree numerically, measure the wall‑clock execution time of each
    method, and report the speedup factor.
    2. Even though broadcasting avoids copying the inputs a and b, the output matrix
    𝐷 must still be materialized in memory. How many megabytes does 𝐷 occupy
    in float32 if a and b each contain 10,000 elements? What lesson does this teach
    about the peak memory footprint of broadcasted outer operations?
"""

import time
import torch

vec200 = torch.randn(200)
vec300 = torch.randn(300)
D = torch.empty(200, 300)

time_start_nested = time.time()
for i in range(200):
    for j in range(300):
        D[i, j] = torch.abs(vec200[i] - vec300[j])

time_end_nested = time.time()
print("Nested loops time:", time_end_nested - time_start_nested)

time_start_broadcasted = time.time()
D_broadcasted = torch.abs(vec200.view(200, 1) - vec300.view(1, 300))
time_end_broadcasted = time.time()
print("Broadcasted time:", time_end_broadcasted - time_start_broadcasted)

print("Matrices agree:", torch.allclose(D, D_broadcasted))
print(
    "Speedup factor:",
    (time_end_nested - time_start_nested)
    / (time_end_broadcasted - time_start_broadcasted),
)

# Conclusion 1: The broadcasted method is significantly faster than the nested loops method, both methods produce the same result.

a = torch.randn(10000)
b = torch.randn(10000)
D_large = torch.abs(a.view(10000, 1) - b.view(1, 10000))
print("D_large shape:", D_large.shape)
print(
    "D_large memory footprint (MB):",
    D_large.element_size() * D_large.nelement() / (1024 * 1024),
)

# Conclusion 2: The broadcasted method is memory efficient in terms of input storage, but the output matrix D_large
# still occupies a significant amount of memory (approximately 381.47 MB for float32). This teaches us that while
# broadcasting avoids copying inputs, the peak memory footprint can still be large due to the materialization of the output tensor.
# So batch sizes and output tensor sizes should be carefully considered to avoid memory issues.
