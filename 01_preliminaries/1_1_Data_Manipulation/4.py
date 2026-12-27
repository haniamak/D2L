"""
Exercise 4: Code In‑place composition. ● Evaluate (A + B) * (-A / 2) for two identically shaped
float32 tensors A and B without allocating any intermediate tensor, using only PyTorch’s
in‑place methods (add_, div_, neg_, mul_) or out= keyword arguments. Confirm that
A.data_ptr() and B.data_ptr() remain unchanged and that the final result matches the
out‑of‑place expression (A + B) * (-A / 2). Explain why writing A[:] = A + B would
not satisfy the zero‑temporary‑allocation requirement.
"""

import torch

A = torch.randn(3, 3, dtype=torch.float32)
B = torch.randn(3, 3, dtype=torch.float32)

expected = (A + B) * (-A / 2)

ptr_A_before = A.data_ptr()
ptr_B_before = B.data_ptr()

B.add_(A)  # B = A + B
A.neg_().div_(2)  # A = -A / 2
A.mul_(B)

print("A data_ptr unchanged:", A.data_ptr() == ptr_A_before)
print("B data_ptr unchanged:", B.data_ptr() == ptr_B_before)

print("Matches expected:", torch.allclose(A, expected))

# Conclusion: The in-place operations successfully compute the expression without allocating
#  any intermediate tensors, and the data pointers of A and B remain unchanged.
# Writing A[:] = A + B would create a temporary tensor for A + B, violating
# the zero-temporary-allocation requirement.
