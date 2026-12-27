"""
Exercise 3: Code Arithmetic limits of data types. Raw pixels in images are stored as 8‑bit unsigned
integers (uint8), whereas neural network layers compute in floating point (float32).
    1. Predict the numerical result of adding 100 to a uint8 tensor entry holding the
    value 200, and verify your prediction in code. Explain why this wrap‑around oc‑
    curs, and show how to brighten the first image of images by 100 intensity levels
    (clamped or promoted) without integer overflow.
    2. An IEEE 754 float32 number allocates 24 bits of significand (mantissa) preci‑
    sion. Explain why float32 can represent every consecutive integer up to 2
    24 = 16,777,216 exactly, and verify in code that evaluating float32(2**24) + float32(
    1) leaves the number unchanged at 16,777,216. If a training loop accumulates
    the total number of examples or tokens processed in a float32 scalar counter (in‑
    crementing by 1 each time), after how many examples will the counter freeze
    completely, and what data type should be used instead?
"""

import torch

num = 100
numuint = torch.tensor(200, dtype=torch.uint8)

print("uint8(200) + 100:", numuint + num)

images = torch.randint(0, 256, (5, 1, 28, 28), dtype=torch.uint8)
print("Original first image:", images[0])
images[0] = torch.clamp(images[0].to(torch.int16) + 100, 0, 255).to(torch.uint8)
print("Brightened first image (clamped):", images[0])

# Conclusion 1: The result is 44 because uint8 wraps around at 255. 300 mod 256 = 44. We can avoid
# overflow by promoting to a larger integer type (int16) before adding, and then clamping the result
#  to the valid range [0, 255] before converting back to uint8.

a = torch.tensor(2**24, dtype=torch.float32)
print("float32(2**24) + float32(1):", a + torch.tensor(1, dtype=torch.float32))

a64 = torch.tensor(2**24, dtype=torch.int64)
print("int64(2**24) + int64(1):", a64 + torch.tensor(1, dtype=torch.int64))

# Conclusion 2: The result is 16777216.0 because float32 has 24 bits of significand precision (23 explicit + 1 implicit bit).
# After 16,777,216 examples, the float32 counter will freeze completely. Instead, a larger integer type (int64)
#  should be used for counting examples or tokens to avoid overflow and maintain accuracy.
