"""Autograd in more depth: gradients of many parameters, accumulation, and turning it off."""
import torch

# 1) Gradients for several parameters at once (what a model has)
w = torch.tensor([1.0, -2.0], requires_grad=True)
b = torch.tensor(0.5, requires_grad=True)
x = torch.tensor([3.0, 4.0])          # input: no gradient needed
target = torch.tensor(1.0)

prediction = (w * x).sum() + b        # 3 - 8 + 0.5 = -4.5
loss = (prediction - target) ** 2     # 30.25
loss.backward()                       # fills .grad for every tensor with requires_grad
print("prediction:", prediction.item(), "loss:", loss.item())
print("dloss/dw:", w.grad)            # 2 * (pred - target) * x = -11 * [3, 4]
print("dloss/db:", b.grad)            # 2 * (pred - target) = -11

# 2) Gradients ACCUMULATE: calling backward again adds to .grad
loss = ((w * x).sum() + b - target) ** 2
loss.backward()
print("\nAfter a second backward, dloss/db doubled:", b.grad)
# That is why training loops call optimizer.zero_grad() every step.
w.grad.zero_()
b.grad.zero_()

# 3) Manual gradient descent: compute loss, backward, step, zero the gradients
for step in range(5):
    loss = ((w * x).sum() + b - target) ** 2
    loss.backward()
    with torch.no_grad():             # updating weights must not be tracked
        w -= 0.01 * w.grad
        b -= 0.01 * b.grad
    w.grad.zero_()
    b.grad.zero_()
    print(f"step {step}: loss {loss.item():.3f}")

# 4) The computation graph: every result remembers how it was made
y = (w * x).sum()
print("\ny.grad_fn:", y.grad_fn)      # the operation that created y
print("requires_grad:", y.requires_grad)

# 5) Turning gradients off
with torch.no_grad():                 # for inference/evaluation: faster, less memory
    z = (w * x).sum()
print("inside no_grad, requires_grad:", z.requires_grad)
detached = y.detach()                 # same values, cut from the graph
print("detached requires_grad:", detached.requires_grad)
# .item() and .numpy() need tensors without gradient tracking: use detach().

# 6) Non-scalar outputs need a gradient argument (or reduce to a scalar first)
v = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
out = v ** 2
out.sum().backward()
print("\nd(sum v^2)/dv:", v.grad)     # 2v
