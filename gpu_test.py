import torch

x = torch.rand(1000, 1000).cuda()
y = torch.rand(1000, 1000).cuda()

z = torch.matmul(x, y)

print("Calculation device:", z.device)
print("GPU calculation successful!")