import torch
import torch.nn as nn

x = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=torch.float)
x = x.view(1, -1)
print('x=', x)

y1 = nn.MaxPool1d(kernel_size=2)(x)
print('y1=', y1)

y2 = nn.MaxPool1d(kernel_size=2, stride=3)(x)
print('y2=', y2)

y3 = nn.MaxPool1d(kernel_size=3, padding=1)(x)
print('y3=', y3)


x2 = torch.tensor([[0,1,2,3,4,5,6,7,8,9],
                  [9,8,7,6,5,4,3,2,1,0]], dtype=torch.float)

z1 = nn.AvgPoo1d(kernel_size=2, stride=3)(x)
print('z1=', z1)

