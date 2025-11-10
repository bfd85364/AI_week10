#pooling,
#신호 처리-> 연산자를 회전 시킴
#그러나 합성곱은 대칭 사용 -> 따라서 회전X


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

y4 = nn.MaxPool1d(kernel_size=3, dilation=2)(x)

print('y4=', y4)


