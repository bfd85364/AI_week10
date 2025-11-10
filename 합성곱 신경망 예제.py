import torch
import torch.nn as nn

x = torch.tensor([[1, 2, 3, 4, 5]], dtype=torch.float)
#x = torch.tensor([[1 ,2, 3, 4, 5]]))
# 내적의 곱을 구한다.
# i=1) 1*1 + 2*2 + 3*3 = 1 + 4 + 9 = 14
# i=2) 2*1 + 3*2 + 4*3 = 2 + 6 + 12 = 20

print('x=', x.shape)

conv = nn.Conv1d(in channels=1, out_channels=1,
                 kernel_size=3, bias=False)
print('conv.weight.shape=', conv.weight.shape)
print('conv.weight.shape=', conv.weight)
print('conv.weight.shape=', conv.bias)
conv.weight.data = torch.tensor([[[1.0, 2.0, 3.0]]])#내적하는 값 (가중치) 

print('conv.weight=', conv.weight)
y = conv(x)
print('y=', y)
                                
