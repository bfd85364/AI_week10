#kernel_size = 2 --> 4개라는뜻 
#영상 처리
#(C, H, W)

#컬러일 경우 C는 3 
#(N, C, H, W) --> 10000, 3, 256, 256 

#inner_product(내적곱): (1,2,4,3), (3,4,2,1), (5,6,0,1), (7,8,2,3)

import torch
import torch.nn as nn

x = torch.tensor([[1,2,3,4,5],
                  [4,3,2,1,0],
                  [5,6,7,8,9],
                  [0,1,2,3,4]], dtype=torch.float)
x = x.reshape(1, 4, 5)
print('x.shape=', x.shape)

conv = nn.Conv2d(in_channels=1, out_channels=1,
                 kernel_size=2, stride=2)

print('conv.weight.shape=', conv.weight.shape)
