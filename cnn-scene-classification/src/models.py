import torch.nn as nn
import torch.nn.functional as F


class ConvNet0(nn.Module):
    def __init__(self):
        super(ConvNet0, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)

        self.layer1 = nn.Linear(4096, 256)
        self.layer2 = nn.Linear(256, 64)
        self.layer3 = nn.Linear(64, 6)

    def forward(self, x):
        # input: 3x140x140 -->
        # (conv 32, 5x5): 32x136x136 -->(maxPool:4x4): 32x34x34 -->
        # (conv: 64, 3x3): 64x32x32 --> (maxPool:4x4): 64x8x8 --> 4096
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=4)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=4)

        x = x.view(-1, 64 * 8 * 8)

        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        x = F.log_softmax(x, dim=1)  # normalization of softmax in [1] dimension --> at 6 neurons of output
        return x


class ConvNet1(nn.Module):
    def __init__(self):
        super(ConvNet1, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3)

        self.layer1 = nn.Linear(4096, 4096)
        self.layer2 = nn.Linear(4096, 4096)
        self.layer3 = nn.Linear(4096, 6)

    def forward(self, x):
        # input: 3x140x140 -->
        # (conv 32, 5x5): 32x136x136 -->(maxPool:4x4): 32x34x34 -->
        # (conv: 64, 3x3): 64x32x32 --> (maxPool:4x4): 64x8x8 --> 4096
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=4)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=4)

        x = x.view(-1, 64 * 8 * 8)

        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        x = F.log_softmax(x, dim=1)  # normalization of softmax in [1] dimension --> at 6 neurons of output
        return x

class ConvNet2(nn.Module):
    def __init__(self):
        super(ConvNet2, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=2, padding=2)

        self.layer1 = nn.Linear(576, 250)
        self.layer2 = nn.Linear(250, 60)
        self.layer3 = nn.Linear(60, 6)

    def forward(self, x):
        # input: 3x140x140 -->
        # (conv32,k=5x5,p=2,s=2): 32x70x70 -->(maxPool:2): 32x35x35 -->
        # (conv64,k=5x5,p=2,s=2): 64x18x18 --> (maxPool:2): 64x9x9 -->
        # (conv64,k=3x3,p=2,s=2): 64x6x6 --> (maxPool:2): 64x3x3 --> 576
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, kernel_size=2)

        x = x.view(-1, 64 * 3 * 3)

        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        x = F.log_softmax(x, dim=1)  # normalization of softmax in [1] dimension --> at 6 neurons of output
        return x


class ConvNet3(nn.Module):
    def __init__(self):
        super(ConvNet3, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=5, stride=2, padding=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=2, padding=2)
        self.conv3 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=2, padding=2)

        self.layer1 = nn.Linear(576, 576)
        self.layer2 = nn.Linear(576, 6)

    def forward(self, x):
        # input: 3x140x140 -->
        # (conv32,k=5x5,p=2,s=2): 32x70x70 -->(maxPool:2): 32x35x35 -->
        # (conv64,k=5x5,p=2,s=2): 64x18x18 --> (maxPool:2): 64x9x9 -->
        # (conv64,k=3x3,p=2,s=2): 64x6x6 --> (maxPool:2): 64x3x3 --> 576
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv3(x))
        x = F.max_pool2d(x, kernel_size=2)

        x = x.view(-1, 64 * 3 * 3)

        x = F.relu(self.layer1(x))
        x = self.layer2(x)
        x = F.log_softmax(x, dim=1)  # normalization of softmax in [1] dimension --> at 6 neurons of output
        return x


class ConvNet4(nn.Module):
    def __init__(self):
        super(ConvNet4, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, stride=2, padding=2)
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=32, kernel_size=3, stride=2, padding=2)
        self.conv3 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=2, padding=2)
        self.conv4 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=2, padding=2)

        self.layer1 = nn.Linear(576, 250)
        self.layer2 = nn.Linear(250, 50)
        self.layer3 = nn.Linear(50, 6)

    def forward(self, x):
        # input: 3x140x140 -->
        # (conv32,k=3x3,p=2,s=2): 32x71x71 --> (conv32,k=3x3,p=2,s=2): 32x37x37 --> (maxPool:2): 32x18x18 -->
        # (conv64,k=3x3,p=2,s=2): 64x10x10 --> (conv64,k=3x3,p=2,s=2): 64x6x6 --> (maxPool:2): 64x3x3 --> 576
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.max_pool2d(x, kernel_size=2)

        x = x.view(-1, 64 * 3 * 3)

        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        x = F.log_softmax(x, dim=1)  # normalization of softmax in [1] dimension --> at 6 neurons of output
        return x


class ConvNet5(nn.Module):
    def __init__(self):
        super(ConvNet5, self).__init__()
        self.conv1 = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3)
        self.conv2 = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3)

        self.conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3)
        self.conv4 = nn.Conv2d(in_channels=128, out_channels=128, kernel_size=3)

        self.conv5 = nn.Conv2d(in_channels=128, out_channels=256, kernel_size=3)
        self.conv6 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3)
        self.conv7 = nn.Conv2d(in_channels=256, out_channels=256, kernel_size=3)

        self.conv8 = nn.Conv2d(in_channels=256, out_channels=512, kernel_size=3)
        self.conv9 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3)
        self.conv10 = nn.Conv2d(in_channels=512, out_channels=512, kernel_size=3)

        self.layer1 = nn.Linear(4608, 4608)
        self.layer2 = nn.Linear(4608, 4608)
        self.layer3 = nn.Linear(4608, 6)

    def forward(self, x):
        # input: 3x140x140 -->
        # (conv64,k=3x3): 64x138x138 --> (conv64,k=3x3): 64x136x136 --> (maxPool:2): 64x68x68 -->
        # (conv128,k=3x3): 128x66x66 --> (conv64,k=3x3): 128x64x64 --> (maxPool:2): 128x32x32 -->
        # (conv256,k=3x3): 256x30x30 --> (conv256,k=3x3): 256x28x28 --> (conv256,k=3x3): 256x26x26 --> (maxPool:2): 256x13x13 -->
        # (conv512,k=3x3): 512x11x11 --> (conv512,k=3x3): 512x9x9 --> (conv512,k=3x3): 512x7x7 --> (maxPool:2): 512x3x3 --> 4608
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv3(x))
        x = F.relu(self.conv4(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv5(x))
        x = F.relu(self.conv6(x))
        x = F.relu(self.conv7(x))
        x = F.max_pool2d(x, kernel_size=2)
        x = F.relu(self.conv8(x))
        x = F.relu(self.conv9(x))
        x = F.relu(self.conv10(x))
        x = F.max_pool2d(x, kernel_size=2)

        x = x.view(-1, 512 * 3 * 3)

        x = F.relu(self.layer1(x))
        x = F.relu(self.layer2(x))
        x = self.layer3(x)
        x = F.log_softmax(x, dim=1)  # normalization of softmax in [1] dimension --> at 6 neurons of output
        return x
