import torch
import torch.nn as nn
import torch.nn.functional as F

class FaultUNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv1 = nn.Conv3d(
            in_channels=1,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.relu = nn.ReLU()

        self.conv2 = nn.Conv3d(
            in_channels=16,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.pool1 = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )

        self.conv3 = nn.Conv3d(
            in_channels=16,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.conv4 = nn.Conv3d(
            in_channels=32,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.pool2 = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )

        self.conv5 = nn.Conv3d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.conv6 = nn.Conv3d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.pool3 = nn.MaxPool3d(
            kernel_size=2,
            stride=2
        )

        self.conv7 = nn.Conv3d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            padding=1
        )

        self.conv8 = nn.Conv3d(
            in_channels=128,
            out_channels=128,
            kernel_size=3,
            padding=1
        )

        # End of the encoder and start of the decoder

        self.up5 = nn.Upsample(
            scale_factor=2,
            mode="nearest"
        )

        self.conv9 = nn.Conv3d(
            in_channels=192,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.conv10 = nn.Conv3d(
            in_channels=64,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        self.up6 = nn.Upsample(
            scale_factor=2,
            mode="nearest"
        )

        self.conv11 = nn.Conv3d(
            in_channels=96,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.conv12 = nn.Conv3d(
            in_channels=32,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.up7 = nn.Upsample(
            scale_factor=2,
            mode="nearest" 
        )

        self.conv13 = nn.Conv3d(
            in_channels=48,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.conv14 = nn.Conv3d(
            in_channels=16,
            out_channels=16,
            kernel_size=3,
            padding=1
        )

        self.conv15 = nn.Conv3d(
            in_channels=16,
            out_channels=1,
            kernel_size=1
        )

        self.sigmoid = nn.Sigmoid()





    def forward(self,x):
        if x.ndim != 5 or x.shape[1] != 1 or any(size == 0 for size in x.shape[2:]):
            raise ValueError("Expected a nonempty tensor with shape (N, 1, D, H, W)")
        original_shape = x.shape[2:]
        # Three pooling stages require multiples of eight. Padding only on the
        # high side keeps existing, divisible-by-eight inputs unchanged.
        padding = tuple(value for size in reversed(original_shape) for value in (0, -size % 8))
        if any(padding):
            x = F.pad(x, padding)

        x = self.conv1(x)
        x = self.relu(x)

        x = self.conv2(x)
        conv1 = self.relu(x)
        pool1 = self.pool1(conv1)

        x = self.conv3(pool1)
        x = self.relu(x)
        x = self.conv4(x)
        conv2 = self.relu(x)
        pool2 = self.pool2(conv2)

        x = self.conv5(pool2)
        x = self.relu(x)
        x = self.conv6(x)
        conv3 = self.relu(x)
        pool3 = self.pool3(conv3)

        x = self.conv7(pool3)
        x = self.relu(x)
        x = self.conv8(x)
        conv4 = self.relu(x)

        up5 = self.up5(conv4)
        merge5 = torch.cat([conv3,up5],dim=1)

        x = self.conv9(merge5)
        x = self.relu(x)
        x = self.conv10(x)
        conv5 = self.relu(x)

        up6 = self.up6(conv5)
        merge6 = torch.cat([conv2,up6],dim=1)
        
        x = self.conv11(merge6)
        x = self.relu(x)
        x = self.conv12(x)
        conv6 = self.relu(x)

        up7 = self.up7(conv6)
        merge7 = torch.cat([conv1,up7],dim=1)

        x = self.conv13(merge7)
        x = self.relu(x)
        x = self.conv14(x)
        conv7 = self.relu(x)

        x = self.conv15(conv7)
        output = self.sigmoid(x)

        return output[..., :original_shape[0], :original_shape[1], :original_shape[2]]



if __name__ == "__main__":
    model = FaultUNet()

    total_params = sum(p.numel() for p in model.parameters())
    print("模型总参数量：", total_params)
    
    x = torch.randn(2,1,128,128,128)

    output = model(x)

    print("输入形状：", x.shape)
    print("输出形状：", output.shape)
    print("最小预测概率：", output.min().item())
    print("最大预测概率：", output.max().item())
