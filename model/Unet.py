#!/usr/bin/env python3
# encoding: utf-8
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random 
from model.models import Model
from networks import Unet3D
# from Unet3D import BCPModel
from torch.nn import Conv3d, ConvTranspose3d, BatchNorm3d, MaxPool3d, AvgPool1d, Dropout3d
from torch.nn import Module, Sequential
from torch.nn import ReLU, Sigmoid

class Conv3D_Block(Module):

    def __init__(self, inp_feat, out_feat, kernel=3, stride=1, padding=1, residual=None):

        super(Conv3D_Block, self).__init__()

        self.conv1 = Sequential(
            Conv3d(inp_feat, out_feat, kernel_size=kernel,
                   stride=stride, padding=padding, bias=True),
            BatchNorm3d(out_feat),
            )

        self.conv2 = Sequential(
            Conv3d(out_feat, out_feat, kernel_size=kernel,
                   stride=stride, padding=padding, bias=True),
            BatchNorm3d(out_feat),
            )

        self.residual = residual
        self.relu = ReLU(inplace=False)

        # 只有当 residual 不为 None 且输入输出通道不一致时才添加 1x1 卷积
        if self.residual is not None and inp_feat != out_feat:
            self.residual_upsampler = Conv3d(inp_feat, out_feat, kernel_size=1, bias=False)
        else:
            self.residual_upsampler = None

    def forward(self, x):

        res = x

        if self.residual_upsampler is not None:
            res = self.residual_upsampler(res)

        '''print("conv2 输入 shape:", x.shape)
        print("conv2 weight shape:", self.conv2[0].weight.shape)
        print("conv2 in_channels:", self.conv2[0].in_channels)
        print("conv2 out_channels:", self.conv2[0].out_channels)'''
        # 卷积流程：conv1 → ReLU → conv2（无激活）
        out = self.conv1(x)
        #print("conv1 输出 shape:", out.shape)
        #print("conv1 输出 dtype:", out.dtype)
        out = self.relu(out)  # 修正2：conv1后激活
        out = self.conv2(out)
        #print("conv2 输入 shape:", out.shape)

        # 修正3：残差相加 → 最终激活（符合残差连接标准流程）
        if self.residual:
            out = out + res  # 先相加
        out = self.relu(out)  # 后激活

        # 验证：输出形状（确保无维度异常）
        #print(f"Conv3D_Block 输入形状: {x.shape}, 输出形状: {out.shape}")
        return out


class Deconv3D_Block(Module):

    def __init__(self, inp_feat, out_feat, kernel=3, stride=2, padding=1,output_padding=1):
        super(Deconv3D_Block, self).__init__()
        print(f"Deconv3D_Block 初始化：stride={stride}, kernel={kernel}, padding={padding}, output_padding={output_padding}")
        self.deconv = Sequential(
            ConvTranspose3d(
                in_channels=inp_feat,
                out_channels=out_feat,
                kernel_size=(kernel, kernel, kernel),
                stride=(stride, stride, stride),
                padding=(padding, padding, padding),
                output_padding=output_padding,
                bias=True
            ),
            ReLU()
        )
        self.deconv = Sequential(
            ConvTranspose3d(inp_feat, out_feat, kernel_size=(kernel, kernel, kernel),
                            stride=(stride, stride, stride), padding=(padding, padding, padding), output_padding=output_padding, bias=True),
            ReLU())

    def forward(self, x):
        # 1. 打印转置卷积层的实际运行参数（关键！确认参数未被修改）
        conv_layer = self.deconv[0]  # 获取 ConvTranspose3d 层
        #print(f"\nDeconv3D_Block 运行时参数：")
        #print(f"  输入形状: {x.shape}")
        #print(f"  stride: {conv_layer.stride}")
        #print(f"  kernel_size: {conv_layer.kernel_size}")
        #print(f"  padding: {conv_layer.padding}")
        #print(f"  output_padding: {conv_layer.output_padding}")
        
        # 2. 根据公式计算预期输出维度
        input_dim = x.shape[2]  # 空间维度（如 64）
        expected_dim = (input_dim - 1) * conv_layer.stride[0] - 2 * conv_layer.padding[0] + conv_layer.kernel_size[0] + conv_layer.output_padding[0]
        #print(f"  输入空间维度: {input_dim}, 预期输出维度: {expected_dim}")
        
        # 3. 执行转置卷积并验证
        out = self.deconv(x)
        actual_dim = out.shape[2]
        assert actual_dim == expected_dim, \
            f"转置卷积维度错误！预期 {expected_dim}，实际 {actual_dim}"
        assert actual_dim == input_dim * 2, \
            f"未实现2倍上采样！输入 {input_dim}，输出 {actual_dim}"
        
        #print(f"  转置卷积输出形状: {out.shape}")
        return out
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super(BasicBlock, self).__init__()
        self.num_groups = 4  # 固定4分组
        assert out_channels % self.num_groups == 0, f"out_channels {out_channels} 需为4的整数倍"
        
        # 1. 分组卷积层1
        self.conv1 = nn.Conv3d(
            in_channels, out_channels, 3, stride, 1, bias=False, groups=self.num_groups
        )
        self.gn1 = nn.GroupNorm(self.num_groups, out_channels)
        self.relu = nn.ReLU(inplace=False)
        
        # 2. 分组卷积层2
        self.conv2 = nn.Conv3d(
            out_channels, out_channels, 3, 1, 1, bias=False, groups=self.num_groups
        )
        self.gn2 = nn.GroupNorm(self.num_groups, out_channels)
        
        self.point_conv = nn.Conv3d(
            out_channels, out_channels, 1, 1, 0, bias=False
        )
        self.gn_point = nn.GroupNorm(1, out_channels)
        
        # 3. 下采样层（若需要）
        self.downsample = None
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv3d(in_channels, out_channels, 1, stride, 0, bias=False, groups=self.num_groups),
                nn.GroupNorm(self.num_groups, out_channels),
                # 下采样后也添加1×1卷积重组
                nn.Conv3d(out_channels, out_channels, 1, 1, 0, bias=False, groups=self.num_groups),
                nn.GroupNorm(self.num_groups, out_channels)
            )

    def forward(self, x):
        residual = x
        # 分组卷积+分组归一化
        out = self.conv1(x)
        out = self.gn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.gn2(out)
        
        # ========== 执行1×1卷积重组（补全逻辑） ==========
        out = self.point_conv(out)
        out = self.gn_point(out)
        out = self.relu(out)
        
        # 残差连接
        if self.downsample is not None:
            residual = self.downsample(x)
        out = out + residual
        out = self.relu(out)
        return out

class encoder(nn.Module):
    def __init__(self, init_channels=8):
        super(encoder, self).__init__()
        self.init_channels = init_channels
        self.conv1a = nn.Conv3d(1, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b = BasicBlock(init_channels, init_channels*1)  # 32

        self.ds1 = torch.nn.MaxPool3d(2)
                    #nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                            # padding=(1, 1, 1))  # down sampling and add channels

        #self.conv2a = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b = BasicBlock(init_channels * 1, init_channels * 2)

        self.ds2 = torch.nn.MaxPool3d(2)
        #nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        #self.conv3a = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b = BasicBlock(init_channels * 2, init_channels * 4)

        self.ds3 = torch.nn.MaxPool3d(2)
        #nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        #self.conv4a = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b = BasicBlock(init_channels * 4, init_channels * 8)
        
        #self.conv4c = BasicBlock(init_channels * 8, init_channels * 8)
        #self.conv4d = BasicBlock(init_channels * 8, init_channels * 8)

    def forward(self, x):
        
        c1 = self.conv1a(x)
        c1 = self.conv1b(c1)
        c1d = self.ds1(c1)
        
        #c2 = self.conv2a(c1d)
        c2 = self.conv2b(c1d)
        c2d = self.ds2(c2)
        
        #c3 = self.conv3a(c2d)
        c3 = self.conv3b(c2d)
        c3d = self.ds3(c3)

        #c4 = self.conv4a(c3d)
        c4 = self.conv4b(c3d)
        #c4 = self.conv4c(c4)
        #c4d = self.conv4d(c4)

        return [c1, c2, c3, c4]

class decoder(nn.Module):
    def __init__(self, init_channels=8):
        super(decoder, self).__init__()
        self.up4conva = nn.Conv3d(init_channels * 8, init_channels * 4, (1, 1, 1))
        self.up4 = nn.Upsample(scale_factor=2)  # mode='bilinear'
        self.up4convb = BasicBlock(init_channels * 8, init_channels * 4)

        self.up3conva = nn.Conv3d(init_channels * 4, init_channels * 2, (1, 1, 1))
        self.up3 = nn.Upsample(scale_factor=2)
        self.up3convb = BasicBlock(init_channels * 4, init_channels * 2)

        self.up2conva = nn.Conv3d(init_channels * 2, init_channels, (1, 1, 1))
        self.up2 = nn.Upsample(scale_factor=2)
        self.up2convb = BasicBlock(init_channels*2, init_channels)
        
        self.pool     = nn.MaxPool3d(kernel_size = 2)
        #self.convc    = nn.Conv3d(init_channels * 20, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        #self.convco   = nn.Conv3d(init_channels * 16, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.up1conv  = nn.Conv3d(init_channels, 3, (1, 1, 1))

    def forward(self, x):
        for l in x:
            print(l.shape)
        u4 = self.up4conva(x[3])
        u4 = self.up4(u4)
        u4 = torch.cat([u4 , x[2]], 1)
        u4 = self.up4convb(u4)

        u3 = self.up3conva(u4)
        u3 = self.up3(u3)
        u3 = torch.cat([u3 , x[1]], 1)
        u3 = self.up3convb(u3)

        u2 = self.up2conva(u3)
        u2 = self.up2(u2)
        u2 = torch.cat([u2 , x[0]], 1)
        u2 = self.up2convb(u2)

        uout = self.up1conv(u2)

        return uout

class UNet3D_hved(nn.Module):
    """
    A normal 3D - Unet, different from the original model architecture in Ref, which use the content and style to reconstruc the high level feature.
    
    3d unet
    Ref:
        3D MRI brain tumor segmentation using autoencoder regularization. Andriy Myronenko
    Args:
        input_shape: tuple, (height, width, depth)
    """

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=16, p=0.2, deep_supervised = False):
        super(UNet3D_hved, self).__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_channels = init_channels
        
        self.ds = deep_supervised
        
        self.encoders = nn.ModuleList()
        for i in range(4):
            self.encoders.append(encoder(init_channels))
        
        self.decoder =decoder(init_channels)
        self.dropout = nn.Dropout(p=p)
        

    def forward(self, x):
        
        encoder_out = []

        for l in range(4):
            encoder_out.append(self.encoders[l](x[:,l:l+1]))
        
        fs = []
        for l2 in range(4):
            cfeature = torch.zeros_like(encoder_out[0][l2])
            for l in encoder_out:
                cfeature += l[l2]
            cfeature /= 4
            fs.append(cfeature)

        uout = self.decoder(fs)

        
        return uout

class UNet3D_hved2(nn.Module):
    """
    A normal 3D - Unet, different from the original model architecture in Ref, which use the content and style to reconstruc the high level feature.
    
    3d unet
    Ref:
        3D MRI brain tumor segmentation using autoencoder regularization. Andriy Myronenko
    Args:
        input_shape: tuple, (height, width, depth)
    """

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=32, p=0.2, deep_supervised = False):
        super(UNet3D_hved2, self).__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_channels = init_channels
        
        self.ds = deep_supervised
        
        self.make_encoder()
        self.make_decoder()
        self.dropout = nn.Dropout(p=p)
        

    def make_encoder(self):
        init_channels = self.init_channels
        self.conv1a = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b = BasicBlock(init_channels, init_channels)  # 32

        self.ds1 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds2 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds3 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d = BasicBlock(init_channels * 8, init_channels * 8)

        #--------------------------------------------------------------#

        self.conv1a2 = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b2 = BasicBlock(init_channels, init_channels)  # 32

        self.ds12 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a2 = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b2 = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds22 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a2 = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b2 = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds32 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a2 = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b2 = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c2 = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d2 = BasicBlock(init_channels * 8, init_channels * 8)

        #--------------------------------------------------------------#

        self.conv1a3 = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b3 = BasicBlock(init_channels, init_channels)  # 32

        self.ds13 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a3 = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b3 = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds23 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a3 = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b3 = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds33 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a3= BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b3 = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c3 = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d3 = BasicBlock(init_channels * 8, init_channels * 8)

    def make_decoder(self):
        init_channels = self.init_channels
        self.up4conva = nn.Conv3d(init_channels * 8, init_channels * 4, (1, 1, 1))
        self.up4 = nn.Upsample(scale_factor=2)  # mode='bilinear'
        self.up4convb = BasicBlock(init_channels * 4, init_channels * 4)

        self.up3conva = nn.Conv3d(init_channels * 4, init_channels * 2, (1, 1, 1))
        self.up3 = nn.Upsample(scale_factor=2)
        self.up3convb = BasicBlock(init_channels * 2, init_channels * 2)

        self.up2conva = nn.Conv3d(init_channels * 2, init_channels, (1, 1, 1))
        self.up2 = nn.Upsample(scale_factor=2)
        self.up2convb = BasicBlock(init_channels, init_channels)
        
        self.pool     = nn.MaxPool3d(kernel_size = 2)
        #self.convc    = nn.Conv3d(init_channels * 20, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        #self.convco   = nn.Conv3d(init_channels * 16, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.up1conv  = nn.Conv3d(init_channels, 3, (1, 1, 1))

    def forward(self, x):
        for l in x:
            print(l.shape)
        u4 = self.up4conva(x[3])
        u4 = self.up4(u4)
        u4 = torch.cat([u4 , x[2]], 1)
        u4 = self.up4convb(u4)

        u3 = self.up3conva(u4)
        u3 = self.up3(u3)
        u3 = torch.cat([u3 , x[1]], 1)
        u3 = self.up3convb(u3)

        u2 = self.up2conva(u3)
        u2 = self.up2(u2)
        u2 = torch.cat([u2 , x[0]], 1)
        u2 = self.up2convb(u2)

        uout = self.up1conv(u2)

        return uout

class UNet3D_hved(nn.Module):
    """
    A normal 3D - Unet, different from the original model architecture in Ref, which use the content and style to reconstruc the high level feature.
    
    3d unet
    Ref:
        3D MRI brain tumor segmentation using autoencoder regularization. Andriy Myronenko
    Args:
        input_shape: tuple, (height, width, depth)
    """

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=16, p=0.2, deep_supervised = False):
        super(UNet3D_hved, self).__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_channels = init_channels
        
        self.ds = deep_supervised
        
        self.encoders = nn.ModuleList()
        for i in range(4):
            self.encoders.append(encoder(init_channels))
        
        self.decoder =decoder(init_channels)
        self.dropout = nn.Dropout(p=p)
        

    def forward(self, x):
        
        encoder_out = []

        for l in range(4):
            encoder_out.append(self.encoders[l](x[:,l:l+1]))
        
        fs = []
        for l2 in range(4):
            cfeature = torch.zeros_like(encoder_out[0][l2])
            for l in encoder_out:
                cfeature += l[l2]
            cfeature /= 4
            fs.append(cfeature)

        uout = self.decoder(fs)

        
        return uout

class UNet3D_hved2(nn.Module):
    """
    A normal 3D - Unet, different from the original model architecture in Ref, which use the content and style to reconstruc the high level feature.
    
    3d unet
    Ref:
        3D MRI brain tumor segmentation using autoencoder regularization. Andriy Myronenko
    Args:
        input_shape: tuple, (height, width, depth)
    """

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=32, p=0.2, deep_supervised = False):
        super(UNet3D_hved2, self).__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_channels = init_channels
        
        self.ds = deep_supervised
        
        self.make_encoder()
        self.make_decoder()
        self.dropout = nn.Dropout(p=p)
        

    def make_encoder(self):
        init_channels = self.init_channels
        self.conv1a = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b = BasicBlock(init_channels, init_channels)  # 32

        self.ds1 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds2 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds3 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d = BasicBlock(init_channels * 8, init_channels * 8)

        #--------------------------------------------------------------#

        self.conv1a2 = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b2 = BasicBlock(init_channels, init_channels)  # 32

        self.ds12 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a2 = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b2 = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds22 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a2 = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b2 = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds32 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a2 = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b2 = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c2 = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d2 = BasicBlock(init_channels * 8, init_channels * 8)

        #--------------------------------------------------------------#

        self.conv1a3 = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b3 = BasicBlock(init_channels, init_channels)  # 32

        self.ds13 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a3 = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b3 = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds23 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a3 = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b3 = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds33 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a3= BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b3 = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c3 = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d3 = BasicBlock(init_channels * 8, init_channels * 8)

    def make_decoder(self):
        init_channels = self.init_channels
        self.up4conva = nn.Conv3d(init_channels * 8, init_channels * 4, (1, 1, 1))
        self.up4 = nn.Upsample(scale_factor=2)  # mode='bilinear'
        self.up4convb = BasicBlock(init_channels * 4, init_channels * 4)

        self.up3conva = nn.Conv3d(init_channels * 4, init_channels * 2, (1, 1, 1))
        self.up3 = nn.Upsample(scale_factor=2)
        self.up3convb = BasicBlock(init_channels * 2, init_channels * 2)

        self.up2conva = nn.Conv3d(init_channels * 2, init_channels, (1, 1, 1))
        self.up2 = nn.Upsample(scale_factor=2)
        self.up2convb = BasicBlock(init_channels, init_channels)
        
        self.pool     = nn.MaxPool3d(kernel_size = 2)
        #self.convc    = nn.Conv3d(init_channels * 20, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        #self.convco   = nn.Conv3d(init_channels * 16, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.up1conv  = nn.Conv3d(init_channels, 3, (1, 1, 1))
        
        self.ds_out = []
        self.up_out = []
        if self.ds:
            self.ds_out.append(nn.Conv3d(init_channels*4, self.out_channels, (1, 1, 1)))
            self.up_out.append(nn.Upsample(scale_factor=4, mode='trilinear', align_corners=True))
            
            self.ds_out.append(nn.Conv3d(init_channels*2, self.out_channels, (1, 1, 1)))
            self.up_out.append(nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True))
            
            self.ds_out = nn.ModuleList(self.ds_out)

    def forward(self, x):
        c1 = self.conv1a(x)
        c1 = self.conv1b(c1)
        c1d = self.ds1(c1)
        
        c2 = self.conv2a(c1d)
        c2 = self.conv2b(c2)
        c2d = self.ds2(c2)
        c2d_p = self.pool(c2d)
        
        c3 = self.conv3a(c2d)
        c3 = self.conv3b(c3)
        c3d = self.ds3(c3)

        c4 = self.conv4a(c3d)
        c4 = self.conv4b(c4)
        c4 = self.conv4c(c4)
        c4d = self.conv4d(c4)

        style = [c2d, c3d, c4d]
        content = c4d 
        
        u4 = self.up4conva(c4d)
        u4 = self.up4(u4)
        u4 = u4 + c3
        u4 = self.up4convb(u4)

        u3 = self.up3conva(u4)
        u3 = self.up3(u3)
        u3 = u3 + c2
        u3 = self.up3convb(u3)

        u2 = self.up2conva(u3)
        u2 = self.up2(u2)
        u2 = u2 + c1
        u2 = self.up2convb(u2)

        uout = self.up1conv(u2)
        
        if self.ds and self.training:
        
            out4 = self.up_out[0](self.ds_out[0](u4))
            out3 = self.up_out[1](self.ds_out[1](u3))
            uout = [out4, out3, uout]
        
        return uout, style, content

class UNet3D_g(nn.Module):
    """
    A normal 3D - Unet, different from the original model architecture in Ref, which use the content and style to reconstruc the high level feature.
    
    3d unet
    Ref:
        3D MRI brain tumor segmentation using autoencoder regularization. Andriy Myronenko
    Args:
        input_shape: tuple, (height, width, depth)
    """

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=32, p=0.2, deep_supervised = False):
        super(UNet3D_g, self).__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_channels = init_channels
        
        self.ds = deep_supervised
        
        self.make_encoder()
        self.make_decoder()
        self.dropout = nn.Dropout(p=p)
        

    def make_encoder(self):
        init_channels = self.init_channels
        self.conv1a = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b = BasicBlock(init_channels, init_channels)  # 32

        self.ds1 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds2 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds3 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d = BasicBlock(init_channels * 8, init_channels * 8)

    def make_decoder(self):
        init_channels = self.init_channels
        self.up4conva = nn.Conv3d(init_channels * 8, init_channels * 4, (1, 1, 1))
        self.up4 = nn.Upsample(scale_factor=2)  # mode='bilinear'
        self.up4convb = BasicBlock(init_channels * 4, init_channels * 4)

        self.up3conva = nn.Conv3d(init_channels * 4, init_channels * 2, (1, 1, 1))
        self.up3 = nn.Upsample(scale_factor=2)
        self.up3convb = BasicBlock(init_channels * 2, init_channels * 2)

        self.up2conva = nn.Conv3d(init_channels * 2, init_channels, (1, 1, 1))
        self.up2 = nn.Upsample(scale_factor=2)
        self.up2convb = BasicBlock(init_channels, init_channels)
        
        self.pool     = nn.MaxPool3d(kernel_size = 2)
        #self.convc    = nn.Conv3d(init_channels * 20, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        #self.convco   = nn.Conv3d(init_channels * 16, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))

        self.up1conv  = nn.Conv3d(init_channels, self.out_channels, (1, 1, 1))
        
        self.ds_out = []
        self.up_out = []
        if self.ds:
            self.ds_out.append(nn.Conv3d(init_channels*4, self.out_channels, (1, 1, 1)))
            self.up_out.append(nn.Upsample(scale_factor=4, mode='trilinear', align_corners=True))
            
            self.ds_out.append(nn.Conv3d(init_channels*2, self.out_channels, (1, 1, 1)))
            self.up_out.append(nn.Upsample(scale_factor=2, mode='trilinear', align_corners=True))
            
            self.ds_out = nn.ModuleList(self.ds_out)

    def forward(self, x):
        c1 = self.conv1a(x)
        c1 = self.conv1b(c1)
        c1d = self.ds1(c1)
        
        c2 = self.conv2a(c1d)
        c2 = self.conv2b(c2)
        c2d = self.ds2(c2)
        c2d_p = self.pool(c2d)
        
        c3 = self.conv3a(c2d)
        c3 = self.conv3b(c3)
        c3d = self.ds3(c3)

        c4 = self.conv4a(c3d)
        c4 = self.conv4b(c4)
        c4 = self.conv4c(c4)
        c4d = self.conv4d(c4)

        style = [c2d, c3d, c4d]
        content = c4d 
        
        u4 = self.up4conva(c4d)
        u4 = self.up4(u4)
        u4 = u4 + c3
        u4 = self.up4convb(u4)

        u3 = self.up3conva(u4)
        u3 = self.up3(u3)
        u3 = u3 + c2
        u3 = self.up3convb(u3)

        u2 = self.up2conva(u3)
        u2 = self.up2(u2)
        u2 = u2 + c1
        u2 = self.up2convb(u2)

        uout = self.up1conv(u2)
        
        if self.ds and self.training:
        
            out4 = self.up_out[0](self.ds_out[0](u4))
            out3 = self.up_out[1](self.ds_out[1](u3))
            uout = [out4, out3, uout]
        
        return uout, style, content

class BCPEncoder(nn.Module):
    def __init__(self, input_shape,in_chns=1, net_type="unet3d", feat_channels=[32, 64, 128, 256, 512], residual='conv'):
        super().__init__()
        self.input_shape = input_shape
        # Encoder downsamplers
        self.pool1 = nn.MaxPool3d((2, 2, 2))
        self.pool2 = nn.MaxPool3d((2, 2, 2))
        self.pool3 = nn.MaxPool3d((2, 2, 2))
        self.pool4 = nn.MaxPool3d((2, 2, 2))

        # Encoder convolutions
        self.conv_blk1 = Conv3D_Block(in_chns, feat_channels[0], residual=residual)
        self.conv_blk2 = Conv3D_Block(feat_channels[0], feat_channels[1], residual=residual)
        self.conv_blk3 = Conv3D_Block(feat_channels[1], feat_channels[2], residual=residual)
        self.conv_blk4 = Conv3D_Block(feat_channels[2], feat_channels[3], residual=residual)
        self.conv_blk5 = Conv3D_Block(feat_channels[3], feat_channels[4], residual=residual)

    def forward(self, x):
        x1 = self.conv_blk1(x)
        x_low1 = self.pool1(x1)
        x2 = self.conv_blk2(x_low1)
        x_low2 = self.pool2(x2)
        x3 = self.conv_blk3(x_low2)
        x_low3 = self.pool3(x3)
        x4 = self.conv_blk4(x_low3)
        x_low4 = self.pool4(x4)
        base = self.conv_blk5(x_low4)
        # 返回所有编码器中间特征，便于解码器使用
        return {
            'x1': x1,
            'x2': x2,
            'x3': x3,
            'x4': x4,
            'base': base
        }

class BCPDecoder(Module):
    def __init__(self, out_channels=4, net_type="unet3d", feat_channels=[32, 64, 128, 256, 512], residual='conv'):
        super().__init__()
        # Decoder convolutions
        self.dec_conv_blk4 = Conv3D_Block(2 * feat_channels[3], feat_channels[3], residual=residual)
        self.dec_conv_blk3 = Conv3D_Block(2 * feat_channels[2], feat_channels[2], residual=residual)
        self.dec_conv_blk2 = Conv3D_Block(2 * feat_channels[1], feat_channels[1], residual=residual)
        self.dec_conv_blk1 = Conv3D_Block(2 * feat_channels[0], feat_channels[0], residual=residual)

        # Decoder upsamplers
        self.deconv_blk4 = Deconv3D_Block(feat_channels[4], feat_channels[3],output_padding=1)
        self.deconv_blk3 = Deconv3D_Block(feat_channels[3], feat_channels[2],output_padding=1)
        self.deconv_blk2 = Deconv3D_Block(feat_channels[2], feat_channels[1],output_padding=1)
        self.deconv_blk1 = Deconv3D_Block(feat_channels[1], feat_channels[0],output_padding=1)
        self.dec_conv_blk1_post = Conv3D_Block(feat_channels[0], feat_channels[0], residual=residual)  # 新增

        # Final 1*1 Conv Segmentation map
        self.one_conv = Conv3d(feat_channels[0], out_channels, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, feats):
        # feats: dict from encoder
        x1 = feats['x1']
        x2 = feats['x2']
        x3 = feats['x3']
        x4 = feats['x4']
        base = feats['base']
        # 打印编码器特征形状，确认 x1 维度
        #print(f"\n编码器特征形状：")
        print(f"  x1: {x1.shape} (目标维度)")
        #print(f"  x2: {x2.shape}")
        #print(f"  x3: {x3.shape}")
        #print(f"  x4: {x4.shape}")
        #print(f"  base: {base.shape}")
        deconv4_out = self.deconv_blk4(base)
        d4 = torch.cat([deconv4_out, x4], dim=1)
        d_high4 = self.dec_conv_blk4(d4)
        
        deconv3_out = self.deconv_blk3(d_high4)
        d3 = torch.cat([deconv3_out, x3], dim=1)
        d_high3 = self.dec_conv_blk3(d3)
        d_high3 = Dropout3d(p=0.5)(d_high3)

        deconv2_out = self.deconv_blk2(d_high3)
        d2 = torch.cat([deconv2_out, x2], dim=1)
        d_high2 = self.dec_conv_blk2(d2)
        d_high2 = Dropout3d(p=0.5)(d_high2)
        #assert d_high2.shape == (d_high2.shape[0], 64, 64, 64, 64), \
        #    f"deconv_blk1 上游输入错误！d_high2 预期 (1,64,64,64,64)，实际 {d_high2.shape}"

        deconv1_out = self.deconv_blk1(d_high2)
        #print(f"[调试] deconv1_out 形状: {deconv1_out.shape}, 设备: {deconv1_out.device}, 内存连续: {deconv1_out.is_contiguous()}")
        # 关键新增：分别验证通道数和空间维度
        #assert deconv1_out.shape[1] == x1.shape[1], \
        #    f"通道不匹配！deconv1_out: {deconv1_out.shape[1]}, x1: {x1.shape[1]}"
        #assert deconv1_out.shape[2:] == x1.shape[2:], \
        #    f"空间维度不匹配！deconv1_out: {deconv1_out.shape[2:]}, x1: {x1.shape[2:]}"
        d1 = torch.cat([deconv1_out, x1], dim=1).contiguous()
        #print(f"[调试] d1 形状: {d1.shape}, 设备: {d1.device}, 内存连续: {d1.is_contiguous()}")
        d_high1 = self.dec_conv_blk1(d1)
        #print(f"[调试] d_high1 形状: {d_high1.shape}, 设备: {d_high1.device}, 内存连续: {d_high1.is_contiguous()}")
        d_high1 = self.dec_conv_blk1_post(d_high1)

        seg = self.one_conv(d_high1)
        #seg = self.sigmoid(self.one_conv(d_high1))
        return seg

class UNet3D_t(nn.Module):
    """3d unet
    Ref:
        3D MRI brain tumor segmentation using autoencoder regularization. Andriy Myronenko
    Args:
        input_shape: tuple, (height, width, depth)
    """

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=32, p=0.2, deep_supervised = False):
        super(UNet3D_t, self).__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_channels = init_channels
        self.make_encoder()
        self.make_decoder()
        self.dropout = nn.Dropout(p=p)
        self.ds = deep_supervised

    def make_encoder(self):
        init_channels = self.init_channels
        self.conv1a = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b = BasicBlock(init_channels, init_channels)  # 32

        self.ds1 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds2 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds3 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d = BasicBlock(init_channels * 8, init_channels * 8)

    def make_decoder(self):
        init_channels = self.init_channels
        self.up4conva = nn.Conv3d(init_channels * 8, init_channels * 4, (1, 1, 1))
        self.up4 = nn.Upsample(scale_factor=2)  # mode='bilinear'
        self.up4convb = BasicBlock(init_channels * 4, init_channels * 4)

        self.up3conva = nn.Conv3d(init_channels * 4, init_channels * 2, (1, 1, 1))
        self.up3 = nn.Upsample(scale_factor=2)
        self.up3convb = BasicBlock(init_channels * 2, init_channels * 2)

        self.up2conva = nn.Conv3d(init_channels * 2, init_channels, (1, 1, 1))
        self.up2 = nn.Upsample(scale_factor=2)
        self.up2convb = BasicBlock(init_channels, init_channels)
        
        self.pool     = nn.MaxPool3d(kernel_size = 2)
        self.convc    = nn.Conv3d(init_channels * 20, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.convco   = nn.Conv3d(init_channels * 16, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.up1conv  = nn.Conv3d(init_channels, self.out_channels, (1, 1, 1))
        
        self.deep_out = []
        if self.ds:
            pass

    def forward(self, x):
        c1 = self.conv1a(x)
        c1 = self.conv1b(c1)
        c1d = self.ds1(c1)
        #print("c1d shape:", c1d.shape)
        
        c2 = self.conv2a(c1d)
        c2 = self.conv2b(c2)
        c2d = self.ds2(c2)
        c2d_p = self.pool(c2d)
#         print("c2d shape:", c2d_p.shape)
        
        c3 = self.conv3a(c2d)
        c3 = self.conv3b(c3)
        c3d = self.ds3(c3)
#         print("c3d shape:", c3d.shape)

        c4 = self.conv4a(c3d)
        c4 = self.conv4b(c4)
        c4 = self.conv4c(c4)
        c4d = self.conv4d(c4) #[1, 128, 20, 24, 16]
#         print("c4d shape:", c4d.shape)

        style = self.convc(torch.cat([c2d_p, c3d, c4d], dim = 1))
        content = c4d 
        
        c4d = self.convco(torch.cat([style, content], dim = 1))
        
        c4d = self.dropout(c4d)

        u4 = self.up4conva(c4d)
        u4 = self.up4(u4)
        u4 = u4 + c3
        u4 = self.up4convb(u4)

        u3 = self.up3conva(u4)
        u3 = self.up3(u3)
        u3 = u3 + c2
        u3 = self.up3convb(u3)

        u2 = self.up2conva(u3)
        u2 = self.up2(u2)
        u2 = u2 + c1
        u2 = self.up2convb(u2)

        uout = self.up1conv(u2)
        
        
        
        return uout, style, content

class UNet3D(nn.Module):
    """3d unet
    Ref:
        3D MRI brain tumor segmentation using autoencoder regularization. Andriy Myronenko
    Args:
        input_shape: tuple, (height, width, depth)
    """

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=32, p=0.2):
        super(UNet3D, self).__init__()
        self.input_shape = input_shape
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.init_channels = init_channels
        self.make_encoder()
        self.make_decoder()
        self.dropout = nn.Dropout(p=p)

    def make_encoder(self):
        init_channels = self.init_channels
        self.conv1a = nn.Conv3d(self.in_channels, init_channels, (3, 3, 3), padding=(1, 1, 1))
        self.conv1b = BasicBlock(init_channels, init_channels)  # 32

        self.ds1 = nn.Conv3d(init_channels, init_channels * 2, (3, 3, 3), stride=(2, 2, 2),
                             padding=(1, 1, 1))  # down sampling and add channels

        self.conv2a = BasicBlock(init_channels * 2, init_channels * 2)
        self.conv2b = BasicBlock(init_channels * 2, init_channels * 2)

        self.ds2 = nn.Conv3d(init_channels * 2, init_channels * 4, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv3a = BasicBlock(init_channels * 4, init_channels * 4)
        self.conv3b = BasicBlock(init_channels * 4, init_channels * 4)

        self.ds3 = nn.Conv3d(init_channels * 4, init_channels * 8, (3, 3, 3), stride=(2, 2, 2), padding=(1, 1, 1))

        self.conv4a = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4b = BasicBlock(init_channels * 8, init_channels * 8)
        
        self.conv4c = BasicBlock(init_channels * 8, init_channels * 8)
        self.conv4d = BasicBlock(init_channels * 8, init_channels * 8)

    def make_decoder(self):
        init_channels = self.init_channels
        self.up4conva = nn.Conv3d(init_channels * 8, init_channels * 4, (1, 1, 1))
        self.up4 = nn.Upsample(scale_factor=2)  # mode='bilinear'
        self.up4convb = BasicBlock(init_channels * 4, init_channels * 4)

        self.up3conva = nn.Conv3d(init_channels * 4, init_channels * 2, (1, 1, 1))
        self.up3 = nn.Upsample(scale_factor=2)
        self.up3convb = BasicBlock(init_channels * 2, init_channels * 2)

        self.up2conva = nn.Conv3d(init_channels * 2, init_channels, (1, 1, 1))
        self.up2 = nn.Upsample(scale_factor=2)
        self.up2convb = BasicBlock(init_channels, init_channels)
        
        self.pool     = nn.MaxPool3d(kernel_size = 2)
        self.convc    = nn.Conv3d(init_channels * 20, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.convco   = nn.Conv3d(init_channels * 16, init_channels * 8, (1, 1, 1), stride=(1, 1, 1), padding=(0, 0, 0))
        self.up1conv  = nn.Conv3d(init_channels, self.out_channels, (1, 1, 1))

    def forward(self, x):
        c1 = self.conv1a(x)
        c1 = self.conv1b(c1)
        c1d = self.ds1(c1)
        #print("c1d shape:", c1d.shape)
        
        c2 = self.conv2a(c1d)
        c2 = self.conv2b(c2)
        c2d = self.ds2(c2)
        c2d_p = self.pool(c2d)
#         print("c2d shape:", c2d_p.shape)
        
        c3 = self.conv3a(c2d)
        c3 = self.conv3b(c3)
        c3d = self.ds3(c3)
#         print("c3d shape:", c3d.shape)

        c4 = self.conv4a(c3d)
        c4 = self.conv4b(c4)
        c4 = self.conv4c(c4)
        c4d = self.conv4d(c4) #[1, 128, 20, 24, 16]
#         print("c4d shape:", c4d.shape)

        style = self.convc(torch.cat([c2d_p, c3d, c4d], dim = 1))
        content = c4d 
        
        c4d = self.convco(torch.cat([style, content], dim = 1))
        
        c4d = self.dropout(c4d)

        u4 = self.up4conva(c4d)
        u4 = self.up4(u4)
        u4 = u4 + c3
        u4 = self.up4convb(u4)

        u3 = self.up3conva(u4)
        u3 = self.up3(u3)
        u3 = u3 + c2
        u3 = self.up3convb(u3)

        u2 = self.up2conva(u3)
        u2 = self.up2(u2)
        u2 = u2 + c1
        u2 = self.up2convb(u2)

        uout = self.up1conv(u2)
        
        
        
        return uout, style, content

def ShuffleIndex_with_MDP(index: list, sample_ratio: float, mdp = 0, mask = True):
    
    temp_index = index.copy()
    mdp_list = []
    mdp = np.random.randint(0, mdp+1)
    
    if mdp > 3:
        mdp = 3

    for l in range(mdp):
        
        cindex = np.random.randint(0,4)
        while cindex in mdp_list:
            cindex = np.random.randint(0,4)
        mdp_list.append(cindex)
    
    if len(mdp_list) != 0:
        for l in mdp_list:
            for ls in range(l*512, (l+1)*512):
                temp_index.remove(ls)

    sample_list = []
    if len(index) < 4:
        raise ValueError("ipnuts must be more than 4")
    elif mask:
        sample_length = int((1-sample_ratio) * len(index))
        
        while len(sample_list) < sample_length:
            sample = random.choice(temp_index)
            sample_list.append(sample)
            temp_index.remove(sample)
        
        mask_list = [x for x in index if x not in sample_list]  # get the remain index not in cls token and not in sample_index

    else:
        # only with MDP
        sample_list = temp_index
        mask_list = [x for x in index if x not in sample_list]
    
    return sample_list, mask_list 
    
def ShuffleIndex_with_mask_modal(index: list, mask_modal = [], patch_shape = 128):
     
    interal = int(np.power(patch_shape / 16, 3))
    temp_index = index.copy()
    
    mdp_list = mask_modal
        
    if len(mdp_list) != 0:
        for l in mdp_list:
            for ls in range(l*interal, (l+1)*interal):
                temp_index.remove(ls)
    #print(mdp, len(temp_index))
    sample_list = []
    
    sample_list = temp_index
    mask_list = [x for x in index if x not in sample_list]
    
    return sample_list, mask_list 
    
def proj(image, patch_size = 16):

    B, C, D, H, W = image.shape
    image_ = image.reshape(B, C, D // patch_size, patch_size, H // patch_size, patch_size, W // patch_size, patch_size)
    
    image_ = image_.permute(0, 1, 2, 4, 6, 3, 5, 7).reshape(B, C * D // patch_size * H // patch_size * W // patch_size,patch_size, patch_size, patch_size)
    
    return image_

def MaskEmbeeding2(B, mask_ratio=0.75, raw_input=None, patch_size=16, mdp=0, mask=True, mask_modal=[], patch_shape=128,real_channels=1):
    """get the mask embeeding after patch_emb + pos_emb
    支持单通道和多通道自动处理，保证 sample_index 不越界
    """
    D, H, W = patch_shape, patch_shape, patch_shape
    num_channels = real_channels
    num_patches_per_channel = (D // patch_size) * (H // patch_size) * (W // patch_size)
    total_patches = num_channels * num_patches_per_channel
    if num_channels == 1:
        # 单通道逻辑
        token_index = list(range(num_patches_per_channel))  # 0~(num_patches_per_channel-1)
        sample_length = int((1 - mask_ratio) * len(token_index))
        sample_index = random.sample(token_index, sample_length)  # 高效采样，避免while循环
        decoder_embeeding = torch.zeros((B, num_patches_per_channel, patch_size, patch_size, patch_size), device=raw_input.device)
        if len(sample_index) > 0:
            decoder_embeeding[:, sample_index, :, :, :] = raw_input[:, sample_index, :, :, :]
        # 修正：将 patch 还原为体素并合并为单通道
        decoder_embeeding = decoder_embeeding.reshape(B, 1, D // patch_size, H // patch_size, W // patch_size, patch_size, patch_size, patch_size)
        decoder_embeeding = decoder_embeeding.permute(0, 1, 2, 5, 4, 6, 3, 7)  # [B, 1, D//ps, ps, H//ps, ps, W//ps, ps]
        decoder_embeeding = decoder_embeeding.reshape(B, 1, D, H, W)
        print("decoder_embeeding shape:", decoder_embeeding.shape)
        return decoder_embeeding
    else:
        # ...原多通道逻辑...
        token_index = list(range(total_patches))
        if len(mask_modal) == 0:
            sample_index, mask_index = ShuffleIndex_with_MDP(token_index, mask_ratio, mdp=mdp, mask=mask)
        else:
            if -1 in mask_modal:
                sample_index, mask_index = ShuffleIndex_with_mask_modal(token_index, mask_modal=[], patch_shape=patch_shape)
            else:
                sample_index, mask_index = ShuffleIndex_with_mask_modal(token_index, mask_modal=mask_modal, patch_shape=patch_shape)
        max_index = raw_input.shape[1]
        sample_index = [i for i in sample_index if 0 <= i < max_index]
        decoder_embeeding = torch.zeros((B, num_channels * num_patches_per_channel, patch_size, patch_size, patch_size), device=raw_input.device)
        if len(sample_index) > 0:
            decoder_embeeding[:, sample_index, :, :, :] = raw_input[:, sample_index, :, :, :]
        decoder_embeeding = decoder_embeeding.reshape(B, num_channels, num_patches_per_channel, patch_size, patch_size, patch_size)
        decoder_embeeding = decoder_embeeding.reshape(B, num_channels, D // patch_size, H // patch_size, W // patch_size, patch_size, patch_size, patch_size)
        decoder_embeeding = decoder_embeeding.permute(0, 1, 2, 5, 3, 6, 4, 7)
        decoder_embeeding = decoder_embeeding.reshape(B, num_channels, D, H, W)
        return decoder_embeeding

class UNet3D_g_Encoder(nn.Module):
    def __init__(self, input_shape, in_channels=4, init_channels=16):
        super().__init__()
        self.input_shape = input_shape
        self.num_groups = 4
        self.num_modals = 4
        self.modal_channels = init_channels // self.num_groups
        assert init_channels % self.num_groups == 0, "init_channels需为4的整数倍"
        
        # 输入层卷积（模态-分组绑定）
        self.conv1a = nn.Conv3d(
            4, init_channels, 3, 1, 1, bias=False, groups=self.num_groups
        )
        
        # ========== 第一层：分组卷积 + 1×1卷积重组 ==========
        self.conv1b = BasicBlock(init_channels, init_channels)  # 内部已含1×1卷积
        # 下采样层：分组卷积 + 1×1卷积重组
        self.ds1 = nn.Sequential(
            nn.Conv3d(init_channels, init_channels*2, 3, 2, 1, bias=False, groups=self.num_groups),
            nn.GroupNorm(self.num_groups, init_channels*2),
            nn.ReLU(inplace=False),
            # 补全1×1卷积
            nn.Conv3d(init_channels*2, init_channels*2, 1, 1, 0, bias=False, groups=self.num_groups),
            nn.GroupNorm(self.num_groups, init_channels*2),
            nn.ReLU(inplace=False)
        )

        # ========== 第二层：分组卷积 + 1×1卷积重组 ==========
        self.conv2a = BasicBlock(init_channels*2, init_channels*2)
        self.conv2b = BasicBlock(init_channels*2, init_channels*2)
        self.ds2 = nn.Sequential(
            nn.Conv3d(init_channels*2, init_channels*4, 3, 2, 1, bias=False, groups=self.num_groups),
            nn.GroupNorm(self.num_groups, init_channels*4),
            nn.ReLU(inplace=False),
            # 补全1×1卷积
            nn.Conv3d(init_channels*4, init_channels*4, 1, 1, 0, bias=False, groups=self.num_groups),
            nn.GroupNorm(self.num_groups, init_channels*4),
            nn.ReLU(inplace=False)
        )
        #self.pool = nn.MaxPool3d(kernel_size=2)

        # ========== 第三层：分组卷积 + 1×1卷积重组 ==========
        self.conv3a = BasicBlock(init_channels*4, init_channels*4)
        self.conv3b = BasicBlock(init_channels*4, init_channels*4)
        self.ds3 = nn.Sequential(
            nn.Conv3d(init_channels*4, init_channels*8, 3, 2, 1, bias=False, groups=self.num_groups),
            nn.GroupNorm(self.num_groups, init_channels*8),
            nn.ReLU(inplace=False),
            # 补全1×1卷积
            nn.Conv3d(init_channels*8, init_channels*8, 1, 1, 0, bias=False, groups=self.num_groups),
            nn.GroupNorm(self.num_groups, init_channels*8),
            nn.ReLU(inplace=False)
        )

        # ========== 第四层：分组卷积 + 1×1卷积重组 ==========
        self.conv4a = BasicBlock(init_channels*8, init_channels*8)
        self.conv4b = BasicBlock(init_channels*8, init_channels*8)
        self.conv4c = BasicBlock(init_channels*8, init_channels*8)
        self.conv4d = BasicBlock(init_channels*8, init_channels*8)

    def forward(self, x):
        # 第一层：Conv1a + Conv1b（含1×1卷积）
        c1 = self.conv1a(x)
        x1 = self.conv1b(c1)
        c1d = self.ds1(x1)  # 下采样+1×1卷积

        # 第二层：Conv2a + Conv2b（含1×1卷积）
        c2 = self.conv2a(c1d)
        x2 = self.conv2b(c2)
        c2d = self.ds2(x2)  # 下采样+1×1卷积
        #c2d_p = self.pool(c2d)

        # 第三层：Conv3a + Conv3b（含1×1卷积）
        c3 = self.conv3a(c2d)
        x3 = self.conv3b(c3)
        c3d = self.ds3(x3)  # 下采样+1×1卷积

        # 第四层：Conv4a-d（含1×1卷积）
        c4 = self.conv4a(c3d)
        c4 = self.conv4b(c4)
        c4 = self.conv4c(c4)
        base = self.conv4d(c4)

        return {'x1': x1, 'x2': x2, 'x3': x3, 'base': base}
    
class UNet3D_g_Decoder(nn.Module):
    def __init__(self, out_channels=4, init_channels=16, dropout_p=0.2):
        super().__init__()
        self.up4conva = nn.Conv3d(init_channels * 8, init_channels * 4, (1, 1, 1))
        self.up4 = nn.Upsample(scale_factor=2)
        self.up4convb = BasicBlock(init_channels * 4, init_channels * 4)
        self.up3conva = nn.Conv3d(init_channels * 4, init_channels * 2, (1, 1, 1))
        self.up3 = nn.Upsample(scale_factor=2)
        self.up3convb = BasicBlock(init_channels * 2, init_channels * 2)
        self.up2conva = nn.Conv3d(init_channels * 2, init_channels, (1, 1, 1))
        self.up2 = nn.Upsample(scale_factor=2)
        self.up2convb = BasicBlock(init_channels, init_channels)
        self.pool = nn.MaxPool3d(kernel_size=2)
        self.up1conv = nn.Conv3d(init_channels, out_channels, (1, 1, 1))
        self.dropout = nn.Dropout(p=dropout_p)
    def forward(self, feats):
        # style/content可根据需要返回
        x1 = feats['x1']
        x2 = feats['x2']
        x3 = feats['x3']
        base = feats['base']
        #style = [c2d_p, c3d, c4d]
        #content = c4d
        u4 = self.up4conva(base)#c4d
        u4 = self.up4(u4)
        u4 = u4 + x3
        u4 = self.up4convb(u4)

        u3 = self.up3conva(u4)
        u3 = self.up3(u3)
        u3 = u3 + x2
        u3 = self.up3convb(u3)

        u2 = self.up2conva(u3)
        u2 = self.up2(u2)
        u2 = u2 + x1
        u2 = self.up2convb(u2)

        uout = self.up1conv(u2)
        return uout
    
class Unet_missing(nn.Module):

    def __init__(self, input_shape, in_channels=1, out_channels=4, init_channels=16, p=0.2, pre_train = False, deep_supervised = False, mdp = 0, mask_modal = [], patch_shape = 128,  mask_ratio = 0.875, augment = False):
        super(Unet_missing, self).__init__()
        self.encoder = UNet3D_g_Encoder(input_shape, in_channels, init_channels)
        self.decoder = UNet3D_g_Decoder(out_channels, init_channels)
        #self.encoder = BCPEncoder(input_shape, in_channels,init_channels)
        #self.decoder = BCPDecoder(out_channels, init_channels)
        # 融合层作为模型的一个成员
        self.feature_fusion = nn.Conv3d(128*4, 128, kernel_size=1, padding=0)
        #self.limage = nn.Parameter(torch.randn((1, 1, 155, 240, 240)))
        self.patch_shape = patch_shape
        self.raw_input = proj(torch.ones((1, 1, patch_shape, patch_shape, patch_shape)))
        self.token_index = [x for x in range(0, self.raw_input.shape[1])]
        self.pre_train = pre_train
        self.mask_ratio = mask_ratio
        self.mdp = mdp
        self.mask_modal = mask_modal
        self.augment = augment
        self.num_groups = 4
        self.base_channels = init_channels * 8
        self.group_channels = self.base_channels // self.num_groups
        #self.score = nn.Conv3d(self.group_channels, 1, kernel_size=1)
        #self.group_project = nn.Conv3d(self.group_channels, self.base_channels, kernel_size=1, bias=False)
        self.weight_eps = 1e-6
        #缩减通道
        self.attn_pre_x1 = nn.Conv3d(init_channels, init_channels//4, kernel_size=1, groups=self.num_groups)
        self.attn_pre_x2 = nn.Conv3d(init_channels*2, (init_channels*2)//4, kernel_size=1, groups=self.num_groups)
        self.attn_pre_x3 = nn.Conv3d(init_channels*4, (init_channels*4)//4, kernel_size=1, groups=self.num_groups)
        self.attn_pre_base = nn.Conv3d(init_channels*8, (init_channels*8)//4, kernel_size=1, groups=self.num_groups)
        #回复通道
        self.attn_post_x1 = nn.Conv3d(init_channels//4, init_channels, kernel_size=1, groups=self.num_groups)
        self.attn_post_x2 = nn.Conv3d((init_channels*2)//4, init_channels*2, kernel_size=1, groups=self.num_groups)
        self.attn_post_x3 = nn.Conv3d((init_channels*4)//4, init_channels*4, kernel_size=1, groups=self.num_groups)
        self.attn_post_base = nn.Conv3d((init_channels*8)//4, init_channels*8, kernel_size=1, groups=self.num_groups)
        #1*1卷积使尺度对齐
        #self.fusion_align = nn.Conv3d(self.base_channels, self.base_channels, kernel_size=1, groups=self.num_groups)
        #自注意力
        self.q_proj = nn.Conv3d((init_channels*8)//4, (init_channels*8)//4, kernel_size=1, bias=False)
        self.k_proj = nn.Conv3d((init_channels*8)//4, (init_channels*8)//4, kernel_size=1, bias=False)
        self.v_proj = nn.Conv3d((init_channels*8)//4, (init_channels*8)//4, kernel_size=1, bias=False)
        #分组融合
        self.level_channels = {
            'x1': init_channels,
            'x2': init_channels * 2,
            'x3': init_channels * 4,
            'base': init_channels * 8,
        }
        self.group_scores = nn.ModuleDict({
            lvl: nn.Conv3d((ch // self.num_groups), 1, kernel_size=1)
            for lvl, ch in self.level_channels.items()
        })
        self.group_projects = nn.ModuleDict({
            lvl: nn.Conv3d((ch // self.num_groups), ch, kernel_size=1, bias=False)
            for lvl, ch in self.level_channels.items()
        })
        self.fusion_aligns = nn.ModuleDict({
            lvl: nn.Conv3d(ch, ch, kernel_size=1, groups=self.num_groups)
            for lvl, ch in self.level_channels.items()
        })

    def _self_attention_core(self, tensor):
        B, C, D, H, W = tensor.shape
        d_k = C  

        Q = self.q_proj(tensor).view(B, C, -1).transpose(1, 2)
        K = self.k_proj(tensor).view(B, C, -1)
        V = self.v_proj(tensor).view(B, C, -1).transpose(1, 2)
        attn_logits = torch.bmm(Q, K) / (d_k ** 0.5)  
        attn = torch.softmax(attn_logits, dim=-1) 
        attended = torch.bmm(attn, V).transpose(1, 2).view(B, C, D, H, W)  # (B, C, D, H, W)
        
        attended = attended + tensor
        
        return attended
    
    def apply_self_attention(self, tensor, level):
        if level == 'x1':
            x_reduced = self.attn_pre_x1(tensor)
            post_conv = self.attn_post_x1
        elif level == 'x2':
            x_reduced = self.attn_pre_x2(tensor)
            post_conv = self.attn_post_x2
        elif level == 'x3':
            x_reduced = self.attn_pre_x3(tensor)
            post_conv = self.attn_post_x3
        elif level == 'base':
            x_reduced = self.attn_pre_base(tensor)
            post_conv = self.attn_post_base
        else:
            raise ValueError(f"Invalid level: {level}")
        
        x_attn_reduced = self._self_attention_core(x_reduced)
        
        x_attn = post_conv(x_attn_reduced)
        
        x_attn = x_attn + tensor
        return x_attn
    def fuse_modal_groups(self, tensor, labels, level=None):
        B, C, D, H, W = tensor.shape
        if level is None:
            level = next(
                (lvl for lvl, ch in self.level_channels.items() if ch == C),
                None
            )
        if level not in self.level_channels:
            raise ValueError(f"Unknown fusion level '{level}' for {C} channels")
        group_channels = C // self.num_groups
        groups = tensor.view(B, self.num_groups, group_channels, D, H, W)
        score_head = self.group_scores[level]
        logits = score_head(groups.reshape(B * self.num_groups, group_channels, D, H, W))
        prob_fg = torch.sigmoid(logits).view(B, self.num_groups, 1, D, H, W)
        prob_bg = 1.0 - prob_fg

        if labels.shape[2:] != (D, H, W):
            labels = F.interpolate(
                labels.float(),
                size=(D, H, W),
                mode='nearest'
            )
        else:
            labels = labels.float()
        label_fg = labels.sum(dim=1, keepdim=True).clamp(0, 1)  
        label_fg = label_fg.unsqueeze(1).expand(-1, self.num_groups, -1, -1, -1, -1)  
        label_bg = 1.0 - label_fg

        pmask_bg = prob_bg * label_bg
        pmask_bg = (1.0 - pmask_bg) * label_bg  # 仅在 label==0 区域内反转概率

        prob_adj = prob_fg * label_fg + pmask_bg
        prob_adj = prob_adj.clamp_min(self.weight_eps)

        pi = prob_adj.mean(dim=(2, 3, 4, 5))
        denom = pi.sum(dim=1, keepdim=True) + self.weight_eps
        wi = (pi / denom).view(B, self.num_groups, 1, 1, 1, 1)

        weights = (prob_adj * wi).expand(-1, -1, group_channels, -1, -1, -1)
        fused = (groups * weights).sum(dim=1)

        projector = self.group_projects[level]
        aligner = self.fusion_aligns[level]
        return aligner(projector(fused))
    def fuse_features(self, *features):
        x = torch.cat(features, dim=1)  # [B, 4C, D, H, W]
        x = self.feature_fusion(x)      # [B, C, D, H, W]
        return x
    def forward(self, x,location = None, fmdp = None, aug_choises = None):

        '''if self.pre_train and location == None: # never into this branch 
            print(f"self.raw_input 形状: {self.raw_input.shape}")
            mask = MaskEmbeeding2(x.shape[0], mask_ratio = self.mask_ratio, raw_input = self.raw_input.to(x.device), mdp = self.mdp, mask = True)
            x = x * mask + self.limage[:, :, :128, :128, :128] * (1-mask)
            
        elif self.pre_train and self.training:
            # print(location, x.shape)
            x_new = []
            for l in range(x.shape[0]):
                print(f"self.raw_input 形状: {self.raw_input.shape}")
                mask = MaskEmbeeding2(1, mask_ratio = self.mask_ratio, raw_input = self.raw_input.to(x.device), mdp = self.mdp, mask = True)
                limage_crop = self.limage[:, :, location[0][0][l]: location[0][1][l], location[1][0][l]: location[1][1][l], location[2][0][l]: location[2][1][l]]
                # 自动裁剪，确保 x[l]、mask、limage_crop 形状一致
                d1, h1, w1 = x[l].shape[-3:]
                d2, h2, w2 = limage_crop.shape[-3:]
                d3, h3, w3 = mask.shape[-3:]
                d = min(d1, d2, d3)
                h = min(h1, h2, h3)
                w = min(w1, w2, w3)
                # 如果有一方比128小，则pad到128
                def pad_to_shape(tensor, target_shape):
                    pd = [(0, max(0, target_shape[0] - tensor.shape[-3])),
                          (0, max(0, target_shape[1] - tensor.shape[-2])),
                          (0, max(0, target_shape[2] - tensor.shape[-1]))]
                    if sum([p[1] for p in pd]) > 0:
                        tensor = F.pad(tensor, (0, pd[2][1], 0, pd[1][1], 0, pd[0][1]))
                    return tensor
                target_d, target_h, target_w = max(d1, d2, d3), max(h1, h2, h3), max(w1, w2, w3)
                if len(x[l].shape) == 4:  # x[l] 形状：[1, 128, 128, 128]（缺通道维）
                    x_l = x[l].unsqueeze(1)  # 补充通道维 → [1, 1, 128, 128, 128]
                else:
                    x_l = x[l]
                x_l_crop = pad_to_shape(x_l[..., :d, :h, :w], (target_d, target_h, target_w))
                limage_crop = pad_to_shape(limage_crop[..., :d, :h, :w], (target_d, target_h, target_w))
                mask_crop = pad_to_shape(mask[..., :d, :h, :w], (target_d, target_h, target_w))
                # debug打印
                if x_l_crop.shape != limage_crop.shape or x_l_crop.shape != mask_crop.shape:
                    print(f"[Unet_missing.forward] x_l_crop: {x_l_crop.shape}, limage_crop: {limage_crop.shape}, mask_crop: {mask_crop.shape}")
                x_new.append(x_l_crop * mask_crop + limage_crop * (1-mask_crop))
            x = torch.cat(x_new)
                
        elif self.mdp != 0 and self.training:

            if fmdp == None:              # in finetune, the x inputed is already do the data augmentation and masking. so no need mask again
                mask = torch.ones_like(x)
                pass

            else:
                if fmdp == 0:
                    cmask_modal = [-1]
                else:
                    cmask_modal = []
                    cmdp = fmdp.cpu()[0]
                    for l in range(cmdp):
                        
                        cindex = np.random.randint(0,4)
                        while cindex in cmask_modal:
                            cindex = np.random.randint(0,4)
                        cmask_modal.append(cindex)
                mask = MaskEmbeeding2(x.shape[0], raw_input = self.raw_input.to(x.device), mdp = self.mdp, mask = False, mask_modal = cmask_modal)
                x = x * mask + self.limage[:,:,location[0][0]: location[0][1],location[1][0]: location[1][1],location[2][0]: location[2][1]] * (1-mask) # detach here
        else:
            mask = torch.ones_like(x)
            
        if len(self.mask_modal) != 0 and not self.training:  # in inference
            mask = MaskEmbeeding2(x.shape[0], mask_ratio = self.mask_ratio, raw_input = self.raw_input.to(x.device), mdp = self.mdp, mask = False, mask_modal = self.mask_modal, patch_shape = self.patch_shape)
            x = x * mask + self.limage[:,:,location[0][0]: location[0][1],location[1][0]: location[1][1],location[2][0]: location[2][1]].detach() * (1-mask)
                    
        uout, style, content = self.decoder(self.encoder(x))
        if self.training:
            return uout, mask.sum((2,3,4)), style, content
        else:
            return uout
        '''
        feats = self.encoder(x)
        uout = self.decoder(feats)
        return uout


class Unet_module(nn.Module):

    def __init__(self, input_shape, in_channels=4, out_channels=3, init_channels=32, p=0.2):
        super(Unet_module, self).__init__()
        self.unet = UNet3D(input_shape, in_channels, out_channels, init_channels, p)
 
    def forward(self, x):
        uout, style, content = self.unet(x)
        return uout, style, content
