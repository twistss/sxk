# file: /home/cvteam2/A-KING/BCP-main1.0/code/networks/net_factory.py
from networks.unet import UNet, UNet_2d
from networks.Unet3D import UNet as UNet3D, BCP_net, BCPEncoder, BCPDecoder
from networks.VNet import VNet
import torch.nn as nn

def net_factory(net_type="unet", in_chns=1, class_num=4, mode = "train", tsne=0):
    if net_type == "unet" and mode == "train":
        net = UNet(in_chns=in_chns, class_num=class_num).cuda()
    if net_type == "unet3d" and mode == "train":
        net = UNet3D(in_dim=in_chns, out_dim=class_num).cuda()
    if net_type == "VNet" and mode == "train" and tsne==0:
        net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=True).cuda()
    if net_type == "VNet" and mode == "test" and tsne==0:
        net = VNet(n_channels=in_chns, n_classes=class_num, normalization='batchnorm', has_dropout=False).cuda()
    return net

def encoder_factory(net_type="unet", in_chns=1):
    if net_type == "unet3d":
        return BCPEncoder(in_chns=in_chns, net_type=net_type)
    # 可扩展其它类型
    raise NotImplementedError

def decoder_factory(net_type="unet", class_num=4):
    if net_type == "unet3d":
        return BCPDecoder(class_num=class_num, net_type=net_type)
    # 可扩展其它类型
    raise NotImplementedError

def BCP_net(in_chns=1, class_num=3, ema=False, net_type="unet"):
    if net_type == "unet3d":
        net = UNet3D(in_dim=in_chns, out_dim=class_num).cuda()
    else:
        net = UNet(in_chns=in_chns, class_num=class_num).cuda()
    if ema:
        for param in net.parameters():
            param.detach_()
    return net
