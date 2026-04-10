import argparse
import os
import pathlib
import time
import csv

from medpy.metric import binary # for hd

import numpy as np
import torch
import torch.nn.parallel
import torch.optim
import torch.utils.data
import torch.nn as nn
import yaml
from monai.data import decollate_batch
from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter

from dataset.brats import get_datasets_train_rf_withvalid,get_datasets_train_rf_withtest
from dataset.brats import get_datasets_brats20_rf
from loss import EDiceLoss
from loss.dice import EDiceLoss_Val
from utils import AverageMeter, ProgressMeter, save_checkpoint, reload_ckpt_bis, \
    count_parameters, save_metrics, save_args_1, inference, post_trans, dice_metric, \
    dice_metric_batch, reload_ckpt
from model.Unet import Unet_missing

from torch.cuda.amp import autocast as autocast

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
torch.cuda.set_device(0)

parser = argparse.ArgumentParser(description='VTUNET BRATS 2021 Training')
# DO not use data_aug argument this argument!!
parser.add_argument('--modal_list', nargs='+', help='<Required> Set flag')

parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--mdp', default=0, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N', help='manual epoch number (useful on restarts)')
parser.add_argument('--epochs', default=300, type=int, metavar='N', help='number of total epochs to run')
parser.add_argument('-b', '--batch-size', default=4, type=int, metavar='N', help='mini-batch size (default: 1)')
parser.add_argument('--lr', '--learning-rate', default=3e-4, type=float, metavar='LR', help='initial learning rate',
                    dest='lr')
parser.add_argument('--wd', '--weight-decay', default=0, type=float,
                    metavar='W', help='weight decay (default: 0)',
                    dest='weight_decay')
parser.add_argument('--devices', default='0', type=str, help='Set the CUDA_VISIBLE_DEVICES env var from this string')
parser.add_argument('--checkpoint', default='/data5/lh/brats/runs/sd_new6/model_1model_best_449.pth.tar', type=str, help='Set the CUDA_VISIBLE_DEVICES env var from this string')


parser.add_argument('--exp_name', default='baseline3_real', type=str, help='exp name')

parser.add_argument('--val', default=20, type=int, help="how often to perform validation step")
parser.add_argument('--fold', default=0, type=int, help="Split number (0 to 4)")
parser.add_argument('--num_classes', type=int,
                    default=3, help='output channel of network')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--cfg', type=str, default="configs/vt_unet_costum.yaml", metavar="FILE",
                    help='path to config file', )
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')


parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                         'full: cache all data, '
                         'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', default=True, type=bool, help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--mae_imp', default=True, type=bool, help='resume from checkpoint')

parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')

device = torch.device("cuda:0")

def cos_loss(cosine, F1, F_list):
    """
    F1: [B, C, ...] teacher最底层特征
    F_list: list of [B, C, ...] student最底层特征 (F2, F3, F4)
    cosine: nn.CosineSimilarity(dim=1, eps=1e-6) 实例
    随机选取一个batch样本，对F1与F2/F3/F4整体特征做余弦相似度损失（矩阵整体，不是像素级）
    所有特征归一化
    返回：loss, index
    """
    # index = random.randint(0, F1.shape[0] - 1)
    # f1 = F1[index]      # [C, D, H, W]
    # f2 = F_list[0][index]
    # f3 = F_list[1][index]
    # f4 = F_list[2][index]
    f1_flat = F1
    f2_flat = F_list[0]
    f3_flat = F_list[1]
    f4_flat = F_list[2]
    # # 展开为 [C, N]
    # f1_flat = f1.view(f1.shape[0], -1)
    # f2_flat = f2.view(f2.shape[0], -1)
    # f3_flat = f3.view(f3.shape[0], -1)
    # f4_flat = f4.view(f4.shape[0], -1)
    # 归一化
    # f1_flat = F.normalize(f1_flat, dim=1)
    # f2_flat = F.normalize(f2_flat, dim=1)
    # f3_flat = F.normalize(f3_flat, dim=1)
    # f4_flat = F.normalize(f4_flat, dim=1)
    # 直接对整个特征矩阵做cosine
    loss = -(cosine(f2_flat, f1_flat.detach()).mean() + cosine(f3_flat, f1_flat.detach()).mean() + cosine(f4_flat, f1_flat.detach()).mean()) / 3
    return loss
def Mix_style(F1, F2):
    B, C, D, H, W = F1.shape
    F1_mean = torch.mean(F1, dim=(0, 2, 3, 4), keepdim=True)
    F1_var = torch.var(F1, dim=(0, 2, 3, 4), keepdim=True)
    F2_mean = torch.mean(F2, dim=(0, 2, 3, 4), keepdim=True)
    F2_var = torch.var(F2, dim=(0, 2, 3, 4), keepdim=True)
    F1_normed = (F1 - F1_mean) / torch.sqrt(F1_var + 1e-5)
    F2_normed = (F2 - F2_mean) / torch.sqrt(F2_var + 1e-5)

    concat_feat = torch.cat([F1, F2], dim=1)
    concat_feat_4d = concat_feat.view(B, 2*C, D*H, W)
    # 保证卷积权重和输入在同一设备
    conv = nn.Conv2d(2*C, 2*C, kernel_size=1).to(concat_feat_4d.device)
    beta_gamma_4d = conv(concat_feat_4d)
    beta_gamma = beta_gamma_4d.view(B, 2*C, D, H, W)
    # β和γ初始化为零
    beta = torch.zeros_like(F1_mean)
    gamma = torch.zeros_like(F1_var)
    gamma, beta = torch.split(beta_gamma, C, dim=1)
    beta = beta + F1_mean
    gamma = gamma + F1_var

    mixed_F2 = F2_normed * gamma + beta

    return mixed_F2
def main(args):
    # setup
    ngpus = torch.cuda.device_count()
    print(f"Working with {ngpus} GPUs")
    print(args.checkpoint)
    args.checkpoint = args.checkpoint[:-1]
    args.save_folder_1 = pathlib.Path(f"/home/cvteam2/A-KING/m3ae-main1.2/runs/{args.exp_name}/model_1")
    args.save_folder_1.mkdir(parents=True, exist_ok=True)
    args.seg_folder_1 = args.save_folder_1 / "segs"
    args.seg_folder_1.mkdir(parents=True, exist_ok=True)
    args.save_folder_1 = args.save_folder_1.resolve()
    save_args_1(args)
    
    t_writer_1 = SummaryWriter(str(args.save_folder_1))
    args.checkpoint_folder = pathlib.Path(f"/home/cvteam2/A-KING/m3ae-main1.2/runs/{args.exp_name}/model_1")

    print(args)
    
    if args.modal_list:
        args.modal_list = [int(l) for l in args.modal_list]
    else:
        args.modal_list = []
    
    # Create model
    
    model_1 = Unet_missing(input_shape = [128,128,128], in_channels=4, out_channels=3, mdp=3, init_channels = 16,  pre_train = False, mask_modal = args.modal_list, patch_shape = 128)

    
    '''temp_model = model_1
    temp_model.eval()
    args.mae_imp= False
    if args.mae_imp:
        args.ccs = "/home/cvteam2/A-KING/m3ae-main1.1/runs/m3ae_pretrain1.1-128/model_1model_best_599.pth.tar"
        reload_ckpt_bis(args.ccs, model_1, temp_model)'''
                      
    #model_1.load_from(config)
    
    
    #model_1 = nn.DataParallel(model_1)
    if args.resume:
        #args.checkpoint = "/data5/lh/brats/runs/sd_new6/model_1model_best_449.pth.tar"
        #reload_ckpt(f'{args.checkpoint}', model_1, device)
        ck = torch.load(args.checkpoint, map_location=torch.device('cpu'))
        model_1.load_state_dict(ck["state_dict"], strict=False)


    
    print(f"total number of trainable parameters {count_parameters(model_1)}")

    model_1 = model_1.cuda()
    model_file = args.save_folder_1 / "model.txt"
    with model_file.open("w") as f:
        print(model_1, file=f)

    criterion = EDiceLoss().cuda()
    criterian_val = EDiceLoss_Val().cuda()
    metric = criterian_val.metric
    print(metric)
    params = model_1.parameters()
    
    limage = []
    ori_para = []
    
    for pname, p in model_1.named_parameters():
        if pname.endswith("limage"):
            limage.append(p)
        else:
            ori_para.append(p)

    optimizer = torch.optim.Adam(ori_para, lr=args.lr, weight_decay=args.weight_decay)
    
    if args.val != 0:
        full_train_dataset, l_val_dataset, _, _ = get_datasets_brats20_rf(args.seed, fold_number=args.fold)
    #else:
    #    full_train_dataset, l_val_dataset, _, _ = get_datasets_train_rf_withtest(args.seed, fold_number=args.fold)
    train_loader = torch.utils.data.DataLoader(full_train_dataset, batch_size=args.batch_size, shuffle=True,
                                               num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(l_val_dataset, batch_size=1, shuffle=False,
                                             pin_memory=True, num_workers=args.workers)
    #bench_loader = torch.utils.data.DataLoader(bench_dataset, batch_size=1, num_workers=args.workers)

    print("Train dataset number of batch:", len(train_loader))
    print("Val dataset number of batch:", len(val_loader))
    #print("Bench Test dataset number of batch:", len(bench_loader))

    # Actual Train loop
    patients_perf = []
        
    

        
    # do_epoch for one epoch
    ts = time.perf_counter()

    # Setup
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses_ = AverageMeter('Loss', ':.4e')
    epoch = 0
    model_1.train()
    
    mode = "train" if model_1.training else "val"
    batch_per_epoch = len(train_loader)
    progress = ProgressMeter(
        batch_per_epoch,
        [batch_time, data_time, losses_],
        prefix=f"{mode} Epoch: [{epoch}]")

    end = time.perf_counter()
    metrics = []

    
    validation_loss_1, validation_dice = step(val_loader, model_1,criterian_val, metric, epoch, t_writer_1,
                                                  save_folder=args.save_folder_1,
                                                  patients_perf=patients_perf, args=args)

    t_writer_1.add_scalar(f"SummaryLoss", validation_loss_1, epoch)
    t_writer_1.add_scalar(f"SummaryDice", validation_dice, epoch)

    print(validation_dice)
    
    ts = time.perf_counter()
            


def step(data_loader, model, criterion: EDiceLoss_Val, metric, epoch, writer, save_folder=None, patients_perf=None, args = None):
    # Setup
    batch_time = AverageMeter('Time', ':6.3f')
    data_time = AverageMeter('Data', ':6.3f')
    losses = AverageMeter('Loss', ':.4e')

    mode = "val"
    batch_per_epoch = len(data_loader)
    progress = ProgressMeter(
        batch_per_epoch,
        [batch_time, data_time, losses],
        prefix=f"{mode} Epoch: [{epoch}]")

    end = time.perf_counter()
    metrics = []
    
    hd_metric = []
    hd95_metric = []
    odice_metric = []

    for i, val_data in enumerate(data_loader):

        # measure data loading time
        data_time.update(time.perf_counter() - end)

        patient_id = val_data["patient_id"]
        
        
        
        model.eval()
        with torch.no_grad():
            val_inputs, val_labels = (
                val_data["image"].cuda().float(),
                val_data["label"].cuda().float(),
            )
        batch_size, num_modal, D, H, W = val_inputs.shape
        '''with torch.no_grad():
            if not args.mae_imp or len(args.modal_list) == 0:
                val_inputs, val_labels = (
                    val_data["image"].cuda(),
                    val_data["label"].cuda(),
                )
                
                
                val_outputs = inference(val_inputs, model)
                
            else:
                val_inputs, val_labels = (
                    val_data["image"].cuda(),
                    val_data["label"].cuda(),
                )
                syn_result = inference(val_inputs, model_temp)
                syn_result = syn_result.cuda()
                val_outputs = inference(syn_result, model)'''
        feats = model.encoder(val_inputs)
        #feats['x1'] = model.apply_self_attention(feats['x1'])
        #feats['x2'] = model.apply_self_attention(feats['x2'])
        #feats['x3'] = model.apply_self_attention(feats['x3'])
        base_feat = feats['base']
        base_attn = model.apply_self_attention(base_feat, level='base')
        #feats['x1']=model.fuse_modal_groups(feats['x1'], val_labels)
        #feats['x2']=model.fuse_modal_groups(feats['x2'], val_labels)
        #feats['x3']=model.fuse_modal_groups(feats['x3'], val_labels)
        base_fused = model.fuse_modal_groups(base_feat, val_labels)
        feats['base'] = base_attn + base_fused
                
        feats_for_decoder = {
            'x1': feats['x1'],
            'x2': feats['x2'],
            'x3': feats['x3'],
            'base': feats['base'],
            }
        segs_S1 = model.decoder(feats_for_decoder)
        val_outputs_1 = [post_trans(i) for i in decollate_batch(segs_S1)]
            
        segs = segs_S1
        targets = val_labels
        loss_ = criterion(segs, targets)
        dice_metric(y_pred=val_outputs_1, y=val_labels)

        if patients_perf is not None:
            patients_perf.append(
                dict(id=patient_id[0], epoch=epoch, split=mode, loss=loss_.item())
            )

        writer.add_scalar(f"Loss/{mode}{''}",
                          loss_.item(),
                          global_step=batch_per_epoch * epoch + i)


        metric_ = metric(segs, targets)
        metrics.extend(metric_)
                
        hd = []
        hd95 = []
        dice = []
        for l in range(segs.shape[1]):
            if targets[0,l].detach().cpu().numpy().sum() == 0:
                hd.append(1)
                hd95.append(0)
                dice.append(metric_[0][l].detach().cpu().numpy())
                print((segs[0,l].detach().cpu().numpy() > 0.5).sum())
                
                continue
            if (segs[0,l].detach().cpu().numpy() > 0.5).sum() == 0:
                hd.append(0)
                hd95.append(0)
                dice.append(metric_[0][l].detach().cpu().numpy())
                continue

            hd.append(binary.hd(segs[0,l].detach().cpu().numpy() > 0.5, targets[0,l].cpu().numpy() > 0.5, voxelspacing=None))
            #hd95
            hd95.append(binary.hd95(segs[0,l].detach().cpu().numpy() > 0.5, targets[0,l].cpu().numpy() > 0.5, voxelspacing=None))
            
            dice.append(metric_[0][l].detach().cpu().numpy())
        hd_metric.append(hd)
        hd95_metric.append(hd95)
        odice_metric.append(dice)
        
        # measure elapsed time
        batch_time.update(time.perf_counter() - end)
        end = time.perf_counter()
        # Display progress
        progress.display(i)

    save_metrics(epoch, metrics, writer, epoch, False, save_folder)
    writer.add_scalar(f"SummaryLoss/val", losses.avg, epoch)

    dice_values = dice_metric.aggregate().item()
    dice_metric.reset()
    dice_metric_batch.reset()
    
    metricss = list(zip(*metrics))
    metrics = [np.nanmean(torch.tensor(dice, device="cpu").numpy()) for dice in metricss]
    stds = [np.nanstd(torch.tensor(dice, device="cpu").numpy()) for dice in metricss]
    # print(stds)
    labels = ("ET", "TC", "WT")
    #metrics = {key: value for key, value in zip(labels, metrics)}
    
    hd_metric = [np.nanmean(l) for l in zip(*hd_metric)]
    hd95_metric = [np.nanmean(l) for l in zip(*hd95_metric)]
    dice_std = [np.nanstd(l) for l in zip(*odice_metric)]
    dice_mean = [np.nanmean(l) for l in zip(*odice_metric)]
    
    # print([l for l in zip(*odice_metric)])
    print("hd: ", hd_metric)
    print("hd_95: ", hd95_metric)
    print("dice_std:", dice_std)
    
    file = open("smu2.csv", "a+")
    csv_writer = csv.writer(file)
    csv_writer.writerow([*hd_metric, *hd95_metric, *dice_std, *dice_mean])
    file.close()
    
    return losses.avg, np.nanmean(metrics)#, metrics


if __name__ == '__main__':
    arguments = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
    main(arguments)
