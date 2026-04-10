import argparse
import os
import pathlib
import time
from itertools import combinations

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
from torch.nn import functional as F
import csv

from dataset.brats import get_datasets_brats20_rf
from loss import EDiceLoss
from loss.dice import EDiceLoss_Val
from utils import AverageMeter, ProgressMeter, save_checkpoint, reload_ckpt_bis, \
    count_parameters, save_metrics, save_args_1, inference, post_trans, dice_metric, \
    dice_metric_batch
from model.Unet import Unet_missing

from torch.cuda.amp import autocast as autocast

from dataset.transforms import *
from model.mask_utils import MaskEmbeeding1

from utils1_0.util import MulticlassDiceLoss



torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
torch.cuda.set_device(0)

parser = argparse.ArgumentParser(description='VTUNET BRATS 2021 Training')
# DO not use data_aug argument this argument!!
parser.add_argument('-j', '--workers', default=8, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--mdp', default=0, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N', help='manual epoch number (useful on restarts)')

parser.add_argument('--patch_shape', default=128, type=int, metavar='N', help='manual epoch number (useful on restarts)')
parser.add_argument('--epochs', default=300, type=int, metavar='N', help='number of total epochs to run')
parser.add_argument('-b', '--batch-size', default=4, type=int, metavar='N', help='mini-batch size (default: 1)')
parser.add_argument('--lr', '--learning-rate', default=3e-4, type=float, metavar='LR', help='initial learning rate',
                    dest='lr')
                    
parser.add_argument('--part', '--data_part', default=1, type=float, help='low shot, data proportion')
parser.add_argument('--all_data', default=False, type=bool, help='if train, when part != 1, do semi-supervise when finetune')
parser.add_argument('--semi_proportion', default=1, type=float, help='the proportion of the data used without label')
parser.add_argument('--use_weight', action='store_true', help='use zipped dataset instead of folder dataset')

parser.add_argument('--wd', '--weight-decay', default=0.00001, type=float,
                    metavar='W', help='weight decay (default: 0)',
                    dest='weight_decay')
parser.add_argument('--model_type', type=str, default='cnnnet', choices=['vtnet', 'cnnnet'])
parser.add_argument('--feature_level', default=2, type=int, metavar='N', help='mini-batch size (default: 1)')

parser.add_argument('--devices', default='0', type=str, help='Set the CUDA_VISIBLE_DEVICES env var from this string')
parser.add_argument('--exp_name', default='m3ae-80-train1.1-1', type=str, help='exp name')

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
parser.add_argument('--deep_supervised', default=False, type=bool, help='resume from checkpoint')

parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')
parser.add_argument('--weight_kl', default=1, type=float, help="train sub")
parser.add_argument('--missing_combo_mode', type=str, default='none',
                    choices=['none', 'all', 'single', 'sequential'],
                    help='Strategy for applying missing-modality augmentation during training.')
parser.add_argument('--missing_combo_list', type=str, default='',
                    help='Semicolon separated custom combinations, e.g. "0" or "0,2;1,3".')
parser.add_argument('--missing_skip_original', action='store_true',
                    help='Drop the untouched input when synthesizing missing-modality variants.')
parser.add_argument('--missing_apply_on_val', action='store_true',
                    help='Apply the missing-modality augmentation pipeline during validation.')

def _parse_missing_combo_list(combo_arg: str):
    combos = []
    if not combo_arg:
        return combos
    for chunk in combo_arg.split(';'):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            combo = tuple(sorted(int(idx.strip()) for idx in chunk.split(',') if idx.strip()))
        except ValueError as exc:
            raise ValueError(f"Invalid missing modality combo specification: {chunk}") from exc
        if combo:
            combos.append(combo)
    return combos

def _validate_custom_combos(custom_combos, num_modalities):
    if not custom_combos:
        return []
    validated = []
    for combo in custom_combos:
        if any(idx < 0 or idx >= num_modalities for idx in combo):
            raise ValueError(
                f"Custom missing combo {combo} is incompatible with {num_modalities} input modalities."
            )
        validated.append(combo)
    return validated

def _enumerate_missing_modalities(num_modalities: int):
    combos = []
    for miss in range(1, num_modalities):
        combos.extend(combinations(range(num_modalities), miss))
    return combos

def _synthesize_concat_variant(inputs: torch.Tensor, missing_indices):
    num_modalities = inputs.shape[1]
    available = [idx for idx in range(num_modalities) if idx not in missing_indices]
    if not available:
        return None
    composite = torch.cat([inputs[:, idx:idx + 1, ...] for idx in available], dim=1)
    composite = composite.mean(dim=1, keepdim=True)
    variant = inputs.clone()
    for miss_idx in missing_indices:
        variant[:, miss_idx:miss_idx + 1, ...] = composite
    return variant

def _build_modal_variants(inputs: torch.Tensor, missing_combos, include_original=True):
    augmented = []
    if include_original:
        augmented.append(inputs)
    for combo in missing_combos:
        variant = _synthesize_concat_variant(inputs, combo)
        if variant is not None:
            augmented.append(variant)
    return augmented

def _stack_augmented_batches(augmented, labels):
    if not augmented:
        return None, None
    if len(augmented) == 1:
        return augmented[0], labels
    stacked = torch.cat(augmented, dim=0)
    labels_repeated = labels.repeat(len(augmented), 1, 1, 1, 1)
    return stacked, labels_repeated

def _prepare_modal_inputs(inputs, labels, combos, include_original=True):
    if not combos:
        return inputs, labels
    augmented = _build_modal_variants(inputs, combos, include_original=include_original)
    inputs_forward, labels_forward = _stack_augmented_batches(augmented, labels)
    if inputs_forward is None:
        return inputs, labels
    return inputs_forward, labels_forward

def _select_missing_combos(mode, all_combos, custom_combos, cursor):
    if mode == 'none':
        return [], cursor
    if mode == 'all':
        return all_combos, cursor
    pool = custom_combos if custom_combos else all_combos
    if not pool:
        return [], cursor
    if mode == 'single':
        return [pool[0]], cursor
    if mode == 'sequential':
        combo = pool[cursor % len(pool)]
        cursor = (cursor + 1) % len(pool)
        return [combo], cursor
    return [], cursor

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
def update_model_ema(student_model, teacher_model, alpha):
    for student_param, teacher_param in zip(student_model.parameters(), teacher_model.parameters()):
        teacher_param.data.mul_(alpha).add_(student_param.data, alpha=1 - alpha)

class LR_Scheduler(object):
    def __init__(self, base_lr, num_epochs, mode='poly'):
        self.mode = mode
        self.lr = base_lr
        self.num_epochs = num_epochs

    def __call__(self, optimizer, epoch):
        if self.mode == 'poly':
            now_lr = round(self.lr * np.power(1 - np.float32(epoch)/np.float32(self.num_epochs), 0.9), 8) 
        self._adjust_learning_rate(optimizer, now_lr)
        return now_lr

    def _adjust_learning_rate(self, optimizer, lr):
        optimizer.param_groups[0]['lr'] = lr

def KL_loss(pred1, pred2):
    
    
    sigmoid1 = torch.sigmoid(pred1)
    sigmoid2 = torch.sigmoid(pred2)
    
    kl_loss = F.kl_div(torch.log(sigmoid1), sigmoid2.detach(), reduction='none')
    
    entropy1 = -1 * sigmoid1.detach() * torch.log(sigmoid1.detach())
    entropy2 = -1 * sigmoid2.detach() * torch.log(sigmoid2.detach())
    
    
    weight = entropy1 - entropy2
    weight[weight < 0] = 0

    
    kl_loss = kl_loss * weight
    
    return kl_loss
  
def mse_loss(fine_pred, missing_pred):  
    loss1 = F.mse_loss(fine_pred[:, 0], missing_pred[:, 0], reduction='mean') 
    loss2 = F.mse_loss(fine_pred[:, 1], missing_pred[:, 1], reduction='mean') 
    loss3 = F.mse_loss(fine_pred[:, 2], missing_pred[:, 2], reduction='mean') 
    
    return loss1 + loss2 + loss3
    
def main(args):

    args.train_transforms = 'Compose([RandomRotion(10), RandomIntensityChange((0.1,0.1)), RandomFlip(0),])'
    args.train_transforms = 'Compose([RandomIntensityChange((0.1,0.1)), RandomFlip(0),])'
    args.train_transforms = eval(args.train_transforms)
    
    
    # setup
    ngpus = torch.cuda.device_count()
    print(f"Working with {ngpus} GPUs")

    args.save_folder_1 = pathlib.Path(f"./runs/{args.exp_name}/model_1")
    args.save_folder_1.mkdir(parents=True, exist_ok=True)
    args.seg_folder_1 = args.save_folder_1 / "segs"
    args.seg_folder_1.mkdir(parents=True, exist_ok=True)
    args.save_folder_1 = args.save_folder_1.resolve()
    save_args_1(args)
    
    t_writer_1 = SummaryWriter(str(args.save_folder_1))
    args.checkpoint_folder = pathlib.Path(f"/apdcephfs/share_1290796/lh/brats/runs/{args.exp_name}/model_1")

    #print(args)
    print(args)
    try:
        custom_missing_spec = _parse_missing_combo_list(args.missing_combo_list)
    except ValueError as exc:
        raise SystemExit(exc)
    model_1 = Unet_missing(input_shape = [128,128,128], in_channels=4, out_channels=3 )
    args.checkpoint = "/home/cvteam2/C/m3ae-main1.3/runs/m3ae_pretrain1.3-1/model_1model_best_399.pth.tar"
    
    
    ck = torch.load(args.checkpoint, map_location=torch.device('cpu'))
    print(ck['state_dict'].keys())
    #del ck['state_dict']['module.unet.up1conv.weight']
    #del ck['state_dict']['module.unet.up1conv.bias']

    
    #model_1 = nn.DataParallel(model_1)
    
    model_1.load_state_dict(ck['state_dict'], strict=False)
    #model_1 = model_1.module
    model_1 = model_1.cuda().float()
    #model_1.module.limage = model_1.module.limage.cpu()
    model_1.raw_input = model_1.raw_input.cpu()
    
    #print(f"total number of trainable parameters {count_parameters(model_1)}")


    model_file = args.save_folder_1 / "model.txt"
    with model_file.open("w") as f:
        print(model_1, file=f)

    mdice = MulticlassDiceLoss()  # 实例化多类Dice损失
    ce_loss = nn.CrossEntropyLoss()
    criterion = EDiceLoss().cuda()
    criterian_val = EDiceLoss_Val().cuda()
    CE_L = torch.nn.BCELoss(reduction = "none").cuda()
    metric = criterian_val.metric
    print(metric)
    params = model_1.parameters()
    
    limage = []
    ori_para = []
    
    for pname, p in model_1.named_parameters():
        if pname.endswith("limage"):
            limage.append(p)
            #ori_para.append(p)
        else:
            ori_para.append(p)

    optimizer = torch.optim.Adam(ori_para, lr=args.lr, weight_decay=args.weight_decay)
    
    if args.val != 0:
        full_train_dataset, l_val_dataset,_,_labeled_name_list = get_datasets_brats20_rf(args.seed, fold_number=args.fold, part = args.part, all_data = args.all_data, patch_shape = args.patch_shape)
        print(_labeled_name_list)
    #else:
    #    full_train_dataset, l_val_dataset, _labeled_name_list = get_datasets_train(args.seed, fold_number=args.fold, part = args.part)
    train_loader = torch.utils.data.DataLoader(full_train_dataset, batch_size=args.batch_size, shuffle=True,
                                               num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(l_val_dataset, batch_size=1, shuffle=False,
                                             pin_memory=True, num_workers=args.workers)
    #bench_loader = torch.utils.data.DataLoader(bench_dataset, batch_size=1, num_workers=args.workers)

    print("Train dataset number of batch:", len(train_loader))
    print("Val dataset number of batch:", len(val_loader))
    #print("Bench Test dataset number of batch:", len(bench_loader))

    # Actual Train loop
    best_1 = 0.0
    patients_perf = []

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    
    best_loss = 10000000
    
    print("start training now!")
        
    #limage = model_1.limage.detach().cpu().numpy()
    raw_input = model_1.raw_input.cpu().numpy()
    start_epoch = 0


    #mean_results = torch.ones(15, 3)
    mean_results = torch.ones(15, 3)
    cached_missing_combos = []
    cached_combo_channels = None
    custom_combo_channels = None
    active_custom_combos = []
    combo_cursor = 0
    if args.eval:
        validation_loss_1, validation_dice = step(
            val_loader, model_1, args, criterian_val, metric, 0, t_writer_1,
            save_folder=args.save_folder_1, patients_perf=[], patch_shape=args.patch_shape
        )
        return
    
    for epoch in range(args.epochs):
        if epoch < start_epoch:
            if scheduler is not None:
                scheduler.step()
            continue
        try:
        
            # step_lr = lr_schedule(optimizer, epoch)
            # do_epoch for one epoch
            ts = time.perf_counter()

            # Setup
            batch_time = AverageMeter('Time', ':6.3f')
            data_time = AverageMeter('Data', ':6.3f')
            losses_ = AverageMeter('Loss', ':.4e')
            #kl_loss = AverageMeter('Loss', ':.4e')
            losses_ce = AverageMeter('CELoss', ':.4e')      # 跟踪 loss_ce（交叉熵）
            losses_cosine = AverageMeter('CosineLoss', ':.4e')  # 跟踪 cosine_loss（余弦对比）
            model_1.train()
            
            mode = "train" if model_1.training else "val"
            batch_per_epoch = len(train_loader)
            progress = ProgressMeter(
                batch_per_epoch,
                [batch_time, data_time, losses_],
                prefix=f"{mode} Epoch: [{epoch}]")

            end = time.perf_counter()
            metrics = []

            

            for i, batch in enumerate(zip(train_loader)):
            
                # measure data loading time
                data_time.update(time.perf_counter() - end)
                print("="*40 + f" Batch {i} " + "="*40)
                modal_names = batch[0]["modalities"] if "modalities" in batch[0] else [str(j) for j in range(batch[0]["image"].shape[1])]
                print("patient_image keys:", modal_names)
                print("inputs_S1 shape:", batch[0]["image"].shape)
                if not batch[0]["patient_id"][0] in _labeled_name_list and (np.random.random() > args.semi_proportion): # or epoch < 50):
                    continue
                    
                inputs_S1, labels_S1 = batch[0]["image"].numpy(), batch[0]["label"].numpy()
                patch_locations = batch[0]["crop_indexes"]
                batch_size, num_modal, D, H, W = inputs_S1.shape
                modal_batches = []
                inputs_S1, labels_S1 = args.train_transforms([inputs_S1.transpose(0,2,3,4,1), labels_S1.transpose(0,2,3,4,1)])
                inputs_S1, labels_S1 = [torch.from_numpy(np.ascontiguousarray(x.transpose(0,4,1,2,3))).float() for x in [inputs_S1, labels_S1]]
            
                #inputs_S1, labels_S1 = Variable(inputs_S1), Variable(labels_S1)
                #inputs_S1, labels_S1 = inputs_S1.cuda(), labels_S1.cuda()
                inputs_S1, labels_S1 = Variable(inputs_S1), Variable(labels_S1)
                inputs_S1, labels_S1 = inputs_S1.cuda(), labels_S1.cuda()
                combos_to_use = []
                include_original = not args.missing_skip_original
                if args.missing_combo_mode != 'none':
                    if cached_combo_channels != inputs_S1.shape[1]:
                        cached_missing_combos = _enumerate_missing_modalities(inputs_S1.shape[1])
                        cached_combo_channels = inputs_S1.shape[1]
                    if custom_combo_channels != inputs_S1.shape[1]:
                        active_custom_combos = _validate_custom_combos(custom_missing_spec, inputs_S1.shape[1])
                        custom_combo_channels = inputs_S1.shape[1]
                    combos_to_use, combo_cursor = _select_missing_combos(
                        args.missing_combo_mode, cached_missing_combos, active_custom_combos, combo_cursor
                    )
                inputs_forward, labels_forward = _prepare_modal_inputs(
                    inputs_S1, labels_S1, combos_to_use, include_original=include_original
                )

                optimizer.zero_grad()
                #feats = model_1.encoder(inputs_S1)
                feats = model_1.encoder(inputs_forward)
                #feats['x1'] = model_1.apply_self_attention(feats['x1'], level='x1')
                #feats['x2'] = model_1.apply_self_attention(feats['x2'], level='x2')
                #feats['x3'] = model_1.apply_self_attention(feats['x3'], level='x3')
                base_feat = feats['base']

                base_attn = model_1.apply_self_attention(base_feat, level='base')
                
                #feats['x1']=model_1.fuse_modal_groups(feats['x1'], labels_S1)
                #feats['x2']=model_1.fuse_modal_groups(feats['x2'], labels_S1)
                #feats['x3']=model_1.fuse_modal_groups(feats['x3'], labels_S1)
                base_fused = model_1.fuse_modal_groups(base_feat, labels_forward)
                feats['base'] = base_attn + base_fused
                #feats['base'] = base_feat
                
                feats_for_decoder = {
                    'x1': feats['x1'],
                    'x2': feats['x2'],
                    'x3': feats['x3'],
                    'base': feats['base'],
                }
                segs_S1 = model_1.decoder(feats_for_decoder)
                print("segs_S1:",segs_S1.shape)


            
                '''inputs_S1 = inputs_S1.repeat(args.batch_size, axis = 0) # double in batch channel
                
                mask_codes = []

                for ci in range(args.batch_size):
                    #mask = MaskEmbeeding1(1, raw_input = raw_input, mdp = args.mdp, mask = False, patch_shape = args.patch_shape)   # do not do patch mask but do modal mask
                    #inputs_S1[ci] = inputs_S1[ci] * mask + limage[:,:,patch_locations[0][0]: patch_locations[0][1],patch_locations[1][0]: patch_locations[1][1],patch_locations[2][0]: patch_locations[2][1]] * (1-mask)# not 
                    mask = MaskEmbeeding1(1, raw_input = raw_input, mdp = args.mdp, mask = False, patch_shape = args.patch_shape)
                    limage_crop = limage[:,:,patch_locations[0][0]: patch_locations[0][1],patch_locations[1][0]: patch_locations[1][1],patch_locations[2][0]: patch_locations[2][1]]
                    x = inputs_S1[ci]
                    d, h, w = x.shape[-3:]
                    # 只补零，不裁剪，保证所有空间维度都补齐到128
                    pad_d = 128 - d
                    pad_h = 128 - h
                    pad_w = 128 - w
                    pad_width = ((0,0),(0,0),(0,max(0,pad_d)),(0,max(0,pad_h)),(0,max(0,pad_w)))
                    if pad_d > 0 or pad_h > 0 or pad_w > 0:
                        x = np.pad(x, pad_width, mode='constant')
                    # mask和limage_crop也补零到128
                    mask_c = mask
                    md, mh, mw = mask_c.shape[-3:]
                    pad_md = 128 - md
                    pad_mh = 128 - mh
                    pad_mw = 128 - mw
                    pad_mask = ((0,0),(0,0),(0,max(0,pad_md)),(0,max(0,pad_mh)),(0,max(0,pad_mw)))
                    if pad_md > 0 or pad_mh > 0 or pad_mw > 0:
                        mask_c = np.pad(mask_c, pad_mask, mode='constant')
                    limage_crop_c = limage_crop
                    ld, lh, lw = limage_crop_c.shape[-3:]
                    pad_ld = 128 - ld
                    pad_lh = 128 - lh
                    pad_lw = 128 - lw
                    pad_limage = ((0,0),(0,0),(0,max(0,pad_ld)),(0,max(0,pad_lh)),(0,max(0,pad_lw)))
                    if pad_ld > 0 or pad_lh > 0 or pad_lw > 0:
                        limage_crop_c = np.pad(limage_crop_c, pad_limage, mode='constant')
                    # 最终三者 shape 都是 (1, 4, 128, 128, 128)
                    inputs_S1[ci] = x * mask_c + limage_crop_c * (1-mask_c)
                    mask_code = mask.mean((2,3,4))
                    for l in range(mask_code.shape[0]):
                        mask_codes.append((mask_code[l, 0] * 8 + mask_code[l,1]*4 + mask_code[l,2]*2 + mask_code[l,3]*1 -1 ).astype(np.int64))
                
                inputs_S1, labels_S1 = args.train_transforms([inputs_S1.transpose(0,2,3,4,1), labels_S1.transpose(0,2,3,4,1)])
                
                inputs_S1, labels_S1 = [torch.from_numpy(np.ascontiguousarray(x.transpose(0,4,1,2,3))).float() for x in [inputs_S1, labels_S1]]
                
                
                labels_S1 = labels_S1.repeat(args.batch_size,1,1,1,1)
                patch_locations = [[s.repeat(args.batch_size) for s in l] for l in patch_locations]
                
                

                inputs_S1, labels_S1 = Variable(inputs_S1), Variable(labels_S1)
                inputs_S1, labels_S1 = inputs_S1.cuda(), labels_S1.cuda()

                optimizer.zero_grad()

                #segs_S1, _, style, content = model_1(inputs_S1, patch_locations)
                #print("模型输出形状:", segs_S1[0].shape)'''

                #style.append(segs_S1[0])
                loss_ = 0
                
                #loss_ += criterion(segs_S1, labels_S1)
                loss_ += criterion(segs_S1, labels_forward)

                    
                #else:
                #    for l in segs_S1:
                #        loss_ += criterion(l, labels_S1)

                #for l in range(segs_S1[0].shape[0]):
                #    print("模型输出形状:", segs_S1[0][l:l+1].shape)
                #    print("标签形状:", labels_S1[l:l+1].shape)
                #    closs = criterion(segs_S1[0][l:l+1], labels_S1[l:l+1])
                #    metric_ = metric(segs_S1[0][l:l+1], labels_S1[l:l+1])
                    
                    #mean_results[mask_codes[l], :] = mean_results[mask_codes[l], :] * 0.99 + torch.tensor([l.detach().cpu() for l in metric_[0]]) * 0.01

                #loss_ce = ce_loss_func(segs_S1, labels_S1)
                '''bce_weights = torch.tensor([1.0, 1.0, 5.0, 3.0]).cuda()  # TC/WT权重设为2，ET为1，可根据实际调整
                #loss_ce = CE_L(torch.sigmoid(segs_S1), labels_S1).mean()
                bce_loss = CE_L(torch.sigmoid(segs_S1), labels_S1)  # shape: [B, 4, D, H, W]
                bce_loss = bce_loss * bce_weights.view(1, 4, 1, 1, 1)
                loss_ce = bce_loss.mean()'''
                #cosine_loss= cos_loss(nn.CosineSimilarity(dim=1, eps=1e-6), f1, [f2, f3, f4])

                '''if args.batch_size == 2:
                    if args.use_weight and epoch > 50:
                        weight1 = []
                        weight2 = []
                        for ii in range(labels_S1.shape[1]):

                            weight1.append(CE_L(torch.sigmoid(segs_S1[-1][:1, ii, :, :, :].detach()), labels_S1[:1, ii, :, :, :]))
                            weight2.append(CE_L(torch.sigmoid(segs_S1[-1][1:, ii, :, :, :].detach()), labels_S1[1:, ii, :, :, :]))
                        weight1 = 1-torch.cat(weight1, dim = 0)
                        weight2 = 1-torch.cat(weight2, dim = 0)
                        weight1[weight1<0] = 0
                        weight2[weight2<0] = 0
                        weight = (weight1 + weight2) / 2
                        weight = torch.mean(weight, 0, keepdim = True)
                        weight = weight.unsqueeze(0)
                        weight = F.interpolate(weight,size=(16,16,16), mode='trilinear', align_corners=True)[0]
                        #F.Upsample(style[args.feature_level][0], scale_factor=8, mode='trilinear', align_corners=True)
                        loss_kl = (F.mse_loss(style[args.feature_level][0], style[args.feature_level][1], reduction = "none") * weight).mean()
                    elif not args.use_weight:
                        loss_kl = F.mse_loss(style[args.feature_level+1][0], style[args.feature_level+1][1], reduction = "none").mean()
                        #loss_kl += (F.mse_loss(style[-1][0], style[-1][1].detach(), reduction = "none").mean((1,2,3)) * (mean_results[mask_codes[0], :] / mean_results[mask_codes[1], :]).to(style[-1].device)).mean() #* mean_results[mask_codes[0]] / mean_results[mask_codes[1]]  
                        #loss_kl += (F.mse_loss(style[-1][0].detach(), style[-1][1], reduction = "none").mean((1,2,3)) * (mean_results[mask_codes[1], :] / mean_results[mask_codes[0], :]).to(style[-1].device)).mean() 
                        

                    else:
                        loss_kl = torch.tensor(0)
                elif args.batch_size == 3:
                    loss_kl = F.mse_loss(style[args.feature_level][0], style[args.feature_level][1])
                    loss_kl += F.mse_loss(style[args.feature_level][1], style[args.feature_level][2])
                    loss_kl += F.mse_loss(style[args.feature_level][0], style[args.feature_level][2])
                    loss_kl /= 6'''
                    
                # compute gradient and do SGD step
                #if batch[0]["patient_id"][0] in _labeled_name_list:
                    #loss = loss_ + loss_kl * args.weight_kl
                #loss = loss_ + cosine_loss
                loss = loss_
                #else:
                #    loss = loss_kl * args.weight_kl
                    
                loss.backward()  
                optimizer.step()
                
                # measure accuracy and record loss_
                if not np.isnan(loss_.item()):
                    losses_.update(loss_.item())
                    #kl_loss.update(loss_kl.item())
                    #losses_ce.update(loss_ce.item())       # 交叉熵损失
                    #losses_cosine.update(cosine_loss.item())  # 余弦对比损失
                else:
                    print("NaN in model loss!!")
                
                
                t_writer_1.add_scalar(f"Loss/{mode}{''}",
                                      loss_.item(),
                                      global_step=batch_per_epoch * epoch + i)
                #optimizer.step()

                t_writer_1.add_scalar("lr", optimizer.param_groups[0]['lr'],
                                      global_step=epoch * batch_per_epoch + i)

               

                # measure elapsed time
                batch_time.update(time.perf_counter() - end)
                end = time.perf_counter()
                # Display progress
                progress.display(i)
            if scheduler is not None:
                scheduler.step()
                    
            t_writer_1.add_scalar(f"SummaryLoss/train", losses_.avg, epoch)

            te = time.perf_counter()
            print(f"Train Epoch done in {te - ts} s")
            #torch.cuda.empty_cache()

            # Validate at the end of epoch every val step
            if args.val != 0:
                if (epoch + 1) % args.val == 0 and epoch > 1:
                    total = 0
                    '''validation_loss_1, validation_dice = step(val_loader, model_1, args, criterian_val, metric, epoch, t_writer_1,
                                                                  save_folder=args.save_folder_1,
                                                                  patients_perf=patients_perf, mask_modal = [1], patch_shape = args.patch_shape)
                    total += validation_dice
                    print(validation_dice)
                    validation_loss_1, validation_dice = step(val_loader, model_1, args, criterian_val, metric, epoch, t_writer_1,
                                                                  save_folder=args.save_folder_1,
                                                                  patients_perf=patients_perf, mask_modal = [1,3], patch_shape = args.patch_shape)
                    total += validation_dice
                    print(validation_dice)
                    validation_loss_1, validation_dice = step(val_loader, model_1, args, criterian_val, metric, epoch, t_writer_1,
                                                                  save_folder=args.save_folder_1,
                                                                  patients_perf=patients_perf, mask_modal = [0,1,3], patch_shape = args.patch_shape)
                    total += validation_dice
                    print(validation_dice)'''
                    #validation_loss_1, validation_dice = step(val_loader, model_1, args, criterian_val, metric, epoch, t_writer_1,
                    #                                             save_folder=args.save_folder_1,
                    #                                              patients_perf=patients_perf, patch_shape = args.patch_shape)
                    validation_loss_1, validation_dice = step(
                        val_loader, model_1, args, criterian_val, metric, epoch, t_writer_1,
                        save_folder=args.save_folder_1, patients_perf=patients_perf, patch_shape=args.patch_shape,
                        missing_mode=args.missing_combo_mode, custom_missing_spec=custom_missing_spec,
                        include_original=not args.missing_skip_original,
                        apply_missing=args.missing_apply_on_val
                    )
                    total += validation_dice
                    print(validation_dice)
                    t_writer_1.add_scalar(f"SummaryLoss", validation_loss_1, epoch)
                    t_writer_1.add_scalar(f"SummaryDice", validation_dice, epoch)


                    print(mean_results)


                    if total > best_1:
                        print(f"Saving the model with DSC {validation_dice}")
                        best_1 = total
                        model_dict = model_1.state_dict()
                        save_checkpoint(
                            dict(
                                epoch=epoch,
                                state_dict=model_dict,
                                optimizer=optimizer.state_dict(),
                                #scheduler=scheduler.state_dict(),
                            ),
                            save_folder=args.save_folder_1, )
                    
                    ts = time.perf_counter()
                    print(f"Val epoch done in {ts - te} s")
                if (epoch + 1) % 50 == 0:
                    model_dict = model_1.state_dict()
                    save_checkpoint(
                        dict(
                            epoch=epoch,
                            state_dict=model_dict,
                            optimizer=optimizer.state_dict(),
                            #scheduler=scheduler.state_dict(),
                        ),
                        save_folder=args.save_folder_1, )
            else:
                if (epoch + 1) % 20 == 0:
                    model_dict = model_1.state_dict()
                    save_checkpoint(
                        dict(
                            epoch=epoch,
                            state_dict=model_dict,
                            optimizer=optimizer.state_dict(),
                            #scheduler=scheduler.state_dict(),
                        ),
                        save_folder=args.save_folder_1, )
                elif losses_.avg < best_loss:
                    best_loss  = losses_.avg
                    model_dict = model_1.state_dict()
                    save_checkpoint(
                        dict(
                            epoch=1000,
                            state_dict=model_dict,
                            optimizer=optimizer.state_dict(),
                            #scheduler=scheduler.state_dict(),
                        ),
                        save_folder=args.save_folder_1, )
                        

        except KeyboardInterrupt:
            print("Stopping training loop, doing benchmark")
            break


def step(data_loader, model, args, criterion: EDiceLoss_Val, metric, epoch, writer,
         save_folder=None, patients_perf=None, mask_modal=None, patch_shape=128,
         missing_mode='none', custom_missing_spec=None, include_original=True, apply_missing=False):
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
    
    #if args.model_type == "vtnet":
    if mask_modal is None:
        mask_modal = []
    if custom_missing_spec is None:
        custom_missing_spec = []
    if args.model_type == "vtnet":
        model.swin_unet.mask_modal = mask_modal
    else:
        #model.module.mask_modal = mask_modal
        model.mask_modal = mask_modal
    cached_missing_combos = []
    cached_combo_channels = None
    custom_combo_channels = None
    active_custom_combos = []
    combo_cursor = 0
    for i, val_data in enumerate(data_loader):
        # measure data loading time
        data_time.update(time.perf_counter() - end)
        print("="*40 + f" Batch {i} " + "="*40)
        modal_names = val_data["modalities"] if "modalities" in val_data else [str(j) for j in range(val_data["image"].shape[1])]
        print("patient_image keys:", modal_names)
        print("inputs_S1 shape:", val_data["image"].shape)

        patient_id = val_data["patient_id"]

        model.eval()
        #with torch.no_grad():
        #    val_inputs, val_labels = (
        #        val_data["image"].cuda().float(),
        #        val_data["label"].cuda().float(),
        #    )
        with torch.no_grad():
            val_inputs, val_labels = (
                val_data["image"].cuda().float(),
                val_data["label"].cuda().float(),
            )
        combos_to_use = []
        if apply_missing and missing_mode != 'none':
            if cached_combo_channels != val_inputs.shape[1]:
                cached_missing_combos = _enumerate_missing_modalities(val_inputs.shape[1])
                cached_combo_channels = val_inputs.shape[1]
            if custom_combo_channels != val_inputs.shape[1]:
                active_custom_combos = _validate_custom_combos(custom_missing_spec, val_inputs.shape[1])
                custom_combo_channels = val_inputs.shape[1]
            combos_to_use, combo_cursor = _select_missing_combos(
                missing_mode, cached_missing_combos, active_custom_combos, combo_cursor
            )
        val_inputs_forward, val_labels_forward = _prepare_modal_inputs(
            val_inputs, val_labels, combos_to_use, include_original=include_original
        )
        '''D, H, W = val_inputs.shape[2:]
        patch_shape = args.patch_shape if hasattr(args, "patch_shape") else 80
        if (D, H, W) != (patch_shape, patch_shape, patch_shape):
            # 中心裁剪
            start_D = (D - patch_shape) // 2
            start_H = (H - patch_shape) // 2
            start_W = (W - patch_shape) // 2
            val_inputs = val_inputs[:, :, start_D:start_D+patch_shape, start_H:start_H+patch_shape, start_W:start_W+patch_shape]
            val_labels = val_labels[:, :, start_D:start_D+patch_shape, start_H:start_H+patch_shape, start_W:start_W+patch_shape]'''
        batch_size, num_modal, D, H, W = val_inputs.shape
        '''modal_batches = []
        for modal_idx in range(num_modal):
            modal_batch = val_inputs[:, modal_idx, ...][:, None, ...]  # [B, 1, D, H, W]
            print(f"  modal_idx {modal_idx} ({modal_names[modal_idx]}): "
                        f"min={modal_batch.min().item():.4f}, "
                        f"max={modal_batch.max().item():.4f}, "
                        f"mean={modal_batch.mean().item():.4f}")
            modal_batches.append(modal_batch)
        print("-"*90)'''
        #print(val_inputs.shape)
        #feats = model.encoder(val_inputs)
        feats = model.encoder(val_inputs_forward)

        base_feat = feats['base']
        base_attn = model.apply_self_attention(base_feat, level='base')
        #feats['x1']=model.fuse_modal_groups(feats['x1'], val_labels)
        #feats['x2']=model.fuse_modal_groups(feats['x2'], val_labels)
        #feats['x3']=model.fuse_modal_groups(feats['x3'], val_labels)
        base_fused = model.fuse_modal_groups(base_feat, val_labels_forward)
        #feats['base'] = base_attn + base_fused
        feats['base'] = base_attn + base_fused
        #feats['base'] = base_feat
                
        feats_for_decoder = {
            'x1': feats['x1'],
            'x2': feats['x2'],
            'x3': feats['x3'],
            'base': feats['base'],
        }
        segs_S1 = model.decoder(feats_for_decoder)
        #val_outputs = inference(val_inputs, model, patch_shape = patch_shape)
        val_outputs_1 = [post_trans(i) for i in decollate_batch(segs_S1)]
        #print("val_outputs_1[0].shape:", val_outputs_1[0].shape)
        #print("val_labels.shape:", val_labels.shape)
        #segs = segs_S1
        #targets = val_labels
        segs = segs_S1
        targets = val_labels_forward
        loss_ = criterion(segs, targets)
        #dice_metric(y_pred=val_outputs_1, y=val_labels)
        val_targets_list = decollate_batch(val_labels_forward)
        dice_metric(y_pred=val_outputs_1, y=val_targets_list)

        if patients_perf is not None:
            patients_perf.append(
                dict(id=patient_id[0], epoch=epoch, split=mode, loss=loss_.item())
            )

        #writer.add_scalar(f"Loss/{mode}{''}",
        #                  loss_.item(),
        #                  global_step=batch_per_epoch * epoch + i)
        writer.add_scalar(f"Loss/{mode}{''}",
                          loss_.item(),
                          global_step=batch_per_epoch * epoch + i)
        # measure accuracy and record loss_
        if not np.isnan(loss_.item()):
            losses.update(loss_.item())
        else:
            print("NaN in model loss!!")

        metric_ = metric(segs, targets)
        metrics.extend(metric_)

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
    
    #print(metrics)
    metrics = list(zip(*metrics))
    metrics = [np.nanmean(torch.tensor(dice, device="cpu").numpy()) for dice in metrics]
    labels = ("ET", "TC", "WT")
    #metrics = {key: value for key, value in zip(labels, metrics)}
    #print(metrics)
    
    return losses.avg, np.nanmean(metrics)#, metrics


if __name__ == '__main__':
    arguments = parser.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
    main(arguments)
