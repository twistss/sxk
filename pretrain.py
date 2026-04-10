import argparse
import os
import pathlib
import time
#
import argparse
import os
import pathlib
import time
from itertools import combinations
#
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

from dataset.brats import get_datasets_train_rf_forpretrain, get_datasets_brats20_rf
from loss import EDiceLoss
from loss.dice import EDiceLoss_Val
from utils import AverageMeter, ProgressMeter, save_checkpoint, reload_ckpt_bis, reload_ckpt, \
    count_parameters, save_metrics, save_args_1, inference, post_trans, dice_metric, \
    dice_metric_batch
from model.Unet import Unet_missing

from networks.Unet3D import BCPModel
from utils1_0.util import MulticlassDiceLoss

from torch.cuda.amp import autocast as autocast


torch.backends.cudnn.benchmark = False
torch.backends.cudnn.enabled = False
#torch.cuda.set_device(0)

parser = argparse.ArgumentParser(description='')
# DO not use data_aug argument this argument!!
parser.add_argument('-j', '--workers', default=12, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--mdp', default=3, type=int, metavar='N',
                    help='number of data loading workers (default: 2).')
parser.add_argument('--start-epoch', default=0, type=int, metavar='N', help='manual epoch number (useful on restarts)')
parser.add_argument('--epochs', default=600, type=int, metavar='N', help='number of total epochs to run')
parser.add_argument('-b', '--batch-size', default=4, type=int, metavar='N', help='mini-batch size (default: 1)')
parser.add_argument('--lr', '--learning-rate', default=3e-4, type=float, metavar='LR', help='initial learning rate',
                    dest='lr')
parser.add_argument('--wd', '--weight-decay', default=0, type=float,
                    metavar='W', help='weight decay (default: 0)',
                    dest='weight_decay')
parser.add_argument('--mask_ratio', default=0.875, type=float, help='mask ratio of pretrain')
parser.add_argument('--model_type', type=str, default='vtnet', choices=['vtnet', 'cnnnet'])
parser.add_argument('--dataset', type=str, default='brats20', choices=['brats18', 'brats20'])

parser.add_argument('--devices', default='0', type=str, help='Set the CUDA_VISIBLE_DEVICES env var from this string')
parser.add_argument('--exp_name', default='m3ae-pretrain1.1-80-4', type=str, help='exp name')

parser.add_argument('--val', default=10, type=int, help="how often to perform validation step")
parser.add_argument('--fold', default=0, type=int, help="Split number (0 to 4)")
parser.add_argument('--batch_size', default=1, type=int, help="Split number (0 to 4)")
parser.add_argument('--num_classes', type=int,
                    default=4, help='output channel of network')
parser.add_argument('--seed', type=int,
                    default=1234, help='random seed')
parser.add_argument('--cfg', type=str, default="configs/vt_unet_costum.yaml", metavar="FILE",
                    help='path to config file', )
parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                    help='no: no cache, '
                         'full: cache all data, '
                         'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
parser.add_argument('--resume', default=False, type=bool, help='resume from checkpoint')
parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
parser.add_argument('--use-checkpoint', action='store_true',
                    help="whether to use gradient checkpointing to save memory")
parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                    help='mixed precision opt level, if O0, no amp is used')
parser.add_argument('--tag', help='tag of experiment')
parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
parser.add_argument('--throughput', action='store_true', help='Test throughput only')
parser.add_argument('--patch_shape', default=128, type=int, 
                    help='patch size for cropping (default: 128)')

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

def _build_modal_variants(inputs: torch.Tensor, missing_combos):
    augmented = [inputs]
    for combo in missing_combos:
        variant = _synthesize_concat_variant(inputs, combo)
        if variant is not None:
            augmented.append(variant)
    return augmented
def main(args):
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
    args.checkpoint_folder = pathlib.Path(f"./runs{args.exp_name}/model_1")

    model_1 = Unet_missing(input_shape = [128,128,128], in_channels=4,out_channels=3)
    torch.autograd.set_detect_anomaly(True)
    model_1 = model_1.cuda()
    model_1 = nn.DataParallel(model_1)
    for name, param in model_1.named_parameters():
        if torch.isnan(param).any():
            print(f"{name} 有 NaN")
        if torch.isinf(param).any():
            print(f"{name} 有 Inf")

    limage = []
    ori_para = []
    
    for pname, p in model_1.named_parameters():
        if pname.endswith("limage"):   # limage: modality completion image
            limage.append(p)
        else:
            ori_para.append(p)

    
    #model_1 = nn.DataParallel(model_1)

    print(f"total number of trainable parameters {count_parameters(model_1)}")
    
    print(args)
    
    model_file = args.save_folder_1 / "model.txt"
    with model_file.open("w") as f:
        print(model_1, file=f)

    params = model_1.parameters()

    optimizer = torch.optim.Adam([{"params": ori_para}, {"params": limage, "lr": 0.005}], lr=args.lr, weight_decay=args.weight_decay)

    if args.dataset == "brats18":
        full_train_dataset, l_val_dataset, _, _ = get_datasets_train_rf_forpretrain(args.seed, fold_number=args.fold)
    if args.dataset == "brats20":
        full_train_dataset, l_val_dataset, _, _ = get_datasets_brats20_rf(args.seed, fold_number=args.fold)


    train_loader = torch.utils.data.DataLoader(full_train_dataset, batch_size=args.batch_size, shuffle=True,
                                               num_workers=args.workers, pin_memory=True, drop_last=True)
    val_loader = torch.utils.data.DataLoader(l_val_dataset, batch_size=1, shuffle=False,
                                             pin_memory=True, num_workers=args.workers)

    print("Train dataset number of batch:", len(train_loader))
    print("Val dataset number of batch:", len(val_loader))

    # Actual Train loop
    best_1 = 0.0
    patients_perf = []

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)

    '''if args.resume:
        checkpoint_path = str("/home/cvteam2/C/m3ae-main1.3/runs/m3ae_pretrain1.3-1/model_1model_best_149.pth.tar")  # 或你实际保存的文件名
        if os.path.exists(checkpoint_path):
            ckpt = torch.load(checkpoint_path, map_location="cpu")
            model_1.load_state_dict(ckpt["state_dict"])
            optimizer.load_state_dict(ckpt["optimizer"])
            scheduler.load_state_dict(ckpt["scheduler"])
            args.start_epoch = ckpt.get("epoch", 0) + 1
            print(f"Resumed from epoch {args.start_epoch}")'''
    
    print("start training now!")
    criterion = EDiceLoss().cuda()
    mdice = MulticlassDiceLoss()  # 实例化多类Dice损失
    ce_loss = nn.CrossEntropyLoss()
    CE_L = torch.nn.BCELoss(reduction = "none").cuda()
    cached_missing_combos = []
    cached_combo_channels = None
    for epoch in range(args.epochs): 
        if epoch < args.start_epoch:
            scheduler.step()
            continue
        try:
            # do_epoch for one epoch
            ts = time.perf_counter()

            # Setup
            batch_time = AverageMeter('Time', ':6.3f')
            data_time = AverageMeter('Data', ':6.3f')
            losses_ = AverageMeter('Loss', ':.4e')

            mode = "train" if model_1.training else "val"
            batch_per_epoch = len(train_loader)
            progress = ProgressMeter(
                batch_per_epoch,
                [batch_time, data_time, losses_],
                prefix=f"{mode} Epoch: [{epoch}]")

            end = time.perf_counter()
            metrics = []

            for i, batch in enumerate(zip(train_loader)):
                #torch.cuda.empty_cache()
                # measure data loading time
                data_time.update(time.perf_counter() - end)
                print("="*40 + f" Batch {i} " + "="*40)
                modal_names = batch[0]["modalities"] if "modalities" in batch[0] else [str(j) for j in range(batch[0]["image"].shape[1])]
                print("patient_image keys:", modal_names)
                print("inputs_S1 shape:", batch[0]["image"].shape)

                inputs_S1, labels_S1 = batch[0]["image"].float(), batch[0]["label"].float()#inputs_S1: torch.Size([1, 4, 128, 128, 128])
                inputs_S1, labels_S1 = Variable(inputs_S1), Variable(labels_S1)
                #inputs_S1, labels_S1 = inputs_S1.cuda(), labels_S1.cuda()
                inputs_S1, labels_S1 = inputs_S1.cuda(), labels_S1.cuda()
                if cached_combo_channels != inputs_S1.shape[1]:
                    cached_missing_combos = _enumerate_missing_modalities(inputs_S1.shape[1])
                    cached_combo_channels = inputs_S1.shape[1]

                modal_batches = _build_modal_variants(inputs_S1, cached_missing_combos)
                total_batches = len(modal_batches)
                inputs_forward = torch.cat(modal_batches, dim=0)
                labels_forward = labels_S1.repeat(total_batches, 1, 1, 1, 1)
                ##optimizer.zero_grad()
                optimizer.zero_grad()
                segs_S1 = model_1(inputs_forward)

                ##segs_S1= model_1(inputs_S1)

                #print("segs_S1:",segs_S1.shape)
                #print("labels_S1:",labels_S1.shape)
                
                #loss_ = torch.pow((single_inputs_S1-segs_S1), 2).mean()
                
                #loss2 = torch.norm(model_1.module.limage - model_1.module.limage.mean((2,3,4), keepdim = True), 2).mean()
                ##loss_ = criterion(segs_S1, labels_S1)
                loss_ = criterion(segs_S1, labels_forward)
                #loss_ = bcp_loss(segs_S1, labels_S1, mdice)
                #loss2 = CE_L(torch.sigmoid(segs_S1), labels_S1).mean()
                
                loss = loss_
                # compute gradient and do SGD step
                loss.backward()  #为了梯度放大
                optimizer.step()
                
                # measure accuracy and record loss_
                if not np.isnan(loss_.item()):
                    losses_.update(loss_.item())
                else:
                    print("NaN in model loss!!")

                t_writer_1.add_scalar(f"Loss/{mode}{''}",
                                      loss_.item(),
                                      global_step=batch_per_epoch * epoch + i)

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

            # Validate at the end of epoch every val step
            if (epoch + 1) % args.val == 0:
                
                    model_dict = model_1.state_dict()
                    save_checkpoint(
                        dict(
                            epoch=epoch,
                            state_dict=model_dict,
                            optimizer=optimizer.state_dict(),
                            scheduler=scheduler.state_dict(),
                        ),
                        save_folder=args.save_folder_1, )


        except KeyboardInterrupt:
            print("Stopping training loop, doing benchmark")
            break


if __name__ == '__main__':
    #os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    arguments = parser.parse_args()
    #os.environ['CUDA_VISIBLE_DEVICES'] = arguments.devices
    arguments.amp_opt_level = 'O0'
    main(arguments)
