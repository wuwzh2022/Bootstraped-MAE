# bootstrapped_main_pretrain.py  (replace your current file with this content)

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# DeiT: https://github.com/facebookresearch/deit
# BEiT: https://github.com/microsoft/unilm/tree/master/beit
# --------------------------------------------------------
import argparse
import datetime
import json
import numpy as np
import os
import time
from pathlib import Path
import collections.abc
import sys
import types

# monkey patch torch._six
torch_six = types.ModuleType("torch._six")
torch_six.container_abcs = collections.abc
sys.modules["torch._six"] = torch_six

import torch
import torch.backends.cudnn as cudnn
from torch.utils.tensorboard import SummaryWriter
import torchvision.transforms as transforms
import torchvision.datasets as datasets

import timm

assert timm.__version__ == "0.3.2"  # version check
import timm.optim.optim_factory as optim_factory

import util.misc as misc
from util.misc import NativeScalerWithGradNormCount as NativeScaler

import models_mae

from engine_pretrain import train_one_epoch, train_one_boot_epoch


def get_args_parser():
    parser = argparse.ArgumentParser('Bootstrapped MAE pre-training', add_help=False)

    parser.add_argument('--batch_size', default=64, type=int,
                        help='Batch size per GPU (effective batch size is batch_size * accum_iter * # gpus')
    parser.add_argument('--epochs', default=400, type=int)
    parser.add_argument('--accum_iter', default=1, type=int,
                        help='Accumulate gradient iterations (for increasing the effective batch size under memory constraints)')

    # Model parameters
    parser.add_argument('--model', default='mae_vit_large_patch16', type=str, metavar='MODEL',
                        help='Name of model to train')

    parser.add_argument('--input_size', default=224, type=int,
                        help='images input size')

    parser.add_argument('--mask_ratio', default=0.75, type=float,
                        help='Masking ratio (percentage of removed patches).')

    parser.add_argument('--norm_pix_loss', action='store_true',
                        help='Use (per-patch) normalized pixels as targets for computing loss')
    parser.set_defaults(norm_pix_loss=False)

    # Optimizer parameters
    parser.add_argument('--weight_decay', type=float, default=0.05,
                        help='weight decay (default: 0.05)')

    parser.add_argument('--lr', type=float, default=None, metavar='LR',
                        help='learning rate (absolute lr)')
    parser.add_argument('--blr', type=float, default=1e-3, metavar='LR',
                        help='base learning rate: absolute_lr = base_lr * total_batch_size / 256')
    parser.add_argument('--min_lr', type=float, default=0., metavar='LR',
                        help='lower lr bound for cyclic schedulers that hit 0')

    parser.add_argument('--warmup_epochs', type=int, default=40, metavar='N',
                        help='epochs to warmup LR')

    # Dataset parameters
    parser.add_argument('--data_path', default='/datasets01/imagenet_full_size/061417/', type=str,
                        help='dataset path')

    parser.add_argument('--output_dir', default='./output_dir',
                        help='path where to save, empty for no saving')
    parser.add_argument('--log_dir', default='./output_dir',
                        help='path where to tensorboard log')
    parser.add_argument('--device', default='cuda',
                        help='device to use for training / testing')
    parser.add_argument('--seed', default=0, type=int)
    parser.add_argument('--resume', default='',
                        help='resume from checkpoint')

    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='start epoch')
    parser.add_argument('--num_workers', default=10, type=int)
    parser.add_argument('--pin_mem', action='store_true',
                        help='Pin CPU memory in DataLoader for more efficient (sometimes) transfer to GPU.')
    parser.add_argument('--no_pin_mem', action='store_false', dest='pin_mem')
    parser.set_defaults(pin_mem=True)

    # distributed training parameters
    parser.add_argument('--world_size', default=1, type=int,
                        help='number of distributed processes')
    parser.add_argument('--local_rank', default=-1, type=int)
    parser.add_argument('--dist_on_itp', action='store_true')
    parser.add_argument('--dist_url', default='env://',
                        help='url used to set up distributed training')

    parser.add_argument('--bootstrapped_k', default=4, type=int, help='Number of bootstrapped MAE models')

    return parser


def safe_load_encoder_weights(target_model, source_state_dict):
    """
    Copy matching parameters from source_state_dict into target_model.
    Only parameters that exist in target_model and have the same shape are copied.
    This avoids shape mismatch errors (e.g. different patch_embed/pos_embed/decoder sizes).
    Returns number of parameters copied.
    """
    target_state = target_model.state_dict()
    copied = 0
    new_state = {}
    for k_src, v_src in source_state_dict.items():
        if k_src in target_state and target_state[k_src].shape == v_src.shape:
            new_state[k_src] = v_src
            copied += 1
    if len(new_state) > 0:
        target_state.update(new_state)
        target_model.load_state_dict(target_state, strict=False)
    return copied


def main(args):
    misc.init_distributed_mode(args)
    device = torch.device(args.device)
    seed = args.seed + misc.get_rank()
    torch.manual_seed(seed)
    np.random.seed(seed)
    cudnn.benchmark = True

    # dataloader
    transform_train = transforms.Compose([
        transforms.RandomResizedCrop(args.input_size, scale=(0.2, 1.0), interpolation=3),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.4914, 0.4822, 0.4465],
                         std=[0.2470, 0.2435, 0.2616])
    ])

    os.makedirs(args.log_dir, exist_ok=True)
    log_writer = SummaryWriter(log_dir=args.log_dir)

    dataset_train = datasets.ImageFolder(os.path.join(args.data_path, 'train'), transform=transform_train)
    sampler_train = torch.utils.data.RandomSampler(dataset_train)
    data_loader_train = torch.utils.data.DataLoader(
        dataset_train, sampler=sampler_train,
        batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=args.pin_mem, drop_last=True
    )

    # Bootstrapped training
    prev_encoders = []  # will store model modules (model_without_ddp) from previous stages

    k_stages = args.bootstrapped_k
    total_epochs = args.epochs
    epochs_per_stage = max(1, total_epochs // k_stages)

    for stage in range(k_stages):
        stage_id = stage + 1
        print(f"\n=== Bootstrapped MAE stage {stage_id}/{k_stages} ===")

        # initialize model for this stage
        model = models_mae.__dict__[args.model](norm_pix_loss=args.norm_pix_loss)
        model.to(device)
        model_without_ddp = model  # we'll wrap in DDP after possible weight init
        print("Model = %s" % str(model_without_ddp))

        # compute lr etc per-stage (recompute effective batch size)
        eff_batch_size = args.batch_size * args.accum_iter * misc.get_world_size()
        if args.lr is None:  # only base_lr is specified
            args.lr = args.blr * eff_batch_size / 256

        print("base lr: %.2e" % (args.lr * 256 / eff_batch_size))
        print("actual lr: %.2e" % args.lr)
        print("accumulate grad iterations: %d" % args.accum_iter)
        print("effective batch size: %d" % eff_batch_size)

        # If we have previous encoder(s), initialize compatible weights from the last one
        if len(prev_encoders) > 0:
            prev_model = prev_encoders[-1]  # model_without_ddp from previous stage
            src_state = prev_model.state_dict()
            copied = safe_load_encoder_weights(model, src_state)
            print(f"Initialized {copied} matching params from previous stage into current model (best-effort).")

        # wrap for distributed if needed (keep model_without_ddp reference)
        if args.distributed:
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
            model_without_ddp = model.module

        # optimizer & scaler
        param_groups = optim_factory.add_weight_decay(model_without_ddp, args.weight_decay)
        optimizer = torch.optim.AdamW(param_groups, lr=args.lr, betas=(0.9, 0.95))
        loss_scaler = NativeScaler()

        # optionally resume stage training if args.resume provided (keeps original behavior)
        misc.load_model(args=args, model_without_ddp=model_without_ddp, optimizer=optimizer, loss_scaler=loss_scaler)

        # create stage-specific output dir
        stage_out = os.path.join(args.output_dir, f"stage_{stage_id}")
        os.makedirs(stage_out, exist_ok=True)

        print(f"Start training stage {stage_id} for {epochs_per_stage} epochs")
        start_time = time.time()
        for epoch in range(epochs_per_stage):
            if args.distributed:
                data_loader_train.sampler.set_epoch(epoch)

            # For stage 0 (first stage) prev_encoders=[] so train_one_epoch (pixel MAE) is used by train_one_boot_epoch implementation.
            train_stats = train_one_boot_epoch(
                model, 
                data_loader_train,
                optimizer, device, epoch, loss_scaler,
                prev_encoders,
                log_writer=log_writer,
                args=args
            )

            # save model checkpoint (save per-stage into stage dir, name includes epoch)
            if stage_out and (epoch % 20 == 0 or epoch + 1 == epochs_per_stage):
                
                ckpt_name = os.path.join(stage_out, f"checkpoint-stage{stage_id}-epoch{epoch}.pth")
                stage_args = argparse.Namespace(**vars(args))
                stage_args.output_dir = stage_out
                misc.save_model(
                    args=stage_args,  # trick misc.save_model reads args.output_dir
                    model=model,
                    model_without_ddp=model_without_ddp,
                    optimizer=optimizer,
                    loss_scaler=loss_scaler,
                    epoch=epoch
                )

            # logging same as original
            log_stats = {**{f'train_{k}': v for k, v in train_stats.items()},
                         'epoch': epoch, 'stage': stage_id}

            if args.output_dir and misc.is_main_process():
                if log_writer is not None:
                    log_writer.flush()
                with open(os.path.join(stage_out, "log.txt"), mode="a", encoding="utf-8") as f:
                    f.write(json.dumps(log_stats) + "\n")

        # end of stage epochs
        total_time = time.time() - start_time
        total_time_str = str(datetime.timedelta(seconds=int(total_time)))
        print(f'Stage {stage_id} training time {total_time_str}')

        # append the trained model_without_ddp to prev_encoders for next stage
        prev_encoders.append(model_without_ddp)

    print("Bootstrapped training finished.")


if __name__ == '__main__':
    args = get_args_parser()
    args = args.parse_args()
    if args.output_dir:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    main(args)
