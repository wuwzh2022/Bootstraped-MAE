# python bootstrapped_pretrain.py \
#   --model mae_vit_cifar_patch4 \
#   --batch_size 1024 \
#   --epochs 100 \
#   --bootstrapped_k 10\
#   --input_size 32\
#   --blr 1.5e-4 \
#   --weight_decay 0.05 \
#   --norm_pix_loss \
#   --data_path /root/autodl-tmp/mae/data/cifar10_imagenet_style \
#   --output_dir ./mae_boost_pretrain_output_k10

python main_ema_pretrain.py \
  --model mae_vit_cifar_patch4 \
  --batch_size 1024 \
  --epochs 100 \
  --input_size 32\
  --blr 1.5e-4 \
  --weight_decay 0.05 \
  --norm_pix_loss \
  --warmup_epochs 10 \
  --data_path /root/autodl-tmp/mae/data/cifar10_imagenet_style \
  --output_dir ./mae_boost_ema_pretrain_output_final
