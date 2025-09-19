python main_pretrain.py \
  --model mae_vit_cifar_patch4 \
  --batch_size 256 \
  --epochs 200 \
  --input_size 32\
  --blr 1.5e-4 \
  --weight_decay 0.05 \
  --norm_pix_loss \
  --data_path /root/autodl-tmp/mae/data/cifar10_imagenet_style \
  --output_dir ./mae_pretrain_output
