python main_finetune.py \
  --model vit_cifar_patch4 \
  --input_size 32\
  --batch_size 256 \
  --epochs 100 \
  --blr 1e-5 \
  --layer_decay 0.65 \
  --weight_decay 0.05 \
  --nb_classes 10\
  --finetune /root/autodl-tmp/mae/mae_pretrain_output/checkpoint-100.pth \
  --data_path /root/autodl-tmp/mae/data/cifar10_imagenet_style \
  --output_dir ./mae_finetune_output




  