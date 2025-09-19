python main_linprobe.py \
  --model vit_cifar_patch4 \
  --batch_size 256 \
  --input_size 32\
  --epochs 100 \
  --blr 0.1 \
  --weight_decay 0 \
  --nb_classes 10\
  --finetune /root/autodl-tmp/mae/mae_pretrain_output/checkpoint-100.pth \
  --data_path /root/autodl-tmp/mae/data/cifar10_imagenet_style \
  --output_dir ./mae_linprobe_output_new




  