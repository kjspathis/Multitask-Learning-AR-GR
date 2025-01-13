# Single Task Learning Commands
python3 main.py --dataset "UCF101" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0112_bs8_it30_ttpre" --standard_or_multitask_train "standard" --standard_or_multitask_model "standard" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 40000 -eoi "iterations" -fl 3

python3 main.py --dataset "IsoGD_rgb" -fos 400 -cra "r_two"  --split "train_val_test" --device "0" --date "0108_bs8_it30_ttpre" --standard_or_multitask_train "standard" --standard_or_multitask_model "standard" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 30000 -eoi "iterations" -fl 3

python3 main.py --dataset "NVGesture_rgb" -fos 400 -cra "r_two"  --split "train_val_test" --device "3" --date "0108_bs8_it30_ttpre" --standard_or_multitask_train "standard" --standard_or_multitask_model "standard" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 30000 -eoi "iterations" -fl 3

python3 main.py --dataset "NTURGBD_ar" -fos 400 -cra "r_two"  --split "train_val_test" --device "0" --date "0108_bs8_it30_ttpre" --standard_or_multitask_train "standard" --standard_or_multitask_model "standard" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 30000 -eoi "iterations" -fl 3

python3 main.py --dataset "NTURGBD_gr_IsoGD_rgb" -fos 400 -cra "r_two"  --split "train_val_test" --device "0" --date "0108_bs8_it30_ttpre" --standard_or_multitask_train "standard" --standard_or_multitask_model "standard" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 30000 -eoi "iterations" -fl 3

python3 main.py --dataset "NTURGBD_gr_NVGesture_rgb" -fos 400 -cra "r_two"  --split "train_val_test" --device "0" --date "0108_bs8_it30_ttpre" --standard_or_multitask_train "standard" --standard_or_multitask_model "standard" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 30000 -eoi "iterations" -fl 3

# HPS
python3 main.py --dataset "UCF101_NVGesture_rgb" -fpc 16 -fos 700 --split "train_val_test" --device "1" --date "0102_bs8_it30" -tmm "full_custom" -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 20000 -eoi "iterations"  -imt "False"

# Cross Stitch 
python3 main.py --dataset "UCF101_NVGesture_rgb" -fos 400 -cra "r_two" --split "train_val_test" --device "1" --date "0107_bs8_it30" -tmm "cross_stitch" -css 0.2 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

# Learned Weight Sharing 
python3 main.py --dataset "UCF101_NVGesture_rgb" -fos 400 -cra "r_two" --split "train_val_test" --device "3" --date "0107_bs8_it30"  -tmm "lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_34" --pretrained_or_simple_model "pretrained_Kinetics_r3d34" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False" 

