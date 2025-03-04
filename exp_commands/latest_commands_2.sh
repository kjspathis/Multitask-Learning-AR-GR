#----------------------------------------------------------------------------------#
Device 0 


#----------------------------------------------------------------------------------#
Device 1 
# 10K done
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0201_sgd" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False" 
# 10K not done
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0201_sgd"  -tmm "lws_custom" -lm "automatic_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True"

-----------------

python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0129_sgd" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           
# 20K done needs 30K 
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0129_sgd"  -tmm "lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True"

#----------------------------------------------------------------------------------#
Device 2 

#python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -tmm "full_custom" -lm "average" --device "2" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --date "0129_sgd" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 5000 -eoi "iterations"  -imt "True"

python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -tmm "full_custom" -lm "average" --device "2" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --date "0129_sgd" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 10000 -eoi "iterations"  -imt "True"
#X
python3 main.py --dataset "UCF101_IsoGD_rgb" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0201_sgd" -tmm "full_custom" -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations"  -imt "True"
#R
#python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0201_sgd"  -tmm "lws_custom" -lm "automatic_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 2000 -eoi "iterations" -imt "True"
#R 1526939
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0205_sgd"  -tmm "lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True"
#R 1563583
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0205_sgd"  -tmm "lws_custom" -lm "dwa_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 1000 -eoi "iterations" -imt "True"
#R 1636707
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0205_sgd" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 10000 -eoi "iterations" -imt "True"           

#----------------------------------------------------------------------------------#
Device 3 

python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0129_sgd" -tmm "cross_stitch" -css 0.2 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           
# train-0202
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -tmm "cross_stitch" -css 0.8 -lm "average" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0129_sgd" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 5000 -eoi "iterations" -imt "True"           

python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -tmm "lws" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0129_sgd" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 5000 -eoi "iterations" -imt "True"


#----------------------------------------------------------------------------------#
RUN: 

cross_ucf101_isogd_lws_custom_lautomatic

cross_ucf101_nvgesture_rgb_cross_stitch_s08_lautomatic

cross_ucf101_nvgesture_rgb_lws_custom_lautomatic_lws


#----------------------------------------------------------------------------------#
#----------------------------------------------------------------------------------#

ucf101_isogd_rgb

# HPS
#python3 main.py --dataset "UCF101_IsoGD_rgb" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0000_sgd" -tmm "full_custom" -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 7000 -eoi "iterations"  -imt "True"

#python3 main.py --dataset "UCF101_IsoGD_rgb" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0000_sgd" -tmm "full_custom" -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 10000 -eoi "iterations"  -imt "True"

#python3 main.py --dataset "UCF101_IsoGD_rgb" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0000_sgd" -tmm "full_custom" -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations"  -imt "False"

# SPS - 0.2
# R210
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0000_sgd" -tmm "cross_stitch" -css 0.2 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 6000 -eoi "iterations" -imt "True"           
# R210
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0000_sgd" -tmm "cross_stitch" -css 0.2 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 100 -eoi "iterations" -imt "True"           

#python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0000_sgd" -tmm "cross_stitch" -css 0.2 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 6000 -eoi "iterations" -imt "True"           

# SPS - 0.8
#R 30 saves +1
#python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0000_sgd" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 3000 -eoi "iterations" -imt "True"           
#R 30 saves 
#python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0000_sgd" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 10000 -eoi "iterations" -imt "True"           
# R210 
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0000_sgd" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 2000 -eoi "iterations" -imt "True"           

# LWS
#R 1526939
#python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0000_sgd"  -tmm "lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"
# R210-possible 12saves
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0000_sgd"  -tmm "lws_custom" -lm "dwa_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"

#python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0000_sgd"  -tmm "lws_custom" -lm "automatic_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"


#----------------------------------------------------------------------------------#
#----------------------------------------------------------------------------------#

ucf101_nvgesture_rgb

# HPS 
#python3 main.py --dataset "UCF101_NVGesture_rgb" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0000_sgd" -tmm "full_custom" -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations"  -imt "False"
# R212
#python3 main.py --dataset "UCF101_NVGesture_rgb" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0000_sgd" -tmm "full_custom" -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 8000 -eoi "iterations"  -imt "True"
# R212
#python3 main.py --dataset "UCF101_NVGesture_rgb" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0000_sgd" -tmm "full_custom" -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 8000 -eoi "iterations"  -imt "True"

# SPS - 0.2
# R212
#python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0000_sgd" -tmm "cross_stitch" -css 0.2 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 100 -eoi "iterations" -imt "True"           
# now
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0000_sgd" -tmm "cross_stitch" -css 0.2 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 1 -eoi "iterations" -imt "True"           
# 
#python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0000_sgd" -tmm "cross_stitch" -css 0.2 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True"           

# SPS - 0.8
# now
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0000_sgd" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 1 -eoi "iterations" -imt "True"           
# now
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0000_sgd" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 5 -eoi "iterations" -imt "True"           

# python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0000_sgd" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           
# python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0201_sgd" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True" 

# LWS
# now
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0000_sgd"  -tmm "lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 1 -eoi "iterations" -imt "True"
# now
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0000_sgd"  -tmm "lws_custom" -lm "dwa_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 100 -eoi "iterations" -imt "True"

#python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0000_sgd"  -tmm "lws_custom" -lm "automatic_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"
#python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0201_sgd"  -tmm "lws_custom" -lm "automatic_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True"

