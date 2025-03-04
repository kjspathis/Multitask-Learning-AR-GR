#----------------------------------------------------------------------------------#
Device 0 


#----------------------------------------------------------------------------------#
Device 1 

lws_2   

#----------------------------------------------------------------------------------#
Device 2 


#----------------------------------------------------------------------------------#
Device 3 

sps_iso_dwa8 
sps_iso_aut8 

halki - 

hps_nvg_dwa
hps_nvg_aut

#----------------------------------------------------------------------------------#
#-------------------------- All the experiments left ------------------------------#
#----------------------------------------------------------------------------------#

####################################################################################
###### Hard Parameter Sharing ######################################################
###-------------> Commands for NTURGBD_ar - NTURGBD_gr_IsoGD_rgb <-------------###
### mtl loss : average
#python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0108_bs8_it30" -tmm "full_custom" -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations"  -imt "False"

### mtl loss : dwa maybe more
#python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0223_sgd" -tmm "full_custom" -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 10000 -eoi "iterations"  -imt "True"

### mtl loss : automatic maybe more
#python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0223_sgd" -tmm "full_custom" -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.000001 -itr 1000 -eoi "iterations"  -imt "True"

###-----------> Commands for NTURGBD_ar - NTURGBD_gr_NVGesture_rgb <-----------###
### mtl loss : average
#python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0226_sgd" -tmm "full_custom" -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations"  -imt "False"

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0226_sgd" -tmm "full_custom" -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations"  -imt "True"

### mtl loss : automatic
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "2" --date "0226_sgd" -tmm "full_custom" -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations"  -imt "True"

####################################################################################
###### Soft Parameter Sharing ###### s = 0.2 #######################################
### mtl loss : average 15
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.2 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.2 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : automatic 15
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.2 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

###-----------> Commands for NTURGBD_ar - NTURGBD_gr_NVGesture_rgb <-----------###
### mtl loss : average
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.2 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.2 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : automatic
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.2 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

####################################################################################
###### Soft Parameter Sharing ###### s = 0.8 #######################################
###-------------> Commands for NTURGBD_ar - NTURGBD_gr_IsoGD_rgb <-------------###
### mtl loss : average 15
#python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_three" -opt "Adam" -lrs "StepLR" --split "train_val_test" --device "1" --date "0115_bs8_it20" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "True"           

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0226_sgd" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True"           

### mtl loss : automatic 15
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "3" --date "0226_sgd" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 5000 -eoi "iterations" -imt "True"           

###-----------> Commands for NTURGBD_ar - NTURGBD_gr_NVGesture_rgb <-----------###
### mtl loss : average
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0226_sgd" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 8000 -eoi "iterations" -imt "True"           

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 8000 -eoi "iterations" -imt "True"           

### mtl loss : automatic
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0226_sgd" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 5000 -eoi "iterations" -imt "True"           

####################################################################################
###### Learned Weight Sharing ######################################################
###-------------> Commands for NTURGBD_ar - NTURGBD_gr_IsoGD_rgb <-------------###
### mtl loss : average
#python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0504_bs8_it30"  -tmm "lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"

### mtl loss : dwa
# python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0223_sgd"  -tmm "lws_custom" -lm "dwa_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 5000 -eoi "iterations" -imt "True"

### mtl loss : automatic
# python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "0" --date "0223_sgd"  -tmm "lws_custom" -lm "automatic_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.00001 -itr 10000 -eoi "iterations" -imt "True"

###-----------> Commands for NTURGBD_ar - NTURGBD_gr_NVGesture_rgb <-----------###
### mtl loss : average
#python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0504_bs8_it30"  -tmm "lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0223_sgd"  -tmm "lws_custom" -lm "dwa_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 5000 -eoi "iterations" -imt "True"

### mtl loss : automatic
# python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_two" -opt "SGD" --split "train_val_test" --device "1" --date "0223_sgd"  -tmm "lws_custom" -lm "automatic_lws" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 10000 -eoi "iterations" -imt "True"

hps_nvg_avg
hps_nvg_dwa
hps_nvg_aut

sps_iso_avg2
sps_iso_dwa2
sps_iso_aut2

sps_iso_avg8
sps_iso_dwa8
sps_iso_aut8

sps_nvg_avg2
sps_nvg_dwa2
sps_nvg_aut2

sps_nvg_avg8
sps_nvg_dwa8
sps_nvg_aut8


