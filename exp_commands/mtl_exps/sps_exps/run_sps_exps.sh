################################################################################
###                            Experiments Commands                          ###
################################################################################
# READ THIS     :   Here are some examples of the commands to run the scripts.
#                   Later in this file the explanation of the arguments is provide,
#                   in order to create the command that finds your experiment.

############                3D-ResNet-18 (SPS s=0.2)                ############
###----------------------> Commands for UCF101 - IsoGD <---------------------### 
### mtl loss : average 0121
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0121_bs8_it20" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 5000 -eoi "iterations" -imt "True"           

### mtl loss : dwa
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0121_bs8_it20" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : automatic
python3 main.py --dataset "UCF101_IsoGD_rgb"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0121_bs8_it20" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

###--------------------> Commands for UCF101 - NVGesture <--------------------###
### mtl loss : average 0118
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "1" --date "0118_bs8_it20" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.0001 -itr 7000 -eoi "iterations" -imt "True"           

### mtl loss : dwa
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0209_bs8_it30" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : automatic
python3 main.py --dataset "UCF101_NVGesture_rgb"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0209_bs8_it30" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

###-------------> Commands for NTURGBD_ar - NTURGBD_gr_IsoGD_rgb <-------------###
### mtl loss : average 15
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+" -fos 400 -cra "r_three" -opt "Adam" -lrs "StepLR" --split "train_val_test" --device "1" --date "0115_bs8_it20" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "True"           

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0209_bs8_it30" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : automatic 15
python3 main.py --dataset "NTURGBD_ar_IsoGD_rgb+"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "1" --date "0115_bs8_it20" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 1000 -eoi "iterations" -imt "True"           

###-----------> Commands for NTURGBD_ar - NTURGBD_gr_NVGesture_rgb <-----------###
### mtl loss : average
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+" -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0209_bs8_it30" -tmm "cross_stitch" -css 0.8 -lm "average" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : dwa
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0209_bs8_it30" -tmm "cross_stitch" -css 0.8 -lm "dwa" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

### mtl loss : automatic
python3 main.py --dataset "NTURGBD_ar_NVGesture_rgb+"  -fos 400 -cra "r_three" -opt "Adam" --split "train_val_test" --device "0" --date "0209_bs8_it30" -tmm "cross_stitch" -css 0.8 -lm "automatic" --standard_or_multitask_train "multitask" --standard_or_multitask_model "multitask" -mn "resnet_18" --pretrained_or_simple_model "pretrained_Kinetics_r3d18" -lr 0.001 -itr 10000 -eoi "iterations" -imt "False"           

################################################################################
###                            Argument Explaination                         ###
################################################################################

'-bs','--batch_size' (int) : default=8, help='choose the batch size'
'-fpc','--frames_per_clip' (int) : default=32, help='choose the frames per video clip'
'-dts','--dataset' (str) :  default="UCF101", help='choose dataset'
'-spl','--split' (str) : default="train_test", help='choose split of the dataset'
'-dvc','--device' (str) : default="3", help='choose deivice'
'-dt','--date' (str) : default="0625", help='date to save the file'
'-somt','--standard_or_multitask_train' (str) :  default="standard", help='choose between standard or multitask training'
'-somm','--standard_or_multitask_model' (str) :  default="standard", help='choose between standard or multitask model'
'-mn','--model_name' (str) : default="resnet", help='choose the model name'
'-posm','--pretrained_or_simple_model' (str) : default="simple", help='choose between pretrained or simple model'
'-tsk','--task' (int) :  default=0, help='choose task'
'-ep','--epochs' (int) : default=20, help='choose the epochs for training'
'-lr','--learning_rate' (float) :  default=0.01, help='choose the learning rate for training'
'-ers','--early_stopping' (int) : default=5, help='choose the epochs for early stopping'
'-itr','--iterations' (int) : default=2000, help='choose the iterations to check'
'-itre','--iteration_eval' (int) : default=20, help='choose the iteration where the model will be checked'
'-eoi','--epochs_or_iterations' (str) : default="epochs", help='choose epochs or iterations for training'
'-tmm','--training_multitask_method' (str) : default="lws", help='choose multitask method for training'

'-lm','--loss_method' (str) :  default='average', help='choose the loss method for multitask training'
'-css','--cross_stitch_sigma' (float) : default=0.2,  help='choose the cross stitch size for multitask training'
'-fl','--frozen_layers' (int) : default=3, help='choose the number of frozen layers for multitask training'
'-imt','--in_media_train' (str) :  default='False', help='choose if the model is trained in media'
'-ptp','--path_to_pretrained' (str) : default="", help='choose the path to the pretrained model'

'-fos','--four_or_seven' (int) : default=400, help='choose the pretrained model Kinetics-400 or Kinetics-700'
'-cra','--choose_resnet_architecture' (str) : default='r_one', help='choose the resnet architecture to train'

'-ift','--is_first_train' (str) : default='True', help='choose if the model is trained for the first time'
'-pmn','--pretrained_model_name' (str) : default='no_pretrained', help='choose the pretrained model name'
 
