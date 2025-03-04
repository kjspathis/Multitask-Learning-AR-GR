from argparse import ArgumentParser
import os
import sys
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
#from tqdm import trange
# import torchvision

# import torch.multiprocessing as mp
# from torch.utils.data.distributed import DistributedSampler
# from torch.nn.parallel import DistributedDataParallel as DDP
# from torch.distributed import init_process_group, destroy_process_group
# import os


#_____________________________________________ Utils Libraries Load ______________________________________________________________#
from utils.utils import count_parameters
# from load_ucf101 import ucf101_custom_collate, ucf101_custom_train_test_split, ucf101_custom_train_val_test_split
# from load_ucf101_custom import ucf101_custom_train_val_test_load 

#_____________________________________________ Datasets Libraries Load ______________________________________________________________#
from dataloaders.standard.load_ucf101_custom import ucf101_custom_train_test_load
from dataloaders.standard.load_nturgbd import nturgbd_train_test_load
from dataloaders.standard.load_isogd import isogd_custom_train_val_test_split, IsoGD
from dataloaders.standard.load_nturgbd_gr_isogd_rgb import nturgbd_gr_isogd_rgb_custom_train_val_test_split, nturgbd_gr_isogd_rgb_custom_train_val_test_split_overlap
from dataloaders.standard.load_nvgesture import nvgesture_train_test_load
from dataloaders.standard.load_nturgbd_gr_nvgesture_rgb import nturgbd_gr_nvgesture_rgb_custom_train_val_test_split, nturgbd_gr_nvgesture_rgb_custom_train_val_test_split_overlap
from dataloaders.standard.load_cross_data import UCF101DropAudio, CrossDataDataset
from dataloaders.standard.dataset_periter import DatasetPerIter

#_____________________________________________ Multitask Datasets Libraries Load ______________________________________________________________#
from dataloaders.multitask.mtl_dataset import heterogeneous_dict_collate, MultitaskProductDataset, MultitaskSequentialDataset
from dataloaders.multitask.mtl_dataset_periter import MultitaskProductDatasetPerIter, MultitaskSequentialDatasetPerIter, MultitaskEvaluationDatasetPerIter, MultitaskTrainDatasetPerIter, multidicts_collate_fn
from dataloaders.multimodal.multimodal_rgbd import MultiModalDatasetPerIter, rgbd_custom_train_val_test_split

from dataloaders.multitask.mtl_ucf101_dataset_custom import seperate_UCF101_in_tasks_paper, seperate_UCF101_in_tasks_custom, ucf101_get_all_task_sets
from dataloaders.multitask.mtl_isogd_dataset import isogd_seperate_in_tasks_custom, isogd_get_all_task_sets
from dataloaders.multitask.mtl_nturgbd import seperate_NTURGBD_in_argr_tasks, seperate_NTURGBD_in_ar_subtasks, nturgbd_get_all_task_sets

#_____________________________________________ Models Libraries Load ______________________________________________________________#
from models.baseline.basic_c3d import C3D
from models.baseline.basic_convlstm import ConvLSTM3DModel
from models.baseline.basic_resnet import Convolution3D, BasicBlock, Bottleneck, BasicStem, ResNet
from models.baseline.basic_resnet400 import generate_resnets400
from models.baseline.basic_resnet700 import generate_model
from models.baseline.pretrained_resnet import PreTrainedResNetVideo, PreTrainedR3D18, PreTrainedR2Plus1D18
from models.baseline.pretrained_resnet400 import PreTrainedResNetVideo400
from models.baseline.pretrained_resnet700 import PreTrainedResNetVideo700
from models.baseline.pretrained_resnet400fl3 import PreTrainedResNetVideo400FL3

#_____________________________________________ MultiTL Models Libraries Load ______________________________________________________________#
from models.multitransfer.multitl_resnet import ResNetVideoMultiTransfer
from models.multitransfer.multitl_preresnet import PretrainedResNetVideoMultiTransfer

#_____________________________________________ Multimodal Models Libraries Load ______________________________________________________________#
from models.multimodal.multimodal_convlstm import ConvLSTM3DMultimodal
from models.multimodal.multimodal_mtl_hps_convlstm import HPSConvLSTM3DMultimodal
from models.multimodal.multimodal_resnet import ResNetMultimodal
from models.multimodal.multimodal_preresnet import PreTrainedResNetVideoMultimodal
from models.multimodal.multimodal_resnet700 import generate_model_multimodal
from models.multimodal.multimodal_preresnet700 import PreTrainedResNetVideoMultimodal700

#_____________________________________________ Multitask Models Libraries Load ______________________________________________________________#
from models.multitask.learned_weight_sharing.lws_resnet import LearnedSharingResNet, FullSharingResNet
from models.multitask.learned_weight_sharing.lws_pretrained_resnet import PreTrainedR3D18LWS
from models.multitask.learned_weight_sharing.lws_pretrained_resnet400 import LWSPretrainedResNet400
from models.multitask.learned_weight_sharing.lws_pretrained_resnet400fl3 import LWSPretrainedResNet400FL3
from models.multitask.learned_weight_sharing.lws_convlstm import ConvLSTM3DMultitaskLWS
from models.multitask.learned_weight_sharing.lws_c3d import C3DLWS
from models.multitask.learned_weight_sharing.lws_preresnet_multimodal import PreTrainedR3D18LWS_Multimodal
from models.multitask.hard_parameter_sharing.hard_parameter_sharing import HardParameterSharingMTLModel, HPSResNet, HPSPretrainedResNet, HPSConvLSTM3D, HPSC3D, HPSPretrainedResNetMultimodal
from models.multitask.hard_parameter_sharing.hps400 import HPSPretrainedResNet400
from models.multitask.hard_parameter_sharing.hps400fl3 import HPSPretrainedResNet400FL3
from models.multitask.hard_parameter_sharing.hps700 import HPSPretrainedResNet700
from models.multitask.cross_stitch.cross_stitch_resnet import CrossStitchResNetVideo
from models.multitask.cross_stitch.cross_stitch_pretrained_resnet import CrossStitchPretrainedResNetVideo
from models.multitask.cross_stitch.cross_stitch_pretrained_resnet400 import CrossStitchPretrainedResNet400
from models.multitask.cross_stitch.cross_stitch_pretrained_resnet400fl3 import CrossStitchPretrainedResNet400FL3
from models.multitask.cross_stitch.cross_stitch_convlstm import CrossStitchConvLSTM3DModel
from models.multitask.cross_stitch.cross_stitch_c3d import CrossStitchC3D
from models.multitask.cross_stitch.cross_stitch_preresnet_multimodal import CrossStitchPretrainedResNetVideoMultimodal
from models.multitask.many_task_learning.matl_resnet import MaTLResnet
from models.multitask.many_task_learning.matl_pretrained_resnet import MaTLPretrainedResnetVideo
from models.multitask.many_task_learning.matl_pretrained_resnet400 import MaTLPretrainedResNet400
from models.multitask.many_task_learning.matl_pretrained_resnet400fl3 import MaTLPretrainedResNet400FL3

#_____________________________________________ Training Libraries Load ______________________________________________________________#
from trainers.standard_training import TrainTestLoop, standard_model_training, model_train_val_loop, standard_model_evaluation
#from trainers.mtl_training import accuracy, multitask_model_train_test, multitask_model_train_val_loop, multitask_model_evaluation   
from trainers.mtl_training import accuracy, multitask_model_train_val_loop_lws, multitask_model_train_val_loop_full, multitask_model_evaluation, multitask_model_train_val_loop

from trainers.standard_training_periter import TrainerBaseline

# from trainers.mtl_training_periter import TrainerMTLLWS, TrainerMTLLWSTVT, TrainerMTLLWSCustomTVT, TrainerMTLLWSCustom
# from trainers.mtl_training_periter import TrainerMTLFull, TrainerMTLFullCustom, TrainerMTLFullCustomTVT
# from trainers.mtl_training_periter import TrainerMTLCrossStitch, TrainerMTLCrossStitchTVT
# from trainers.mtl_training_periter import TrainerMTLMultimodalTVT

from trainers.mtl_trainiter_lws import TrainerMTLLWSTVT, TrainerMTLLWS
from trainers.mtl_trainiter_lws_mtlloss import TrainerMTLLWSCustomTVT, TrainerMTLLWSCustom
from trainers.mtl_trainiter_full import TrainerMTLFullCustomTVT, TrainerMTLFullCustom 
from trainers.mtl_trainiter_cross_stitch import TrainerMTLCrossStitchTVT, TrainerMTLCrossStitch
from trainers.mtl_trainiter_multimodal import TrainerMultimodalTVT
from trainers.mtl_trainiter_multimodal_mtl_full import TrainerMTLMultimodalTVT_FullMTL
from trainers.mtl_trainiter_lws_multimodal import TrainerMTLLWSCustomTVT_Multimodal, TrainerMTLLWSTVT_Multimodal
#from trainers.mtl_trainiter_lws_mtlloss_multimodal import TrainerMTLLWSCustomTVT_Multimodal


from get_results import GetResultFromTrainedModel


################################################################################################################################################
"""                                                    Arguments for ArgumentParser                                                          """
################################################################################################################################################

parser = ArgumentParser()

parser.add_argument('-bs', '--batch_size', default=8, type=int, help='choose the batch size')
parser.add_argument('-fpc', '--frames_per_clip', default=32, type=int, help='choose the frames per video clip')
parser.add_argument('-dts', '--dataset', default="UCF101", type=str, help='choose dataset')
parser.add_argument('-spl', '--split', default="train_test", type=str, help='choose split of the dataset')
parser.add_argument('-dvc', '--device', default="3", type=str, help='choose deivice')
parser.add_argument('-dt', '--date', default="0625", type=str, help='date to save the file')
parser.add_argument('-somt', '--standard_or_multitask_train', default="standard", type=str, help='choose between standard or multitask training')
parser.add_argument('-somm', '--standard_or_multitask_model', default="standard", type=str, help='choose between standard or multitask model')
parser.add_argument('-mn', '--model_name', default="resnet", type=str, help='choose the model name')
parser.add_argument('-posm', '--pretrained_or_simple_model', default="simple", type=str, help='choose between pretrained or simple model')
parser.add_argument('-tsk', '--task', default=0, type=int, help='choose task')
parser.add_argument('-ep', '--epochs', default=20, type=int, help='choose the epochs for training')
parser.add_argument('-lr', '--learning_rate', default=0.01, type=float, help='choose the learning rate for training')
parser.add_argument('-lrs', '--learning_rate_scheduler', default="NoLRS", type=str, help='choose the learning rate scheduler for training')
parser.add_argument('-ers', '--early_stopping', default=5, type=int, help='choose the epochs for early stopping')
parser.add_argument('-itr', '--iterations', default=2000, type=int, help='choose the iterations to check')
parser.add_argument('-itre', '--iteration_eval', default=20, type=int, help='choose the iteration where the model will be checked')
parser.add_argument('-eoi', '--epochs_or_iterations', default="epochs", type=str, help='choose epochs or iterations for training')
parser.add_argument('-tmm', '--training_multitask_method', default="lws", type=str, help='choose multitask method for training')
parser.add_argument('-opt', '--optimizer', default='Adam', type=str, help='choose an optimizer')

parser.add_argument('-lm', '--loss_method', default='average', type=str, help='choose the loss method for multitask training')
parser.add_argument('-css', '--cross_stitch_sigma', default=0.2, type=float, help='choose the cross stitch size for multitask training')
parser.add_argument('-fl', '--frozen_layers', default=3, type=int, help='choose the number of frozen layers for multitask training')
parser.add_argument('-imt', '--in_media_train', default='False', type=str, help='choose if the model is trained in media')
parser.add_argument('-ptp', '--path_to_pretrained', default="", type=str, help='choose the path to the pretrained model')

parser.add_argument('-fos', '--four_or_seven', default=400, type=int, help='choose the pretrained model Kinetics-400 or Kinetics-700')
parser.add_argument('-cra', '--choose_resnet_architecture', default='r_one', type=str, help='choose the resnet architecture to train')

parser.add_argument('-ift', '--is_first_train', default='True', type=str, help='choose if the model is trained for the first time')
parser.add_argument('-pmn', '--pretrained_model_name', default='no_pretrained', type=str, help='choose the pretrained model name')

parser.add_argument('-tor', '--train_or_results', default='train', type=str, help='choose if the model will be trained or if you will test it')

args = parser.parse_args()

batch_size = args.batch_size
frames_per_clip = args.frames_per_clip
dataset_chooser = args.dataset
split_chooser = args.split
device_num = args.device
date = args.date
standard_or_multitask_train = args.standard_or_multitask_train
standard_or_multitask_model = args.standard_or_multitask_model
model_name = args.model_name
pretrained_or_simple_model = args.pretrained_or_simple_model
task = args.task
epochs = args.epochs
lr = args.learning_rate
lr_scheduler = args.learning_rate_scheduler
early_stopping = args.early_stopping
iterations = args.iterations
iteration_eval = args.iteration_eval
epochs_or_iterations = args.epochs_or_iterations
training_multitask_method = args.training_multitask_method
optimizer = args.optimizer
loss_method = args.loss_method
cross_stitch_sigma = args.cross_stitch_sigma
frozen_layers = args.frozen_layers
in_media_train = args.in_media_train
path_to_pretrained = args.path_to_pretrained
is_first_train = args.is_first_train
pretrained_model_name = args.pretrained_model_name
four_or_seven = args.four_or_seven
choose_resnet_architecture = args.choose_resnet_architecture
train_or_results = args.train_or_results

################################################################################################################################################
"""                                                        Define the device                                                                 """
################################################################################################################################################

import torch
is_cuda = torch.cuda.is_available()
print(torch.cuda.device_count())

if is_cuda:
    device = torch.device("cuda:"+device_num)
    print("GPU is available")
else:
    device = torch.device("cpu")
    print("GPU not available, CPU used")
print(device)


################################################################################################################################################
################################################################################################################################################
"""                                 Load the dataset & Choose between standard or multitask training                                         """
################################################################################################################################################
################################################################################################################################################

###################################################################################################################################################
#_________________________________________________________ Standard Training _____________________________________________________________________#
###################################################################################################################################################
if standard_or_multitask_train == "standard" :
    #---------------------------------------------------------- UCF 101 --------------------------------------------------------------------#
    if dataset_chooser == "UCF101":
        ucf101_batch_size = batch_size
        if split_chooser == "train_test":
            
            #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/" 
            ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed
            
            ucf101_trainset, ucf101_testset = ucf101_custom_train_test_load(path_to_dataset=ucf101_path_to_videos)

            print("The UCF101 trainset length is:",len(ucf101_trainset))
            print("The UCF101 testset length is:",len(ucf101_testset))
            print("The UCF101 trainset and testset were build successfully!")

            if epochs_or_iterations == "epochs":
                trainloader = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)

                trainloader_tobe_sampled = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(trainloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
            
            elif epochs_or_iterations == "iterations":
                ucf101_trainset_periter = DatasetPerIter(ucf101_trainset)
                
                trainloader = DataLoader(ucf101_trainset_periter, batch_size=ucf101_batch_size, shuffle=False)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)
                
                testloader_tobe_sampled = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(testloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
            
            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> split_chooser -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 169")
                sys.exit()

        elif split_chooser == "train_val_test":
            #_________________ Simple Baseline Training _________________#
            # FRAMES_PER_CLIP = 30
            # HEIGHT, WIDTH = 169, 169
            # PRETRAINED_OR_SIMPLE = "simple"

            #_________________ Pretrained Training _________________#
            #FRAMES_PER_CLIP = 32
            HEIGHT, WIDTH = 112, 112
            PRETRAINED_OR_SIMPLE = "pretrained"

            #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/" 
            ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed

            ucf101_trainset, ucf101_validset = ucf101_custom_train_test_load(
                path_to_dataset=ucf101_path_to_videos,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            _, ucf101_testset = ucf101_custom_train_test_load(
                path_to_dataset=ucf101_path_to_videos,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            
            print("The UCF101 trainset length is:",len(ucf101_trainset))
            print("The UCF101 validset length is:",len(ucf101_validset))
            print("The UCF101 testset length is:",len(ucf101_testset))
            print("The UCF101 trainset, validset, testset were build successfully!")

            if epochs_or_iterations == "epochs":
                trainloader = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                valloader = DataLoader(ucf101_validset, batch_size=ucf101_batch_size, shuffle=True)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)

                trainloader_tobe_sampled = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(trainloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
            
            elif epochs_or_iterations == "iterations":
                ucf101_trainset_periter = DatasetPerIter(ucf101_trainset)
                
                trainloader = DataLoader(ucf101_trainset_periter, batch_size=ucf101_batch_size, shuffle=False)
                valloader = DataLoader(ucf101_validset, batch_size=ucf101_batch_size, shuffle=True)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)

                testloader_tobe_sampled = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(testloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
                            
            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> split_chooser -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 208")
                sys.exit()


        else:
            print("Wrong split_chooser input for [standard -> UCF101 -> split_chooser]! Options are: train_test or train_val_test")
            sys.exit()

    #---------------------------------------------------------- NTURGBD 120 --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD":
        nturgbd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        # nturgbd_path_to_videos = "/gpu-data2/test/NTURGBD_ttpre_temponly/"
        
        nturgbd_trainset, nturgbd_validset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, nturgbd_testset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NTU-RGB+D trainset length is:",len(nturgbd_trainset))
        print("The NTU-RGB+D validset length is:",len(nturgbd_validset))
        print("The NTU-RGB+D testset length is:",len(nturgbd_testset))
        print("The NTU-RGB+D trainset, validset, testset were build successfully!")
        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nturgbd_trainset, batch_size=nturgbd_batch_size, shuffle=True)
            valloader = DataLoader(nturgbd_validset, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset, batch_size=nturgbd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nturgbd_trainset, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nturgbd_trainset_periter = DatasetPerIter(nturgbd_trainset)
            
            trainloader = DataLoader(nturgbd_trainset_periter, batch_size=nturgbd_batch_size, shuffle=False)
            valloader = DataLoader(nturgbd_validset, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset, batch_size=nturgbd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nturgbd_testset, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> NTU-RGB+D -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()

    #---------------------------------------------------------- IsoGD RGD Data --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_rgb":
        isogd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")

        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            isogd_trainset_periter = DatasetPerIter(isogd_trainset)
            
            trainloader = DataLoader(isogd_trainset_periter, batch_size=isogd_batch_size, shuffle=False)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()
    
    #---------------------------------------------------------- IsoGD Depth Data --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_depth":
        isogd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/depth/"       # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/depth/"           # preprocessed

        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")

        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            isogd_trainset_periter = DatasetPerIter(isogd_trainset)
            
            trainloader = DataLoader(isogd_trainset_periter, batch_size=isogd_batch_size, shuffle=False)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 291")
            sys.exit()

    #---------------------------------------------------------- NVGesture RGD Data --------------------------------------------------------------------#
    elif dataset_chooser == "NVGesture_rgb":
        nvgesture_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed
        
        nvgesture_trainset, nvgesture_validset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        _, nvgesture_testset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NVGesture trainset length is:",len(nvgesture_trainset))
        print("The NVGesture validset length is:",len(nvgesture_validset))
        print("The NVGesture testset length is:",len(nvgesture_testset))
        print("The NVGesture trainset, validset, testset were build successfully!")

        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nvgesture_trainset_periter = DatasetPerIter(nvgesture_trainset)
            
            trainloader = DataLoader(nvgesture_trainset_periter, batch_size=nvgesture_batch_size, shuffle=False)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()
    
    #---------------------------------------------------------- NVGesture RGD Data --------------------------------------------------------------------#
    elif dataset_chooser == "NVGesture_depth":
        nvgesture_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/depth/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/depth/"         # preprocessed
        
        nvgesture_trainset, nvgesture_validset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        _, nvgesture_testset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NVGesture trainset length is:",len(nvgesture_trainset))
        print("The NVGesture validset length is:",len(nvgesture_validset))
        print("The NVGesture testset length is:",len(nvgesture_testset))
        print("The NVGesture trainset, validset, testset were build successfully!")

        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nvgesture_trainset_periter = DatasetPerIter(nvgesture_trainset)
            
            trainloader = DataLoader(nvgesture_trainset_periter, batch_size=nvgesture_batch_size, shuffle=False)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()

    #---------------------------------------------------------- UCF101 - IsoGD RGB --------------------------------------------------------------------#
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        cross_data_batch_size = batch_size

        print("Loading the UCF101 dataset ...")
        
        #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/" 
        ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed 
        ucf101_trainset, ucf101_validset = ucf101_custom_train_test_load(path_to_dataset=ucf101_path_to_videos)
        _, ucf101_testset = ucf101_custom_train_test_load(path_to_dataset=ucf101_path_to_videos)
        
        print("The UCF101 trainset length is:",len(ucf101_trainset))
        print("The UCF101 validset length is:",len(ucf101_validset))
        print("The UCF101 testset length is:",len(ucf101_testset))
        print("The UCF101 trainset, validset, testset were build successfully!")

        print("Loading the IsoGD dataset ...")
        
        isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"
        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(path_to_dataset=isogd_path_to_videos)
        
        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")

        cross_data_trainset = CrossDataDataset(datasets=[ucf101_trainset, isogd_trainset])
        cross_data_valset = CrossDataDataset(datasets=[ucf101_validset, isogd_validset])
        cross_data_testset = CrossDataDataset(datasets=[ucf101_testset, isogd_testset])

        print("The CrossData trainset length is:",len(cross_data_trainset))
        print("The CrossData validset length is:",len(cross_data_valset))
        print("The CrossData testset length is:",len(cross_data_testset))
        print("The CrossData trainset, validset, testset were build successfully!")

        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            trainloader_tobe_sampled = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            cross_data_trainset_periter = DatasetPerIter(cross_data_trainset)
            
            trainloader = DataLoader(cross_data_trainset_periter, batch_size=cross_data_batch_size, shuffle=False)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            testloader_tobe_sampled = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101_IsoGD_rgb -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 360")
            sys.exit()
    
    #---------------------------------------------------------- NTURGBD 120 Action Classes --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_ar":
        nturgbd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        # nturgbd_path_to_videos = "/gpu-data2/test/NTURGBD_ttpre_temponly/"
        
        nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes = seperate_NTURGBD_in_argr_tasks()

        nturgbd_train_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="train", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip, 
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_valid_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_test_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_trainset_ar = nturgbd_train_subsets_per_task[0]
        nturgbd_validset_ar = nturgbd_valid_subsets_per_task[0]
        nturgbd_testset_ar = nturgbd_test_subsets_per_task[0]
        
        print("The NTU-RGB+D trainset length is:",len(nturgbd_trainset_ar))
        print("The NTU-RGB+D validset length is:",len(nturgbd_validset_ar))
        print("The NTU-RGB+D testset length is:",len(nturgbd_testset_ar))
        print("The NTU-RGB+D trainset, validset, testset were build successfully!")
        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nturgbd_trainset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            valloader = DataLoader(nturgbd_validset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nturgbd_trainset_periter = DatasetPerIter(nturgbd_trainset_ar)
            
            trainloader = DataLoader(nturgbd_trainset_periter, batch_size=nturgbd_batch_size, shuffle=False)
            valloader = DataLoader(nturgbd_validset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> NTU-RGB+D -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()

    #---------------------------------------------------------- NTURGBD_gr - IsoGD RGB --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_gr_IsoGD_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        cross_data_trainset, cross_data_valset, cross_data_testset = nturgbd_gr_isogd_rgb_custom_train_val_test_split(
            path_to_ds_nturgbd=nturgbd_path_to_videos,
            path_to_ds_isogd=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        print("The CrossData total trainset length is:",len(cross_data_trainset))
        print("The CrossData total valset length is:",len(cross_data_valset))
        print("The CrossData total testset length is:",len(cross_data_testset))
        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            trainloader_tobe_sampled = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            cross_data_trainset_periter = DatasetPerIter(cross_data_trainset)
            
            trainloader = DataLoader(cross_data_trainset_periter, batch_size=cross_data_batch_size, shuffle=False)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            # print("The CrossData total trainloader length is:",len(cross_data_total_trainloader))
            # print("The CrossData total valloader length is:",len(cross_data_total_valloader))
            # print("The CrossData total testloader length is:",len(cross_data_total_testloader))

            testloader_tobe_sampled = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101_IsoGD_rgb -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 360")
            sys.exit()
    
    #---------------------------------------------------------- NTURGBD_gr - NVGesture RGB --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_gr_NVGesture_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed
        
        cross_data_trainset, cross_data_valset, cross_data_testset = nturgbd_gr_nvgesture_rgb_custom_train_val_test_split(
            path_to_ds_nturgbd=nturgbd_path_to_videos,
            path_to_ds_nvgesture=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The CrossData total trainset length is:",len(cross_data_trainset))
        print("The CrossData total valset length is:",len(cross_data_valset))
        print("The CrossData total testset length is:",len(cross_data_testset))
        

        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            trainloader_tobe_sampled = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            cross_data_trainset_periter = DatasetPerIter(cross_data_trainset)
            
            trainloader = DataLoader(cross_data_trainset_periter, batch_size=cross_data_batch_size, shuffle=False)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            # print("The CrossData total trainloader length is:",len(cross_data_total_trainloader))
            # print("The CrossData total valloader length is:",len(cross_data_total_valloader))
            # print("The CrossData total testloader length is:",len(cross_data_total_testloader))

            testloader_tobe_sampled = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101_IsoGD_rgb -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 360")
            sys.exit()
    
    #TODO: DATE 1003 Add elif option for IsoGD_rgb and IsoGD_depth
    else:
        print("Wrong dataset_chooser input for [standard -> dataset_chooser]! Options are: UCF101 or IsoGD or Cross Data! \n Check line 365")
        sys.exit()

###################################################################################################################################################
#_____________________________________________________ MultiStep Transfer Learning _______________________________________________________________#
###################################################################################################################################################
elif standard_or_multitask_train == "multistep_tl" :
    #---------------------------------------------------------- UCF 101 --------------------------------------------------------------------#
    if dataset_chooser == "UCF101":
        ucf101_batch_size = batch_size
        if split_chooser == "train_test":
            
            #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/" 
            ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed
            
            ucf101_trainset, ucf101_testset = ucf101_custom_train_test_load(path_to_dataset=ucf101_path_to_videos)

            print("The UCF101 trainset length is:",len(ucf101_trainset))
            print("The UCF101 testset length is:",len(ucf101_testset))
            print("The UCF101 trainset and testset were build successfully!")

            if epochs_or_iterations == "epochs":
                trainloader = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)

                trainloader_tobe_sampled = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(trainloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
            
            elif epochs_or_iterations == "iterations":
                ucf101_trainset_periter = DatasetPerIter(ucf101_trainset)
                
                trainloader = DataLoader(ucf101_trainset_periter, batch_size=ucf101_batch_size, shuffle=False)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)
                
                testloader_tobe_sampled = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(testloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
            
            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> split_chooser -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 169")
                sys.exit()

        elif split_chooser == "train_val_test":
            #_________________ Simple Baseline Training _________________#
            # FRAMES_PER_CLIP = 30
            # HEIGHT, WIDTH = 169, 169
            # PRETRAINED_OR_SIMPLE = "simple"

            #_________________ Pretrained Training _________________#
            #FRAMES_PER_CLIP = 32
            HEIGHT, WIDTH = 112, 112
            PRETRAINED_OR_SIMPLE = "pretrained"

            #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/" 
            ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed

            ucf101_trainset, ucf101_validset = ucf101_custom_train_test_load(
                path_to_dataset=ucf101_path_to_videos,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            _, ucf101_testset = ucf101_custom_train_test_load(
                path_to_dataset=ucf101_path_to_videos,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            
            print("The UCF101 trainset length is:",len(ucf101_trainset))
            print("The UCF101 validset length is:",len(ucf101_validset))
            print("The UCF101 testset length is:",len(ucf101_testset))
            print("The UCF101 trainset, validset, testset were build successfully!")

            if epochs_or_iterations == "epochs":
                trainloader = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                valloader = DataLoader(ucf101_validset, batch_size=ucf101_batch_size, shuffle=True)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)

                trainloader_tobe_sampled = DataLoader(ucf101_trainset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(trainloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
            
            elif epochs_or_iterations == "iterations":
                ucf101_trainset_periter = DatasetPerIter(ucf101_trainset)
                
                trainloader = DataLoader(ucf101_trainset_periter, batch_size=ucf101_batch_size, shuffle=False)
                valloader = DataLoader(ucf101_validset, batch_size=ucf101_batch_size, shuffle=True)
                testloader = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)

                testloader_tobe_sampled = DataLoader(ucf101_testset, batch_size=ucf101_batch_size, shuffle=True)
                sample = next(iter(testloader_tobe_sampled))
                video, label = sample
                print("The video shape is:",video.shape)
                #print(f"The label is: {label} and the type is {type(label)}")
                            
            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> split_chooser -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 208")
                sys.exit()


        else:
            print("Wrong split_chooser input for [standard -> UCF101 -> split_chooser]! Options are: train_test or train_val_test")
            sys.exit()

    #---------------------------------------------------------- NTURGBD 120 --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD":
        nturgbd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        # nturgbd_path_to_videos = "/gpu-data2/test/NTURGBD_ttpre_temponly/"
        
        nturgbd_trainset, nturgbd_validset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, nturgbd_testset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NTU-RGB+D trainset length is:",len(nturgbd_trainset))
        print("The NTU-RGB+D validset length is:",len(nturgbd_validset))
        print("The NTU-RGB+D testset length is:",len(nturgbd_testset))
        print("The NTU-RGB+D trainset, validset, testset were build successfully!")
        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nturgbd_trainset, batch_size=nturgbd_batch_size, shuffle=True)
            valloader = DataLoader(nturgbd_validset, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset, batch_size=nturgbd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nturgbd_trainset, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nturgbd_trainset_periter = DatasetPerIter(nturgbd_trainset)
            
            trainloader = DataLoader(nturgbd_trainset_periter, batch_size=nturgbd_batch_size, shuffle=False)
            valloader = DataLoader(nturgbd_validset, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset, batch_size=nturgbd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nturgbd_testset, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> NTU-RGB+D -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()

    #---------------------------------------------------------- IsoGD RGD Data --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_rgb":
        isogd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")

        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            isogd_trainset_periter = DatasetPerIter(isogd_trainset)
            
            trainloader = DataLoader(isogd_trainset_periter, batch_size=isogd_batch_size, shuffle=False)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()
    
    #---------------------------------------------------------- IsoGD Depth Data --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_depth":
        isogd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/depth/"       # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/depth/"           # preprocessed

        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")

        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(isogd_trainset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            isogd_trainset_periter = DatasetPerIter(isogd_trainset)
            
            trainloader = DataLoader(isogd_trainset_periter, batch_size=isogd_batch_size, shuffle=False)
            valloader = DataLoader(isogd_validset, batch_size=isogd_batch_size, shuffle=True)
            testloader = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(isogd_testset, batch_size=isogd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The IsoGD video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 291")
            sys.exit()

    #---------------------------------------------------------- NVGesture RGD Data --------------------------------------------------------------------#
    elif dataset_chooser == "NVGesture_rgb":
        nvgesture_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed
        
        nvgesture_trainset, nvgesture_validset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        _, nvgesture_testset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NVGesture trainset length is:",len(nvgesture_trainset))
        print("The NVGesture validset length is:",len(nvgesture_validset))
        print("The NVGesture testset length is:",len(nvgesture_testset))
        print("The NVGesture trainset, validset, testset were build successfully!")

        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nvgesture_trainset_periter = DatasetPerIter(nvgesture_trainset)
            
            trainloader = DataLoader(nvgesture_trainset_periter, batch_size=nvgesture_batch_size, shuffle=False)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()
    
    #---------------------------------------------------------- NVGesture RGD Data --------------------------------------------------------------------#
    elif dataset_chooser == "NVGesture_depth":
        nvgesture_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/depth/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/depth/"         # preprocessed
        
        nvgesture_trainset, nvgesture_validset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        _, nvgesture_testset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NVGesture trainset length is:",len(nvgesture_trainset))
        print("The NVGesture validset length is:",len(nvgesture_validset))
        print("The NVGesture testset length is:",len(nvgesture_testset))
        print("The NVGesture trainset, validset, testset were build successfully!")

        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nvgesture_trainset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nvgesture_trainset_periter = DatasetPerIter(nvgesture_trainset)
            
            trainloader = DataLoader(nvgesture_trainset_periter, batch_size=nvgesture_batch_size, shuffle=False)
            valloader = DataLoader(nvgesture_validset, batch_size=nvgesture_batch_size, shuffle=True)
            testloader = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nvgesture_testset, batch_size=nvgesture_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NVGesture video shape is:",video.shape)
            #print(f"The IsoGD label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> IsoGD -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()

    #---------------------------------------------------------- UCF101 - IsoGD RGB --------------------------------------------------------------------#
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        cross_data_batch_size = batch_size

        print("Loading the UCF101 dataset ...")
        
        #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/" 
        ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed 
        ucf101_trainset, ucf101_validset = ucf101_custom_train_test_load(path_to_dataset=ucf101_path_to_videos)
        _, ucf101_testset = ucf101_custom_train_test_load(path_to_dataset=ucf101_path_to_videos)
        
        print("The UCF101 trainset length is:",len(ucf101_trainset))
        print("The UCF101 validset length is:",len(ucf101_validset))
        print("The UCF101 testset length is:",len(ucf101_testset))
        print("The UCF101 trainset, validset, testset were build successfully!")

        print("Loading the IsoGD dataset ...")
        
        isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"
        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(path_to_dataset=isogd_path_to_videos)
        
        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")

        cross_data_trainset = CrossDataDataset(datasets=[ucf101_trainset, isogd_trainset])
        cross_data_valset = CrossDataDataset(datasets=[ucf101_validset, isogd_validset])
        cross_data_testset = CrossDataDataset(datasets=[ucf101_testset, isogd_testset])

        print("The CrossData trainset length is:",len(cross_data_trainset))
        print("The CrossData validset length is:",len(cross_data_valset))
        print("The CrossData testset length is:",len(cross_data_testset))
        print("The CrossData trainset, validset, testset were build successfully!")

        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            trainloader_tobe_sampled = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            cross_data_trainset_periter = DatasetPerIter(cross_data_trainset)
            
            trainloader = DataLoader(cross_data_trainset_periter, batch_size=cross_data_batch_size, shuffle=False)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            testloader_tobe_sampled = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101_IsoGD_rgb -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 360")
            sys.exit()
    
    #---------------------------------------------------------- NTURGBD 120 Action Classes --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_ar":
        nturgbd_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        # nturgbd_path_to_videos = "/gpu-data2/test/NTURGBD_ttpre_temponly/"
        
        nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes = seperate_NTURGBD_in_argr_tasks()

        nturgbd_train_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="train", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip, 
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_valid_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_test_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_trainset_ar = nturgbd_train_subsets_per_task[0]
        nturgbd_validset_ar = nturgbd_valid_subsets_per_task[0]
        nturgbd_testset_ar = nturgbd_test_subsets_per_task[0]
        
        print("The NTU-RGB+D trainset length is:",len(nturgbd_trainset_ar))
        print("The NTU-RGB+D validset length is:",len(nturgbd_validset_ar))
        print("The NTU-RGB+D testset length is:",len(nturgbd_testset_ar))
        print("The NTU-RGB+D trainset, validset, testset were build successfully!")
        
        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(nturgbd_trainset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            valloader = DataLoader(nturgbd_validset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)

            trainloader_tobe_sampled = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            nturgbd_trainset_periter = DatasetPerIter(nturgbd_trainset_ar)
            
            trainloader = DataLoader(nturgbd_trainset_periter, batch_size=nturgbd_batch_size, shuffle=False)
            valloader = DataLoader(nturgbd_validset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            testloader = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)

            testloader_tobe_sampled = DataLoader(nturgbd_testset_ar, batch_size=nturgbd_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The NTU-RGB+D video shape is:",video.shape)
            #print(f"The NTU-RGB+D label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> NTU-RGB+D -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 252")
            sys.exit()

    #---------------------------------------------------------- NTURGBD_gr - IsoGD RGB --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_gr_IsoGD_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        cross_data_trainset, cross_data_valset, cross_data_testset = nturgbd_gr_isogd_rgb_custom_train_val_test_split(
            path_to_ds_nturgbd=nturgbd_path_to_videos,
            path_to_ds_isogd=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            trainloader_tobe_sampled = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            cross_data_trainset_periter = DatasetPerIter(cross_data_trainset)
            
            trainloader = DataLoader(cross_data_trainset_periter, batch_size=cross_data_batch_size, shuffle=False)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            # print("The CrossData total trainloader length is:",len(cross_data_total_trainloader))
            # print("The CrossData total valloader length is:",len(cross_data_total_valloader))
            # print("The CrossData total testloader length is:",len(cross_data_total_testloader))

            testloader_tobe_sampled = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101_IsoGD_rgb -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 360")
            sys.exit()
    
    #---------------------------------------------------------- NTURGBD_gr - NVGesture RGB --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_gr_NVGesture_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed
        
        cross_data_trainset, cross_data_valset, cross_data_testset = nturgbd_gr_nvgesture_rgb_custom_train_val_test_split(
            path_to_ds_nturgbd=nturgbd_path_to_videos,
            path_to_ds_nvgesture=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        if epochs_or_iterations == "epochs":
            trainloader = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            print("The CrossData total trainloader length is:",len(trainloader))
            print("The CrossData total valloader length is:",len(valloader))
            print("The CrossData total testloader length is:",len(testloader))

            trainloader_tobe_sampled = DataLoader(cross_data_trainset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(trainloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        elif epochs_or_iterations == "iterations":
            cross_data_trainset_periter = DatasetPerIter(cross_data_trainset)
            
            trainloader = DataLoader(cross_data_trainset_periter, batch_size=cross_data_batch_size, shuffle=False)
            valloader = DataLoader(cross_data_valset, batch_size=cross_data_batch_size, shuffle=True)
            testloader = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)

            # print("The CrossData total trainloader length is:",len(cross_data_total_trainloader))
            # print("The CrossData total valloader length is:",len(cross_data_total_valloader))
            # print("The CrossData total testloader length is:",len(cross_data_total_testloader))

            testloader_tobe_sampled = DataLoader(cross_data_testset, batch_size=cross_data_batch_size, shuffle=True)
            sample = next(iter(testloader_tobe_sampled))
            video, label = sample
            print("The video shape is:",video.shape)
            #print(f"The label is: {label} and the type is {type(label)}")
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101_IsoGD_rgb -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 360")
            sys.exit()
    
    #TODO: DATE 1003 Add elif option for IsoGD_rgb and IsoGD_depth
    else:
        print("Wrong dataset_chooser input for [standard -> dataset_chooser]! Options are: UCF101 or IsoGD or Cross Data! \n Check line 365")
        sys.exit()



###################################################################################################################################################
#_________________________________________________________ Multitask Training ____________________________________________________________________#
###################################################################################################################################################
elif standard_or_multitask_train == "multitask" :
    #---------------------------------------------------------- UCF 101 --------------------------------------------------------------------#
    if dataset_chooser == "UCF101" :
        if split_chooser == "train_test":
            
            ucf101_batch_size = batch_size
            #FRAMES_PER_CLIP = 32
            HEIGHT, WIDTH = 196, 196
            SAMPLE_INPUT_SIZE = (ucf101_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

            ucf101_task_seperation, ucf101_task_outputs, ucf101_mapped_classes = seperate_UCF101_in_tasks_paper()

            #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/"     # sorted
            ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed
            
            ucf101_train_subsets_per_task = ucf101_get_all_task_sets(
                num_tasks=len(ucf101_task_seperation.keys()),
                path_to_dataset=ucf101_path_to_videos,
                train_test="train", 
                classes_of_task=ucf101_task_seperation,
                mapped_classes=ucf101_mapped_classes,
                frames_per_clip=frames_per_clip,
                map_class=True
            )
            
            ucf101_test_subsets_per_task = ucf101_get_all_task_sets(
                num_tasks=len(ucf101_task_seperation.keys()),
                path_to_dataset=ucf101_path_to_videos,
                train_test="test", 
                classes_of_task=ucf101_task_seperation,
                mapped_classes=ucf101_mapped_classes,
                frames_per_clip=frames_per_clip,
                map_class=True
            )
            
            print("The UCF101 TASK trainsets and testsets were build successfully!")

            if epochs_or_iterations == "epochs":
                mtl_trainset = MultitaskProductDataset(datasets=ucf101_train_subsets_per_task)
                mtl_testset = MultitaskSequentialDataset(datasets=ucf101_test_subsets_per_task)

                mtl_testloader = DataLoader(mtl_testset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

                mtl_trainloaders = []
                for _ in range(epochs):
                    ucf101_mtl_trainset_helper = MultitaskProductDataset(datasets=ucf101_train_subsets_per_task)
                    ucf101_mtl_trainloaders_helper = DataLoader(ucf101_mtl_trainset_helper, batch_size=ucf101_batch_size, shuffle=False, num_workers=0)
                    mtl_trainloaders.append(ucf101_mtl_trainloaders_helper)

                check_mtl_trainloader = DataLoader(mtl_trainset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            
            elif epochs_or_iterations == "iterations":
                mtl_trainset = MultitaskProductDatasetPerIter(datasets=ucf101_train_subsets_per_task)
                #ucf101_mtl_testset = MultitaskSequentialDataset(datasets=ucf101_test_subsets_per_task)
                mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=ucf101_test_subsets_per_task)

                mtl_trainloader = DataLoader(mtl_trainset, batch_size=ucf101_batch_size, shuffle=False, num_workers=0)
                #ucf101_mtl_testloader = DataLoader(ucf101_mtl_testset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(mtl_testset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 788")
                sys.exit()

        elif split_chooser == "train_val_test":
            ucf101_batch_size = batch_size
            
            #_________________ Simple Baseline Training _________________#
            # FRAMES_PER_CLIP = 30
            # HEIGHT, WIDTH = 169, 169
            # PRETRAINED_OR_SIMPLE = "simple"

            #_________________ Pretrained Training _________________#
            #FRAMES_PER_CLIP = 32
            HEIGHT, WIDTH = 112, 112
            PRETRAINED_OR_SIMPLE = "pretrained"

            SAMPLE_INPUT_SIZE = (ucf101_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

            ucf101_task_seperation, ucf101_task_outputs, ucf101_mapped_classes = seperate_UCF101_in_tasks_paper()

            #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/"     # sorted
            ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed
            
            ucf101_train_subsets_per_task = ucf101_get_all_task_sets(
                num_tasks=len(ucf101_task_seperation.keys()),
                path_to_dataset=ucf101_path_to_videos,
                train_test="train", 
                classes_of_task=ucf101_task_seperation,
                mapped_classes=ucf101_mapped_classes,
                frames_per_clip=frames_per_clip,
                map_class=True
            )
            
            ucf101_valid_subsets_per_task = ucf101_get_all_task_sets(
                num_tasks=len(ucf101_task_seperation.keys()),
                path_to_dataset=ucf101_path_to_videos,
                train_test="test", 
                classes_of_task=ucf101_task_seperation,
                mapped_classes=ucf101_mapped_classes,
                frames_per_clip=frames_per_clip,
                map_class=True
            )
            
            ucf101_test_subsets_per_task = ucf101_get_all_task_sets(
                num_tasks=len(ucf101_task_seperation.keys()),
                path_to_dataset=ucf101_path_to_videos,
                train_test="test", 
                classes_of_task=ucf101_task_seperation,
                mapped_classes=ucf101_mapped_classes,
                frames_per_clip=frames_per_clip,
                map_class=True
            )
            
            print("The UCF101 TASK trainsets, validsets and testsets were build successfully!")

            if epochs_or_iterations == "epochs":
                ucf101_mtl_trainset = MultitaskProductDataset(datasets=ucf101_train_subsets_per_task)
                ucf101_mtl_validset = MultitaskSequentialDataset(datasets=ucf101_valid_subsets_per_task)
                ucf101_mtl_testset = MultitaskSequentialDataset(datasets=ucf101_test_subsets_per_task)

                mtl_validloader = DataLoader(ucf101_mtl_validset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(ucf101_mtl_testset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

                mtl_trainloaders = []
                for _ in range(epochs):
                    ucf101_mtl_trainset_helper = MultitaskProductDataset(datasets=ucf101_train_subsets_per_task)
                    ucf101_mtl_trainloaders_helper = DataLoader(ucf101_mtl_trainset_helper, batch_size=ucf101_batch_size, shuffle=False, num_workers=0)
                    mtl_trainloaders.append(ucf101_mtl_trainloaders_helper)
            
            elif epochs_or_iterations == "iterations":
                if training_multitask_method == "lws":
                    # this is where the output for the evaluation comes duplicated like 
                    # batch_i = [(task_0, sample_0)] 
                    # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                    ucf101_mtl_trainset = MultitaskProductDatasetPerIter(datasets=ucf101_train_subsets_per_task)
                    ucf101_mtl_validset = MultitaskSequentialDataset(datasets=ucf101_valid_subsets_per_task)
                    ucf101_mtl_testset = MultitaskSequentialDataset(datasets=ucf101_test_subsets_per_task)
                
                    mtl_trainloader = DataLoader(ucf101_mtl_trainset, batch_size=ucf101_batch_size, shuffle=False, num_workers=0)
                    mtl_validloader = DataLoader(ucf101_mtl_validset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                    mtl_testloader = DataLoader(ucf101_mtl_testset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
                else:
                    # this is where the output for the evaluation comes once like
                    # batch_i = [task_0, sample_0] 
                    # batch_j = [task_1, sample_1]
                    
                    ucf101_mtl_trainset = MultitaskProductDatasetPerIter(datasets=ucf101_train_subsets_per_task)
                    ucf101_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=ucf101_valid_subsets_per_task)
                    ucf101_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=ucf101_test_subsets_per_task)

                    mtl_trainloader = DataLoader(ucf101_mtl_trainset, batch_size=ucf101_batch_size, shuffle=False, num_workers=0)
                    mtl_validloader = DataLoader(ucf101_mtl_validset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                    mtl_testloader = DataLoader(ucf101_mtl_testset, batch_size=ucf101_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                
            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 860")
                sys.exit()
            
        else:
            print("Wrong split_chooser input for [multitask/task -> UCF101 -> split_chooser]! Options are train_test or train_val_test! \n Check line 903")
            sys.exit()
    
    #---------------------------------------------------------- NTURGBD 120 --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD" :
        nturgbd_batch_size = batch_size
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"

        # nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes = seperate_NTURGBD_in_ar_subtasks()
        nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes = seperate_NTURGBD_in_argr_tasks()

        nturgbd_train_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="train", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip, 
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_valid_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_test_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        print("The NTURGBD-120 TASK trainsets, validsets and testsets were build successfully!")

        if epochs_or_iterations == "epochs":
            nturgbd_mtl_trainset = MultitaskProductDataset(datasets=nturgbd_train_subsets_per_task)
            nturgbd_mtl_validset = MultitaskSequentialDataset(datasets=nturgbd_valid_subsets_per_task)
            nturgbd_mtl_testset = MultitaskSequentialDataset(datasets=nturgbd_test_subsets_per_task)

            mtl_validloader = DataLoader(nturgbd_mtl_validset, batch_size=nturgbd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(nturgbd_mtl_testset, batch_size=nturgbd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                nturgbd_mtl_trainset_helper = MultitaskProductDataset(datasets=nturgbd_train_subsets_per_task)
                nturgbd_mtl_trainloaders_helper = DataLoader(nturgbd_mtl_trainset_helper, batch_size=nturgbd_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(nturgbd_mtl_trainloaders_helper)
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                nturgbd_mtl_trainset = MultitaskProductDatasetPerIter(datasets=nturgbd_train_subsets_per_task)
                nturgbd_mtl_validset = MultitaskSequentialDataset(datasets=nturgbd_valid_subsets_per_task)
                nturgbd_mtl_testset = MultitaskSequentialDataset(datasets=nturgbd_test_subsets_per_task)

                mtl_trainloader = DataLoader(nturgbd_mtl_trainset, batch_size=nturgbd_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(nturgbd_mtl_validset, batch_size=nturgbd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(nturgbd_mtl_testset, batch_size=nturgbd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                    
                nturgbd_mtl_trainset = MultitaskProductDatasetPerIter(datasets=nturgbd_train_subsets_per_task)
                nturgbd_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=nturgbd_valid_subsets_per_task)
                nturgbd_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=nturgbd_test_subsets_per_task)

                mtl_trainloader = DataLoader(nturgbd_mtl_trainset, batch_size=nturgbd_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(nturgbd_mtl_validset, batch_size=nturgbd_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(nturgbd_mtl_testset, batch_size=nturgbd_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 972")
            sys.exit()

    #---------------------------------------------------------- IsoGD RGB Data --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_rgb" :
        isogd_batch_size = batch_size
        # FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 196, 196
        SAMPLE_INPUT_SIZE = (isogd_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/" 

        isogd_task_seperation, isogd_task_outputs, isogd_mapped_classes = isogd_seperate_in_tasks_custom()

        isogd_train_subsets_per_task = isogd_get_all_task_sets(
            num_tasks=len(isogd_task_seperation.keys()),
            path_to_dataset=isogd_path_to_videos,
            train_test="train", 
            classes_of_task=isogd_task_seperation,
            mapped_classes=isogd_mapped_classes,
            frames_per_clip=frames_per_clip,
            map_class=True
        )
        
        isogd_valid_subsets_per_task = isogd_get_all_task_sets(
            num_tasks=len(isogd_task_seperation.keys()),
            path_to_dataset=isogd_path_to_videos,
            train_test="valid", 
            classes_of_task=isogd_task_seperation,
            mapped_classes=isogd_mapped_classes,
            frames_per_clip=frames_per_clip,
            map_class=True
        )
        
        isogd_test_subsets_per_task = isogd_get_all_task_sets(
            num_tasks=len(isogd_task_seperation.keys()),
            path_to_dataset=isogd_path_to_videos,
            train_test="test", 
            classes_of_task=isogd_task_seperation,
            mapped_classes=isogd_mapped_classes,
            frames_per_clip=frames_per_clip,
            map_class=True
        )
        
        print("The UCF101 TASK trainsets and testsets were build successfully!")

        if epochs_or_iterations == "epochs":
            isogd_mtl_trainset = MultitaskProductDataset(datasets=isogd_train_subsets_per_task)
            isogd_mtl_validset = MultitaskSequentialDataset(datasets=isogd_valid_subsets_per_task)
            isogd_mtl_testset = MultitaskSequentialDataset(datasets=isogd_test_subsets_per_task)

            mtl_validloader = DataLoader(isogd_mtl_validset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(isogd_mtl_testset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                isogd_mtl_trainset_helper = MultitaskProductDataset(datasets=isogd_train_subsets_per_task)
                isogd_mtl_trainloaders_helper = DataLoader(isogd_mtl_trainset_helper, batch_size=isogd_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(isogd_mtl_trainloaders_helper)
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                isogd_mtl_trainset = MultitaskProductDatasetPerIter(datasets=isogd_train_subsets_per_task)
                isogd_mtl_validset = MultitaskSequentialDataset(datasets=isogd_valid_subsets_per_task)
                isogd_mtl_testset = MultitaskSequentialDataset(datasets=isogd_test_subsets_per_task)

                mtl_trainloader = DataLoader(isogd_mtl_trainset, batch_size=isogd_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(isogd_mtl_validset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(isogd_mtl_testset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                    
                isogd_mtl_trainset = MultitaskProductDatasetPerIter(datasets=isogd_train_subsets_per_task)
                isogd_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=isogd_valid_subsets_per_task)
                isogd_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=isogd_test_subsets_per_task)

                mtl_trainloader = DataLoader(isogd_mtl_trainset, batch_size=isogd_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(isogd_mtl_validset, batch_size=isogd_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(isogd_mtl_testset, batch_size=isogd_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)


        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 972")
            sys.exit()
    
    #---------------------------------------------------------- IsoGD Depth Data --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_depth" :
        isogd_batch_size = batch_size
        #FRAMES_PER_CLIP = 32 
        HEIGHT, WIDTH = 196, 196
        SAMPLE_INPUT_SIZE = (isogd_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/depth/" 

        isogd_task_seperation, isogd_task_outputs, isogd_mapped_classes = isogd_seperate_in_tasks_custom()

        isogd_train_subsets_per_task = isogd_get_all_task_sets(
            num_tasks=len(isogd_task_seperation.keys()),
            path_to_dataset=isogd_path_to_videos,
            train_test="train", 
            classes_of_task=isogd_task_seperation,
            mapped_classes=isogd_mapped_classes,
            frames_per_clip=frames_per_clip,
            map_class=True
        )
        
        isogd_valid_subsets_per_task = isogd_get_all_task_sets(
            num_tasks=len(isogd_task_seperation.keys()),
            path_to_dataset=isogd_path_to_videos,
            train_test="valid", 
            classes_of_task=isogd_task_seperation,
            mapped_classes=isogd_mapped_classes,
            frames_per_clip=frames_per_clip,
            map_class=True
        )
        
        isogd_test_subsets_per_task = isogd_get_all_task_sets(
            num_tasks=len(isogd_task_seperation.keys()),
            path_to_dataset=isogd_path_to_videos,
            train_test="test", 
            classes_of_task=isogd_task_seperation,
            mapped_classes=isogd_mapped_classes,
            frames_per_clip=frames_per_clip,
            map_class=True
        )
        
        print("The UCF101 TASK trainsets and testsets were build successfully!")

        if epochs_or_iterations == "epochs":
            isogd_mtl_trainset = MultitaskProductDataset(datasets=isogd_train_subsets_per_task)
            isogd_mtl_validset = MultitaskSequentialDataset(datasets=isogd_valid_subsets_per_task)
            isogd_mtl_testset = MultitaskSequentialDataset(datasets=isogd_test_subsets_per_task)

            mtl_validloader = DataLoader(isogd_mtl_validset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(isogd_mtl_testset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                isogd_mtl_trainset_helper = MultitaskProductDataset(datasets=isogd_train_subsets_per_task)
                isogd_mtl_trainloaders_helper = DataLoader(isogd_mtl_trainset_helper, batch_size=isogd_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(isogd_mtl_trainloaders_helper)
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                isogd_mtl_trainset = MultitaskProductDatasetPerIter(datasets=isogd_train_subsets_per_task)
                isogd_mtl_validset = MultitaskSequentialDataset(datasets=isogd_valid_subsets_per_task)
                isogd_mtl_testset = MultitaskSequentialDataset(datasets=isogd_test_subsets_per_task)

                mtl_trainloader = DataLoader(isogd_mtl_trainset, batch_size=isogd_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(isogd_mtl_validset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(isogd_mtl_testset, batch_size=isogd_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                    
                isogd_mtl_trainset = MultitaskProductDatasetPerIter(datasets=isogd_train_subsets_per_task)
                isogd_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=isogd_valid_subsets_per_task)
                isogd_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=isogd_test_subsets_per_task)

                mtl_trainloader = DataLoader(isogd_mtl_trainset, batch_size=isogd_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(isogd_mtl_validset, batch_size=isogd_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(isogd_mtl_testset, batch_size=isogd_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1041")
            sys.exit()
    
    #---------------------------------------------------------- UCF101 - IsoGD RGB --------------------------------------------------------------------#
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"
        
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        #__________________________________________________ Loading the UCF101 dataset _______________________________________________________#
        
        #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/"     # sorted
        ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed
            
        ucf101_trainset, ucf101_validset = ucf101_custom_train_test_load(
            path_to_dataset=ucf101_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, ucf101_testset = ucf101_custom_train_test_load(
            path_to_dataset=ucf101_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The UCF101 trainset length is:",len(ucf101_trainset))
        print("The UCF101 validset length is:",len(ucf101_validset))
        print("The UCF101 testset length is:",len(ucf101_testset))
        print("The UCF101 trainset, validset, testset were build successfully!")

        #__________________________________________________ Loading the IsoGD dataset _______________________________________________________#
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")
        
        #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        cross_data_trainsets = [ucf101_trainset, isogd_trainset]
        cross_data_validsets = [ucf101_validset, isogd_validset]
        cross_data_testsets = [ucf101_testset, isogd_testset]

        if epochs_or_iterations == "epochs":
            cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
            cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
            cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
            
            # train_sample = next(iter(cross_data_mtl_trainloader))
            # for task, (x, y) in train_sample.items():
            #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                
                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                
                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1111")
            sys.exit()

    #---------------------------------------------------------- NTURGBD120 - IsoGD RGB --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_IsoGD_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        #__________________________________________________ Loading the NTU-RGB+D 120 dataset _______________________________________________________#
        
        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        
        nturgbd_trainset, nturgbd_validset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, nturgbd_testset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        print("The NTURGBD-120 trainset length is:",len(nturgbd_trainset))
        print("The NTURGBD-120 validset length is:",len(nturgbd_validset))
        print("The NTURGBD-120 testset length is:",len(nturgbd_testset))
        print("The NTURGBD-120 TASK trainsets, validsets and testsets were build successfully!")
        
        #__________________________________________________ Loading the IsoGD dataset _______________________________________________________#
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD trainset length is:",len(isogd_trainset))
        print("The IsoGD validset length is:",len(isogd_validset))
        print("The IsoGD testset length is:",len(isogd_testset))
        print("The IsoGD trainset, validset, testset were build successfully!")
        
        #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        cross_data_trainsets = [nturgbd_trainset, isogd_trainset]
        cross_data_validsets = [nturgbd_validset, isogd_validset]
        cross_data_testsets = [nturgbd_testset, isogd_testset]

        if epochs_or_iterations == "epochs":
            cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
            cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
            cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
            
            # train_sample = next(iter(cross_data_mtl_trainloader))
            # for task, (x, y) in train_sample.items():
            #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                
                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                
                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1111")
            sys.exit()

    #---------------------------------------------------------- NTURGBD120_ar - IsoGD RGB + --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_ar_IsoGD_rgb+":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #|FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        #__________________________________________________ Loading the NTU-RGB+D 120 dataset _______________________________________________________#
        
        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed

        nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes = seperate_NTURGBD_in_argr_tasks()

        nturgbd_train_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="train", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip, 
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_valid_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_test_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_trainset_ar = nturgbd_train_subsets_per_task[0]
        nturgbd_validset_ar = nturgbd_valid_subsets_per_task[0]
        nturgbd_testset_ar = nturgbd_test_subsets_per_task[0]

        # nturgbd_trainset_gr = nturgbd_train_subsets_per_task[1]
        # nturgbd_validset_gr = nturgbd_valid_subsets_per_task[1]
        # nturgbd_testset_gr = nturgbd_test_subsets_per_task[1]

        # print("The NTURGBD-120 trainset length is:",len(nturgbd_trainset_ar))
        # print("The NTURGBD-120 validset length is:",len(nturgbd_validset_ar))
        # print("The NTURGBD-120 testset length is:",len(nturgbd_testset_ar))
        # print("The NTURGBD-120 trainset length is:",len(nturgbd_trainset_gr))
        # print("The NTURGBD-120 validset length is:",len(nturgbd_validset_gr))
        # print("The NTURGBD-120 testset length is:",len(nturgbd_testset_gr))
        
        print("The NTURGBD-120 TASK trainsets, validsets and testsets were build successfully!")
        
        # #__________________________________________________ Loading the IsoGD dataset _______________________________________________________#
        # #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        # isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        # isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
        #     path_to_dataset=isogd_path_to_videos,
        #     frames_per_clip=FRAMES_PER_CLIP,
        #     height=HEIGHT,
        #     width=WIDTH,
        #     pretrained_or_simple=PRETRAINED_OR_SIMPLE
        # )
        
        # print("The IsoGD trainset length is:",len(isogd_trainset))
        # print("The IsoGD validset length is:",len(isogd_validset))
        # print("The IsoGD testset length is:",len(isogd_testset))
        # print("The IsoGD trainset, validset, testset were build successfully!")
        
        # #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        isogd_trainset_aug, isogd_validset_aug, isogd_testset_aug = nturgbd_gr_isogd_rgb_custom_train_val_test_split(
            path_to_ds_nturgbd=nturgbd_path_to_videos,
            path_to_ds_isogd=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        # isogd_trainset_aug = CrossDataDataset(datasets=[nturgbd_trainset_gr, isogd_trainset])
        # isogd_validset_aug = CrossDataDataset(datasets=[nturgbd_validset_gr, isogd_validset])
        # isogd_testset_aug = CrossDataDataset(datasets=[nturgbd_testset_gr, isogd_testset])
        
        cross_data_trainsets = [nturgbd_trainset_ar, isogd_trainset_aug]
        cross_data_validsets = [nturgbd_validset_ar, isogd_validset_aug]
        cross_data_testsets = [nturgbd_testset_ar, isogd_testset_aug]

        if epochs_or_iterations == "epochs":
            cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
            cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
            cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
            
            # train_sample = next(iter(cross_data_mtl_trainloader))
            # for task, (x, y) in train_sample.items():
            #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                
                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                
                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1111")
            sys.exit()

    #---------------------------------------------------------- IsoGD RGB - IsoGD Depth --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        cross_data_batch_size = batch_size
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 196, 196
        PRETRAINED_OR_SIMPLE = "pretrained"
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        if "multimodal_mtl" in training_multitask_method:
            # item = [(rgb_video, depth_video), label]
            isogd_path_to_videos_rgbd = "/gpu-data/IsoGD_ttpre/"
            cross_data_mtl_trainset, cross_data_mtl_validset, cross_data_mtl_testset = rgbd_custom_train_val_test_split(path_to_dataset=isogd_path_to_videos_rgbd, 
                                                                                                                        split_chooser="train_val_test")
            cross_data_batch_size = 8
            cross_data_mtl_trainset = MultiModalDatasetPerIter(dataset=cross_data_mtl_trainset)
            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
        else:
            #_______________________________________________ Loading the IsoGD dataset RGB _______________________________________________________#
            
            #isogd_path_to_videos_rgb = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
            isogd_path_to_videos_rgb = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed

            isogd_trainset_rgb, isogd_validset_rgb, isogd_testset_rgb = isogd_custom_train_val_test_split(
                path_to_dataset=isogd_path_to_videos_rgb,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            
            print("The IsoGD trainset length is:",len(isogd_trainset_rgb))
            print("The IsoGD validset length is:",len(isogd_validset_rgb))
            print("The IsoGD testset length is:",len(isogd_testset_rgb))
            print("The IsoGD trainset, validset, testset were build successfully!")

            #_______________________________________________ Loading the IsoGD dataset DEPTH _____________________________________________________#
            
            #isogd_path_to_videos_depth = "/gpu-data/IsoGD_sort_rgbd/depth/"     # sorted
            isogd_path_to_videos_depth = "/gpu-data/IsoGD_ttpre/depth/"         # preprocessed

            isogd_trainset_depth, isogd_validset_depth, isogd_testset_depth = isogd_custom_train_val_test_split(
                path_to_dataset=isogd_path_to_videos_depth,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            
            print("The IsoGD trainset length is:",len(isogd_trainset_depth))
            print("The IsoGD validset length is:",len(isogd_validset_depth))
            print("The IsoGD testset length is:",len(isogd_testset_depth))
            print("The IsoGD trainset, validset, testset were build successfully!")
                    
            #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
            
            cross_data_trainsets = [isogd_trainset_rgb, isogd_trainset_depth]
            cross_data_validsets = [isogd_validset_rgb, isogd_validset_depth]
            cross_data_testsets = [isogd_testset_rgb, isogd_testset_depth]

            if epochs_or_iterations == "epochs":
                cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

                mtl_trainloaders = []
                for _ in range(epochs):
                    cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                    cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                    mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
                
                # train_sample = next(iter(cross_data_mtl_trainloader))
                # for task, (x, y) in train_sample.items():
                #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
            
            elif epochs_or_iterations == "iterations":
                if training_multitask_method == "lws":
                    # cross_data_mtl_trainset = MultiModalDatasetPerIter(datasets=cross_data_trainsets)
                    # #cross_data_mtl_trainset = MultitaskTrainDatasetPerIter(datasets=cross_data_trainsets) #TODO: check if this is correct causes it gives some weird results
                    
                    # this is where the output for the evaluation comes duplicated like 
                    # batch_i = [(task_0, sample_0)] 
                    # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                    cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                    cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                    cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                    
                    mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                    mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                    mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                    
                else:
                    # this is where the output for the evaluation comes once like
                    # batch_i = [task_0, sample_0] 
                    # batch_j = [task_1, sample_1]
                    
                    cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                    cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                    cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                    mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                    mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                    mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                    
            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1182")
                sys.exit()
    
    #---------------------------------------------------------- UCF101 - NVGesture RGB --------------------------------------------------------------------#
    elif dataset_chooser == "UCF101_NVGesture_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"
        
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        #__________________________________________________ Loading the UCF101 dataset _______________________________________________________#
        
        #ucf101_path_to_videos = "/gpu-data/UCF101_train_test_sort/"     # sorted
        ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed
            
        ucf101_trainset, ucf101_validset = ucf101_custom_train_test_load(
            path_to_dataset=ucf101_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, ucf101_testset = ucf101_custom_train_test_load(
            path_to_dataset=ucf101_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The UCF101 trainset length is:",len(ucf101_trainset))
        print("The UCF101 validset length is:",len(ucf101_validset))
        print("The UCF101 testset length is:",len(ucf101_testset))
        print("The UCF101 trainset, validset, testset were build successfully!")

        #__________________________________________________ Loading the IsoGD dataset _______________________________________________________#
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed
        
        nvgesture_trainset, nvgesture_validset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        _, nvgesture_testset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NVGesture trainset length is:",len(nvgesture_trainset))
        print("The NVGesture validset length is:",len(nvgesture_validset))
        print("The NVGesture testset length is:",len(nvgesture_testset))
        print("The NVGesture trainset, validset, testset were build successfully!")
        
        #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        cross_data_trainsets = [ucf101_trainset, nvgesture_trainset]
        cross_data_validsets = [ucf101_validset, nvgesture_validset]
        cross_data_testsets = [ucf101_testset, nvgesture_testset]

        if epochs_or_iterations == "epochs":
            cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
            cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
            cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
            
            # train_sample = next(iter(cross_data_mtl_trainloader))
            # for task, (x, y) in train_sample.items():
            #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                
                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                
                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1111")
            sys.exit()

    #---------------------------------------------------------- NTURGBD120 - NVGesture RGB --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_NVGesture_rgb":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        #__________________________________________________ Loading the NTU-RGB+D 120 dataset _______________________________________________________#
        
        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        
        nturgbd_trainset, nturgbd_validset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, nturgbd_testset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        print("The NTURGBD-120 trainset length is:",len(nturgbd_trainset))
        print("The NTURGBD-120 validset length is:",len(nturgbd_validset))
        print("The NTURGBD-120 testset length is:",len(nturgbd_testset))
        print("The NTURGBD-120 TASK trainsets, validsets and testsets were build successfully!")
        
        #__________________________________________________ Loading the IsoGD dataset _______________________________________________________#
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed
        
        nvgesture_trainset, nvgesture_validset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        _, nvgesture_testset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The NVGesture trainset length is:",len(nvgesture_trainset))
        print("The NVGesture validset length is:",len(nvgesture_validset))
        print("The NVGesture testset length is:",len(nvgesture_testset))
        print("The NVGesture trainset, validset, testset were build successfully!")
        
        #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        cross_data_trainsets = [nturgbd_trainset, nvgesture_trainset]
        cross_data_validsets = [nturgbd_validset, nvgesture_validset]
        cross_data_testsets = [nturgbd_testset, nvgesture_testset]

        if epochs_or_iterations == "epochs":
            cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
            cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
            cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
            
            # train_sample = next(iter(cross_data_mtl_trainloader))
            # for task, (x, y) in train_sample.items():
            #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                
                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                
                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1111")
            sys.exit()

    #---------------------------------------------------------- NTURGBD120_ar - NVGesture RGB + --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_ar_NVGesture_rgb+":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"

        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        #__________________________________________________ Loading the NTU-RGB+D 120 dataset _______________________________________________________#
        
        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed

        nturgbd_task_seperation, nturgbd_task_outputs, nturgbd_mapped_classes = seperate_NTURGBD_in_argr_tasks()

        nturgbd_train_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="train", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip, 
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_valid_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_test_subsets_per_task = nturgbd_get_all_task_sets(
            num_tasks=len(nturgbd_task_seperation.keys()),
            path_to_dataset=nturgbd_path_to_videos,
            train_test="test", 
            classes_of_task=nturgbd_task_seperation,
            mapped_classes=nturgbd_mapped_classes,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE,
            map_class=True
        )
        
        nturgbd_trainset_ar = nturgbd_train_subsets_per_task[0]
        nturgbd_validset_ar = nturgbd_valid_subsets_per_task[0]
        nturgbd_testset_ar = nturgbd_test_subsets_per_task[0]

        # nturgbd_trainset_gr = nturgbd_train_subsets_per_task[1]
        # nturgbd_validset_gr = nturgbd_valid_subsets_per_task[1]
        # nturgbd_testset_gr = nturgbd_test_subsets_per_task[1]

        # print("The NTURGBD-120 trainset length is:",len(nturgbd_trainset_ar))
        # print("The NTURGBD-120 validset length is:",len(nturgbd_validset_ar))
        # print("The NTURGBD-120 testset length is:",len(nturgbd_testset_ar))
        # print("The NTURGBD-120 trainset length is:",len(nturgbd_trainset_gr))
        # print("The NTURGBD-120 validset length is:",len(nturgbd_validset_gr))
        # print("The NTURGBD-120 testset length is:",len(nturgbd_testset_gr))
        
        print("The NTURGBD-120 TASK trainsets, validsets and testsets were build successfully!")
        
        # #__________________________________________________ Loading the IsoGD dataset _______________________________________________________#
        # #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        # isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        # isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
        #     path_to_dataset=isogd_path_to_videos,
        #     frames_per_clip=FRAMES_PER_CLIP,
        #     height=HEIGHT,
        #     width=WIDTH,
        #     pretrained_or_simple=PRETRAINED_OR_SIMPLE
        # )
        
        # print("The IsoGD trainset length is:",len(isogd_trainset))
        # print("The IsoGD validset length is:",len(isogd_validset))
        # print("The IsoGD testset length is:",len(isogd_testset))
        # print("The IsoGD trainset, validset, testset were build successfully!")
        
        # #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        nvgesture_trainset_aug, nvgesture_validset_aug, nvgesture_testset_aug = nturgbd_gr_nvgesture_rgb_custom_train_val_test_split(
            path_to_ds_nturgbd=nturgbd_path_to_videos,
            path_to_ds_nvgesture=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        # isogd_trainset_aug = CrossDataDataset(datasets=[nturgbd_trainset_gr, isogd_trainset])
        # isogd_validset_aug = CrossDataDataset(datasets=[nturgbd_validset_gr, isogd_validset])
        # isogd_testset_aug = CrossDataDataset(datasets=[nturgbd_testset_gr, isogd_testset])
        
        cross_data_trainsets = [nturgbd_trainset_ar, nvgesture_trainset_aug]
        cross_data_validsets = [nturgbd_validset_ar, nvgesture_validset_aug]
        cross_data_testsets = [nturgbd_testset_ar, nvgesture_testset_aug]

        if epochs_or_iterations == "epochs":
            cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
            cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
            cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
            
            # train_sample = next(iter(cross_data_mtl_trainloader))
            # for task, (x, y) in train_sample.items():
            #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                
                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                
                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1111")
            sys.exit()

    #---------------------------------------------------------- NVGesture RGB - NVGesture Depth --------------------------------------------------------------------#
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        cross_data_batch_size = batch_size
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 196, 196
        PRETRAINED_OR_SIMPLE = "pretrained"
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        if "multimodal_mtl" in training_multitask_method:
            nvgesture_path_to_videos_rgbd = "/gpu-data/NVGesture_ttpre/"
            cross_data_mtl_trainset, cross_data_mtl_validset, cross_data_mtl_testset = rgbd_custom_train_val_test_split(path_to_dataset=nvgesture_path_to_videos_rgbd,
                                                                                                                        split_chooser="train_test")
            cross_data_batch_size = batch_size
            cross_data_mtl_trainset = MultiModalDatasetPerIter(dataset=cross_data_mtl_trainset)
            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
        else:
            #_______________________________________________ Loading the IsoGD dataset RGB _______________________________________________________#
            
            #isogd_path_to_videos_rgb = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
            nvgesture_path_to_videos_rgb = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed

            nvgesture_trainset_rgb, nvgesture_validset_rgb = nvgesture_train_test_load(
                path_to_dataset=nvgesture_path_to_videos_rgb,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )

            _, nvgesture_testset_rgb = nvgesture_train_test_load(
                path_to_dataset=nvgesture_path_to_videos_rgb,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            
            print("The IsoGD trainset length is:",len(nvgesture_trainset_rgb))
            print("The IsoGD validset length is:",len(nvgesture_validset_rgb))
            print("The IsoGD testset length is:",len(nvgesture_testset_rgb))
            print("The IsoGD trainset, validset, testset were build successfully!")

            #_______________________________________________ Loading the IsoGD dataset DEPTH _____________________________________________________#
            
            #isogd_path_to_videos_depth = "/gpu-data/IsoGD_sort_rgbd/depth/"     # sorted
            nvgesture_path_to_videos_depth = "/gpu-data/NVGesture_ttpre/depth/"         # preprocessed

            nvgesture_trainset_depth, nvgesture_validset_depth = nvgesture_train_test_load(
                path_to_dataset=nvgesture_path_to_videos_depth,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )

            _, nvgesture_testset_depth = nvgesture_train_test_load(
                path_to_dataset=nvgesture_path_to_videos_depth,
                frames_per_clip=frames_per_clip,
                height=HEIGHT,
                width=WIDTH,
                pretrained_or_simple=PRETRAINED_OR_SIMPLE
            )
            
            print("The IsoGD trainset length is:",len(nvgesture_trainset_depth))
            print("The IsoGD validset length is:",len(nvgesture_validset_depth))
            print("The IsoGD testset length is:",len(nvgesture_testset_depth))
            print("The IsoGD trainset, validset, testset were build successfully!")
                    
            #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
            
            cross_data_trainsets = [nvgesture_trainset_rgb, nvgesture_trainset_depth]
            cross_data_validsets = [nvgesture_validset_rgb, nvgesture_validset_depth]
            cross_data_testsets = [nvgesture_testset_rgb, nvgesture_testset_depth]

            if epochs_or_iterations == "epochs":
                cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

                mtl_trainloaders = []
                for _ in range(epochs):
                    cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                    cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                    mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
                
                # train_sample = next(iter(cross_data_mtl_trainloader))
                # for task, (x, y) in train_sample.items():
                #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
            
            elif epochs_or_iterations == "iterations":
                if training_multitask_method == "lws":
                    # cross_data_mtl_trainset = MultiModalDatasetPerIter(datasets=cross_data_trainsets)
                    # #cross_data_mtl_trainset = MultitaskTrainDatasetPerIter(datasets=cross_data_trainsets) #TODO: check if this is correct causes it gives some weird results
                    
                    # this is where the output for the evaluation comes duplicated like 
                    # batch_i = [(task_0, sample_0)] 
                    # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                    cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                    cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                    cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                    
                    mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                    mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                    mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                    
                else:
                    # this is where the output for the evaluation comes once like
                    # batch_i = [task_0, sample_0] 
                    # batch_j = [task_1, sample_1]
                    
                    cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                    cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                    cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                    mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                    mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                    mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                    
            else:
                print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1182")
                sys.exit()
    
    #---------------------------------------------------------- 2 ARs & 2 GRs --------------------------------------------------------------------#
    elif dataset_chooser == "2ARs_2GRs":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"
        
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        #__________________________________________________ Loading the UCF101 dataset _______________________________________________________#
        
        ucf101_path_to_videos = "/gpu-data/UCF101_ttpre/"               # preprocessed
            
        ucf101_trainset, ucf101_validset = ucf101_custom_train_test_load(
            path_to_dataset=ucf101_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, ucf101_testset = ucf101_custom_train_test_load(
            path_to_dataset=ucf101_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        #__________________________________________________ Loading the NTU-RGB+D 120 dataset _______________________________________________________#
        
        nturgbd_path_to_videos = "/gpu-data/NTURGBD_ttpre/"
        
        nturgbd_trainset, nturgbd_validset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        _, nturgbd_testset = nturgbd_train_test_load(
            path_to_dataset=nturgbd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        #__________________________________________________ Loading the IsoGD dataset _______________________________________________________#
        isogd_path_to_videos = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        isogd_trainset, isogd_validset, isogd_testset = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        #__________________________________________________ Loading the NVGesture dataset _______________________________________________________#
        nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/rgb/"         # preprocessed
        
        nvgesture_trainset, nvgesture_validset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        _, nvgesture_testset = nvgesture_train_test_load(
            path_to_dataset=nvgesture_path_to_videos,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )

        #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        cross_data_trainsets = [ucf101_trainset, nturgbd_trainset, isogd_trainset, nvgesture_trainset]
        cross_data_validsets = [ucf101_validset, nturgbd_validset, isogd_validset, nvgesture_validset]
        cross_data_testsets = [ucf101_testset, nturgbd_testset, isogd_testset, nvgesture_testset]

        if epochs_or_iterations == "epochs":
            cross_data_mtl_trainset = MultitaskProductDataset(datasets=cross_data_trainsets)
            cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
            cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)

            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)

            mtl_trainloaders = []
            for _ in range(epochs):
                cross_data_mtl_trainset_helper = MultitaskProductDataset(datasets=cross_data_trainsets)
                cross_data_mtl_trainloaders_helper = DataLoader(cross_data_mtl_trainset_helper, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_trainloaders.append(cross_data_mtl_trainloaders_helper)
            
            # train_sample = next(iter(cross_data_mtl_trainloader))
            # for task, (x, y) in train_sample.items():
            #     print(f"Task {task} has x shape {x.shape} and y shape {y.shape} with y value {y}")
        
        elif epochs_or_iterations == "iterations":
            if training_multitask_method == "lws":
                # this is where the output for the evaluation comes duplicated like 
                # batch_i = [(task_0, sample_0)] 
                # batch_j = [(task_0, sample_0), (task_1, sample_1)]

                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskSequentialDataset(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskSequentialDataset(datasets=cross_data_testsets)
                
                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=heterogeneous_dict_collate, num_workers=0)
                
            else:
                # this is where the output for the evaluation comes once like
                # batch_i = [task_0, sample_0] 
                # batch_j = [task_1, sample_1]
                
                cross_data_mtl_trainset = MultitaskProductDatasetPerIter(datasets=cross_data_trainsets)
                cross_data_mtl_validset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_validsets)
                cross_data_mtl_testset = MultitaskEvaluationDatasetPerIter(datasets=cross_data_testsets)

                mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
                mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)
                mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, collate_fn=multidicts_collate_fn, num_workers=0)

        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1111")
            sys.exit()


    else:
        print("Wrong dataset_chooser input for [multitask/standard -> dataset_chooser]! Options are: UCF101 or IsoGD or UCF101_IsoGD! \n Check line 1186")
        sys.exit()

###################################################################################################################################################
#______________________________________________________ Multimodal Training ______________________________________________________________________#
###################################################################################################################################################
elif standard_or_multitask_train == "multimodal":
    if dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"
        
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)
        #_______________________________________________ Loading the IsoGD dataset RGB _______________________________________________________#
        
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"        # sorted
        isogd_path_to_videos_rgb = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        isogd_trainset_rgb, isogd_validset_rgb, isogd_testset_rgb = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos_rgb,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD RGB trainset length is:",len(isogd_trainset_rgb))
        print("The IsoGD RGB validset length is:",len(isogd_validset_rgb))
        print("The IsoGD RGB testset length is:",len(isogd_testset_rgb))
        print("The IsoGD RGB trainset, validset, testset were build successfully!")

        #_______________________________________________ Loading the IsoGD dataset DEPTH _____________________________________________________#
        
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos_depth = "/gpu-data/IsoGD_ttpre/depth/"         # preprocessed
        
        isogd_trainset_depth, isogd_validset_depth, isogd_testset_depth = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos_depth,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD DEPTH trainset length is:",len(isogd_trainset_depth))
        print("The IsoGD DEPTH validset length is:",len(isogd_validset_depth))
        print("The IsoGD DEPTH testset length is:",len(isogd_testset_depth))
        print("The IsoGD DEPTH trainset, validset, testset were build successfully!")
                
        #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        cross_data_trainsets = [isogd_trainset_rgb, isogd_trainset_depth]
        cross_data_validsets = [isogd_validset_rgb, isogd_validset_depth]
        cross_data_testsets = [isogd_testset_rgb, isogd_testset_depth]

        if epochs_or_iterations == "epochs":
            print("under construction")
        
        elif epochs_or_iterations == "iterations":
            #isogd_path_to_videos_rgbd = "/gpu-data/IsoGD_sort_rgbd/"
            isogd_path_to_videos_rgbd = "/gpu-data/IsoGD_ttpre/"
            cross_data_mtl_trainset, cross_data_mtl_validset, cross_data_mtl_testset = rgbd_custom_train_val_test_split(path_to_dataset=isogd_path_to_videos_rgbd, 
                                                                                                                        split_chooser="train_val_test")
            cross_data_batch_size = batch_size
            cross_data_mtl_trainset = MultiModalDatasetPerIter(dataset=cross_data_mtl_trainset)
            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1237")
            sys.exit()
    
    elif dataset_chooser == "NTU_rgb_NTU_depth":
        print("under construction")
        sys.exit()
    
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"
        
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)
        
        if epochs_or_iterations == "epochs":
            print("under construction")
        
        elif epochs_or_iterations == "iterations":
            nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/"
            cross_data_mtl_trainset, cross_data_mtl_validset, cross_data_mtl_testset = rgbd_custom_train_val_test_split(path_to_dataset=nvgesture_path_to_videos, 
                                                                                                                        split_chooser="train_test")
            cross_data_batch_size = batch_size
            cross_data_mtl_trainset = MultiModalDatasetPerIter(dataset=cross_data_mtl_trainset)
            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1237")
            sys.exit()

    else:
        print("Wrong dataset_chooser input for [multitask/standard -> dataset_chooser]! Options are: IsoGD_rgb_IsoGD_depth! \n Check line 1245")
        sys.exit()

################################################################################################################################################################
#_________________________________________________________ Multimodal - Multitask Training ____________________________________________________________________#
################################################################################################################################################################
elif standard_or_multitask_train == "multimodal_multitask" :
    if dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"
        
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)
        #_______________________________________________ Loading the IsoGD dataset RGB _______________________________________________________#
        
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"        # sorted
        isogd_path_to_videos_rgb = "/gpu-data/IsoGD_ttpre/rgb/"         # preprocessed
        
        isogd_trainset_rgb, isogd_validset_rgb, isogd_testset_rgb = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos_rgb,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD RGB trainset length is:",len(isogd_trainset_rgb))
        print("The IsoGD RGB validset length is:",len(isogd_validset_rgb))
        print("The IsoGD RGB testset length is:",len(isogd_testset_rgb))
        print("The IsoGD RGB trainset, validset, testset were build successfully!")

        #_______________________________________________ Loading the IsoGD dataset DEPTH _____________________________________________________#
        
        #isogd_path_to_videos = "/gpu-data/IsoGD_sort_rgbd/rgb/"     # sorted
        isogd_path_to_videos_depth = "/gpu-data/IsoGD_ttpre/depth/"         # preprocessed
        
        isogd_trainset_depth, isogd_validset_depth, isogd_testset_depth = isogd_custom_train_val_test_split(
            path_to_dataset=isogd_path_to_videos_depth,
            frames_per_clip=frames_per_clip,
            height=HEIGHT,
            width=WIDTH,
            pretrained_or_simple=PRETRAINED_OR_SIMPLE
        )
        
        print("The IsoGD DEPTH trainset length is:",len(isogd_trainset_depth))
        print("The IsoGD DEPTH validset length is:",len(isogd_validset_depth))
        print("The IsoGD DEPTH testset length is:",len(isogd_testset_depth))
        print("The IsoGD DEPTH trainset, validset, testset were build successfully!")
                
        #__________________________________________________ Creating the Multitask Dataset _______________________________________________________#
        
        cross_data_trainsets = [isogd_trainset_rgb, isogd_trainset_depth]
        cross_data_validsets = [isogd_validset_rgb, isogd_validset_depth]
        cross_data_testsets = [isogd_testset_rgb, isogd_testset_depth]

        if epochs_or_iterations == "epochs":
            print("under construction")
        
        elif epochs_or_iterations == "iterations":
            #isogd_path_to_videos_rgbd = "/gpu-data/IsoGD_sort_rgbd/"
            isogd_path_to_videos_rgbd = "/gpu-data/IsoGD_ttpre/"
            cross_data_mtl_trainset, cross_data_mtl_validset, cross_data_mtl_testset = rgbd_custom_train_val_test_split(path_to_dataset=isogd_path_to_videos_rgbd, 
                                                                                                                        split_chooser="train_val_test")
            cross_data_batch_size = batch_size
            cross_data_mtl_trainset = MultiModalDatasetPerIter(dataset=cross_data_mtl_trainset)
            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)

            # print("---> ISOGD cross_data_mtl_testset", cross_data_mtl_testset[0])
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1237")
            sys.exit()
    
    elif dataset_chooser == "NTU_rgb_NTU_depth":
        print("under construction")
        sys.exit()
    
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        cross_data_batch_size = batch_size
        
        #_________________ Simple Baseline Training _________________#
        # FRAMES_PER_CLIP = 30
        # HEIGHT, WIDTH = 169, 169
        # PRETRAINED_OR_SIMPLE = "simple"

        #_________________ Pretrained Training _________________#
        #FRAMES_PER_CLIP = 32
        HEIGHT, WIDTH = 112, 112
        PRETRAINED_OR_SIMPLE = "pretrained"
        
        SAMPLE_INPUT_SIZE = (cross_data_batch_size, 3, frames_per_clip, HEIGHT, WIDTH)

        if epochs_or_iterations == "epochs":
            print("under construction")
        
        elif epochs_or_iterations == "iterations":
            nvgesture_path_to_videos = "/gpu-data/NVGesture_ttpre/"
            cross_data_mtl_trainset, cross_data_mtl_validset, cross_data_mtl_testset = rgbd_custom_train_val_test_split(path_to_dataset=nvgesture_path_to_videos, 
                                                                                                                        split_chooser="train_test")
            cross_data_batch_size = batch_size
            cross_data_mtl_trainset = MultiModalDatasetPerIter(dataset=cross_data_mtl_trainset)
            mtl_trainloader = DataLoader(cross_data_mtl_trainset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_validloader = DataLoader(cross_data_mtl_validset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)
            mtl_testloader = DataLoader(cross_data_mtl_testset, batch_size=cross_data_batch_size, shuffle=False, num_workers=0)

            # print("---> NVGESTURE cross_data_mtl_testset", cross_data_mtl_testset[0])
        
        else:
            print("Wrong epochs_or_iterations input for [standard -> UCF101 -> epochs_or_iterations]! Options are: epochs or iterations! \n Check line 1237")
            sys.exit()
        
    else:
        print("Wrong dataset_chooser input for [multitask/standard -> dataset_chooser]! Options are: IsoGD_rgb_IsoGD_depth! \n Check line 1245")
        sys.exit()

else: 
    print("Wrong standard_or_multitask_train input! The options are: standard, multitask or task! \n Check line 1249")
    sys.exit()

################################################################################################################################################
################################################################################################################################################
"""                                                     Create the ResNet models                                                             """
################################################################################################################################################
################################################################################################################################################

# The standard and task training will have model named : resnet_18
# The multitask training will have model named : resnet_lws
# Does not matter the name :
# * if the dataset is UCF101 or IsoGD
# * if the model is pretrained or not

#############################################################################################################################################
###____________________________________________________________ Standard model ___________________________________________________________###
#############################################################################################################################################

if standard_or_multitask_model == "standard" :
    # Choose the classes of the dataset / ouput of the model
    if dataset_chooser == "UCF101":
        num_classes = 101
    elif dataset_chooser == "NTURGBD":
        num_classes = 120
    elif dataset_chooser == "IsoGD_rgb" or dataset_chooser == "IsoGD_depth":
        num_classes = 249
    elif dataset_chooser == "NVGesture_rgb" or dataset_chooser == "NVGesture_depth":
        num_classes = 25
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        #TODO: It needs so much work... well the problem is what
        # are you gonna do with the classes of the model
        #if pretrained_or_simple_model == "simple" :
        num_classes = 350
    elif dataset_chooser == "NTURGBD_ar":
        num_classes = 97
    elif dataset_chooser == "NTURGBD_gr_IsoGD_rgb":
        num_classes = 23 + 249      # NO overlap in classes
        #num_classes = 21 + 249      # overlap in classes
    elif dataset_chooser == "NTURGBD_gr_NVGesture_rgb":
        num_classes = 23 + 25
    else:
        print("Wrong dataset_chooser input for [standard -> UCF101 -> dataset_chooser]! Options are: UCF101 or IsoGD or NTURGBD or NVGesture! \n Check line 2546")
        sys.exit()
    # Choose pretrained or simple model and which model to use
    if "simple" in pretrained_or_simple_model :
        if "resnet" in model_name:
            if choose_resnet_architecture == 'r_one':
                baseline_model = ResNet(
                    block=BasicBlock, 
                    conv_makers=[Convolution3D] * 4, 
                    layers=[2, 2, 2, 2], 
                    stem=BasicStem, 
                    num_classes=num_classes
                )
                print("The total trainable parameters of the simple ResNet are: " + str(count_parameters(baseline_model)))
            elif choose_resnet_architecture == 'r_two':
                if four_or_seven == 400:
                    model_depth = int(model_name.split("_")[1])
                    baseline_model = generate_resnets400(
                        model_depth=model_depth, 
                        num_classes=num_classes,
                        device=device
                    )
                    print("The total trainable parameters of the simple ResNet with depth " + str(model_depth) + " are: " + str(count_parameters(baseline_model)))
                elif four_or_seven == 700:
                    model_depth = int(model_name.split("_")[1])
                    baseline_model = generate_model(
                        model_depth=model_depth, 
                        num_classes=num_classes
                    )
                    print("The total trainable parameters of the simple ResNet with depth " + str(model_depth) + " are: " + str(count_parameters(baseline_model)))
        
                else:
                    print("Wrong input for four_or_seven. Options are 400 or 700")
            
            else:
                print("Wrong input for 'choose_resnet_architecture'. Options are r_one, r_two")
                
        elif model_name == "c3d":
            # baseline_model = C3DBasic(
            #     in_channels=3,
            #     num_classes=ucf101_num_classes
            # )
            baseline_model = C3D(
                in_channels=3,
                num_classes=num_classes
            )
            print("The total trainable parameters of the simple C3D are: " + str(count_parameters(baseline_model)))
        elif model_name == "convlstm":
            baseline_model = ConvLSTM3DModel(
                in_channels=3,
                num_classes=num_classes
            )
            print("The total trainable parameters of the simple ConvLSTM3DModel are: " + str(count_parameters(baseline_model)))
        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1294")
            sys.exit()
    elif "pretrained" in pretrained_or_simple_model:
        if "resnet" in model_name:
            if choose_resnet_architecture == 'r_one':
                ucf_pretrained_model_path = "/gpu-data/UCF101/pretrained_models/resnet_18_model_0716.pth"
                baseline_model = PreTrainedResNetVideo(
                    num_classes=num_classes,
                    device=device,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_path=ucf_pretrained_model_path,
                    num_freeze_layers=frozen_layers
                )
                print("The total trainable parameters of the pretrained ResNet are: " + str(count_parameters(baseline_model)))
            elif choose_resnet_architecture == 'r_two':
                if four_or_seven == 400:
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-" + str(model_depth) + "-kinetics.pth"
                    baseline_model = PreTrainedResNetVideo400(
                        num_classes=num_classes, 
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device
                    )
                    print("The total trainable parameters of the simple ResNet with depth " + str(model_depth) + " are: " + str(count_parameters(baseline_model)))
                elif four_or_seven == 700:
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-" + str(model_depth) + "-kinetics.pth"
                    baseline_model = PreTrainedResNetVideo700(
                        num_classes=num_classes, 
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device
                    )
                    print("The total trainable parameters of the simple ResNet with depth " + str(model_depth) + " are: " + str(count_parameters(baseline_model)))
                    
                else:
                    print("Wrong input for 'four_or_seven'. Options are 400 or 700")

            elif choose_resnet_architecture == 'r_three':
                model_depth = int(model_name.split("_")[1])
                pretrained_model_path = "/gpu-data/pretrained_models/resnet-" + str(model_depth) + "-kinetics.pth"
                baseline_model = PreTrainedResNetVideo400FL3(
                    num_classes=num_classes, 
                    model_depth=model_depth,
                    pretrained_model_path=pretrained_model_path,
                    num_freeze_layers=frozen_layers,
                    device=device
                )
                print("The total trainable parameters of the simple ResNet with depth " + str(model_depth) + " are: " + str(count_parameters(baseline_model)))
            else:
                print("Wrong input for 'choose_resnet_architecture'. Options are r_one, r_two")
   
        elif model_name == "c3d":
            print("Model C3D pretrained under construction...")
        elif model_name == "convlstm":
            print("Model ConvLSTM pretrained under construction...")
        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1312")
            sys.exit()
    else:
        print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 1315")
        sys.exit()

################################################################################################################################################
###_______________________________________________  Multi-step Transfer Learning model ______________________________________________________###
################################################################################################################################################

elif standard_or_multitask_model == "multistep_tl" :
    # Choose the classes of the dataset / ouput of the model
    if dataset_chooser == "UCF101":
        num_classes = 101
    elif dataset_chooser == "NTURGBD":
        num_classes = 120
    elif dataset_chooser == "IsoGD_rgb" or dataset_chooser == "IsoGD_depth":
        num_classes = 249
    elif dataset_chooser == "NVGesture_rgb" or dataset_chooser == "NVGesture_depth":
        num_classes = 25
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        #TODO: It needs so much work... well the problem is what
        # are you gonna do with the classes of the model
        #if pretrained_or_simple_model == "simple" :
        num_classes = 350
    elif dataset_chooser == "NTURGBD_ar":
        num_classes = 97
    elif dataset_chooser == "NTURGBD_gr_IsoGD_rgb":
        num_classes = 23 + 249      # NO overlap in classes
        #num_classes = 21 + 249      # overlap in classes
    elif dataset_chooser == "NTURGBD_gr_NVGesture_rgb":
        num_classes = 23 + 25
    else:
        print("Wrong dataset_chooser input for [standard -> UCF101 -> dataset_chooser]! Options are: UCF101 or IsoGD or NTURGBD or NVGesture! \n Check line 2546")
        sys.exit()
    # Choose pretrained or simple model and which model to use
    if "simple" in pretrained_or_simple_model :
        if "resnet" in model_name:
            if model_name == "resnet_18" :
                multitl_model = ResNetVideoMultiTransfer(
                    num_classes=num_classes, 
                    device=device,
                    is_first_train=is_first_train,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_name=pretrained_model_name,
                    num_freeze_layers=frozen_layers
                )
                print("The total trainable parameters of the simple ResNet are: " + str(count_parameters(multitl_model)))
            else:
                print('under construction')
                #TODO: 08/21/24 - Adjust the different resnet options to fit the 
                # multi-step transfer learning structure
                # #resnet_18 = generate_model(model_depth=18, num_classes=ucf101_num_classes)
                # if model_name == "resnet_18" :
                #     baseline_model = ResNetVideoMultiTransfer(
                #         block=BasicBlock, 
                #         conv_makers=[Convolution3D] * 4, 
                #         layers=[2, 2, 2, 2], 
                #         stem=BasicStem, 
                #         num_classes=num_classes
                #     )
                #     print("The total trainable parameters of the simple ResNet are: " + str(count_parameters(baseline_model)))
                # else: 
                #     model_depth = int(model_name.split("_")[1])
                #     baseline_model = generate_model(
                #         model_depth=model_depth, 
                #         num_classes=num_classes
                #     )
        elif model_name == "c3d":
            # baseline_model = C3DBasic(
            #     in_channels=3,
            #     num_classes=ucf101_num_classes
            # )
            baseline_model = C3D(
                in_channels=3,
                num_classes=num_classes
            )
            print("The total trainable parameters of the simple C3D are: " + str(count_parameters(baseline_model)))
        elif model_name == "convlstm":
            baseline_model = ConvLSTM3DModel(
                in_channels=3,
                num_classes=num_classes
            )
        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1294")
            sys.exit()
    elif "pretrained" in pretrained_or_simple_model:
        if "resnet" in model_name:
            if model_name == "resnet_18" :
                multitl_model = PretrainedResNetVideoMultiTransfer(
                    num_classes=num_classes, 
                    device=device,
                    is_first_train=is_first_train,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_path=pretrained_model_name,
                    num_freeze_layers=frozen_layers
                )
                print("The total trainable parameters of the simple ResNet are: " + str(count_parameters(multitl_model)))
            else:
                print('under construction')
                #TODO: 08/21/24 - Adjust the different resnet options to fit the 
                # if model_name == "resnet_18":
                #     ucf_pretrained_model_path = "/gpu-data/UCF101/pretrained_models/resnet_18_model_0716.pth"
                #     baseline_model = PreTrainedResNetVideo(
                #         num_classes=num_classes,
                #         device=device,
                #         dataset_pretrained_model_chooser=pretrained_or_simple_model,
                #         pretrained_model_path=ucf_pretrained_model_path,
                #         num_freeze_layers=frozen_layers
                #     )
                #     print("The total trainable parameters of the pretrained ResNet are: " + str(count_parameters(baseline_model)))
                # else:
                #     model_depth = int(model_name.split("_")[1])
                #     pretrained_model_path = ""
                #     baseline_model = PreTrainedResNetVideo700(
                #         num_classes=num_classes, 
                #         model_depth=model_depth,
                #         pretrained_model_path=pretrained_model_path,
                #         num_freeze_layers=frozen_layers,
                #         device=device
                #     )
        elif model_name == "c3d":
            print("Model C3D pretrained under construction...")
        elif model_name == "convlstm":
            print("Model ConvLSTM pretrained under construction...")
        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1312")
            sys.exit()
    else:
        print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 1315")
        sys.exit()

##############################################################################################################################################
###____________________________________________________________ Multitask model ___________________________________________________________###
##############################################################################################################################################

elif standard_or_multitask_model == "multitask":
    # Choose the classes of the dataset / ouput of the model
    if dataset_chooser == "UCF101":
        task_outputs = ucf101_task_outputs
    elif dataset_chooser == "NTURGBD":
        task_outputs = nturgbd_task_outputs
    elif dataset_chooser == "IsoGD_rgb" or dataset_chooser == "IsoGD_depth":
        task_outputs = isogd_task_outputs
    elif dataset_chooser == "NVGesture_rgb" or dataset_chooser == "NVGesture_depth":
        # haven't made this one
        task_outputs = 25
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        task_outputs = {0:101, 1:249}
    elif dataset_chooser == "NTURGBD_IsoGD_rgb":
        task_outputs = {0:120, 1:249}
    elif dataset_chooser == "NTURGBD_ar_IsoGD_rgb+":
        task_outputs = {0:97, 1:272} # 272 = 23 + 249           # NO overlap in classes
        #task_outputs = {0:97, 1:272} # 272 = 23 + 249           # overlap in classes
    elif dataset_chooser == "UCF101_NVGesture_rgb":
        task_outputs = {0:101, 1:25}
    elif dataset_chooser == "NTURGBD_NVGesture_rgb":
        task_outputs = {0:120, 1:25}
    elif dataset_chooser == "NTURGBD_ar_NVGesture_rgb+":
        task_outputs = {0:97, 1:48} # 48 = 23 + 25
    elif dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        task_outputs = {0:249, 1:249}
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        task_outputs = {0:25, 1:25}
    elif dataset_chooser == "2ARs_2GRs":
        task_outputs = {0:101, 1:120, 2:249, 3:25} 
    else:
        print("Wrong dataset_chooser input for [standard -> UCF101 -> dataset_chooser]! Options are: UCF101 or IsoGD or NTURGBD or NVGesture! \n Check line 2546")
        sys.exit()
    
    if "simple" in pretrained_or_simple_model :

        if "resnet" in model_name:
            #____________________________________________ LWS Sharing Model ____________________________________________#
            mtl_lws = LearnedSharingResNet(
                task_outputs=task_outputs, 
                num_modules=2, 
                block=BasicBlock, 
                conv_makers=[Convolution3D] * 4, 
                layers=[2, 2, 2, 2]
            )
            print("The total trainable parameters of the ResNet with LWS sharing are: " + str(count_parameters(mtl_lws)))

            #_______________________________________ Hard Parameter Sharing Model ______________________________________#
            mtl_full = HPSResNet(
                task_outputs=task_outputs,
                block=BasicBlock, 
                conv_makers=[Convolution3D] * 4, 
                layers=[2, 2, 2, 2], 
                stem=BasicStem
            )
            print("The total trainable parameters of the ResNet with Full sharing are: " + str(count_parameters(mtl_full)))

            #_______________________________________ Soft Parameter Sharing Model ______________________________________#
            alpha_same_ = cross_stitch_sigma
            alpha_diff_ = 1.0 - cross_stitch_sigma
            mtl_cross_stich = CrossStitchResNetVideo(
                task_outputs=task_outputs, 
                block=BasicBlock, 
                conv_makers=[Convolution3D] * 4, 
                layers=[2, 2, 2, 2],
                alpha_same=alpha_same_, 
                alpha_diff=alpha_diff_
            )
            print("The total trainable parameters of the ResNet with Cross-Stitch sharing are: " + str(count_parameters(mtl_cross_stich)))

            #___________________________________________ Task Routing Model ____________________________________________#
            mtl_matl = MaTLResnet(
                task_outputs=task_outputs, 
                block=BasicBlock, 
                conv_makers=[Convolution3D] * 4, 
                layers=[2, 2, 2, 2],
                sigma=0.2, 
                frames_per_clip=frames_per_clip,
                device=device
            )
            print("The total trainable parameters of the ResNet with MaTL sharing are: " + str(count_parameters(mtl_matl)))
        
        elif model_name == "c3d":
            #____________________________________________ LWS Sharing Model ____________________________________________#
            mtl_lws = C3DLWS(
                task_outputs=task_outputs, 
                num_modules=len(list(task_outputs.keys()))
            )
            print("The total trainable parameters of the ResNet with LWS sharing are: " + str(count_parameters(mtl_lws)))

            #____________________________________________ Full Sharing Model ____________________________________________#
            mtl_full = HPSC3D(
                task_outputs=task_outputs,
                in_channels=3
            )
            print("The total trainable parameters of the ResNet with Full sharing are: " + str(count_parameters(mtl_full)))

            #_______________________________________ Soft Parameter Sharing Model ______________________________________#
            alpha_same_ = cross_stitch_sigma
            alpha_diff_ = 1.0 - cross_stitch_sigma
            mtl_cross_stich = CrossStitchC3D(
                task_outputs=task_outputs, 
                alpha_same=alpha_same_, 
                alpha_diff=alpha_diff_
            )
            print("The total trainable parameters of the ResNet with Cross-Stitch sharing are: " + str(count_parameters(mtl_cross_stich)))

            #___________________________________________ Task Routing Model ____________________________________________#
            #print("Model C3D under construction...")

        elif model_name == "convlstm":
            #____________________________________________ LWS Sharing Model ____________________________________________#
            mtl_lws = ConvLSTM3DMultitaskLWS(
                task_outputs=task_outputs,
                num_modules=len(task_outputs)
            )
            print("The total trainable parameters of the ConvLSTM with LWS sharing are: " + str(count_parameters(mtl_lws)))

            #____________________________________________ Full Sharing Model ____________________________________________#
            #mtl_full = ConvLSTM3DMultitaskFull(task_outputs=cross_data_task_outputs)
            
            mtl_full = HPSConvLSTM3D(
                task_outputs=task_outputs,
                in_channels=3
            )
            print("The total trainable parameters of the ConvLSTM with Full sharing are: " + str(count_parameters(mtl_full)))

            #_______________________________________ Soft Parameter Sharing Model ______________________________________#
            alpha_same_ = cross_stitch_sigma
            alpha_diff_ = 1.0 - cross_stitch_sigma
            mtl_cross_stich = CrossStitchConvLSTM3DModel(
                task_outputs=task_outputs,
                alpha_same=alpha_same_, 
                alpha_diff=alpha_diff_
            )
            print("The total trainable parameters of the ResNet with Cross-Stitch sharing are: " + str(count_parameters(mtl_cross_stich)))

        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1823")
            sys.exit()

    elif "pretrained" in pretrained_or_simple_model :
        if "resnet" in model_name:
            if choose_resnet_architecture == 'r_one':
                #ucf_pretrained_model_path = "/gpu-data/UCF101/pretrained_models/resnet_18_model_0716.pth"
                ucf_pretrained_model_path = "/gpu-data/UCF101/pretrained_models/pretrained_kinetics_resnet_ucf101_model_1008.pth"
                #____________________________________________ LWS Sharing Model ____________________________________________#
                mtl_lws = PreTrainedR3D18LWS(
                    task_outputs=task_outputs, 
                    num_modules=len(list(task_outputs.keys())), 
                    device=device,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_path=ucf_pretrained_model_path,
                    num_freeze_layers=frozen_layers
                )
                print("The total trainable parameters of the ResNet with LWS sharing are: " + str(count_parameters(mtl_lws)))

                #____________________________________________ Full Sharing Model ____________________________________________#
                mtl_full = HPSPretrainedResNet(
                    task_outputs=task_outputs,
                    device=device,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_path=ucf_pretrained_model_path,
                    num_freeze_layers=frozen_layers
                )
                print("The total trainable parameters of the ResNet with Full sharing are: " + str(count_parameters(mtl_full)))

                #_______________________________________ Soft Parameter Sharing Model ______________________________________#
                alpha_same_ = cross_stitch_sigma
                alpha_diff_ = 1.0 - cross_stitch_sigma
                mtl_cross_stich = CrossStitchPretrainedResNetVideo(
                    task_outputs=task_outputs, 
                    alpha_same=alpha_same_, 
                    alpha_diff=alpha_diff_,
                    device=device,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_path=ucf_pretrained_model_path,
                    num_freeze_layers=frozen_layers
                )
                print("The total trainable parameters of the ResNet with Cross-Stitch sharing are: " + str(count_parameters(mtl_cross_stich)))

                #___________________________________________ Task Routing Model ____________________________________________#
                matl_sigma = cross_stitch_sigma
                mtl_matl = MaTLPretrainedResnetVideo(
                    task_outputs=task_outputs, 
                    sigma=matl_sigma, 
                    device=device,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    num_freeze_layers=frozen_layers   
                )
                print("The total trainable parameters of the ResNet with MaTL sharing are: " + str(count_parameters(mtl_matl)))
            
            elif choose_resnet_architecture == 'r_two':
                if four_or_seven == 400:
                    #____________________________________________ Full Sharing Model ____________________________________________#
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-"+str(model_depth)+"-kinetics.pth"
                    mtl_full = HPSPretrainedResNet400(
                        task_outputs=task_outputs,
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        device=device,
                        num_freeze_layers=frozen_layers
                    )
                    print("The total trainable parameters of the ResNet with Full sharing are: " + str(count_parameters(mtl_full)))
                
                    #_______________________________________ Soft Parameter Sharing Model ______________________________________#
                    alpha_same_ = cross_stitch_sigma
                    alpha_diff_ = 1.0 - cross_stitch_sigma
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-"+str(model_depth)+"-kinetics.pth"
                    mtl_cross_stich = CrossStitchPretrainedResNet400(
                        task_outputs=task_outputs, 
                        alpha_same=alpha_same_, 
                        alpha_diff=alpha_diff_,
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device
                    )
                    print("The total trainable parameters of the ResNet with Cross-Stitch sharing are: " + str(count_parameters(mtl_cross_stich)))
                    
                    #____________________________________________ LWS Sharing Model ____________________________________________#
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-"+str(model_depth)+"-kinetics.pth"
                    mtl_lws = LWSPretrainedResNet400(
                        task_outputs=task_outputs, 
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device
                    )
                    print("The total trainable parameters of the ResNet with LWS sharing are: " + str(count_parameters(mtl_lws)))

                    #___________________________________________ Task Routing Model ____________________________________________#
                    matl_sigma = cross_stitch_sigma
                    mtl_matl = MaTLPretrainedResNet400(
                        task_outputs=task_outputs, 
                        sigma=matl_sigma, 
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device  
                    )
                    print("The total trainable parameters of the ResNet with MaTL sharing are: " + str(count_parameters(mtl_matl)))
            
                elif four_or_seven == 700:
                    print("Under Construction... Errors will occur... :)")
                    #____________________________________________ Full Sharing Model ____________________________________________#
                    model_depth = int(model_name.split("_")[1])
                    # pretrained_model_path = "/gpu-data/pretrained_models/resnet-"+str(model_depth)+"-kinetics.pth"
                    pretrained_model_path = "/gpu-data/pretrained_models/r3d"+str(model_depth)+"_K_200ep.pth"
                    mtl_full = HPSPretrainedResNet700(
                        task_outputs=task_outputs,
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        device=device,
                        num_freeze_layers=frozen_layers
                    )
                    print("The total trainable parameters of the ResNet with Full sharing are: " + str(count_parameters(mtl_full)))
                

                else:
                    print("Wrong input for four_or_seven. Options are 400 or 700")
            
            elif choose_resnet_architecture == 'r_three':
                #____________________________________________ Full Sharing Model ____________________________________________#
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-"+str(model_depth)+"-kinetics.pth"
                    mtl_full = HPSPretrainedResNet400FL3(
                        task_outputs=task_outputs,
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        device=device,
                        num_freeze_layers=frozen_layers
                    )
                    print("The total trainable parameters of the ResNet with Full sharing are: " + str(count_parameters(mtl_full)))
                
                    #_______________________________________ Soft Parameter Sharing Model ______________________________________#
                    alpha_same_ = cross_stitch_sigma
                    alpha_diff_ = 1.0 - cross_stitch_sigma
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-"+str(model_depth)+"-kinetics.pth"
                    mtl_cross_stich = CrossStitchPretrainedResNet400FL3(
                        task_outputs=task_outputs, 
                        alpha_same=alpha_same_, 
                        alpha_diff=alpha_diff_,
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device
                    )
                    print("The total trainable parameters of the ResNet with Cross-Stitch sharing are: " + str(count_parameters(mtl_cross_stich)))
                    
                    #____________________________________________ LWS Sharing Model ____________________________________________#
                    model_depth = int(model_name.split("_")[1])
                    pretrained_model_path = "/gpu-data/pretrained_models/resnet-"+str(model_depth)+"-kinetics.pth"
                    mtl_lws = LWSPretrainedResNet400FL3(
                        task_outputs=task_outputs, 
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device
                    )
                    print("The total trainable parameters of the ResNet with LWS sharing are: " + str(count_parameters(mtl_lws)))

                    #___________________________________________ Task Routing Model ____________________________________________#
                    matl_sigma = cross_stitch_sigma
                    mtl_matl = MaTLPretrainedResNet400FL3(
                        task_outputs=task_outputs, 
                        sigma=matl_sigma, 
                        model_depth=model_depth,
                        pretrained_model_path=pretrained_model_path,
                        num_freeze_layers=frozen_layers,
                        device=device  
                    )
                    print("The total trainable parameters of the ResNet with MaTL sharing are: " + str(count_parameters(mtl_matl)))

            else:
                print("Wrong input for 'choose_resnet_architecture'. Options are r_one, r_two")
   

        elif model_name == "c3d":
            print("Model C3D under construction...")

        elif model_name == "convlstm":
            print("Model ConvLSTM under construction...")

        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1867")
            sys.exit()

    else:
        print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 1871")
        sys.exit()

##############################################################################################################################################
###__________________________________________________________ Multimodal model ____________________________________________________________###
##############################################################################################################################################

elif standard_or_multitask_model == "multimodal":
    if dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        num_classes = 249
    elif dataset_chooser == "NTU_rgb_NTU_depth":
        num_classes = 120
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        num_classes = 25
    else:
        print("Wrong dataset_chooser input! Options are: IsoGD_rgb_IsoGD_depth or NTU_rgb_NTU_depth! \n Check line 2927")
        sys.exit()

    if "simple" in pretrained_or_simple_model :
        if "resnet" in model_name:
            if model_name == "resnet_18":
                multimodal_model = ResNetMultimodal(
                    block=BasicBlock, 
                    conv_makers=[Convolution3D] * 4, 
                    layers=[2, 2, 2, 2], 
                    stem=BasicStem, 
                    num_classes=num_classes
                )
            else:
                model_depth = int(model_name.split("_")[1])
                multimodal_model = generate_model_multimodal(
                    model_depth=model_depth, 
                    num_classes=num_classes
                )
        elif model_name == "c3d":
            print("Multimodal c3d under construction...")
        elif model_name == "convlstm":
            multimodal_model = ConvLSTM3DMultimodal(num_classes=num_classes)
            print("The total trainable parameters of the multimodal ConvLSTM are: " + str(count_parameters(multimodal_model)))
        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 2030")
            sys.exit()

    elif "pretrained" in pretrained_or_simple_model:
        if "resnet" in model_name:
            if model_name == "resnet_18":
                multimodal_model = PreTrainedResNetVideoMultimodal(
                    num_classes=num_classes,
                    device=device,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_path="",
                    num_freeze_layers=frozen_layers
                )
            else:
                model_depth = int(model_name.split("_")[1])
                pretrained_model_path = ""
                multimodal_model = PreTrainedResNetVideoMultimodal700(
                    num_classes=num_classes, 
                    model_depth=model_depth,
                    dataset_pretrained_model_chooser=pretrained_or_simple_model,
                    pretrained_model_path=pretrained_model_path,
                    num_freeze_layers=frozen_layers,
                    device=device
                )
            print("The total trainable parameters of the multimodal ResNet are: " + str(count_parameters(multimodal_model)))
        elif model_name == "c3d":
            print("Multimodal pretrained c3d under construction...")
        elif model_name == "convlstm":
            print("Multimodal pretrained convlstm under construction...")
        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 2041")
            sys.exit()

    else:
        print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 2045")
        sys.exit()

##############################################################################################################################################
###___________________________________________________ Multitask - Multimodal model _______________________________________________________###
##############################################################################################################################################

elif standard_or_multitask_model == "multimodal_multitask":
    if dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        task_outputs = {0:249, 1:249}
    elif dataset_chooser == "NTU_rgb_NTU_depth":
        task_outputs = {0:120, 1:120}
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        task_outputs = {0:25, 1:25}
    else:
        print("Wrong dataset_chooser input! Options are: IsoGD_rgb_IsoGD_depth or NTU_rgb_NTU_depth! \n Check line 2975")
        sys.exit()
    
    if "simple" in pretrained_or_simple_model :
        if "resnet" in model_name:
            print("Multimodal multitask resnet under construction...")
            #____________________________________________ LWS Sharing Model ____________________________________________#
            #_______________________________________ Hard Parameter Sharing Model ______________________________________#
            #_______________________________________ Soft Parameter Sharing Model ______________________________________#
            #___________________________________________ Task Routing Model ____________________________________________#
            
        elif model_name == "c3d":
            print("Multimodal multitask c3d under construction...")
            #____________________________________________ LWS Sharing Model ____________________________________________#
            #_______________________________________ Hard Parameter Sharing Model ______________________________________#
            #_______________________________________ Soft Parameter Sharing Model ______________________________________#
            #___________________________________________ Task Routing Model ____________________________________________#
            
        elif model_name == "convlstm":
            print("Multimodal multitask convlstm under construction...")
            #____________________________________________ LWS Sharing Model ____________________________________________#
            #_______________________________________ Hard Parameter Sharing Model ______________________________________#
            #_______________________________________ Soft Parameter Sharing Model ______________________________________#
            #___________________________________________ Task Routing Model ____________________________________________#
            
        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1823")
            sys.exit()

    elif "pretrained" in pretrained_or_simple_model :
        if "resnet" in model_name:
            #ucf_pretrained_model_path = "/gpu-data/UCF101/pretrained_models/resnet_18_model_0716.pth"
            ucf_pretrained_model_path = "/gpu-data/UCF101/pretrained_models/pretrained_kinetics_resnet_ucf101_model_1008.pth"
            #____________________________________________ LWS Sharing Model ____________________________________________#
            multimodal_mtl_lws = PreTrainedR3D18LWS_Multimodal(
                task_outputs=task_outputs, 
                num_modules=len(list(task_outputs.keys())), 
                device=device,
                dataset_pretrained_model_chooser=pretrained_or_simple_model,
                pretrained_model_path=ucf_pretrained_model_path,
                num_freeze_layers=frozen_layers
            )
            print("The total trainable parameters of the ResNet with LWS sharing are: " + str(count_parameters(multimodal_mtl_lws)))

            #____________________________________________ Full Sharing Model ____________________________________________#
            multimodal_mtl_full = HPSPretrainedResNetMultimodal(
                task_outputs=task_outputs,
                device=device,
                dataset_pretrained_model_chooser=pretrained_or_simple_model,
                pretrained_model_path=ucf_pretrained_model_path,
                num_freeze_layers=frozen_layers
            )
            print("The total trainable parameters of the ResNet with Full sharing are: " + str(count_parameters(multimodal_mtl_full)))

            #_______________________________________ Soft Parameter Sharing Model ______________________________________#
            alpha_same_ = cross_stitch_sigma
            alpha_diff_ = 1.0 - cross_stitch_sigma
            multimodal_mtl_cross_stich = CrossStitchPretrainedResNetVideoMultimodal(
                task_outputs=task_outputs, 
                alpha_same=alpha_same_, 
                alpha_diff=alpha_diff_,
                device=device,
                dataset_pretrained_model_chooser=pretrained_or_simple_model,
                pretrained_model_path=ucf_pretrained_model_path,
                num_freeze_layers=frozen_layers
            )
            print("The total trainable parameters of the ResNet with Cross-Stitch sharing are: " + str(count_parameters(multimodal_mtl_cross_stich)))

            #___________________________________________ Task Routing Model ____________________________________________#
            # multimodal_mtl_matl = MaTLPretrainedResnetVideo(
            #     task_outputs=task_outputs, 
            #     sigma=0.6, 
            #     device=device,
            #     dataset_pretrained_model_chooser=pretrained_or_simple_model,
            #     pretrained_model_path=ucf_pretrained_model_path,
            #     frames_per_clip=FRAMES_PER_CLIP,
            #     num_freeze_layers=frozen_layers   
            # )
            # print("The total trainable parameters of the ResNet with MaTL sharing are: " + str(count_parameters(mtl_matl)))
        
        elif model_name == "c3d":
            print("Model C3D under construction...")

        elif model_name == "convlstm":
            print("Model ConvLSTM under construction...")

        else:
            print("Wrong model_name input! Options are: resnet , c3d or convlstm! \n Check line 1867")
            sys.exit()

    else:
        print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 1871")
        sys.exit()

else:
    print("Wrong standard_or_multitask_model input! The options are: standard, multitask or task! \n Check line 2080")
    sys.exit()
    
################################################################################################################################################
################################################################################################################################################
"""                                                     Choose standard or multitask training                                                """
################################################################################################################################################
################################################################################################################################################

################################################################################################################################################
###____________________________________________________________ Standard training ___________________________________________________________###
################################################################################################################################################

if standard_or_multitask_train == "standard" :
    # Choose the name of the dataset / ouput of the file results
    if dataset_chooser == "UCF101":
        this_dataset_name = "_ucf101_fl"
    elif dataset_chooser == "NTURGBD":
        this_dataset_name = "_nturgbd_fl"
    elif dataset_chooser == "IsoGD_rgb":
        this_dataset_name = "_isogd_rgb_fl"
    elif dataset_chooser == "IsoGD_depth":
        this_dataset_name = "_isogd_depth_fl"
    elif dataset_chooser == "NVGesture_rgb":
        this_dataset_name = "_nvgesture_rgb_fl"
    elif dataset_chooser == "NVGesture_depth":
        this_dataset_name = "_nvgesture_depth_fl"
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        #TODO: It needs so much work... well the problem is what
        # are you gonna do with the classes of the model
        #if pretrained_or_simple_model == "simple" :
        this_dataset_name = "_ucf101_isogd_rgb_fl"
    elif dataset_chooser == "NTURGBD_ar":
        this_dataset_name = "_nturgbd_ar_fl"
    elif dataset_chooser == "NTURGBD_gr_IsoGD_rgb":
        this_dataset_name = "_cross_nturgbd_gr_isogd_rgb_fl"
    elif dataset_chooser == "NTURGBD_gr_NVGesture_rgb":
        this_dataset_name = "_cross_nturgbd_gr_nvgesture_rgb_fl"
    else:
        print("Wrong dataset_chooser input for [standard -> UCF101 -> dataset_chooser]! Options are: UCF101 or IsoGD or NTURGBD or NVGesture! \n Check line 2546")
        sys.exit()
    # Define the name of the output file
    if "simple" in pretrained_or_simple_model :
        #results_name = "custom_" + model_name + this_dataset_name + str(frozen_layers) + "_"
        results_name = "custom_" + model_name + this_dataset_name[:-2]
    elif "pretrained_UCF101" in pretrained_or_simple_model:
        results_name = "pretrained_ucf101_" + model_name + this_dataset_name + str(frozen_layers) + "_"
    elif "pretrained_Kinetics" in pretrained_or_simple_model:
        results_name = pretrained_or_simple_model + "_" + model_name + this_dataset_name + str(frozen_layers) + "_"
    else:
        print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 2102")
        sys.exit()

    if train_or_results == "train":
        if epochs_or_iterations == "epochs":
            print("under construction...")
        
        elif epochs_or_iterations == "iterations":
            CHECKPOINT = 20
            baseline_model_trainer = TrainerBaseline(
                model=baseline_model, 
                train_loader=trainloader, 
                valid_loader=valloader,
                test_loader=testloader, 
                optimizer=optimizer, 
                criterion=nn.CrossEntropyLoss(),
                lr=lr, 
                lr_scheduler=lr_scheduler,
                model_state=results_name+"model_"+date, 
                csv_results_filename=results_name+date,
                model_name=results_name,
                task_type="total",
                checkpoint=CHECKPOINT, 
                pretrained_or_simple=pretrained_or_simple_model,
                device=device,
                in_media_train=in_media_train,
                pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
            )
            
            for iteration in range(iterations):
                baseline_model_trainer.trainstep(iteration)
                # if iteration % (50*CHECKPOINT) == 0:
                #     baseline_model_trainer.validation(iteration)

                if iteration == 20000:
                    baseline_model_trainer.evaluation()

                if iteration == 50000:
                    baseline_model_trainer.evaluation()
            
            baseline_model_trainer.evaluation()

        else:
            print("Wrong epochs_or_iterations input! Options are: epochs or iterations! \n Check line 2389")
            sys.exit()

    elif train_or_results == "results":
        print("under construction")
    
    else: 
        print("Wrong input for train_or_results. Options are 'train' or 'results' .")

################################################################################################################################################
###______________________________________________  Multi-step Transfer Learning training ____________________________________________________###
################################################################################################################################################

elif standard_or_multitask_train == "multistep_tl" :

    if not os.path.exists("/models/pretrained_models/"):
        os.mkdir("/models/pretrained_models/")
        print("created folder '/models/pretrained_models/'")

    if is_first_train == "True":
        this_is_first_train = True
    elif is_first_train == "False":
        this_is_first_train = False
    else:
        print("Wrong is_first_train input! The options are: True or False! \n Check line 1284")
        sys.exit()
    
    # Choose the name of the dataset / ouput of the file results
    if dataset_chooser == "UCF101":
        this_dataset_name = "_ucf101_fl"
    elif dataset_chooser == "NTURGBD":
        this_dataset_name = "_nturgbd_fl"
    elif dataset_chooser == "IsoGD_rgb":
        this_dataset_name = "_isogd_rgb_fl"
    elif dataset_chooser == "IsoGD_depth":
        this_dataset_name = "_isogd_depth_fl"
    elif dataset_chooser == "NVGesture_rgb":
        this_dataset_name = "_nvgesture_rgb_fl"
    elif dataset_chooser == "NVGesture_depth":
        this_dataset_name = "_nvgesture_depth_fl"
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        #TODO: It needs so much work... well the problem is what
        # are you gonna do with the classes of the model
        #if pretrained_or_simple_model == "simple" :
        this_dataset_name = "_ucf101_isogd_rgb_fl"
    elif dataset_chooser == "NTURGBD_ar":
        this_dataset_name = "_nturgbd_ar_fl"
    elif dataset_chooser == "NTURGBD_gr_IsoGD_rgb":
        this_dataset_name = "_cross_nturgbd_gr_isogd_rgb_fl"
    elif dataset_chooser == "NTURGBD_gr_NVGesture_rgb":
        this_dataset_name = "_cross_nturgbd_gr_nvgesture_rgb_fl"
    else:
        print("Wrong dataset_chooser input for [standard -> UCF101 -> dataset_chooser]! Options are: UCF101 or IsoGD or NTURGBD or NVGesture! \n Check line 2546")
        sys.exit()

    if this_is_first_train: 
        # Define the name of the output file
        if "simple" in pretrained_or_simple_model :
            # results_name = "custom_" + model_name + this_dataset_name + str(frozen_layers) + "_"
            results_name = "custom_" + model_name + this_dataset_name[:-2]
        # elif "pretrained_UCF101" in pretrained_or_simple_model:
        #     results_name = "pretrained_ucf101_" + model_name + this_dataset_name + str(frozen_layers) + "_"
        elif "pretrained_Kinetics" in pretrained_or_simple_model:
            results_name = pretrained_or_simple_model + "_pretrained_on_" + model_name + this_dataset_name + str(frozen_layers) + "_"
        else:
            print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 2102")
            sys.exit()
    
    else:
        # Choose the previous model name
        if "ucf101" in pretrained_model_name:
            this_previous_dataset_name = "ucf101"
        elif "nturgbd" in pretrained_model_name:
            this_previous_dataset_name = "nturgbd"
        elif "isogd_rgb" in pretrained_model_name:
            this_previous_dataset_name = "isogd_rgb"
        elif "isogd_depth" in pretrained_model_name:
            this_previous_dataset_name = "isogd_depth"
        elif "nvgesture_rgb" in pretrained_model_name:
            this_previous_dataset_name = "nvgesture_rgb"
        elif "nvgesture_depth" in pretrained_model_name:
            this_previous_dataset_name = "nvgesture_depth"
        elif "ucf101_isogd_rgb" in pretrained_model_name:
            this_previous_dataset_name = "ucf101_isogd_rgb"
        elif "nturgbd_ar" in pretrained_model_name:
            this_previous_dataset_name = "nturgbd_ar"
        elif "nturgbd_gr_isogd_rgb" in pretrained_model_name:
            this_previous_dataset_name = "cross_nturgbd_gr_isogd_rgb"
        elif "nturgbd_gr_nvgesture_rgb" in pretrained_model_name:
            this_previous_dataset_name = "cross_nturgbd_gr_nvgesture_rgb"
        else:
            print("Wrong pretrained_model_name input! The options are: ucf101 or nturgbd or isogd_rgb or isogd_depth or nvgesture_rgb or nvgesture_depth! \n Check line 2142")
            sys.exit()
            
        # Define the name of the output file
        if "simple" in pretrained_or_simple_model :
            # results_name = "custom_multi_tl_" + model_name + "_from_" + this_previous_dataset_name + "_to_" + this_dataset_name + str(frozen_layers) + "_"
            results_name = "custom_multi_tl_" + model_name + "_from_" + this_previous_dataset_name + "_to_" + this_dataset_name[:-2]
        # elif "pretrained_UCF101" in pretrained_or_simple_model:
        #     results_name = "pretrained_ucf101_" + model_name + "_from_" + this_previous_dataset_name + "_to_" + this_dataset_name + str(frozen_layers) + "_"
        elif "pretrained_Kinetics" in pretrained_or_simple_model:
            results_name = pretrained_or_simple_model + "_" + model_name + "_from_" + this_previous_dataset_name + "_to_" + this_dataset_name + str(frozen_layers) + "_"
        else:
            print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 2102")
            sys.exit()

    if epochs_or_iterations == "epochs":
        print("under construction...")
    
    elif epochs_or_iterations == "iterations":
        CHECKPOINT = 20
        multitl_model_trainer = TrainerBaseline(
            model=multitl_model, 
            train_loader=trainloader, 
            valid_loader=valloader,
            test_loader=testloader, 
            optimizer=torch.optim.Adam, 
            criterion=nn.CrossEntropyLoss(),
            lr=lr, 
            lr_scheduler=lr_scheduler,
            model_state="pretrained_models/"+results_name+"model_"+date, 
            csv_results_filename=results_name+date,
            model_name=results_name,
            task_type="total",
            checkpoint=CHECKPOINT, 
            pretrained_or_simple=pretrained_or_simple_model,
            device=device,
            in_media_train=in_media_train,
            pretrained_model_path="/models/pretrained_models/"+results_name+"model_"+date+".pth"
        )
        
        for iteration in range(iterations):
            multitl_model_trainer.trainstep(iteration)
            # if iteration % (50*CHECKPOINT) == 0:
            #     multitl_model_trainer.validation(iteration)

            if iteration == 20000:
                multitl_model_trainer.evaluation()
        
        multitl_model_trainer.evaluation()

    else:
        print("Wrong epochs_or_iterations input! Options are: epochs or iterations! \n Check line 2389")
        sys.exit()

#################################################################################################################################################
###____________________________________________________________ Multitask training ___________________________________________________________###
#################################################################################################################################################

elif standard_or_multitask_train == "multitask":
    loss_fn = F.cross_entropy
    metric_fn = accuracy
    #---------------------------------------------------------- UCF 101 --------------------------------------------------------------------#
    if dataset_chooser == "UCF101":
        datasets_names = "_ucf101_l"
    #---------------------------------------------------------- NTURGBD 120 --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD":
        datasets_names = "_nturgbd_l"
    #-------------------------------------------------- IsoGD_rgb --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_rgb":
        datasets_names = "_isogd_rgb_l"
    #-------------------------------------------------- IsoGD_depth --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_depth":
        datasets_names = "_isogd_depth_l"
    #-------------------------------------------------- UCF101 IsoGD rgb --------------------------------------------------------------------#
    elif dataset_chooser == "UCF101_IsoGD_rgb":
        datasets_names = "_cross_ucf101_isogd_"
        num_tasks_ = 2
        task_0_names = [*range(1, 102, 1)]
        task_1_names = [*range(0, 249, 1)]
    #-------------------------------------------------- NTURGBD IsoGD rgb --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_IsoGD_rgb":
        datasets_names = "_cross_nturgbd_isogd_rgb_"
        num_tasks_ = 2
        task_0_names = [*range(1, 121, 1)]
        task_1_names = [*range(0, 249, 1)]
    #-------------------------------------------------- NTURGBD_ar IsoGD rgb + --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_ar_IsoGD_rgb+":
        datasets_names = "_cross_nturgbd_ar_isogd_rgb+_"
        num_tasks_ = 2
        # NO overalp in classes
        task_0_names = [*range(1, 98, 1)]
        task_1_names = [*range(0, 272, 1)]
        # overalp in classes
        #task_0_names = [*range(1, 98, 1)]
        #task_1_names = [*range(0, 272, 1)]
    #-------------------------------------------------- IsoGD_rgb IsoGD_depth --------------------------------------------------------------------#
    elif dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        datasets_names = "_isogd_rgb_isogd_depth_"
        num_tasks_ = 2
        task_0_names = [*range(0, 249, 1)]
        task_1_names = [*range(0, 249, 1)]
    #-------------------------------------------------- UCF101 NVGesture_rgb --------------------------------------------------------------------#
    elif dataset_chooser == "UCF101_NVGesture_rgb":
        datasets_names = "_cross_ucf101_nvgesture_rgb_"
        num_tasks_ = 2
        task_0_names = [*range(1, 102, 1)]
        task_1_names = [*range(0, 25, 1)]
    #-------------------------------------------------- NTURGBD_gr NVGesture_rgb --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_NVGesture_rgb":
        datasets_names = "_cross_nturgbd_nvgesture_rgb_"
        num_tasks_ = 2
        task_0_names = [*range(1, 121, 1)]
        task_1_names = [*range(0, 25, 1)]
    #-------------------------------------------------- NTURGBD_ar NVGesture_rgb + --------------------------------------------------------------------#
    elif dataset_chooser == "NTURGBD_ar_NVGesture_rgb+":
        datasets_names = "_cross_nturgbd_ar_nvgesture_rgb+_"
        num_tasks_ = 2
        task_0_names = [*range(1, 98, 1)]
        task_1_names = [*range(0, 48, 1)]
    #-------------------------------------------------- NVGesture_rgb NVGesture_depth --------------------------------------------------------------------#
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        datasets_names = "_cross_nvgesture_rgb_nvgesture_depth_"
        num_tasks_ = 2
        task_0_names = [*range(0, 25, 1)]
        task_1_names = [*range(0, 25, 1)]
    #-------------------------------------------------- 2ARs 2GRs --------------------------------------------------------------------#
    elif dataset_chooser == "2ARs_2GRs":
        datasets_names = "_cross_2ar_2gr_"
        num_tasks_ = 4
        task_0_names = [*range(1, 102, 1)]
        task_1_names = [*range(1, 121, 1)]
        task_2_names = [*range(0, 249, 1)]
        task_3_names = [*range(0, 25, 1)]
    else:
        print("Wrong dataset_chooser input for [multitask -> dataset_chooser]! Options are: UCF101_IsoGD_rgb or NTURGBD_IsoGD_rgb! \n Check line 2420")
        sys.exit()
    
    if training_multitask_method == "cross_stitch":
        if cross_stitch_sigma == 0.2:
            results_name = pretrained_or_simple_model + "_mtl_" + model_name + datasets_names + training_multitask_method + "_s02_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        elif cross_stitch_sigma == 0.8:
            results_name = pretrained_or_simple_model + "_mtl_" + model_name + datasets_names + training_multitask_method + "_s08_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        else:
            print("Wrong cross_stitch_sigma input! The options are: 0.2 or 0.8! \n Check line 5654")
            sys.exit()
    else:
        if "simple" in pretrained_or_simple_model :
            results_name = "custom_mtl_" + model_name + datasets_names + training_multitask_method + "_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        elif "pretrained_UCF101" in pretrained_or_simple_model:
            results_name = "pretrained_ucf101_mtl_" + model_name + datasets_names + training_multitask_method + "_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        elif "pretrained_Kinetics" in pretrained_or_simple_model:
            results_name = pretrained_or_simple_model + "_mtl_" + model_name + datasets_names + training_multitask_method + "_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        else:
            print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 3054")
            sys.exit()

    if train_or_results == "train":
        if epochs_or_iterations == "epochs":
            print("under construction 5724")
        
        elif epochs_or_iterations == "iterations":
            ###___________________________________ LWS TVT _____________________________________###
            if training_multitask_method == "lws":
                CHECKPOINT = 20
                mtl_lws_trainer = TrainerMTLLWSTVT(
                    model=mtl_lws, 
                    mtl_trainloader=mtl_trainloader, 
                    mtl_validloader=mtl_validloader,
                    mtl_testloader=mtl_testloader, 
                    optimizer=optimizer, 
                    loss_fn=loss_fn, 
                    metric_fn=metric_fn, 
                    num_tasks=num_tasks_, 
                    nes_samples=8, 
                    nes_lr=0.01,  
                    sgd_samples=8, 
                    sgd_lr=0.001, 
                    model_state=results_name+"model_"+date, 
                    csv_results_filename=results_name+date,
                    checkpoint=CHECKPOINT,
                    device=device,
                    lr_scheduler=lr_scheduler,
                    in_media_train=in_media_train,
                    pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
                )
                
                
                if iterations == 30000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration == 10000 or iteration == 20000:
                            mtl_lws_trainer.evaluation(iteration)
                if iterations == 20000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration == 10000:
                            mtl_lws_trainer.inference()
                elif iterations == 10000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_lws_trainer.save_the_model()
                elif iterations == 5000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_lws_trainer.save_the_model()
                else:
                    print("Do you want to rethink the iterations number for the LWS Network training? (iterations",iterations,")")
                    last_iteration = iterations - 1
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_lws_trainer.save_the_model()
                        if iteration == last_iteration:
                            mtl_lws_trainer.save_the_model()
                
                mtl_lws_trainer.inference()
                if in_media_train == "True" or iterations == 20000:
                    mtl_lws_trainer.get_per_class_acc()
                    if dataset_chooser == "2ARs_2GRs":
                        mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names, task_2_names, task_3_names])
                    else:
                        mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names])
            
            ###___________________________________ LWS Custom TVT ________________________________###
            elif training_multitask_method == "lws_custom":
                CHECKPOINT = 20
                mtl_lws_trainer = TrainerMTLLWSCustomTVT(
                    model=mtl_lws, 
                    mtl_trainloader=mtl_trainloader, 
                    mtl_validloader=mtl_validloader,
                    mtl_testloader=mtl_testloader, 
                    optimizer=optimizer, 
                    loss_fn=nn.CrossEntropyLoss(), 
                    loss_method=loss_method,
                    metric_fn=metric_fn, 
                    num_tasks=num_tasks_, 
                    nes_samples=8, 
                    nes_lr=0.01,  
                    sgd_samples=8, 
                    sgd_lr=0.001, 
                    model_state=results_name+"model_"+date, 
                    csv_results_filename=results_name+date, 
                    iterations=iterations, 
                    checkpoint=CHECKPOINT,
                    device=device,
                    lr_scheduler=lr_scheduler,
                    in_media_train=in_media_train,
                    pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
                )
                
                if iterations == 30000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration == 10000 or iteration == 20000:
                            mtl_lws_trainer.evaluation(iteration)
                if iterations == 20000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration == 10000:
                            mtl_lws_trainer.inference()
                elif iterations == 10000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_lws_trainer.save_the_model()
                elif iterations == 5000:
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_lws_trainer.save_the_model()
                else:
                    print("Do you want to rethink the iterations number for the LWS-MTLoss Network training? (iterations",iterations,")")
                    last_iteration = iterations - 1
                    for iteration in range(iterations):
                        mtl_lws_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_lws_trainer.save_the_model()
                        if iteration == last_iteration:
                            mtl_lws_trainer.save_the_model()
                
                mtl_lws_trainer.inference()
                if in_media_train == "True" or iterations == 20000:
                    mtl_lws_trainer.get_per_class_acc()
                    if dataset_chooser == "2ARs_2GRs":
                        mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names, task_2_names, task_3_names])
                    else:
                        mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names])
            

            ###___________________________________ Full TVT _________________________________###
            elif training_multitask_method == "full_custom":
                CHECKPOINT = 20
                mtl_full_trainer = TrainerMTLFullCustomTVT(
                    model=mtl_full, 
                    mtl_trainloader=mtl_trainloader,
                    mtl_validloader=mtl_validloader, 
                    mtl_testloader=mtl_testloader, 
                    optimizer=optimizer, 
                    loss_fn=nn.CrossEntropyLoss(), 
                    loss_method=loss_method,
                    metric_fn=metric_fn, 
                    num_tasks=num_tasks_, 
                    lr=0.001, 
                    model_state=results_name+"model_"+date, 
                    csv_results_filename=results_name+date, 
                    iterations=iterations, 
                    checkpoint=CHECKPOINT,
                    device=device,
                    lr_scheduler=lr_scheduler,
                    in_media_train=in_media_train,
                    pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
                )
                
                if iterations == 30000:
                    for iteration in range(iterations):
                        mtl_full_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_full_trainer.save_the_model()
                        if iteration == 10000 or iteration == 20000:
                            mtl_full_trainer.evaluation(iteration)
                if iterations == 20000:
                    for iteration in range(iterations):
                        mtl_full_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_full_trainer.save_the_model()
                        if iteration == 10000:
                            mtl_full_trainer.inference()
                elif iterations == 10000:
                    for iteration in range(iterations):
                        mtl_full_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_full_trainer.save_the_model()
                elif iterations == 5000:
                    for iteration in range(iterations):
                        mtl_full_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_full_trainer.save_the_model()
                else:
                    print("Do you want to rethink the iterations number for the HPS Network training? (iterations",iterations,")")
                    last_iteration = iterations - 1
                    for iteration in range(iterations):
                        mtl_full_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_full_trainer.save_the_model()
                        if iteration == last_iteration: 
                            mtl_full_trainer.save_the_model()
                
                mtl_full_trainer.inference()
                if in_media_train == "True" or iterations == 20000:
                    mtl_full_trainer.get_per_class_acc()
                    if dataset_chooser == "2ARs_2GRs":
                        mtl_full_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names, task_2_names, task_3_names])
                    else:
                        mtl_full_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names])
            
            
            ###____________________________________ MaTL Full TVT ____________________________________###
            elif training_multitask_method == "matl_full":
                CHECKPOINT = 20
                mtl_matl_trainer = TrainerMTLFullCustomTVT(
                    model=mtl_matl, 
                    mtl_trainloader=mtl_trainloader,
                    mtl_validloader=mtl_validloader, 
                    mtl_testloader=mtl_testloader, 
                    optimizer=optimizer, 
                    loss_fn=nn.CrossEntropyLoss(), 
                    loss_method=loss_method,
                    metric_fn=metric_fn, 
                    num_tasks=num_tasks_, 
                    lr=0.001, 
                    model_state=results_name+"model_"+date, 
                    csv_results_filename=results_name+date, 
                    iterations=iterations, 
                    checkpoint=CHECKPOINT,
                    device=device,
                    lr_scheduler=lr_scheduler,
                    in_media_train=in_media_train,
                    pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
                )
                
                if iterations == 30000:
                    for iteration in range(iterations):
                        mtl_matl_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_matl_trainer.save_the_model()
                        if iteration == 10000 or iteration == 20000:
                            mtl_matl_trainer.evaluation(iteration)
                if iterations == 20000:
                    for iteration in range(iterations):
                        mtl_matl_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_matl_trainer.save_the_model()
                        if iteration == 10000:
                            mtl_matl_trainer.inference()
                elif iterations == 10000:
                    for iteration in range(iterations):
                        mtl_matl_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_matl_trainer.save_the_model()
                elif iterations == 5000:
                    for iteration in range(iterations):
                        mtl_matl_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_matl_trainer.save_the_model()
                else:
                    print("Do you want to rethink the iterations number for the MaTL Network training? (iterations",iterations,")")
                    last_iteration = iterations - 1
                    for iteration in range(iterations):
                        mtl_matl_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_matl_trainer.save_the_model()
                        if iteration == last_iteration:
                            mtl_matl_trainer.save_the_model()
                
                mtl_matl_trainer.inference()
                if in_media_train == "True" or iterations == 20000:
                    mtl_matl_trainer.get_per_class_acc()
                    if dataset_chooser == "2ARs_2GRs":
                        mtl_matl_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names, task_2_names, task_3_names])
                    else:
                        mtl_matl_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names])
            
            
            ###___________________________________ Cross Stitch _____________________________________###
            elif training_multitask_method == "cross_stitch":
                # Option 1 : inputs : x, task = input
                CHECKPOINT = 20
                mtl_cross_stich_trainer = TrainerMTLFullCustomTVT(
                    model=mtl_cross_stich, 
                    mtl_trainloader=mtl_trainloader, 
                    mtl_validloader=mtl_validloader,
                    mtl_testloader=mtl_testloader, 
                    optimizer=optimizer, 
                    loss_fn=nn.CrossEntropyLoss(), 
                    loss_method=loss_method,
                    metric_fn=metric_fn, 
                    num_tasks=num_tasks_, 
                    lr=0.001, 
                    model_state=results_name+"model_"+date, 
                    csv_results_filename=results_name+date, 
                    iterations=iterations, 
                    checkpoint=CHECKPOINT,
                    device=device,
                    lr_scheduler=lr_scheduler,
                    in_media_train=in_media_train,
                    pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
                )
                
                if iterations == 30000:
                    for iteration in range(iterations):
                        mtl_cross_stich_trainer.trainstep(iteration)
                        if iteration == 10000 or iteration == 20000:
                            mtl_cross_stich_trainer.evaluation(iteration)
                if iterations == 20000:
                    for iteration in range(iterations):
                        mtl_cross_stich_trainer.trainstep(iteration)
                        if iteration == 10000:
                            mtl_cross_stich_trainer.inference()
                elif iterations == 10000:
                    for iteration in range(iterations):
                        mtl_cross_stich_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_cross_stich_trainer.save_the_model()
                elif iterations == 5000:
                    for iteration in range(iterations):
                        mtl_cross_stich_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_cross_stich_trainer.save_the_model()
                else:
                    print("Do you want to rethink the iterations number for the Cross-Stitch Network training? (iterations",iterations,")")
                    last_iteration = iterations - 1
                    for iteration in range(iterations):
                        mtl_cross_stich_trainer.trainstep(iteration)
                        if iteration % 1000 == 0 and iteration != 0:
                            mtl_cross_stich_trainer.save_the_model()
                        if iteration == last_iteration: 
                            mtl_cross_stich_trainer.save_the_model()
                            
                mtl_cross_stich_trainer.inference()
                if in_media_train == "True" or iterations == 20000:
                    mtl_cross_stich_trainer.get_per_class_acc()
                    if dataset_chooser == "2ARs_2GRs":
                        mtl_cross_stich_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names, task_2_names, task_3_names])
                    else:
                        mtl_cross_stich_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names])

        else:
            print("Wrong epochs_or_iterations input! Options are: epochs or iterations! \n Check line 3275")
            sys.exit()
        
    elif "results" in train_or_results :
        if "hps" in train_or_results:
            this_model = mtl_full
            this_testloader = mtl_testloader
        elif "sps" in train_or_results:
            this_model = mtl_cross_stich
            this_testloader = mtl_testloader
        elif "lws" in train_or_results:
            this_model = mtl_lws
            this_testloader = mtl_testloader
        elif "matl" in train_or_results:
            this_model = mtl_matl
            this_testloader = mtl_testloader
        else:
            print("Wrong input for the train_or_results!")

        get_results_from_model = GetResultFromTrainedModel(
            train_or_results=train_or_results,
            model=this_model, 
            testloader=this_testloader, 
            loss_fn=nn.CrossEntropyLoss(), 
            num_tasks=num_tasks_, 
            model_state=results_name+"model_"+date, 
            csv_results_filename=results_name+date, 
            device=device,
            pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
        )

        if "hps" in train_or_results:
            get_results_from_model.get_results_mtl(write_or_not=False)
        elif "sps" in train_or_results:
            get_results_from_model.get_results_mtl(write_or_not=False)
        elif "lws" in train_or_results:
            get_results_from_model.get_results_mtl(write_or_not=False)
        elif "matl" in train_or_results:
            get_results_from_model.get_results_mtl(write_or_not=False)
        else:
            print("Wrong input for the train_or_results!")
    
    else: 
        print("Wrong input for train_or_results. Options are 'train' or 'results' .")

#################################################################################################################################################
###___________________________________________________________ Multimodal training ___________________________________________________________###
#################################################################################################################################################
elif standard_or_multitask_train == "multimodal":
    if dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        this_dataset_name = "_isogd_rgb_isogd_depth_fl"
    elif dataset_chooser == "NTU_rgb_NTU_depth":
        this_dataset_name = "_ntu_rgb_ntu_depth_fl"
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        this_dataset_name = "_nvgesture_rgb_nvgesture_depth_fl"
    else:
        print("Wrong dataset_chooser input! Options are: IsoGD_rgb_IsoGD_depth or NTU_rgb_NTU_depth! \n Check line 2927")
        sys.exit()
    
    # Define the name of the output file
    if "simple" in pretrained_or_simple_model :
        results_name = "custom_multimodal_" + model_name + this_dataset_name + str(frozen_layers) + "_"
    elif "pretrained_UCF101" in pretrained_or_simple_model:
        results_name = "pretrained_ucf101_multimodal_" + model_name + this_dataset_name + str(frozen_layers) + "_"
    elif "pretrained_Kinetics" in pretrained_or_simple_model:
        results_name = pretrained_or_simple_model + "_multimodal_" + model_name + this_dataset_name + str(frozen_layers) + "_"
    else:
        print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 2102")
        sys.exit()

    if epochs_or_iterations == "epochs":
        print("under construction")
        sys.exit()
                        
    elif epochs_or_iterations == "iterations":
        CHECKPOINT = 20
        multimodal_trainer = TrainerMultimodalTVT(
            model=multimodal_model, 
            mtl_trainloader=mtl_trainloader, 
            mtl_validloader=mtl_validloader,
            mtl_testloader=mtl_testloader, 
            optimizer=torch.optim.Adam, 
            criterion=nn.CrossEntropyLoss(),
            lr=lr, 
            lr_scheduler="NoScheduler",
            model_state=results_name+"model_"+date, 
            csv_results_filename=results_name+date,
            model_name=results_name,
            task_type="total",
            checkpoint=CHECKPOINT, 
            pretrained_or_simple=pretrained_or_simple_model,
            device=device
        )
        
        for iteration in range(iterations):
            multimodal_trainer.trainstep(iteration)
            # if iteration % (50*CHECKPOINT) == 0 and iteration != 0:
            #     multimodal_trainer.validation(iteration)

            if iteration == 20000:
                multimodal_trainer.evaluation()
                            
        multimodal_trainer.evaluation()
    
    else:
        print("Wrong epochs_or_iterations input! Options are: epochs or iterations! \n Check line 3530")
        sys.exit()


#################################################################################################################################################
###___________________________________________________ Multitask - Multimodal training _______________________________________________________###
#################################################################################################################################################

elif standard_or_multitask_train == "multimodal_multitask":
    loss_fn = F.cross_entropy
    metric_fn = accuracy
    #-------------------------------------------------- IsoGD_rgb IsoGD_depth --------------------------------------------------------------------#
    if dataset_chooser == "IsoGD_rgb_IsoGD_depth":
        datasets_names = "_isogd_rgb_isogd_depth_"
        num_tasks_ = 2
        task_0_names = [*range(0, 249, 1)]
        task_1_names = [*range(0, 249, 1)]
    #-------------------------------------------------- NTURGBD_rgb NTURGBD_depth --------------------------------------------------------------------#
    elif dataset_chooser == "NTU_rgb_NTU_depth":
        datasets_names = "_cross_nturgbd_rgb_nturgbd_depth_"
        num_tasks_ = 2
        task_0_names = [*range(1, 121, 1)]
        task_1_names = [*range(1, 121, 1)]
    #-------------------------------------------------- NVGesture_rgb NVGesture_depth --------------------------------------------------------------------#
    elif dataset_chooser == "NVGesture_rgb_NVGesture_depth":
        datasets_names = "_cross_nvgesture_rgb_nvgesture_depth_"
        num_tasks_ = 2
        task_0_names = [*range(0, 25, 1)]
        task_1_names = [*range(0, 25, 1)]
    #-------------------------------------------------- 2ARs 2GRs --------------------------------------------------------------------#
    elif dataset_chooser == "2ARs_2GRs":
        datasets_names = "_cross_2ar_2gr_"
        num_tasks_ = 4
        task_0_names = [*range(1, 102, 1)]
        task_1_names = [*range(1, 121, 1)]
        task_2_names = [*range(0, 249, 1)]
        task_3_names = [*range(0, 25, 1)]
    else:
        print("Wrong dataset_chooser input for [multitask -> dataset_chooser]! Options are: UCF101_IsoGD_rgb or NTURGBD_IsoGD_rgb! \n Check line 2420")
        sys.exit()
    
    if training_multitask_method == "cross_stitch":
        if cross_stitch_sigma == 0.2:
            results_name = pretrained_or_simple_model + "_mtl_" + model_name + datasets_names + training_multitask_method + "_s02_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        elif cross_stitch_sigma == 0.8:
            results_name = pretrained_or_simple_model + "_mtl_" + model_name + datasets_names + training_multitask_method + "_s08_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        else:
            print("Wrong cross_stitch_sigma input! The options are: 0.2 or 0.8! \n Check line 5654")
            sys.exit()
    else:
        if "simple" in pretrained_or_simple_model :
            results_name = "custom_mtl_" + model_name + datasets_names + training_multitask_method + "_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        elif "pretrained_UCF101" in pretrained_or_simple_model:
            results_name = "pretrained_ucf101_mtl_" + model_name + datasets_names + training_multitask_method + "_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        elif "pretrained_Kinetics" in pretrained_or_simple_model:
            results_name = pretrained_or_simple_model + "_mtl_" + model_name + datasets_names + training_multitask_method + "_l" + loss_method + "_fl" + str(frozen_layers) + "_"
        else:
            print("Wrong pretrained_or_simple_model input! The options are: pretrained or simple! \n Check line 3054")
            sys.exit()

    if epochs_or_iterations == "epochs":
        print("under construction 5724")
    
    elif epochs_or_iterations == "iterations":
        ###___________________________________ LWS TVT _____________________________________###
        if training_multitask_method == "lws":
            CHECKPOINT = 20
            multimodal_mtl_lws_trainer = TrainerMTLLWSTVT_Multimodal(
                model=multimodal_mtl_lws, 
                mtl_trainloader=mtl_trainloader, 
                mtl_validloader=mtl_validloader,
                mtl_testloader=mtl_testloader, 
                optimizer=torch.optim.Adam, 
                loss_fn=loss_fn, 
                metric_fn=metric_fn, 
                num_tasks=num_tasks_, 
                nes_samples=8, 
                nes_lr=0.01,  
                sgd_samples=8, 
                sgd_lr=0.001, 
                model_state=results_name+"model_"+date, 
                csv_results_filename=results_name+date,
                checkpoint=CHECKPOINT,
                device=device,
                in_media_train=in_media_train,
                pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
            )
            
            # for iteration in range(iterations):
            #     mtl_lws_trainer.trainstep(iteration)
            #     # if iteration % (50*CHECKPOINT) == 0 and iteration != 0:
            #     #     mtl_lws_trainer.evaluation(iteration)
                
            #     # if iteration == 20000:
            #     #     mtl_lws_trainer.inference()
            
            if iterations == 30000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
                    if iteration == 10000 or iteration == 20000:
                        multimodal_mtl_lws_trainer.evaluation(iteration)
            if iterations == 20000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
                    if iteration == 10000:
                        multimodal_mtl_lws_trainer.inference()
            elif iterations == 10000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
            elif iterations == 5000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
            else:
                print("Do you want to rethink the iterations number? \n Check line 5665")
            
            multimodal_mtl_lws_trainer.inference()
            if in_media_train == "True" or iterations == 20000:
                multimodal_mtl_lws_trainer.get_per_class_acc()
                if dataset_chooser == "2ARs_2GRs":
                    multimodal_mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names, task_2_names, task_3_names])
                else:
                    multimodal_mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names])
        
        ###___________________________________ LWS Custom TVT ________________________________###
        elif training_multitask_method == "lws_custom":
            CHECKPOINT = 20
            multimodal_mtl_lws_trainer = TrainerMTLLWSCustomTVT_Multimodal(
                model=multimodal_mtl_lws, 
                mtl_trainloader=mtl_trainloader, 
                mtl_validloader=mtl_validloader,
                mtl_testloader=mtl_testloader, 
                optimizer=torch.optim.Adam, 
                loss_fn=nn.CrossEntropyLoss(), 
                loss_method=loss_method,
                metric_fn=metric_fn, 
                num_tasks=num_tasks_, 
                nes_samples=8, 
                nes_lr=0.01,  
                sgd_samples=8, 
                sgd_lr=0.001, 
                model_state=results_name+"model_"+date, 
                csv_results_filename=results_name+date, 
                iterations=iterations, 
                checkpoint=CHECKPOINT,
                device=device,
                in_media_train=in_media_train,
                pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
            )
            
            # for iteration in range(iterations):
            #     mtl_lws_trainer.trainstep(iteration)
            #     # if iteration % (50*CHECKPOINT) == 0 and iteration != 0:
            #     #     mtl_lws_trainer.evaluation(iteration)

            #     # if iteration == 1:
            #     #     mtl_lws_trainer.inference()
            
            if iterations == 30000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
                    if iteration == 10000 or iteration == 20000:
                        multimodal_mtl_lws_trainer.evaluation(iteration)
            if iterations == 20000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
                    if iteration == 10000:
                        multimodal_mtl_lws_trainer.inference()
            elif iterations == 10000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
            elif iterations == 5000:
                for iteration in range(iterations):
                    multimodal_mtl_lws_trainer.trainstep(iteration)
            else:
                print("Do you want to rethink the iterations number? \n Check line 5702")
            
            multimodal_mtl_lws_trainer.inference()
            if in_media_train == "True" or iterations == 20000:
                multimodal_mtl_lws_trainer.get_per_class_acc()
                if dataset_chooser == "2ARs_2GRs":
                    multimodal_mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names, task_2_names, task_3_names])
                else:
                    multimodal_mtl_lws_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names])
        

        ###___________________________________ Full TVT _________________________________###
        elif training_multitask_method == "full_custom":
            CHECKPOINT = 20
            multimodal_mtl_full_trainer = TrainerMTLMultimodalTVT_FullMTL(
                model=multimodal_mtl_full, 
                mtl_trainloader=mtl_trainloader,
                mtl_validloader=mtl_validloader, 
                mtl_testloader=mtl_testloader, 
                optimizer=torch.optim.Adam, 
                loss_fn=nn.CrossEntropyLoss(), 
                loss_method=loss_method,
                metric_fn=metric_fn, 
                num_tasks=num_tasks_, 
                lr=0.001, 
                model_state=results_name+"model_"+date, 
                csv_results_filename=results_name+date, 
                iterations=iterations, 
                checkpoint=CHECKPOINT,
                device=device,
                tmm="hps",
                in_media_train=in_media_train,
                pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
            )
            
            # for iteration in range(iterations):
            #     mtl_full_trainer.trainstep(iteration)
            #     # if iteration % (50*CHECKPOINT) == 0 and iteration != 0:
            #     #     mtl_full_trainer.evaluation(iteration)
                
            #     # if iteration == 10000 or iteration == 20000:
            #     #     mtl_full_trainer.inference()

            #     # if iteration == 10000:
            #     #     mtl_full_trainer.inference()
            
            if iterations == 30000:
                for iteration in range(iterations):
                    multimodal_mtl_full_trainer.trainstep(iteration)
                    if iteration == 10000 or iteration == 20000:
                        multimodal_mtl_full_trainer.evaluation(iteration)
            if iterations == 20000:
                for iteration in range(iterations):
                    multimodal_mtl_full_trainer.trainstep(iteration)
                    if iteration == 10000:
                        multimodal_mtl_full_trainer.inference()
            elif iterations == 10000:
                for iteration in range(iterations):
                    multimodal_mtl_full_trainer.trainstep(iteration)
            elif iterations == 5000:
                for iteration in range(iterations):
                    multimodal_mtl_full_trainer.trainstep(iteration)
            else:
                print("Do you want to rethink the iterations number? \n Check line 5767")
            
            multimodal_mtl_full_trainer.inference()
            if in_media_train == "True" or iterations == 20000:
                multimodal_mtl_full_trainer.get_per_class_acc()
                if dataset_chooser == "2ARs_2GRs":
                    multimodal_mtl_full_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names, task_2_names, task_3_names])
                else:
                    multimodal_mtl_full_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names])
        
        
        ###____________________________________ MaTL Full TVT ____________________________________###
        # elif training_multitask_method == "matl_full":
        #     CHECKPOINT = 20
        #     mtl_matl_trainer = TrainerMTLFullCustomTVT(
        #         model=mtl_matl, 
        #         mtl_trainloader=mtl_trainloader,
        #         mtl_validloader=mtl_validloader, 
        #         mtl_testloader=mtl_testloader, 
        #         optimizer=torch.optim.Adam, 
        #         loss_fn=nn.CrossEntropyLoss(), 
        #         loss_method=loss_method,
        #         #loss_method="average",
        #         #loss_method="dynamic_weight_average",
        #         #loss_method="automatic_weighting",
        #         metric_fn=metric_fn, 
        #         num_tasks=num_tasks_, 
        #         lr=0.001, 
        #         model_state=results_name+"model_"+date, 
        #         csv_results_filename=results_name+date, 
        #         iterations=iterations, 
        #         checkpoint=CHECKPOINT,
        #         device=device,
        #         in_media_train=in_media_train,
        #         #pretrained_model_path="/models/"+path_to_pretrained
        #         pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
        #     )
            
        #     # for iteration in range(iterations):
        #     #     mtl_matl_trainer.trainstep(iteration)
        #     #     # if iteration % (50*CHECKPOINT) == 0 and iteration != 0:
        #     #     #     mtl_matl_trainer.evaluation(iteration)

        #     #     if iteration == 10000:
        #     #         mtl_matl_trainer.inference()
            
        #     if iterations == 30000:
        #         for iteration in range(iterations):
        #             mtl_matl_trainer.trainstep(iteration)
        #             if iteration == 10000 or iteration == 20000:
        #                 mtl_matl_trainer.evaluation(iteration)
        #     if iterations == 20000:
        #         for iteration in range(iterations):
        #             mtl_matl_trainer.trainstep(iteration)
        #             if iteration == 10000:
        #                 mtl_matl_trainer.inference()
        #     elif iterations == 10000:
        #         for iteration in range(iterations):
        #             mtl_matl_trainer.trainstep(iteration)
        #     elif iterations == 5000:
        #         for iteration in range(iterations):
        #             mtl_matl_trainer.trainstep(iteration)
        #     else:
        #         print("Do you want to rethink the iterations number? \n Check line 5820")
            
        #     mtl_matl_trainer.inference()
        #     if in_media_train == "True" or iterations == 20000:
        #         mtl_matl_trainer.get_per_class_acc()
        #         if dataset_chooser == "2ARs_2GRs":
        #             mtl_matl_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names, task_2_names, task_3_names])
        #         else:
        #             mtl_matl_trainer.load_data_n_show_confusion_matrix(class_names_per_tasks=[task_0_names, task_1_names])
        
        
        ###___________________________________ Cross Stitch _____________________________________###
        elif training_multitask_method == "cross_stitch":
            # Option 1 : inputs : x, task = input
            CHECKPOINT = 20
            multimodal_mtl_cross_stich_trainer = TrainerMTLMultimodalTVT_FullMTL(
                model=multimodal_mtl_cross_stich, 
                mtl_trainloader=mtl_trainloader, 
                mtl_validloader=mtl_validloader,
                mtl_testloader=mtl_testloader, 
                optimizer=torch.optim.Adam, 
                loss_fn=nn.CrossEntropyLoss(), 
                loss_method=loss_method,
                metric_fn=metric_fn, 
                num_tasks=num_tasks_, 
                lr=0.001, 
                model_state=results_name+"model_"+date, 
                csv_results_filename=results_name+date, 
                iterations=iterations, 
                checkpoint=CHECKPOINT,
                device=device,
                tmm="cross_stitch",
                in_media_train=in_media_train,
                pretrained_model_path="/models/"+results_name+"model_"+date+".pth"
            )
            
            # for iteration in range(iterations):
            #     mtl_cross_stich_trainer.trainstep(iteration)
            #     # if iteration % (50*CHECKPOINT) == 0 and iteration != 0:
            #     #     mtl_cross_stich_trainer.evaluation(iteration)

            #     # if iteration == 10000 or iteration == 20000:
            #     #     #mtl_cross_stich_trainer.evaluation(iteration)
            #     #     mtl_cross_stich_trainer.inference()

            #     if iteration == 10000:
            #         #mtl_cross_stich_trainer.evaluation(iteration)
            #         mtl_cross_stich_trainer.inference()
            
            if iterations == 30000:
                for iteration in range(iterations):
                    multimodal_mtl_cross_stich_trainer.trainstep(iteration)
                    if iteration == 10000 or iteration == 20000:
                        multimodal_mtl_cross_stich_trainer.evaluation(iteration)
            if iterations == 20000:
                for iteration in range(iterations):
                    multimodal_mtl_cross_stich_trainer.trainstep(iteration)
                    if iteration == 10000:
                        multimodal_mtl_cross_stich_trainer.inference()
            elif iterations == 10000:
                for iteration in range(iterations):
                    multimodal_mtl_cross_stich_trainer.trainstep(iteration)
            elif iterations == 5000:
                for iteration in range(iterations):
                    multimodal_mtl_cross_stich_trainer.trainstep(iteration)
            else:
                print("Do you want to rethink the iterations number? \n Check line 5873")
                        
            multimodal_mtl_cross_stich_trainer.inference()
            if in_media_train == "True" or iterations == 20000:
                multimodal_mtl_cross_stich_trainer.get_per_class_acc()
                if dataset_chooser == "2ARs_2GRs":
                    multimodal_mtl_cross_stich_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names, task_2_names, task_3_names])
                else:
                    multimodal_mtl_cross_stich_trainer.load_data_n_show_confusion_matrix(class_names=[task_0_names, task_1_names])
        

            #######################################################################
            # Option 2 : inputs : {task_id: (x, y)} for task_id in range(num_tasks)
            # CHECKPOINT = 20
            # mtl_cross_stich_trainer = TrainerMTLCrossStitchTVT(
            #     model=mtl_cross_stich, 
            #     mtl_trainloader=cross_data_mtl_trainloader, 
            #     mtl_validloader=cross_data_mtl_validloader,
            #     mtl_testloader=cross_data_mtl_testloader, 
            #     optimizer=torch.optim.Adam, 
            #     loss_fn=nn.CrossEntropyLoss(), 
            #     loss_method="dynamic_weight_average",
            #     metric_fn=metric_fn, 
            #     num_tasks=2, 
            #     lr=0.001, 
            #     model_state=results_name+"model_"+date, 
            #     csv_results_filename=results_name+date, 
            #     iterations=iterations, 
            #     checkpoint=CHECKPOINT,
            #     device=device
            # )
            
            # for iteration in range(iterations):
            #     mtl_cross_stich_trainer.trainstep(iteration)
            #     if iteration % (50*CHECKPOINT) == 0 and iteration != 0:
            #         mtl_cross_stich_trainer.evaluation(iteration)
            
            # mtl_cross_stich_trainer.inference()

    else:
        print("Wrong epochs_or_iterations input! Options are: epochs or iterations! \n Check line 3275")
        sys.exit()

else:
    print("Wrong standard_or_multitask_train input! Options are: standard or multitask! \n Check line 3544")
    sys.exit()

#################################################################################################################################################
#################################################################################################################################################
#################################################################################################################################################
    
