import matplotlib.pyplot as plt
import numpy as np
import pickle
import torch
import torch.nn as nn
import pandas as pd

def save_checkpoint(save_file_path, epoch, arch, model, optimizer, scheduler):
    if hasattr(model, 'module'):
        model_state_dict = model.module.state_dict()
    else:
        model_state_dict = model.state_dict()
    save_states = {
        'epoch': epoch,
        'arch': arch,
        'state_dict': model_state_dict,
        'optimizer': optimizer.state_dict(),
        'scheduler': scheduler.state_dict()
    }
    torch.save(save_states, save_file_path)
    
def make_data_parallel(model, is_distributed, device):
    if is_distributed:
        if device.type == 'cuda' and device.index is not None:
            torch.cuda.set_device(device)
            model.to(device)

            model = nn.parallel.DistributedDataParallel(model,
                                                        device_ids=[device])
        else:
            model.to(device)
            model = nn.parallel.DistributedDataParallel(model)
    elif device.type == 'cuda':
        model = nn.DataParallel(model, device_ids=None).cuda()

    return model

def save_something_pickle(to_be_saved, filename):
    """_summary_

    Args:
        to_be_saved (_type_): _description_
        filename (_type_): _description_

    Returns:
        _type_: _description_
    """
    with open(filename, 'wb') as f:
        pickle.dump(to_be_saved, f, protocol=pickle.HIGHEST_PROTOCOL)
    f.close()
    return None

def get_something_pickle(filename):
    """_summary_

    Args:
        filename (str): _description_

    Returns:
        _type_: _description_
    """
    with open(filename, 'rb') as f:
       to_be_variable = pickle.load(f)
    f.close()
    return to_be_variable

def count_parameters(model, grad_only=True):
    """ Function   : Calculating the total number of model parameters

        Parameters : model (object of class)
                     grad_only (boolean)
    
        Return     : ()
    """
    # requires_grad : if TRUE the variable is trainable
    # torch.numel() : returns the total number of elements in the input tensor
    return sum(p.numel() for p in model.parameters() if not grad_only or p.requires_grad)

def extract_predictions_and_labels(csv_file_path):
    file_data = pd.read_csv(csv_file_path)

    # Extract the column and convert its elements to integers starting from the second element
    predictions = file_data['Predictions'].tolist()[1:]
    #predictions = file_data['Iteration'].tolist()[1:]
    labels = file_data['Labels'].tolist()[1:]

    # Convert the remaining elements to integers
    predictions = [int(x) for x in predictions]
    labels = [int(x) for x in labels]

    return predictions, labels

def save_confusion_matrix(confusion_mat, class_names, output_path):
    plt.figure(figsize=(20, 20))
    plt.imshow(confusion_mat, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    num_classes = len(class_names)
    plt.xticks(np.arange(num_classes), class_names, rotation=45)
    plt.yticks(np.arange(num_classes), class_names)

    fmt = 'd'
    thresh = confusion_mat.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, format(confusion_mat[i, j], fmt),
                     ha="center", va="center",
                     color="white" if confusion_mat[i, j] > thresh else "black")

    plt.tight_layout()
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(output_path, format='png')
    plt.close()

    return None

def save_confusion_matrix_multimodal(confusion_mat, class_names, output_path):
    plt.figure(figsize=(24, 20))  # Increase figure size
    plt.imshow(confusion_mat, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.colorbar()

    num_classes = len(class_names)
    plt.xticks(np.arange(num_classes), class_names, rotation=45, ha='right', fontsize=12)
    plt.yticks(np.arange(num_classes), class_names, fontsize=12)

    fmt = 'd'
    thresh = confusion_mat.max() / 2.
    for i in range(num_classes):
        for j in range(num_classes):
            plt.text(j, i, format(confusion_mat[i, j], fmt),
                     ha="center", va="center",
                     color="white" if confusion_mat[i, j] > thresh else "black")

    plt.tight_layout(rect=[0, 0, 1, 1])  # Adjust layout to fit all elements
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.savefig(output_path, format='png')
    plt.close()

    return None

####################################################################################################################################
###________________________________ from https://github.com/kenshohara/3D-ResNets-PyTorch/tree/master ___________________________###
####################################################################################################################################
# import csv
# import random
# from functools import partialmethod
# import torch
# import numpy as np
# from sklearn.metrics import precision_recall_fscore_support


# class AverageMeter(object):
#     """Computes and stores the average and current value"""

#     def __init__(self):
#         self.reset()

#     def reset(self):
#         self.val = 0
#         self.avg = 0
#         self.sum = 0
#         self.count = 0

#     def update(self, val, n=1):
#         self.val = val
#         self.sum += val * n
#         self.count += n
#         self.avg = self.sum / self.count


# class Logger(object):

#     def __init__(self, path, header):
#         self.log_file = path.open('w')
#         self.logger = csv.writer(self.log_file, delimiter='\t')

#         self.logger.writerow(header)
#         self.header = header

#     def __del(self):
#         self.log_file.close()

#     def log(self, values):
#         write_values = []
#         for col in self.header:
#             assert col in values
#             write_values.append(values[col])

#         self.logger.writerow(write_values)
#         self.log_file.flush()


# def calculate_accuracy(outputs, targets):
#     with torch.no_grad():
#         batch_size = targets.size(0)

#         _, pred = outputs.topk(1, 1, largest=True, sorted=True)
#         pred = pred.t()
#         correct = pred.eq(targets.view(1, -1))
#         n_correct_elems = correct.float().sum().item()

#         return n_correct_elems / batch_size


# def calculate_precision_and_recall(outputs, targets, pos_label=1):
#     with torch.no_grad():
#         _, pred = outputs.topk(1, 1, largest=True, sorted=True)
#         precision, recall, _, _ = precision_recall_fscore_support(
#             targets.view(-1, 1).cpu().numpy(),
#             pred.cpu().numpy())

#         return precision[pos_label], recall[pos_label]


# def worker_init_fn(worker_id):
#     torch_seed = torch.initial_seed()

#     random.seed(torch_seed + worker_id)

#     if torch_seed >= 2**32:
#         torch_seed = torch_seed % 2**32
#     np.random.seed(torch_seed + worker_id)


# def get_lr(optimizer):
#     lrs = []
#     for param_group in optimizer.param_groups:
#         lr = float(param_group['lr'])
#         lrs.append(lr)

#     return max(lrs)


# def partialclass(cls, *args, **kwargs):

#     class PartialClass(cls):
#         __init__ = partialmethod(cls.__init__, *args, **kwargs)

#     return PartialClass
