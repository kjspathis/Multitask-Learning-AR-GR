from collections import defaultdict
import csv
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import pandas as pd

from dataloaders.multitask.task_routing import get_routing_probs, task_routing_apply, learned_task_routing_apply 
from utils.mtl_loss_methods import get_multitask_loss, get_multitask_loss_method
from utils.utils import extract_predictions_and_labels, save_confusion_matrix, save_confusion_matrix_multimodal


def taskbatch_to_device(batch, device):
    return {k: (x.to(device), y.to(device)) for k, (x, y) in batch.items()}

def entropy(probs):
    return -(probs * probs.log()).sum(-1)

def model_entropy(model):
    probs = get_routing_probs(model)
    ent = [entropy(p) for p in probs]
    if ent:
        return torch.cat(ent).mean().item()
    else:
        return float('nan')

def reset_parameters(mod):
    if hasattr(mod, 'reset_parameters'):
        mod.reset_parameters()

def accuracy(logits, y, *args, **kwargs):
    return (logits.argmax(1) == y).to(torch.float32)


class TrainerMTLLWSTVT_Multimodal:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_validloader,
            mtl_testloader, 
            optimizer, 
            loss_fn,
            metric_fn, 
            num_tasks, 
            nes_samples, 
            nes_lr,  
            sgd_samples, 
            sgd_lr, 
            model_state, 
            csv_results_filename,
            checkpoint,
            device,
            in_media_train=False,
            pretrained_model_path=None
        ) -> None:

        if in_media_train == "False":
            in_media_train = False
        elif in_media_train == "True":
            in_media_train = True
        else:
            raise Exception("in_media_train must be either True or False")
        
        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader

        # Define NES and SGD parameters
        self.nes_samples = nes_samples
        self.nes_lr = nes_lr
        self.sgd_samples = sgd_samples
        self.sgd_lr = sgd_lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,self.num_tasks)]
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.nes_losses_periter = []
        self.sgd_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
        self.all_predictions, self.all_labels = [], []

        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        # Initialize the loss and optimizer
        self.optimizer = optimizer(self.model.parameters(), lr=sgd_lr)

        # Initialize model state name
        self.total_model_state = "/models/" + model_state + ".pth"   
        self.csv_results_filename = csv_results_filename
        if not in_media_train:
            # Initialize the csv files to save the training and validation stats
            self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            train_header = ['Iteration', 'Loss']
            with open(self.train_file_path, 'w', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_header) 
            
            self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            val_header = ['Iteration', 'Task', 'Loss', 'Metric']
            with open(self.val_file_path, 'w', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_header)
                    
        else:
            self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'

            self.class_acc_file_path = "/dumps/per_class_accs/" + csv_results_filename + '_per_class_accuracy.csv'
            class_acc_header = ['Batch', 'Sample', 'Predictions', 'Labels']
            with open(self.class_acc_file_path, 'w', newline='') as csv_class_acc:
                class_acc_writer = csv.writer(csv_class_acc)
                class_acc_writer.writerow(class_acc_header)

        print("*"*100)
        print("*****"," "*30,"Training Loop Iteration 0"," "*30,"*****")
        print("*"*100)
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        self.model.eval()
        self.model.change_nes_or_sgd(set_nes_or_sgd="nes") #sgd --> nes
        
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        inputs, labels = batch
        inputs = [inputs[0].to(self.device), inputs[1].to(self.device)]
        y = labels.to(self.device)
        tasks = [0, 1]

        nes_samples_losses = []
        for nes_sample in range(self.nes_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            nes_sample_losses_per_tasks = []
            #for task, (x, y) in batch_in_device.items():
            for x, task in zip(inputs, tasks):
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=False):
                    out, task = self.model((x, task))
                    nes_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1) # nes_sample_loss_per_task : torch.Size([batch_size])  
                nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())
                self.nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.detach().mean())
                _, predictions = torch.max(out.data, 1)
                print(f"Iteration: {iteration+1}, NES sample: {nes_sample}, Task: {task}, Predictions: {predictions}, Labels: {y}")
            print(150*"-")
            nes_sample_loss_concat = torch.cat(nes_sample_losses_per_tasks) # nes_sample_loss_concat : torch.Size([batch_size*num_tasks])
            nes_sample_loss = nes_sample_loss_concat.mean() # nes_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
            nes_samples_losses.append(nes_sample_loss) # list of tensors of size torch.Size([]) (scalar)    
        print(150*'-')   
        nes_samples_losses_stacked = torch.stack(nes_samples_losses) # nested_samples_losses_stacked : torch.Size([nes_samples])
        
        descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
        utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
        learned_task_routing_apply(self.model, lambda m: m.update_routing_probs(utilities, self.nes_lr, p_min=0.001))

        nes_samples_losses_stacked_mean = nes_samples_losses_stacked.mean() # nes_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.nes_losses_periter.append(nes_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.nes_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, NES Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'NES', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                print(f"Iteration {iteration+1} Task {task} Train loss: {nes_task_loss:.4f}")
            print(150*"-")

        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        self.model.change_nes_or_sgd(set_nes_or_sgd="sgd") #nes --> sgd

        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        inputs, labels = batch
        inputs = [inputs[0].to(self.device), inputs[1].to(self.device)]
        y = labels.to(self.device)
        tasks = [0, 1]

        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for x, task in zip(inputs, tasks):
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = self.model((x, task))
                    sgd_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1) # sgd_sample_loss_per_task : torch.Size([batch_size])
                sgd_sample_loss_per_task_mean = sgd_sample_loss_per_task.mean() # sgd_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
                sgd_sample_loss_per_task_mean.backward()
                sgd_sample_losses_per_task.append(sgd_sample_loss_per_task.detach())
                self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task.detach().mean())
                _, predictions = torch.max(out.data, 1)
                print(f"Iteration: {iteration+1}, SGD sample: {sgd_sample}, Task: {task}, Predictions: {predictions}, Labels: {y}")
            print(150*'-')
            sgd_sample_losses_per_task_concat = torch.cat(sgd_sample_losses_per_task) # sgd_sample_losses_per_task_concat : torch.Size([batch_size*num_tasks])
            sgd_sample_loss = sgd_sample_losses_per_task_concat.mean() # sgd_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
            sgd_samples_losses.append(sgd_sample_loss)
        print(150*'-')

        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) # sgd_samples_losses_stacked : torch.Size([sgd_samples])
        sgd_samples_losses_stacked_mean = sgd_samples_losses_stacked.mean() # sgd_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.sgd_losses_periter.append(sgd_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.sgd_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, SGD Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'SGD', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                sgd_task_loss = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])/check_num
                print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
            print(150*"-")

        return None
        
    def evaluation(self, iteration):
        print("Under Construction...")
        return None
    
    def inference(self):
        self.model.eval()
        #self.model.change_nes_or_sgd(set_nes_or_sgd="sgd") #nes --> sgd
        
        torch.save(self.model.state_dict(), self.total_model_state)

        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        self.all_predictions, self.all_labels = [], []
        total_predictions, correct = 0, 0
        total_loss = 0
        with torch.no_grad():
            for batch in tqdm(self.mtl_testloader):
                inputs, labels = batch
                inputs = (inputs[0].to(self.device), inputs[1].to(self.device))
                labels = labels.to(self.device)
                out = self.model(inputs)
                loss = self.loss_fn(out, labels)
                _, predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
                total_loss += loss.item()
                self.all_predictions.append(predictions.cpu().numpy().tolist())
                self.all_labels.append(labels.cpu().numpy().tolist())

        accuracy = correct/total_predictions
        loss_mean = total_loss/len(self.mtl_testloader)
        print(100*"~")
        print("Models accuracy {:.2f} % ".format(accuracy*100))
        print(100*"~")

        metric_value = np.round(accuracy*100, 2)
        eval_results_row = ["inference", "ALL", loss_mean, metric_value]
        with open(self.val_file_path, 'a', newline='') as csv_eval:
            eval_writer = csv.writer(csv_eval)
            eval_writer.writerow(eval_results_row)
        
        return None
    
    def get_per_class_acc(self):
        for batch_i in range(len(self.all_predictions)):
            for sample_j in range(len(self.all_predictions[batch_i])):
                eval_results_row = [f"Batch {batch_i}", f"Sample {sample_j}", self.all_predictions[batch_i][sample_j], self.all_labels[batch_i][sample_j]]
                with open(self.class_acc_file_path, 'a', newline='') as csv_eval:
                    eval_writer = csv.writer(csv_eval)
                    eval_writer.writerow(eval_results_row)
        return None
    
    def load_data_n_show_confusion_matrix(self, class_names):
        predictions, labels = extract_predictions_and_labels(self.class_acc_file_path)
        results_matrix = confusion_matrix(labels, predictions)
        # save the confusion matrix
        conf_matrix_file_path = "/dumps/confusion_matrix/" + self.csv_results_filename + '_confusion_matrix.png'
        
        # testing changes...
        #save_confusion_matrix(results_matrix, class_names, conf_matrix_file_path)
        save_confusion_matrix_multimodal(results_matrix, class_names, conf_matrix_file_path)
        
        # rank the classes
        class_accuracies = np.diag(results_matrix) / np.sum(results_matrix, axis=1)
        most_predicted_labels = np.argsort(results_matrix, axis=1)[:, :-1][:, ::-1]
        
        # # rank the classes
        # class_accuracies = np.diag(results_matrix) / np.sum(results_matrix, axis=1)
        # most_predicted_labels = np.argsort(results_matrix, axis=1)[:, :-1][:, ::-1]
        
        # # df_new = pd.DataFrame({
        # #     'Rank Classes': np.arange(len(class_accuracies)) + 1,
        # #     'Class': np.arange(len(class_accuracies)),
        # #     'Accuracy': class_accuracies,
        # #     '2nd Most predicted label': most_predicted_labels[:, 0],
        # #     '3rd Most predicted label': most_predicted_labels[:, 1],
        # #     '4th Most predicted label': most_predicted_labels[:, 2],
        # #     '5th Most predicted label': most_predicted_labels[:, 3],
        # # })
        # df_new = pd.DataFrame({
        #     'Class': np.arange(len(class_accuracies)),
        #     'Accuracy': class_accuracies,
        #     '2nd Most predicted label': most_predicted_labels[:, 0],
        #     '3rd Most predicted label': most_predicted_labels[:, 1],
        #     '4th Most predicted label': most_predicted_labels[:, 2],
        #     '5th Most predicted label': most_predicted_labels[:, 3],
        # })

        # # Sort by accuracy and reset the index
        # df_new = df_new.sort_values(by='Accuracy', ascending=False).reset_index(drop=True)

        # Get the total number of classes
        num_classes = len(results_matrix)

        # Initialize lists to store results
        class_names = []
        accuracies = []
        top_predictions = {i: [] for i in range(5)}

        # Iterate over each class
        for i in range(num_classes):
            # Calculate accuracy for the current class
            class_total = sum(results_matrix[i])
            class_correct = results_matrix[i][i]
            accuracy = class_correct / class_total if class_total > 0 else 0

            # Store class name and accuracy
            class_names.append(i)
            accuracies.append(accuracy)

            # Find top predicted labels for the current class
            sorted_indices = sorted(range(num_classes), key=lambda x: results_matrix[i][x], reverse=True)
            top_labels = [idx for idx in sorted_indices[:5]]
            top_predictions[i] = top_labels

        # Create a DataFrame
        data = {
            "Class": class_names,
            "Accuracy": accuracies,
            "1st Most predicted label": [top_predictions[i][0] for i in range(num_classes)],
            "2nd Most predicted label": [top_predictions[i][1] for i in range(num_classes)],
            "3rd Most predicted label": [top_predictions[i][2] for i in range(num_classes)],
            "4th Most predicted label": [top_predictions[i][3] for i in range(num_classes)],
            "5th Most predicted label": [top_predictions[i][4] for i in range(num_classes)]
        }

        df = pd.DataFrame(data)

        # Sort DataFrame by accuracy in descending order
        df_new = df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

        # Step 6: Write the DataFrame to a new CSV file
        outlier_file_path = "/dumps/outliers/" + self.csv_results_filename + '_outliers.csv'
        df_new.to_csv(outlier_file_path, index=False)
        return None

#########################################################################################################################################################
#########################################################################################################################################################

class TrainerMTLLWSCustomTVT_Multimodal:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
            mtl_validloader, 
            mtl_testloader, 
            optimizer, 
            loss_fn, 
            loss_method,
            metric_fn, 
            num_tasks, 
            nes_samples, 
            nes_lr,  
            sgd_samples, 
            sgd_lr, 
            model_state, 
            csv_results_filename, 
            iterations, 
            checkpoint,
            device,
            in_media_train=False,
            pretrained_model_path=None
        ) -> None:

        if in_media_train == "False":
            in_media_train = False
        elif in_media_train == "True":
            in_media_train = True
        else:
            raise Exception("in_media_train must be either True or False")
        
        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader

        # Define NES and SGD parameters
        self.nes_samples = nes_samples
        self.nes_lr = nes_lr
        self.sgd_samples = sgd_samples
        self.sgd_lr = sgd_lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.nes_losses_per_tasks_per_nes_sample = [[] for _ in range(0,self.num_tasks)]
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.nes_losses_periter = []
        self.sgd_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
        self.all_predictions, self.all_labels = [], []

        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        self.multitask_loss_calculator = get_multitask_loss_method(
            loss_method=loss_method, 
            num_tasks=num_tasks, 
            dwa_step=0, 
            # dwa_steps=(iterations // (50*checkpoint)), 
            dwa_steps=(iterations // checkpoint), 
            T=2, 
            K=num_tasks, 
            fi=2,
        )

        optimizer_params = [{'params': self.model.parameters()}, {'params': self.multitask_loss_calculator.parameters(), 'weight_decay': 0}]
        self.optimizer = optimizer(params=optimizer_params, lr=sgd_lr)
    
        self.total_model_state = "/models/" + model_state + ".pth"   
        self.csv_results_filename = csv_results_filename
        if not in_media_train:
            # Initialize the csv files to save the training and validation stats
            self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            train_header = ['Iteration', 'Loss']
            with open(self.train_file_path, 'w', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_header) 
            
            self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            val_header = ['Iteration', 'Task', 'Loss', 'Metric']
            with open(self.val_file_path, 'w', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_header)

        else:
            self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            
            self.class_acc_file_path = "/dumps/per_class_accs/" + csv_results_filename + '_per_class_accuracy.csv'
            class_acc_header = ['Batch', 'Sample', 'Predictions', 'Labels']
            with open(self.class_acc_file_path, 'w', newline='') as csv_class_acc:
                class_acc_writer = csv.writer(csv_class_acc)
                class_acc_writer.writerow(class_acc_header)

        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)
        
    def trainstep(self, iteration):
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
            self.multitask_loss_calculator.init_lambda_weight()

        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        if self.loss_method == "dwa_lws" or self.loss_method == "automatic_lws":
            self.multitask_loss_calculator.change_nes_or_sgd()

        self.model.eval()
        self.model.change_nes_or_sgd(set_nes_or_sgd="nes") #sgd --> nes

        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        inputs, labels = batch
        inputs = [inputs[0].to(self.device), inputs[1].to(self.device)]
        y = labels.to(self.device)
        tasks = [0, 1]

        nes_samples_losses = []
        for nes_sample in range(self.nes_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            nes_sample_losses_per_tasks = []
            for x, task in zip(inputs, tasks):
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=False):
                    out, task = self.model((x, task))
                    nes_sample_loss_per_task = self.loss_fn(out, y)                                             # reduction mean tensor(LOSS_VALUE, grad_fn=<NllLossBackward0>)                               
                nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())                           # adds a tensor of size [] (has the task's loss value) to the list
                self.nes_losses_per_tasks_per_nes_sample[task].append(nes_sample_loss_per_task.detach())
                _, predictions = torch.max(out.data, 1)
                print(f"Iteration: {iteration}, nes sample: {nes_sample}, Task {task}, Predictions: {predictions}, Labels: {y}")
            nes_sample_loss = self.multitask_loss_calculator(nes_sample_losses_per_tasks)
            print(f'Iteration: {iteration}, NES Loss: {nes_sample_loss}')
            print(150*"-")
            nes_samples_losses.append(nes_sample_loss)           
        nes_samples_losses_stacked = torch.stack(nes_samples_losses) # nested_samples_losses_stacked : torch.Size([nes_samples])
        
        descending_ranks = nes_samples_losses_stacked.argsort(descending=True).argsort()
        utilities = descending_ranks.to(torch.float32) / (descending_ranks.size(0) - 1) * 2 - 1
        learned_task_routing_apply(self.model, lambda m: m.update_routing_probs(utilities, self.nes_lr, p_min=0.001))

        nes_samples_losses_stacked_mean = nes_samples_losses_stacked.mean() # nes_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.nes_losses_periter.append(nes_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.nes_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, NES Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'NES', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            #___________________ nes update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
                nes_avg_cost_task_losses = []
                for task in range(self.num_tasks):
                    task_i_sum = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])
                    nes_task_loss = task_i_sum / check_num
                    #nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                    nes_avg_cost_task_losses.append(nes_task_loss)
                    print(f"Iteration {iteration+1} Task {task} NES loss: {nes_task_loss:.4f}")
                self.multitask_loss_calculator.update_nes_avg_cost(nes_avg_cost_task_losses)
                print(150*"~")
        
        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        if self.loss_method == "dwa_lws" or self.loss_method == "automatic_lws":
            self.multitask_loss_calculator.change_nes_or_sgd()

        self.optimizer.zero_grad()
        self.model.train()
        self.model.change_nes_or_sgd(set_nes_or_sgd="sgd") #nes --> sgd
        
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        inputs, labels = batch
        inputs = [inputs[0].to(self.device), inputs[1].to(self.device)]
        y = labels.to(self.device)
        tasks = [0, 1]

        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for x, task in zip(inputs, tasks):
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = self.model((x, task))
                    sgd_sample_loss_per_task = self.loss_fn(out, y)                                     # reduction mean tensor(LOSS_VALUE, grad_fn=<NllLossBackward0>)
                sgd_sample_losses_per_task.append(sgd_sample_loss_per_task)
                self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task)
                _, predictions = torch.max(out.data, 1)
                print(f"Iteration: {iteration}, sgd sample: {sgd_sample}, Task {task}, Predictions: {predictions}, Labels: {y}")
            sgd_sample_multitask_loss = self.multitask_loss_calculator(sgd_sample_losses_per_task)
            sgd_sample_multitask_loss.backward()
            print(f'Iteration: {iteration}, SGD Loss: {sgd_sample_multitask_loss}')
            sgd_samples_losses.append(sgd_sample_multitask_loss.detach()) # sgd_samples_losses : list of torch.Size([]
            #sgd_samples_losses.append(sgd_sample_multitask_loss) # sgd_samples_losses : list of torch.Size([]

        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        sgd_samples_losses_stacked = torch.stack(sgd_samples_losses) # sgd_samples_losses_stacked : torch.Size([sgd_samples])
        sgd_samples_losses_stacked_mean = sgd_samples_losses_stacked.mean() # sgd_samples_losses_stacked_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
        self.sgd_losses_periter.append(sgd_samples_losses_stacked_mean.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.sgd_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, SGD Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, 'SGD', checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
                sgd_avg_cost_task_losses = []
                for task in range(self.num_tasks):
                    sgd_task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    sgd_task_loss = ((sgd_task_loss_sum.item())/check_num)
                    sgd_avg_cost_task_losses.append(sgd_task_loss)
                    print(f"Iteration {iteration+1} Task {task} Train loss: {sgd_task_loss:.4f}")
                self.multitask_loss_calculator.update_sgd_avg_cost(sgd_avg_cost_task_losses)
                print(150*"~")
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "dwa_lws":
                self.multitask_loss_calculator.increment_dwa_step()
                
        return None
     
    def evaluation(self, iteration):
        print("Under Construction...")
        return None
    
    def inference(self):
        self.model.eval()
        #self.model.change_nes_or_sgd(set_nes_or_sgd="sgd") #nes --> sgd

        torch.save(self.model.state_dict(), self.total_model_state)

        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())

        self.all_predictions, self.all_labels = [], []
        total_predictions, correct = 0, 0
        total_loss = 0
        with torch.no_grad():
            for batch in tqdm(self.mtl_testloader):
                inputs, labels = batch
                inputs = (inputs[0].to(self.device), inputs[1].to(self.device))
                labels = labels.to(self.device)
                out = self.model(inputs)
                loss = self.loss_fn(out, labels)
                _, predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
                total_loss += loss.item()
                self.all_predictions.append(predictions.cpu().numpy().tolist())
                self.all_labels.append(labels.cpu().numpy().tolist())
                
        accuracy = correct/total_predictions
        loss_mean = total_loss/len(self.mtl_testloader)
        print(100*"~")
        print("Models accuracy {:.2f} % ".format(accuracy*100))
        print(100*"~")

        metric_value = np.round(accuracy*100, 2)
        eval_results_row = ["inference", "ALL", loss_mean, metric_value]
        with open(self.val_file_path, 'a', newline='') as csv_eval:
            eval_writer = csv.writer(csv_eval)
            eval_writer.writerow(eval_results_row)
        
        return None
    
    def get_per_class_acc(self):
        for batch_i in range(len(self.all_predictions)):
            for sample_j in range(len(self.all_predictions[batch_i])):
                eval_results_row = [f"Batch {batch_i}", f"Sample {sample_j}", self.all_predictions[batch_i][sample_j], self.all_labels[batch_i][sample_j]]
                with open(self.class_acc_file_path, 'a', newline='') as csv_eval:
                    eval_writer = csv.writer(csv_eval)
                    eval_writer.writerow(eval_results_row)
        return None
    
    def load_data_n_show_confusion_matrix(self, class_names):
        predictions, labels = extract_predictions_and_labels(self.class_acc_file_path)
        results_matrix = confusion_matrix(labels, predictions)
        # save the confusion matrix
        conf_matrix_file_path = "/dumps/confusion_matrix/" + self.csv_results_filename + '_confusion_matrix.png'
        
        # testing changes...
        #save_confusion_matrix(results_matrix, class_names, conf_matrix_file_path)
        save_confusion_matrix_multimodal(results_matrix, class_names, conf_matrix_file_path)
        
        # rank the classes
        class_accuracies = np.diag(results_matrix) / np.sum(results_matrix, axis=1)
        most_predicted_labels = np.argsort(results_matrix, axis=1)[:, :-1][:, ::-1]
        
        # # rank the classes
        # class_accuracies = np.diag(results_matrix) / np.sum(results_matrix, axis=1)
        # most_predicted_labels = np.argsort(results_matrix, axis=1)[:, :-1][:, ::-1]
        
        # # df_new = pd.DataFrame({
        # #     'Rank Classes': np.arange(len(class_accuracies)) + 1,
        # #     'Class': np.arange(len(class_accuracies)),
        # #     'Accuracy': class_accuracies,
        # #     '2nd Most predicted label': most_predicted_labels[:, 0],
        # #     '3rd Most predicted label': most_predicted_labels[:, 1],
        # #     '4th Most predicted label': most_predicted_labels[:, 2],
        # #     '5th Most predicted label': most_predicted_labels[:, 3],
        # # })
        # df_new = pd.DataFrame({
        #     'Class': np.arange(len(class_accuracies)),
        #     'Accuracy': class_accuracies,
        #     '2nd Most predicted label': most_predicted_labels[:, 0],
        #     '3rd Most predicted label': most_predicted_labels[:, 1],
        #     '4th Most predicted label': most_predicted_labels[:, 2],
        #     '5th Most predicted label': most_predicted_labels[:, 3],
        # })

        # # Sort by accuracy and reset the index
        # df_new = df_new.sort_values(by='Accuracy', ascending=False).reset_index(drop=True)

        # Get the total number of classes
        num_classes = len(results_matrix)

        # Initialize lists to store results
        class_names = []
        accuracies = []
        top_predictions = {i: [] for i in range(5)}

        # Iterate over each class
        for i in range(num_classes):
            # Calculate accuracy for the current class
            class_total = sum(results_matrix[i])
            class_correct = results_matrix[i][i]
            accuracy = class_correct / class_total if class_total > 0 else 0

            # Store class name and accuracy
            class_names.append(i)
            accuracies.append(accuracy)

            # Find top predicted labels for the current class
            sorted_indices = sorted(range(num_classes), key=lambda x: results_matrix[i][x], reverse=True)
            top_labels = [idx for idx in sorted_indices[:5]]
            top_predictions[i] = top_labels

        # Create a DataFrame
        data = {
            "Class": class_names,
            "Accuracy": accuracies,
            "1st Most predicted label": [top_predictions[i][0] for i in range(num_classes)],
            "2nd Most predicted label": [top_predictions[i][1] for i in range(num_classes)],
            "3rd Most predicted label": [top_predictions[i][2] for i in range(num_classes)],
            "4th Most predicted label": [top_predictions[i][3] for i in range(num_classes)],
            "5th Most predicted label": [top_predictions[i][4] for i in range(num_classes)]
        }

        df = pd.DataFrame(data)

        # Sort DataFrame by accuracy in descending order
        df_new = df.sort_values(by="Accuracy", ascending=False).reset_index(drop=True)

        # Step 6: Write the DataFrame to a new CSV file
        outlier_file_path = "/dumps/outliers/" + self.csv_results_filename + '_outliers.csv'
        df_new.to_csv(outlier_file_path, index=False)
        return None

####################################################################################################

# def evaluation(self, iteration):
#     print("*"*100)
#     print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
#     print("*"*100)

#     self.model.eval()
#     learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
    
#     batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
#     with torch.no_grad():
#         for idx, batch in enumerate(self.mtl_validloader):
#             batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
#             for task, (x, y) in batch_in_device.items():
#                 batch_size, channels, frames, height, width = x.size()
#                 out, task = self.model((x, task))
#                 loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
#                 metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
#                 batches_val_loss[task].append(loss)
#                 batches_val_metric[task].append(metric)

#     val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
#     val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
    
#     val_results_row = [iteration+1, "ALL", val_loss, val_metric]
#     with open(self.val_file_path, 'a', newline='') as csv_val:
#         val_writer = csv.writer(csv_val)
#         val_writer.writerow(val_results_row)
    
#     tasks = list(range(len(batches_val_loss)))
#     val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
#     val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
#     for i in range(0,self.num_tasks):
#         val_results_row = [iteration+1, i, val_loss_per_task[i], val_metric_per_task[i]]
#         with open(self.val_file_path, 'a', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_results_row)
#         print(f"Iteration {iteration+1} Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
#     print(100*'-')
    
#     self.val_losses.append(val_loss)
#     self.val_metrics.append(val_metric)
#     val_entropy = model_entropy(self.model)
#     probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]
#     self.val_entropies.append(val_entropy)

#     # if self.val_losses[self.val_counter] < self.min_val_loss:
#     #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
#     #     self.min_val_loss = self.val_losses[self.val_counter]
#     #     if "DONT SAVE" not in self.total_model_state:
#     #         torch.save(self.model.state_dict(), self.total_model_state)

#     if self.val_metrics[self.val_counter] > self.max_val_acc:
#         print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
#         self.max_val_acc = self.val_metrics[self.val_counter]
#         if "DONT SAVE" not in self.total_model_state:
#             torch.save(self.model.state_dict(), self.total_model_state)

#     self.val_counter += 1
    
#     print("*"*100)
#     print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
#     print("*"*100)

#     return None
    