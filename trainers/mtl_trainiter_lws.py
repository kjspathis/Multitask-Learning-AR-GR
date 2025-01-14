from collections import defaultdict
import csv
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import pandas as pd

from dataloaders.multitask.task_routing import get_routing_probs, task_routing_apply, learned_task_routing_apply 
from utils.utils import extract_predictions_and_labels, save_confusion_matrix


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

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION TVT                          ### start ###
################################################################################################################################################################

class TrainerMTLLWSTVT:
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
            lr_scheduler="StepLR",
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
        self.predictions_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]
        
        # Pass model to device
        if in_media_train:
            self.model = model
            model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
            self.model.load_state_dict(model_checkpoint)
            self.model = self.model.to(device)
        else:
            self.model = model.to(device)

        # Initialize the loss and optimizer
        #self.optimizer = optimizer(self.model.parameters(), lr=sgd_lr)
        if (optimizer == 'SGD'): 
            # 5e-4
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.sgd_lr, momentum=0.9, weight_decay=1e-3)                       # for SGD
        elif (optimizer == 'Adam'): 
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.sgd_lr, weight_decay=5e-4)                                    # for Adam
        else:
            print("Wrong optimizer")

        ## Declare LR scheduler
        self.lr_scheduler = lr_scheduler
        if lr_scheduler == "ReduceLROnPlateau":
            self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer=self.optimizer, mode='min', factor=0.1, patience=4)
        elif lr_scheduler == "StepLR":
            self.scheduler = torch.optim.lr_scheduler.StepLR(optimizer=self.optimizer, step_size=4000, gamma=0.5)  
        elif lr_scheduler == "MultiStepLR":
            self.scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer=self.optimizer, milestones=[10000,30000,70000], gamma=0.1) 
        else:
            print("No Scheduler declared")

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

            self.model_saves_count = 0
            self.track_model_saves = "/training_stats/" + csv_results_filename + '_model_saves.csv'
            model_saves = ['Iteration', 'Checkpoint']
            with open(self.track_model_saves, 'w', newline='') as csv_model_saves:
                model_saves_writer = csv.writer(csv_model_saves)
                model_saves_writer.writerow(model_saves)
        
        else:
            self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
            self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
            self.track_model_saves = "/training_stats/" + csv_results_filename + '_model_saves.csv'

            # Open the CSV file and read its contents
            last_iteration = 0
            try:
                with open(self.track_model_saves, 'r') as csv_model_saves:
                    model_saves_reader = csv.reader(csv_model_saves)
                    # Skip the header row
                    next(model_saves_reader)
                    # Iterate through the rows to find the last one
                    for row in model_saves_reader:
                        last_iteration = int(row[0])  # Assuming "Iteration" is the first column
            except FileNotFoundError:
                print(f"File not found: {self.track_model_saves}")
            except Exception as e:
                print(f"An error occurred: {e}")

            # Print or use the last iteration value
            if last_iteration is not None:
                self.model_saves_count = last_iteration
                print(f"Last iteration: {last_iteration}")
            else:
                print("No data found in the 'Iteration' column.")

            self.class_acc_file_path = []
            for task in range(self.num_tasks):
                self.class_acc_file_path.append("/dumps/per_class_accs/" + csv_results_filename + '_per_class_accuracy_task_' + str(task) + '.csv')
                class_acc_header = ['Batch', 'Sample', 'Predictions', 'Labels']
                with open(self.class_acc_file_path[task], 'w', newline='') as csv_class_acc:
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
        
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        nes_samples_losses = []
        for nes_sample in range(self.nes_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            nes_sample_losses_per_tasks = []
            for task, (x, y) in batch_in_device.items():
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
        
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for task, (x, y) in batch_in_device.items():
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

        if self.lr_scheduler == "StepLR" or self.lr_scheduler == "MultiStepLR":
            self.scheduler.step()
            
        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
                for task, (x, y) in batch_in_device.items():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        
        val_results_row = [iteration+1, "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = [iteration+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1} Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')
        
        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]
        self.val_entropies.append(val_entropy)

        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        return None
    
    def inference(self):
        self.model.eval()

        torch.save(self.model.state_dict(), self.total_model_state)

        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        self.predictions_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]

        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(tqdm(self.mtl_testloader)):
            batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)
                    _, task_predictions = torch.max(out.data, 1)
                    self.predictions_per_tasks[task].append(task_predictions.cpu().numpy().tolist())
                    self.labels_per_tasks[task].append(y.cpu().numpy().tolist())

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        
        val_results_row = ["inference", "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = ["inference", i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]
        self.val_entropies.append(val_entropy)
        
        return None

    def save_the_model(self):
        torch.save(self.model.state_dict(), self.total_model_state)
        self.model_saves_count += 1
        model_saves = [self.model_saves_count, 1000]
        with open(self.track_model_saves, 'a', newline='') as csv_model_saves:
            model_saves_writer = csv.writer(csv_model_saves)
            model_saves_writer.writerow(model_saves)
        print("Saved the model successfully!",self.model_saves_count)
        return None
    
    def get_per_class_acc(self):
        for task in range(self.num_tasks):
            for batch_i in range(len(self.predictions_per_tasks[task])):
                # print(f"all_predictions[{i}]: {all_predictions[i]}")
                # print(f"all_labels[{i}]: {all_labels[i]}")
                # print(100*"-")
                for sample_i in range(len(self.predictions_per_tasks[task][batch_i])):
                    eval_results_row = [f"Batch {batch_i}", f"Sample {sample_i}", self.predictions_per_tasks[task][batch_i][sample_i], self.labels_per_tasks[task][batch_i][sample_i]]
                    with open(self.class_acc_file_path[task], 'a', newline='') as csv_eval:
                        eval_writer = csv.writer(csv_eval)
                        eval_writer.writerow(eval_results_row)
        return None
    
    def load_data_n_show_confusion_matrix(self, class_names_per_tasks):
        for task in range(self.num_tasks):
            predictions, labels = extract_predictions_and_labels(self.class_acc_file_path[task])
            results_matrix = confusion_matrix(labels, predictions)
            # save the confusion matrix
            conf_matrix_file_path = "/dumps/confusion_matrix/" + self.csv_results_filename + '_confusion_matrix_' + str(task) + '.png'
            save_confusion_matrix(results_matrix, class_names_per_tasks[task], conf_matrix_file_path)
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
            outlier_file_path = "/dumps/outliers/" + self.csv_results_filename + '_outliers_' + str(task) + '.csv'
            df_new.to_csv(outlier_file_path, index=False)
        return None
    

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION TVT                            ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION                              ### start ###
################################################################################################################################################################

class TrainerMTLLWS:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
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
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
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
        
        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.optimizer = optimizer(self.model.parameters(), lr=sgd_lr)

        # Initialize model state name
        self.total_model_state = "/models/" + model_state + ".pth"   

        # Initialize the csv files to save the training and validation stats
        self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
        train_header = ['Iteration', 'Type', 'Loss']
        with open(self.train_file_path, 'w', newline='') as csv_train:
            train_writer = csv.writer(csv_train)
            train_writer.writerow(train_header) 
        
        self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
        val_header = ['Iteration', 'Task', 'Loss', 'Metric']
        with open(self.val_file_path, 'w', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_header)
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                                         NES OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        nes_samples_losses = []
        for nes_sample in range(self.nes_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            nes_sample_losses_per_tasks = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=False):
                    out, task = self.model((x, task))
                    nes_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(dim=1) # nes_sample_loss_per_task : torch.Size([batch_size])  
                nes_sample_losses_per_tasks.append(nes_sample_loss_per_task.detach())
            nes_sample_loss_concat = torch.cat(nes_sample_losses_per_tasks) # nes_sample_loss_concat : torch.Size([batch_size*num_tasks])
            nes_sample_loss = nes_sample_loss_concat.mean() # nes_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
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
            for task in range(self.num_tasks):
                nes_task_loss = sum(self.nes_losses_per_tasks_per_nes_sample[task][check_start:check_end])/check_num
                print(f"Iteration {iteration+1} Task {task} Train loss: {nes_task_loss:.4f}")
            print(150*"-")

        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        sgd_samples_losses = []
        for sgd_sample in range(self.sgd_samples):
            learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
            sgd_sample_losses_per_task = []
            for task, (x, y) in batch_in_device.items():
                batch_size, channels, frames, height, width = x.size()
                with torch.set_grad_enabled(mode=True):
                    out, task = self.model((x, task))
                    sgd_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1) # sgd_sample_loss_per_task : torch.Size([batch_size])
                sgd_sample_loss_per_task_mean = sgd_sample_loss_per_task.mean() # sgd_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
                sgd_sample_loss_per_task_mean.backward()
                sgd_sample_losses_per_task.append(sgd_sample_loss_per_task.detach())
            sgd_sample_losses_per_task_concat = torch.cat(sgd_sample_losses_per_task) # sgd_sample_losses_per_task_concat : torch.Size([batch_size*num_tasks])
            sgd_sample_loss = sgd_sample_losses_per_task_concat.mean() # sgd_sample_loss : torch.Size([]) because it is a scalar (it takes the mean of the all samples of all tasks)
            sgd_samples_losses.append(sgd_sample_loss)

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
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(self.mtl_testloader):
            batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
                
        val_results_row = [iteration+1, "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = [iteration+1, i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1} Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')
        
        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]
        self.val_entropies.append(val_entropy)

        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        return None

    def inference(self):
        self.model.eval()
        learned_task_routing_apply(self.model, lambda m: m.maximum_likelihood_routing())
        
        batches_val_loss, batches_val_metric = defaultdict(list), defaultdict(list)
        for idx, batch in enumerate(tqdm(self.mtl_testloader)):
            batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
            for task, (x, y) in batch_in_device.items():
                with torch.no_grad():
                    batch_size, channels, frames, height, width = x.size()
                    out, task = self.model((x, task))
                    loss = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    metric = self.metric_fn(out, y, reduction='none').view(batch_size, -1).mean(1)
                    batches_val_loss[task].append(loss)
                    batches_val_metric[task].append(metric)

        val_loss = torch.cat(sum(batches_val_loss.values(), [])).mean().item()
        val_metric = torch.cat(sum(batches_val_metric.values(), [])).mean().item()
        
        val_results_row = ["inference", "ALL", val_loss, val_metric]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        
        tasks = list(range(len(batches_val_loss)))
        val_loss_per_task = [torch.cat(batches_val_loss[t]).mean().item() for t in tasks]
        val_metric_per_task = [torch.cat(batches_val_metric[t]).mean().item() for t in tasks]               
        for i in range(0,self.num_tasks):
            val_results_row = ["inference", i, val_loss_per_task[i], val_metric_per_task[i]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Task {i} Test loss: {val_loss_per_task[i]:.4f} Test metric: {val_metric_per_task[i]*100:.4f} %")
        print(100*'-')

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]
        self.val_entropies.append(val_entropy)
        
        return None

################################################################################################################################################################
###                            Multitask Model Train Validation Loop with Learned Weight Sharing PAPER IMPLEMENTATION                                ### end ###
################################################################################################################################################################

