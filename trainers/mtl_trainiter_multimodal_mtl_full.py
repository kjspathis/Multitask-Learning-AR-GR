import csv
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import pandas as pd

from utils.mtl_loss_methods import get_multitask_loss, get_multitask_loss_method
from utils.utils import extract_predictions_and_labels, save_confusion_matrix, save_confusion_matrix_multimodal

################################################################################################################################################################
###                                       Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                       ### start ###
################################################################################################################################################################

def are_all_labels_same(list_of_batched_labels):
    first_batched_labels = list_of_batched_labels[0]  
    for batched_labels in list_of_batched_labels:
        for i in range(batched_labels.size(0)):
            if batched_labels[i].item() != first_batched_labels[i].item():
                return False  
    return True

class TrainerMTLMultimodalTVT_FullMTL:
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
            lr, 
            model_state, 
            csv_results_filename, 
            iterations, 
            checkpoint,
            device,
            tmm="",
            in_media_train=False,
            pretrained_model_path=None
        ) -> None:
        
        if in_media_train == "False":
            in_media_train = False
        elif in_media_train == "True":
            in_media_train = True
        else:
            raise Exception("in_media_train must be either True or False")
        
        self.tmm = tmm
        self.pretrained_or_simple = "pretrained"

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_validloader = mtl_validloader
        self.mtl_testloader = mtl_testloader
        
        # Initialize loss and metric functions
        self.lr = lr
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn
         
        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint
         
        # Define dependecies for dwa update
        self.losses_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.preds_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]
         
        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []
         
        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0
        self.train_preds = []
        self.train_labels = []
        self.acc_or_loss = [False, False]
        self.acc_or_loss_counter = 0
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
        self.optimizer = optimizer(params=optimizer_params, lr=lr)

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
        ##### 0 : RGB, 1 : Depth #####
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            self.multitask_loss_calculator.init_lambda_weight()
            
        self.model.train()                   
        if "pretrained" in self.pretrained_or_simple:
            if "hps" in self.tmm:
                self.model.model.train()
            elif "cross_stitch" in self.tmm:
                self.model.model_rgb.train()
                self.model.model_depth.train()
            else:
                print("No pretrained model found")

        batch = next(self.mtl_trainloader)
        inputs, labels = batch
        inputs = [inputs[0].to(self.device), inputs[1].to(self.device)]
        y = labels.to(self.device)
        tasks = [0, 1]

        self.optimizer.zero_grad()
                
        sample_losses_per_task = []
        for x, task in zip(inputs, tasks):
            out, task = self.model((x, task))
            sample_loss_per_task = self.loss_fn(out, y)
            sample_losses_per_task.append(sample_loss_per_task)
            self.losses_per_tasks[task].append(sample_loss_per_task)
            # show predictions
            _, predictions = torch.max(out.data, 1)
            print(f"Train Iteration {iteration} - Task {task} - Predictions {predictions} - Labels {y}")
            new_preds = predictions.cpu().numpy().tolist()
            self.train_preds.extend(new_preds)
            self.preds_per_tasks[task].extend(new_preds)
            new_labels = y.cpu().numpy().tolist()
            self.train_labels.extend(new_labels)
            self.labels_per_tasks[task].extend(new_labels)
        print(150*"-")

        multitask_loss = self.multitask_loss_calculator(sample_losses_per_task)
        print(f"Train Iteration {iteration} - Multitask Loss: {multitask_loss}")
        multitask_loss.backward()
        self.optimizer.step()
        
        self.train_losses_periter.append(multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            preds_check = np.array(self.train_preds[check_start:check_end])
            labels_check = np.array(self.train_labels[check_start:check_end])
            correct_check = (preds_check == labels_check).sum()
            total_check = len(preds_check)
            checkpoint_accuracy = correct_check/total_check
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}, Accuracy: {checkpoint_accuracy:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.losses_per_tasks[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                avg_update_task_losses = []
                avg_update_task_metrics = []
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.losses_per_tasks[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    avg_update_task_losses.append(task_loss)
                    task_preds_check = np.array(self.preds_per_tasks[task][check_start:check_end])
                    task_labels_check = np.array(self.labels_per_tasks[task][check_start:check_end])
                    task_correct_check = (task_preds_check == task_labels_check).sum()
                    task_total_check = len(task_preds_check)
                    task_checkpoint_accuracy = task_correct_check/task_total_check
                    print(f'Itr {iteration+1} Task {task} Accuracy: {task_checkpoint_accuracy} %')
                    avg_update_task_metrics.append(task_checkpoint_accuracy)
                
                #################################################
                # Option 1: Update lambda weights with accuracy #
                #################################################
                # check_bool = True
                # for task_metric in avg_update_task_metrics:
                #     if task_metric == 0.0:
                #         check_bool = False
                # self.acc_or_loss[self.acc_or_loss_counter] = check_bool
                # if self.acc_or_loss_counter == 0:
                #     self.acc_or_loss_counter = 1
                # elif self.acc_or_loss_counter == 1:
                #     self.acc_or_loss_counter = 0
                # else:
                #     raise Exception("acc_or_loss_counter must be 0 or 1")

                # if all(self.acc_or_loss):
                #     print("All tasks have accuracy > 0.0! Updating lambda weights with accuracy")
                #     self.multitask_loss_calculator.update_avg_cost(avg_update_task_metrics)
                # else:
                #     print("Some tasks have accuracy = 0.0! Updating lambda weights with loss")
                #     self.multitask_loss_calculator.update_avg_cost(avg_update_task_losses)
                
                #############################################
                # Option 2: Update lambda weights with loss #
                #############################################
                self.multitask_loss_calculator.update_avg_cost(avg_update_task_losses)

                if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                    self.multitask_loss_calculator.increment_dwa_step()
                

        return None
    
    def evaluation(self, iteration):
        print("Under Construction")
        return None
    
    def inference(self):
        print("*"*100)
        print("*****"," "*35,"Inference"," "*35,"*****")
        print("*"*100)
        self.model.eval()
        if "pretrained" in self.pretrained_or_simple:
            if "hps" in self.tmm:
                self.model.model.eval()
            elif "cross_stitch" in self.tmm:
                self.model.model_rgb.eval()
                self.model.model_depth.eval()
            else:
                print("No pretrained model found")
        
        torch.save(self.model.state_dict(), self.total_model_state)
        
        self.all_predictions, self.all_labels = [], []
        total_predictions, correct = 0, 0
        
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.mtl_testloader)):
                inputs, labels = batch
                inputs = (inputs[0].to(self.device), inputs[1].to(self.device))
                labels = labels.to(self.device)
                model_outputs = self.model.forward(inputs)
                _, predictions = torch.max(model_outputs.data, 1)
                total_predictions += labels.size(0)
                correct += (predictions == labels).sum().item()
                self.all_predictions.append(predictions.cpu().numpy().tolist())
                self.all_labels.append(labels.cpu().numpy().tolist())
        accuracy = correct/total_predictions
        print(100*"~")
        print("Models accuracy {:.2f} % ".format(accuracy*100))
        print(100*"~")

        metric_value = np.round(accuracy*100, 2)
        eval_results_row = ["inference", "ALL", metric_value]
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

################################################################################################################################################################
###                                        Multitask Model Train Validation Loop with Cross Stich Sharing TVT                                        ### end ###
################################################################################################################################################################
