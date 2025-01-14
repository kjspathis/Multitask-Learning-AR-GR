import csv
import numpy as np
import torch
from tqdm import tqdm
from sklearn.metrics import confusion_matrix
import pandas as pd

from utils.mtl_loss_methods import get_multitask_loss, get_multitask_loss_method
from utils.utils import extract_predictions_and_labels, save_confusion_matrix

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing TVT                                        ### start ###
################################################################################################################################################################
class TrainerMTLFullCustomTVT:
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
        # self.optimizer = optimizer(params=optimizer_params, lr=lr)
        if (optimizer == 'SGD'): 
            # 5e-4
            self.optimizer = torch.optim.SGD(optimizer_params, lr=self.lr, momentum=0.9, weight_decay=1e-3)                  # for SGD
        elif (optimizer == 'Adam'): 
            self.optimizer = torch.optim.Adam(optimizer_params, lr=self.lr, weight_decay=5e-4)                                    # for Adam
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
        print("*****"," "*28,"Training Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)
        
    def trainstep(self, iteration):
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            self.multitask_loss_calculator.init_lambda_weight()
            
        self.model.train()                   
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

        self.optimizer.zero_grad()
                
        sample_losses_per_task = []
        for task, (x, y) in batch_in_device.items():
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
                

        if self.lr_scheduler == "StepLR" or self.lr_scheduler == "MultiStepLR":
            self.scheduler.step()

        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.val_counter+1)," "*29,"*****")
        print("*"*100)

        # if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
        #     self.multitask_loss_calculator.increment_dwa_step()
        
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_validloader):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = [iteration+1, "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        self.val_losses.append(total_loss)

        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        self.val_metrics.append(accuracy)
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
        print("*"*100)
        print("*****"," "*35,"Inference"," "*35,"*****")
        print("*"*100)
        self.model.eval()

        torch.save(self.model.state_dict(), self.total_model_state)

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        
        self.predictions_per_tasks = [[] for _ in range(0,self.num_tasks)]
        self.labels_per_tasks = [[] for _ in range(0,self.num_tasks)]
        
        with torch.no_grad():
            for idx, batch in enumerate(tqdm(self.mtl_testloader)):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                self.predictions_per_tasks[task].append(task_predictions.cpu().numpy().tolist())
                self.labels_per_tasks[task].append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = ["inference", "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = ["inference", task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        # for task in range(self.num_tasks):
        #     for batch_i in range(len(self.predictions_per_tasks[task])):
        #         # print(f"all_predictions[{i}]: {all_predictions[i]}")
        #         # print(f"all_labels[{i}]: {all_labels[i]}")
        #         # print(100*"-")
        #         for sample_i in range(len(self.predictions_per_tasks[task][batch_i])):
        #             eval_results_row = [f"Batch {batch_i}", f"Sample {sample_i}", self.predictions_per_tasks[task][batch_i][sample_i], self.labels_per_tasks[task][batch_i][sample_i]]
        #             with open(self.class_acc_file_path[task], 'a', newline='') as csv_eval:
        #                 eval_writer = csv.writer(csv_eval)
        #                 eval_writer.writerow(eval_results_row)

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

# class TrainerMTLFullCustomTVT:
#     def __init__(
#             self, 
#             model, 
#             mtl_trainloader, 
#             mtl_validloader,
#             mtl_testloader, 
#             optimizer, 
#             loss_fn, 
#             loss_method,
#             metric_fn, 
#             num_tasks,
#             lr, 
#             model_state, 
#             csv_results_filename, 
#             iterations, 
#             checkpoint,
#             device,
#             in_media_train=False,
#             pretrained_model_path=None
#         ) -> None:
        
#         # Define loaders
#         self.mtl_trainloader = iter(mtl_trainloader)
#         self.mtl_validloader = mtl_validloader
#         self.mtl_testloader = mtl_testloader
        
#         # Initialize loss and metric functions
#         self.lr = lr
#         self.loss_fn = loss_fn
#         self.loss_method = loss_method
#         self.metric_fn = metric_fn
         
#         # Define device
#         self.num_tasks = num_tasks
#         self.device = device
#         self.checkpoint = checkpoint
         
#         # Define dependecies for dwa update
#         self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]
         
#         # Define lists to track training 
#         self.train_losses_periter = []
#         self.valid_losses_periter = []
         
#         # Define lists to track evaluation
#         self.val_losses = []
#         self.val_metrics = []
#         self.min_val_loss = np.inf
#         self.max_val_acc = 0.0
#         self.val_counter = 0
         
#         # Pass model to device
#         if in_media_train:
#             self.model = model
#             model_checkpoint = torch.load(pretrained_model_path, map_location=self.device)
#             self.model.load_state_dict(model_checkpoint)
#             self.model = self.model.to(device)
#         else:
#             self.model = model.to(device)

#         # Initialize the loss and optimizer
#         self.dwa_steps = (iterations // (50*checkpoint))
#         self.dwa_step = 0
#         self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
#         self.optimizer = optimizer(optimizer_params, lr=lr)

#         if dwa_variables is not None:
#             self.T = dwa_variables["T"]
#             self.K = dwa_variables["K"]
#             self.fi = dwa_variables["fi"]
#             self.avg_cost = dwa_variables["avg_cost"]
#             self.lambda_weight = dwa_variables["lambda_weight"]
    
#         self.total_model_state = "/models/" + model_state + ".pth"   

#         # Initialize the csv files to save the training and validation stats
#         self.train_file_path = "/training_stats/" + csv_results_filename + '_train.csv'
#         train_header = ['Iteration', 'Loss']
#         with open(self.train_file_path, 'w', newline='') as csv_train:
#             train_writer = csv.writer(csv_train)
#             train_writer.writerow(train_header) 
        
#         self.val_file_path = "/training_stats/" + csv_results_filename + '_validation.csv'
#         val_header = ['Iteration', 'Task', 'Loss', 'Metric']
#         with open(self.val_file_path, 'w', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_header)
        
#         print("*"*100)
#         print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
#         print("*"*100)

#     def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
#         if loss_method == "average":
#             print("Average Loss")
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
            
#             dwa_variables = None

#         elif loss_method == "uncertainty_weighting":
#             print("Uncertainty Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "automatic_weighting":
#             print("Automatic Weighted Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "revised_uncertainty_weighting":
#             print("RUW Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "restrained_revised_uncertainty_weighting":
#             print("RRUW Loss")
#             fi = 2
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)
            
#             dwa_variables = None

#         elif loss_method == "dynamic_weight_average":
#             log_vars = None
#             print("Dynamic Weight Average Loss")
            
#             #optimizer_params = [{'params': model.parameters()}]
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
            
#             # Declare variables for dynamic weight averaging
#             T = 2 
#             K = num_tasks
#             fi = 2
#             avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

#             dwa_variables = {
#                 "T": T,
#                 "K": K,
#                 "fi": fi,
#                 "avg_cost": avg_cost,
#                 "lambda_weight": lambda_weight
#             }

#         elif loss_method == "rruw_dwa":
#             print("RRUW_DWA Loss")
#             # Declare the log variables to optimize (param => log(σ^2))
#             log_vars = []
#             for i in range(num_tasks):
#                 log_var_i = torch.zeros((1,), requires_grad=True, device=device)
#                 log_vars.append(log_var_i)
            
#             #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
#             optimizer_params = []
#             for param in self.model.parameters():
#                 optimizer_params.append(param)
#             for log_var in log_vars:
#                 optimizer_params.append(log_var)

#             # Declare variables for dynamic weight averaging
#             T = 2 
#             K = num_tasks
#             fi = 2
#             avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
#             lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

#             dwa_variables = {
#                 "T": T,
#                 "K": K,
#                 "fi": fi,
#                 "avg_cost": avg_cost,
#                 "lambda_weight": lambda_weight
#             }

#         else:
#             print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
#         return log_vars, optimizer_params, dwa_variables
        
#     def trainstep(self, iteration):
#         ######################################################################################################################
#         ###                            Dynamic Weight Average Update Parameters                                            ###
#         ######################################################################################################################
#         if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
#             index = self.dwa_step
#             if index == 0 or index == 1:
#                 self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
#             else:
#                 wk_t_1_all = []
#                 sum_exp_wk_t_1 = 0
#                 for task in range(self.num_tasks):
#                     wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
#                     wk_t_1_all.append(wk_t_1)
#                     sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
#                 for task in range(self.num_tasks):
#                     self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
#         ######################################################################################################################
#         ###                                          Training Method                                                       ###
#         ######################################################################################################################
#         self.model.train()                   
        
#         batch = next(self.mtl_trainloader)
#         batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

#         self.optimizer.zero_grad()
                
#         sample_losses_per_task = []
#         for task, (x, y) in batch_in_device.items():
#             out, task = self.model((x, task))
#             sample_loss_per_task = self.loss_fn(out, y)
#             sample_losses_per_task.append(sample_loss_per_task)
#             self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
#             # show predictions
#             _, actual_predictions = torch.max(out.data, 1)
#             print(f"Train Iteration {iteration} - Task {task} - Predictions {actual_predictions} - Labels {y}")
        
#         multitask_loss = get_multitask_loss(
#             loss_method=self.loss_method, 
#             num_tasks=self.num_tasks, 
#             task_losses_per_sample=sample_losses_per_task, 
#             log_vars=self.log_vars, 
#             lambda_weight=self.lambda_weight, 
#             dwa_step=self.dwa_step, 
#             fi=self.fi
#         )

#         multitask_loss.backward()
#         self.optimizer.step()
        
#         self.train_losses_periter.append(multitask_loss.item())

#         if iteration % self.checkpoint == 0 and iteration != 0:
#             check_start = (iteration-self.checkpoint)
#             check_end = iteration
#             check_num = self.checkpoint
#             checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
#             print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
#             train_results_row = [iteration+1, checkpoint_loss]
#             with open(self.train_file_path, 'a', newline='') as csv_train:
#                 train_writer = csv.writer(csv_train)
#                 train_writer.writerow(train_results_row)
#             for task in range(self.num_tasks):
#                 task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
#                 task_i_loss = ((task_i_sum.item())/check_num)
#                 print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
#             print(150*"-")
#             #___________________ sgd update dwa parameters ___________________#
#             if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
#                 for task in range(self.num_tasks):
#                     task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
#                     task_loss = ((task_loss_sum.item())/check_num)
#                     self.avg_cost[self.dwa_step, task] = task_loss

#         return None
        

#     def evaluation(self, iteration):
#         print("*"*100)
#         print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
#         print("*"*100)

#         #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
#         self.dwa_step += 1
        
#         self.model.eval()

#         all_predictions, all_labels = [], []
#         total_predictions, correct = 0, 0

#         total_loss_all = []
#         loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

#         total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
#         correct_per_task = [0 for _ in range(0,self.num_tasks)]
#         with torch.no_grad():
#             for idx, batch in enumerate(self.mtl_validloader):
#                 assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
#                 assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
#                 task = list(batch.keys())[0]
#                 inputs, labels = list(batch.values())[0]
#                 inputs, labels = inputs.to(self.device), labels.to(self.device)
#                 out, task = self.model((inputs, task))
#                 task_loss = self.loss_fn(out, labels)
#                 total_loss_all.append(task_loss.cpu())
#                 loss_per_task_all[task].append(task_loss.cpu())
#                 _, task_predictions = torch.max(out.data, 1)
#                 total_predictions += labels.size(0)
#                 correct += (task_predictions == labels).sum().item()
#                 total_predictions_per_task[task] += labels.size(0)
#                 correct_per_task[task] += (task_predictions == labels).sum().item()
#                 all_predictions.append(task_predictions.cpu().numpy().tolist())
#                 all_labels.append(labels.cpu().numpy().tolist())
#                 print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
#         accuracy_ = correct / total_predictions
#         accuracy = np.round(accuracy_*100, 2)
#         accuracy_per_task = []
#         for task in range(self.num_tasks):
#             accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
#             accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
#             accuracy_per_task.append(accuracy_per_task_helper) 
        
#         total_loss = np.round(np.mean(total_loss_all), 4)
#         loss_per_task = []
#         for task in range(self.num_tasks):
#             loss_per_task_mean = np.mean(loss_per_task_all[task])
#             loss_per_task_helper = np.round(loss_per_task_mean, 4)
#             loss_per_task.append(loss_per_task_helper)     
       
#         val_results_row = [iteration+1, "ALL", total_loss, accuracy]
#         with open(self.val_file_path, 'a', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_results_row)
#         print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
#         for task in range(0,self.num_tasks):
#             val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
#             with open(self.val_file_path, 'a', newline='') as csv_val:
#                 val_writer = csv.writer(csv_val)
#                 val_writer.writerow(val_results_row)
#             print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
#         print(100*'-')

#         self.val_losses.append(total_loss)

#         # if self.val_losses[self.val_counter] < self.min_val_loss:
#         #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
#         #     self.min_val_loss = self.val_losses[self.val_counter]
#         #     if "DONT SAVE" not in self.total_model_state:
#         #         torch.save(self.model.state_dict(), self.total_model_state)

#         self.val_metrics.append(accuracy)
#         if self.val_metrics[self.val_counter] > self.max_val_acc:
#             print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
#             self.max_val_acc = self.val_metrics[self.val_counter]
#             if "DONT SAVE" not in self.total_model_state:
#                 torch.save(self.model.state_dict(), self.total_model_state)

#         self.val_counter += 1
        
#         print("*"*100)
#         print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
#         print("*"*100)
#         return None
    
#     def inference(self):
#         self.model.eval()

#         all_predictions, all_labels = [], []
#         total_predictions, correct = 0, 0

#         total_loss_all = []
#         loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

#         total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
#         correct_per_task = [0 for _ in range(0,self.num_tasks)]
#         with torch.no_grad():
#             for idx, batch in enumerate(self.mtl_testloader):
#                 assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
#                 assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
#                 task = list(batch.keys())[0]
#                 inputs, labels = list(batch.values())[0]
#                 inputs, labels = inputs.to(self.device), labels.to(self.device)
#                 out, task = self.model((inputs, task))
#                 task_loss = self.loss_fn(out, labels)
#                 total_loss_all.append(task_loss.cpu())
#                 loss_per_task_all[task].append(task_loss.cpu())
#                 _, task_predictions = torch.max(out.data, 1)
#                 total_predictions += labels.size(0)
#                 correct += (task_predictions == labels).sum().item()
#                 total_predictions_per_task[task] += labels.size(0)
#                 correct_per_task[task] += (task_predictions == labels).sum().item()
#                 all_predictions.append(task_predictions.cpu().numpy().tolist())
#                 all_labels.append(labels.cpu().numpy().tolist())
#                 print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
#         accuracy_ = correct / total_predictions
#         accuracy = np.round(accuracy_*100, 2)
#         accuracy_per_task = []
#         for task in range(self.num_tasks):
#             accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
#             accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
#             accuracy_per_task.append(accuracy_per_task_helper) 
        
#         total_loss = np.round(np.mean(total_loss_all), 4)
#         loss_per_task = []
#         for task in range(self.num_tasks):
#             loss_per_task_mean = np.mean(loss_per_task_all[task])
#             loss_per_task_helper = np.round(loss_per_task_mean, 4)
#             loss_per_task.append(loss_per_task_helper)     
       
#         val_results_row = ["inference", "ALL", total_loss, accuracy]
#         with open(self.val_file_path, 'a', newline='') as csv_val:
#             val_writer = csv.writer(csv_val)
#             val_writer.writerow(val_results_row)
#         print(f"Test loss: {total_loss}, Accuracy: {accuracy} %")
        
#         for task in range(0,self.num_tasks):
#             val_results_row = ["inference", task, loss_per_task[task], accuracy_per_task[task]]
#             with open(self.val_file_path, 'a', newline='') as csv_val:
#                 val_writer = csv.writer(csv_val)
#                 val_writer.writerow(val_results_row)
#             print(f"Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
#         print(100*'-')
       
#         return None

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing TVT                                          ### end ###
################################################################################################################################################################

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                            ### start ###
################################################################################################################################################################

class TrainerMTLFullCustom:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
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
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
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
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.min_val_loss = np.inf
        self.max_val_acc = 0.0
        self.val_counter = 0

        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.avg_cost = dwa_variables["avg_cost"]
            self.lambda_weight = dwa_variables["lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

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
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            log_vars = None
            print("Dynamic Weight Average Loss")
            
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(self.num_tasks):
                    wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
        ######################################################################################################################
        ###                                          Training Method                                                       ###
        ######################################################################################################################
        self.model.train()                   
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}

        self.optimizer.zero_grad()
                
        sample_losses_per_task = []
        for task, (x, y) in batch_in_device.items():
            out, task = self.model((x, task))
            sample_loss_per_task = self.loss_fn(out, y)
            sample_losses_per_task.append(sample_loss_per_task)
            self.sgd_losses_per_tasks_per_sgd_sample[task].append(sample_loss_per_task)
        
        multitask_loss = get_multitask_loss(
            loss_method=self.loss_method, 
            num_tasks=self.num_tasks, 
            task_losses_per_sample=sample_losses_per_task, 
            log_vars=self.log_vars, 
            lambda_weight=self.lambda_weight, 
            dwa_step=self.dwa_step, 
            fi=self.fi
        )

        self.train_losses_periter.append(multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    self.avg_cost[self.dwa_step, task] = task_loss
        
        multitask_loss.backward()
        self.optimizer.step() 
        
        return None
        

    def evaluation(self, iteration):
        print("*"*100)
        print("*****"," "*28,"Evaluation Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)

        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1
        
        self.model.eval()

        all_predictions, all_labels = [], []
        total_predictions, correct = 0, 0

        total_loss_all = []
        loss_per_task_all = [[] for _ in range(0,self.num_tasks)]

        total_predictions_per_task = [0 for _ in range(0,self.num_tasks)]
        correct_per_task = [0 for _ in range(0,self.num_tasks)]
        with torch.no_grad():
            for idx, batch in enumerate(self.mtl_testloader):
                assert len(list(batch.keys())) == 1 , "MTL TestLoader does not return task, (x, y) pairs, key is the problem"
                assert len(list(batch.values())) == 1, "MTL TestLoader does not return task, (x, y) pairs, value is the problem"
                task = list(batch.keys())[0]
                inputs, labels = list(batch.values())[0]
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                out, task = self.model((inputs, task))
                task_loss = self.loss_fn(out, labels)
                total_loss_all.append(task_loss.cpu())
                loss_per_task_all[task].append(task_loss.cpu())
                _, task_predictions = torch.max(out.data, 1)
                total_predictions += labels.size(0)
                correct += (task_predictions == labels).sum().item()
                total_predictions_per_task[task] += labels.size(0)
                correct_per_task[task] += (task_predictions == labels).sum().item()
                all_predictions.append(task_predictions.cpu().numpy().tolist())
                all_labels.append(labels.cpu().numpy().tolist())
                print(f"Batch {idx}, Task {task}, Test loss: {task_loss}")
        
        accuracy_ = correct / total_predictions
        accuracy = np.round(accuracy_*100, 2)
        accuracy_per_task = []
        for task in range(self.num_tasks):
            accuracy_per_task_ = correct_per_task[task] / total_predictions_per_task[task]
            accuracy_per_task_helper = np.round(accuracy_per_task_*100, 2)
            accuracy_per_task.append(accuracy_per_task_helper) 
        
        total_loss = np.round(np.mean(total_loss_all), 4)
        loss_per_task = []
        for task in range(self.num_tasks):
            loss_per_task_mean = np.mean(loss_per_task_all[task])
            loss_per_task_helper = np.round(loss_per_task_mean, 4)
            loss_per_task.append(loss_per_task_helper)     
       
        val_results_row = [iteration+1, "ALL", total_loss, accuracy]
        with open(self.val_file_path, 'a', newline='') as csv_val:
            val_writer = csv.writer(csv_val)
            val_writer.writerow(val_results_row)
        print(f"Iteration {iteration+1}, Test loss: {total_loss}, Accuracy: {accuracy} %")
        
        for task in range(0,self.num_tasks):
            val_results_row = [iteration+1, task, loss_per_task[task], accuracy_per_task[task]]
            with open(self.val_file_path, 'a', newline='') as csv_val:
                val_writer = csv.writer(csv_val)
                val_writer.writerow(val_results_row)
            print(f"Iteration {iteration+1}, Task {task}, Test loss: {loss_per_task[task]}, Test metric: {accuracy_per_task[task]} %")
        print(100*'-')

        self.val_losses.append(total_loss)

        # if self.val_losses[self.val_counter] < self.min_val_loss:
        #     print(f'Validation Loss Decreased from {self.min_val_loss:.6f} to {self.val_losses[self.val_counter]:.6f}, Saving The Model...')
        #     self.min_val_loss = self.val_losses[self.val_counter]
        #     if "DONT SAVE" not in self.total_model_state:
        #         torch.save(self.model.state_dict(), self.total_model_state)

        self.val_metrics.append(accuracy)
        if self.val_metrics[self.val_counter] > self.max_val_acc:
            print(f'Validation Accuracy Increased from {self.max_val_acc} to {self.val_metrics[self.val_counter]}, Saving The Model...')
            self.max_val_acc = self.val_metrics[self.val_counter]
            if "DONT SAVE" not in self.total_model_state:
                torch.save(self.model.state_dict(), self.total_model_state)

        self.val_counter += 1
        
        print("*"*100)
        print("*****"," "*28,"Training Loop Iteration {}".format(self.dwa_step+1)," "*29,"*****")
        print("*"*100)
        return None

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                              ### end ###
################################################################################################################################################################

"""

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                            ### start ###
################################################################################################################################################################

class TrainerMTLFull:
    def __init__(
            self, 
            model, 
            mtl_trainloader, 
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
            device
        ) -> None:

        # Define loaders
        self.mtl_trainloader = iter(mtl_trainloader)
        self.mtl_testloader = mtl_testloader

        # Define SGD parameters
        self.sgd_samples = 1
        self.lr = lr

        # Initialize loss and metric functions
        self.loss_fn = loss_fn
        self.loss_method = loss_method
        self.metric_fn = metric_fn

        # Define device
        self.num_tasks = num_tasks
        self.device = device
        self.checkpoint = checkpoint

        # Define dependecies for dwa update
        self.sgd_losses_per_tasks_per_sgd_sample = [[] for _ in range(0,self.num_tasks)]

        # Define lists to track training 
        self.train_losses_periter = []
        self.valid_losses_periter = []

        # Define lists to track evaluation
        self.val_losses = []
        self.val_metrics = []
        self.val_entropies = []

        # Pass model to device
        self.model = model.to(device)

        # Initialize the loss and optimizer
        self.dwa_steps = (iterations // (50*checkpoint))
        self.dwa_step = 0
        self.log_vars, optimizer_params, dwa_variables = self._init_loss_variables(loss_method=loss_method, num_tasks=num_tasks, dwa_steps=self.dwa_steps, device=device)
        self.optimizer = optimizer(optimizer_params, lr=lr)

        if dwa_variables is not None:
            self.T = dwa_variables["T"]
            self.K = dwa_variables["K"]
            self.fi = dwa_variables["fi"]
            self.avg_cost = dwa_variables["avg_cost"]
            self.lambda_weight = dwa_variables["lambda_weight"]
    
        self.total_model_state = "/models/" + model_state + ".pth"   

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

    def _init_loss_variables(self, loss_method: str, num_tasks: int, dwa_steps: int, device: torch.device):
        if loss_method == "average":
            print("Average Loss")
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            dwa_variables = None

        elif loss_method == "uncertainty_weighting":
            print("Uncertainty Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "automatic_weighting":
            print("Automatic Weighted Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "revised_uncertainty_weighting":
            print("RUW Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "restrained_revised_uncertainty_weighting":
            print("RRUW Loss")
            fi = 2
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)
            
            dwa_variables = None

        elif loss_method == "dynamic_weight_average":
            log_vars = None
            print("Dynamic Weight Average Loss")
            
            #optimizer_params = [{'params': model.parameters()}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            
            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        elif loss_method == "rruw_dwa":
            print("RRUW_DWA Loss")
            # Declare the log variables to optimize (param => log(σ^2))
            log_vars = []
            for i in range(num_tasks):
                log_var_i = torch.zeros((1,), requires_grad=True, device=device)
                log_vars.append(log_var_i)
            
            #optimizer_params = [{'params': model.parameters()}, {'params': log_vars}]
            optimizer_params = []
            for param in self.model.parameters():
                optimizer_params.append(param)
            for log_var in log_vars:
                optimizer_params.append(log_var)

            # Declare variables for dynamic weight averaging
            T = 2 
            K = num_tasks
            fi = 2
            avg_cost = torch.zeros((dwa_steps, num_tasks), dtype=torch.float32)
            lambda_weight = torch.ones((num_tasks, dwa_steps), dtype=torch.float32)

            dwa_variables = {
                "T": T,
                "K": K,
                "fi": fi,
                "avg_cost": avg_cost,
                "lambda_weight": lambda_weight
            }

        else:
            print("Wrong loss method! Options: average, uncertainty, rruw, dwa, rruw_dwa")    
        
        return log_vars, optimizer_params, dwa_variables
        
    def trainstep(self, iteration):
        ######################################################################################################################
        ###                            Dynamic Weight Average Update Parameters                                            ###
        ######################################################################################################################
        if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
            index = self.dwa_step
            if index == 0 or index == 1:
                self.lambda_weight[:, index] = 1.0 # for all the tasks lambda_weight = 1
            else:
                wk_t_1_all = []
                sum_exp_wk_t_1 = 0
                for task in range(self.num_tasks):
                    wk_t_1 = self.avg_cost[index - 1, task] / self.avg_cost[index - 2, task] # Loss of task t-1 / Loss of task t-2
                    wk_t_1_all.append(wk_t_1)
                    sum_exp_wk_t_1 += torch.exp(wk_t_1 / self.T)
                
                for task in range(self.num_tasks):
                    self.lambda_weight[task, index] = ( self.K * torch.exp(wk_t_1_all[task] / self.T) ) / sum_exp_wk_t_1
        
        ######################################################################################################################
        ###                                         SGD OPTIMIZER UPDATE                                                   ###
        ######################################################################################################################

        self.optimizer.zero_grad()
        self.model.train()
        learned_task_routing_apply(self.model, lambda m: m.clear_routing_history())                    
        
        batch = next(self.mtl_trainloader)
        batch_in_device = {task_idx: (x.to(self.device), y.to(self.device)) for task_idx, (x, y) in batch.items()}
        
        learned_task_routing_apply(self.model, lambda m: m.sample_routing(record=True))
        sgd_sample_losses_per_task = []
        for task, (x, y) in batch_in_device.items():
            batch_size, channels, frames, height, width = x.size()
            with torch.set_grad_enabled(mode=True):
                out, task = self.model((x, task))
                sgd_sample_loss_per_task = self.loss_fn(out, y, reduction='none').view(batch_size, -1).mean(1) # sgd_sample_loss_per_task : torch.Size([batch_size])
            sgd_sample_loss_per_task_mean = sgd_sample_loss_per_task.mean() # sgd_sample_loss_per_task_mean : torch.Size([]) because it is a scalar (it takes the mean of the all samples)
            #sgd_sample_loss_per_task_mean.backward()
            sgd_sample_losses_per_task.append(sgd_sample_loss_per_task_mean)
            self.sgd_losses_per_tasks_per_sgd_sample[task].append(sgd_sample_loss_per_task_mean)
        
        sgd_multitask_loss = get_multitask_loss(
            loss_method=self.loss_method, 
            num_tasks=self.num_tasks, 
            task_losses_per_sample=sgd_sample_losses_per_task, 
            log_vars=self.log_vars, 
            lambda_weight=self.lambda_weight, 
            dwa_step=self.dwa_step, 
            fi=self.fi
        )
        sgd_multitask_loss.backward()
        
        task_routing_apply(self.model, lambda m: m.normalize_weight_gradients(self.num_tasks, self.sgd_samples))
        self.optimizer.step() 
        
        self.train_losses_periter.append(sgd_multitask_loss.item())

        if iteration % self.checkpoint == 0 and iteration != 0:
            check_start = (iteration-self.checkpoint)
            check_end = iteration
            check_num = self.checkpoint
            checkpoint_loss = sum(self.train_losses_periter[check_start:check_end])/check_num
            print(f"Iteration {iteration+1}, Loss: {checkpoint_loss:.4f}")
            train_results_row = [iteration+1, checkpoint_loss]
            with open(self.train_file_path, 'a', newline='') as csv_train:
                train_writer = csv.writer(csv_train)
                train_writer.writerow(train_results_row)
            for task in range(self.num_tasks):
                task_i_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                task_i_loss = ((task_i_sum.item())/check_num)
                print(f"Iteration {iteration+1} Task {task} Train loss: {task_i_loss:.4f}")
            print(150*"-")
            #___________________ sgd update dwa parameters ___________________#
            if self.loss_method == "dynamic_weight_average" or self.loss_method == "rruw_dwa":
                for task in range(self.num_tasks):
                    task_loss_sum = sum(self.sgd_losses_per_tasks_per_sgd_sample[task][check_start:check_end])
                    task_loss = ((task_loss_sum.item())/check_num)
                    self.avg_cost[self.dwa_step, task] = task_loss

        return None
        

    def evaluation(self, iteration):
        #TODO: DATE 1001 : Decide wether to update dwa step here or in each checkpoint?
        self.dwa_step += 1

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
        val_entropy = model_entropy(self.model)
        probslist = [p.cpu().tolist() for p in get_routing_probs(self.model)]

        self.val_losses.append(val_loss)
        self.val_metrics.append(val_metric)
        self.val_entropies.append(val_entropy)
        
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
        
        return None

################################################################################################################################################################
###                                             Multitask Model Train Validation Loop with Full Sharing                                              ### end ###
################################################################################################################################################################

"""