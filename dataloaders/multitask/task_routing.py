import torch
import torch.nn as nn
from torch.distributions import Categorical


def natural_gradient(probs, sample):
    """ Function   : Calculate the natural gradient
                     of what ???

        Parameters : probs (tensor - probability )
                     sample (int)
    
        Return     : grad (tensor)
    """
    # probs : torch.Size([])
    # sample : torch.Size([])
    case_eq = torch.zeros_like(probs)
    case_eq[range(case_eq.size(0)), sample] = 1
    grad = case_eq - probs
    return grad


def learned_task_routing_apply(model, fn):
    """ Function   : Applies a function to every LearnedTaskRouting module 
                     in the given model and returns the results

        Parameters : model ()
                     fn ()
    
        Return     : results (list of )
    """
    results = []
    for m in model.modules():
        if isinstance(m, LearnedTaskRouting):
            out = fn(m)
            results.append(out)
    return results


def task_routing_apply(model, fn):
    """ Function   : Applies a function to every TaskRouting module 
                     in the given model and returns the results

        Parameters : model ()
                     fn ()
    
        Return     : results ()
    """
    results = []
    for m in model.modules():
        if isinstance(m, TaskRouting):
            out = fn(m)
            results.append(out)
    return results


def get_routing_probs(model):
    """ Function   : Create the Learned Weight Sharing Model

        Parameters : model ()
    
        Return     : results ()
    """
    return learned_task_routing_apply(model, lambda m: m.routing_probs)

class TaskRouting(nn.Module):
    """ Class      : Class TaskRouting with the attribute normalize_weight_gradients
                     so that the following classes can inherit from this class and 
                     override this attribute
    """
    def normalize_weight_gradients(self, num_tasks, num_samples):
        raise NotImplementedError

class StaticTaskRouting(TaskRouting):
    """ Class      : This class 
                     (Inherits from Class TaskRouting)

        Arguments  : num_tasks (int - number of tasks)
                     module_list (list - a list of residual blocks)
    
        Attributes : forward
                     normalize_weight_gradients
    """
    def __init__(self, num_tasks, module_list):
        super().__init__()
        assert num_tasks == len(module_list)
        self.num_tasks = num_tasks
        self.module_list = nn.ModuleList(module_list)

    def forward(self, input):
        """ Function   : Choose the residual block corresponding to the task of the input

            Parameters : input (tensor - dict)
    
            Return     : module(x)
                         task 
        """
        x, task = input
        module = self.module_list[task]
        return module(x), task

    def normalize_weight_gradients(self, num_tasks, num_samples):
        """ Function   : Normalize weight gradients according to the number of samples

            Parameters : num_tasks (int)
                         num_samples (int)
    
            Return     : -
        """
        for p in self.parameters():
            if p.grad is not None:
                p.grad /= num_samples

class LearnedTaskRouting(TaskRouting):
    """ Class      : This class 
                     (Inherits from Class TaskRouting)

        Arguments  : num_tasks (int - number of tasks)
                     module_list (list - a list of residual blocks)
    
        Attributes : sample_routing
                     set_routing_from_history
                     maximum_likelihood_routing
                     clear_routing_history
                     update_routing_probs
                     normalize_weight_gradients
                     forward
    """
    def __init__(self, num_tasks, module_list):
        super().__init__()
        self.num_tasks = num_tasks
        self.num_modules = len(module_list)
        self.module_list = nn.ModuleList(module_list)
        
        """___________!!!___________ !!! ___________!!!____________"""
        """___________!!!___________ !!! ___________!!!____________"""
        """___________!!!___________ !!! ___________!!!____________"""
        
        # initialize routing probabilities uniformly according to the number of tasks and modules of the network         
        routing_probs = torch.ones(num_tasks, self.num_modules) / self.num_modules # routing_probs.shape = [num_tasks, num_modules]       
        routing_sample = Categorical(probs=routing_probs).sample() # routing_sample shape is [num_tasks]

        # the parameters in your model that dont wont to be trained by the optimizer
        # are registered as buffers (they may be saved and restored in the state_dict)
        self.register_buffer('routing_probs', routing_probs)
        self.register_buffer('routing_sample', routing_sample)
        self.routing_history = []

    def sample_routing(self, record=False):
        """ Function   : Get another sample for the routing probabilities
                        If record=True update the routing_history

            Parameters : record (Boolean)
    
            Return     : -
        """
        self.routing_sample = Categorical(probs=self.routing_probs).sample()
        if record:
            self.routing_history.append(self.routing_sample.clone())

    def set_routing_from_history(self, index):
        """ Function   : Get the routing_sample according to the routing_history

            Parameters : index ()
    
            Return     : -
        """
        self.routing_sample = self.routing_history[index]

    def maximum_likelihood_routing(self):
        """ Function   : Calculate the maximum likelihood routing for each "line"
                         according to the last dimension of tensor

            Parameters : -
    
            Return     : -
        """
        self.routing_sample = self.routing_probs.argmax(dim=-1)

    def clear_routing_history(self):
        """ Function   : Clear the routing history (list.clear())

            Parameters : -
    
            Return     : -
        """
        self.routing_history.clear()

    def update_routing_probs(self, utilities, stepsize, p_min):
        """ Function   : 

            Parameters : utilities ()
                         stepsize ()
                         p_min ()
    
            Return     : -
        """
        """___________!!!___________ !!! ___________!!!____________"""
        """___________!!!___________ !!! ___________!!!____________"""
        """___________!!!___________ !!! ___________!!!____________"""
        # Utility-weighted mean of gradients
        # stacked_grads.Size([len(self.routing_history), ???, ???])
        stacked_grads = torch.stack([natural_gradient(self.routing_probs, sample) for sample in self.routing_history])
        grad = (stacked_grads * utilities.view(-1, 1, 1)).mean(0)

        # Update step on probabilities
        self.routing_probs = self.routing_probs + stepsize * grad
        assert self.routing_probs.sum(-1).allclose(torch.tensor(1.0, device=self.routing_probs.device))

        # Clamp probabilities to prevent degenerate distribution
        self.routing_probs.clamp_(min=p_min)
        self.routing_probs /= self.routing_probs.sum(-1, keepdim=True)

    def normalize_weight_gradients(self, num_tasks, num_samples):
        """ Function   : 

            Parameters : num_tasks ()
                         num_samples ()
    
            Return     : -
        """
        module_factors = self.routing_probs.sum(0)
        for mod, factor in zip(self.module_list, module_factors):
            for p in mod.parameters():
                if p.grad is not None:
                    p.grad /= factor * num_samples

    def forward(self, input):
        """ Function   : 

            Parameters : input ()
    
            Return     : module(x)
                         task
        """
        x, task = input
        route = self.routing_sample[task]
        module = self.module_list[route]
        return module(x), task

class IgnoreTaskRouting(TaskRouting):
    """ Class      : This class 
                     (Inherits from Class TaskRouting)

        Arguments  : wrapped (object of class "Residual" Block)
    
        Attributes : forward
                     normalize_weight_gradients
    """
    def __init__(self, wrapped):
        super().__init__()
        self.wrapped = wrapped

    def forward(self, input):
        """ Function   : Choose the residual block corresponding to the task of the input

            Parameters : input ()
    
            Return     : self.wrapped(x)
                         task 
        """
        x, task = input
        return self.wrapped(x), task

    def normalize_weight_gradients(self, num_tasks, num_samples):
        """ Function   : Normalize weight gradients according to the 
                         number of tasks and number of samples

            Parameters : num_tasks (int)
                         num_samples (int)
    
            Return     : -
        """
        # torch.nn.parameter.Parameter
        for p in self.parameters():
            if p.grad is not None:
                p.grad /= num_tasks * num_samples
