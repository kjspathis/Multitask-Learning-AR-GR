import torch.nn as nn

from dataloaders.multitask.task_routing import IgnoreTaskRouting, StaticTaskRouting, LearnedTaskRouting
from models.baseline.basic_resnet import Convolution3D, BasicBlock, Bottleneck

       
def check_a_tuple_of_dicts(a_tuple):
    print(type(a_tuple))
    print(len(a_tuple))
    print(["-"]*30)
    print(type(a_tuple[0]),type(a_tuple[1]))

class Flatten(nn.Module):
    """ Class      : Convert a tensor to a 2D tensor according to its first dimension
                     (Inherits from class torch.nn.Model)

        Arguments  : -
    
        Attributes : forward
    """
    def forward(self, x):
        """ Function   : Convert a tensor to a 2D tensor according to its first dimension

            Parameters : x (tensor)
    
            Return     : (tensor)
        """
        return x.view(x.size(0), -1)
        #return x.view(-1)

class ResNetBaseLWS(nn.Module):
    """ Class      : Create the ResNet model
                     
        Arguments  : block              (object of class BasicBlock or Bottleneck)
                     conv_makers        (list of objects of class Conv3DSimple, Conv3DNoTemporal or Conv2Plus1D)
                     layers             (list of ints)
                     stem               (object of class)
                     num_classes        (int)
                     zero_init_residual (bool - If False )
    
        Attributes : make_layer
                     forward    
    """
    def __init__(
            self, 
            task_outputs, 
            num_modules, 
            block, 
            conv_makers, 
            layers, 
            zero_init_residual=False):
        super(ResNetBaseLWS, self).__init__()
        self.in_planes = 64
        # maybe a mapping will be needed (etc {0,11,12,23,...,44}->{0,1,2,3...,N})
        self.num_tasks = len(task_outputs)
        self.num_modules = num_modules

        self.stem = IgnoreTaskRouting(
            nn.Sequential(
                nn.Conv3d(in_channels=3, out_channels=64, kernel_size=(3, 7, 7), stride=(1, 2, 2), padding=(1, 3, 3), bias=False),
                nn.BatchNorm3d(64),
                nn.ReLU(inplace=True)
            )
        )
               
        self.layer1 = self.make_layer(block, conv_makers[0], 64, layers[0], stride=1)
        self.layer2 = self.make_layer(block, conv_makers[1], 128, layers[1], stride=2)
        self.layer3 = self.make_layer(block, conv_makers[2], 256, layers[2], stride=2)
        self.layer4 = self.make_layer(block, conv_makers[3], 512, layers[3], stride=2)
        
        self.avgpool = IgnoreTaskRouting(
            nn.Sequential(
                nn.AdaptiveAvgPool3d((1, 1, 1)),
                Flatten()
            )
        )
        
        #self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(512 * block.expansion, task_classes) for task_classes in task_outputs])
        self.fc = StaticTaskRouting(self.num_tasks, [nn.Linear(512 * block.expansion, task_classes) for _, task_classes in task_outputs.items()])

        # init weights
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm3d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)  

    def make_layer(self, block, conv_builder, out_planes, blocks, stride=1):
        """ Function   : 

            Parameters : block        (int)
                         conv_builder (class - Choose )
                         out_planes   ()
                         blocks       (int)
                         stride       ()
    
            Return     : (object of class torch.nn.Sequential)
        """
        downsample = None

        if stride != 1 or self.in_planes != out_planes * block.expansion:
            ds_stride = conv_builder.get_downsample_stride(stride)
            downsample = nn.Sequential(
                nn.Conv3d(self.in_planes, out_planes * block.expansion, kernel_size=1, stride=ds_stride, bias=False),
                nn.BatchNorm3d(out_planes * block.expansion),
                nn.MaxPool3d(kernel_size=1, stride=ds_stride, padding=0)
            )
        layers = []
        
        # 1st block in_planes, out_planes, conv_builder, stride, downsample=None
        #block_1 = block(in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder, stride=stride, downsample=downsample)
        #block_1 = self.make_block(block=block, in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder, stride=stride, downsample=downsample)
        block_1 = self.make_wrapped_block(block=block, in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder, stride=stride, downsample=downsample)
        layers.append(block_1)

        self.in_planes = out_planes * block.expansion
        for i in range(1, blocks):
            #block_i = block(in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder)
            #block_i = self.make_block(block=block, in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder)
            block_i = self.make_wrapped_block(block=block, in_planes=self.in_planes, out_planes=out_planes, conv_builder=conv_builder)
            layers.append(block_i)

        return nn.Sequential(*layers)
    
    def make_block(self, block, in_planes, out_planes, conv_builder, stride=1, downsample=None):
        """ Function   : 

            Parameters : block        (object of class BasicBlock or BottleneckBlock)
                         in_planes    (int - number of channels in the input image)
                         out_planes   (int - number of channels)
                         conv_builder (class - Choose the convolution)
                         stride       (list of 2 tuples (D,H,W) - stride of the convolution for layers 1 and 2)
                         downsample   ()

            Return     : out (tensor)
        """
        return block(in_planes=in_planes, out_planes=out_planes, conv_builder=conv_builder, stride=stride, downsample=downsample)

    def make_wrapped_block(self, block, in_planes, out_planes, conv_builder, stride=1, downsample=None):
        """ Function   : 

            Parameters : block        (object of class BasicBlock or BottleneckBlock)
                         in_planes    (int - number of channels in the input image)
                         out_planes   (int - number of channels)
                         conv_builder (class - Choose the convolution)
                         stride       (list of 2 tuples (D,H,W) - stride of the convolution for layers 1 and 2)
                         downsample   ()

            Return     : out (tensor)
        """
        raise NotImplementedError

    def forward(self, x):
        """ Function   : 

            Parameters : x (tuple - {batch, task}={tensor,int})
    
            Return     : out (tensor)
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        
        x = self.fc(x)
        x = (x[0].squeeze(1), x[1])
        
        return x

class LearnedSharingResNet(ResNetBaseLWS):
    """ Class      : Create the Learned Sharing ResNet model 
                     (Inherits from class ResNet18 - overrides the attribute make_wrapped_block)
    """
    #def make_wrapped_block(self, channels, stride):
    def make_wrapped_block(self, block, in_planes, out_planes, conv_builder, stride=1, downsample=None):
        """ Function   : 

            Parameters : channels ()
                         stride (int)
        
            Return     : out (object of class LearnedTaskRouting)
        """
        num_tasks = self.num_tasks
        #module_list = [self.make_block(channels, stride) for _ in range(self.num_modules)]
        module_list = [self.make_block(block, in_planes, out_planes, conv_builder, stride, downsample) for _ in range(self.num_modules)]
        return LearnedTaskRouting(num_tasks=num_tasks, module_list=module_list)

class FullSharingResNet(ResNetBaseLWS):
    #def make_wrapped_block(self, channels, stride):
    def make_wrapped_block(self, block, in_planes, out_planes, conv_builder, stride=1, downsample=None):
        #return IgnoreTaskRouting(wrapped=self.make_block(channels, stride))
        return IgnoreTaskRouting(wrapped=self.make_block(block, in_planes, out_planes, conv_builder, stride, downsample))

