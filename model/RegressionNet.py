from torchvision import models
from torch import nn
import torch
from torchsummary import summary


class Regression(nn.Module):

    def __init__(self, pretrained=True):
        super(Regression, self).__init__()
        resnet1 = models.resnet18()
        resnet2 = models.resnet18()
        if pretrained:
            resnet1.load_state_dict(torch.load("./pretrained/resnet18-f37072fd.pth"))
            resnet2.load_state_dict(torch.load("./pretrained/resnet18-f37072fd.pth"))

        self.resnet1 = resnet1
        self.resnet2 = resnet2

        self.out = nn.Sequential(
            nn.Linear(2000, 1000),
            nn.ReLU(),
            nn.Linear(1000, 500),
            nn.ReLU(),
            nn.Linear(500, 200),
            nn.ReLU(),
            nn.Linear(200, 6),
        )

    def forward(self, x1, x2):
        x1 = self.resnet1(x1)
        x2 = self.resnet2(x2)
        y = torch.concat((x2, x1), dim=1)
        y = self.out(y)
        return y




