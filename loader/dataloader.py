import pandas as pd
from PIL import Image
from torch.utils import data
import torchvision.transforms as transforms
import numpy as np
import torch


class LoadTrainDataset(data.Dataset):
    def __init__(self, data_root):
        self.root = data_root
        csv = pd.read_csv(self.root+"/label.csv")
        self.path_list = csv.iloc[:, 0].to_numpy()  # image column
        self.label_list = csv.iloc[:, 1:7].to_numpy()  # label column
        self.resize = 224
        self.image_num = len(self.path_list)

    def __getitem__(self, item):
        img = Image.open(self.root + '/Image/' + self.path_list[item])
        pose = self.label_list[item].astype(np.float64)
        pose = torch.tensor(pose, dtype=torch.float32)

        label_transform = transforms.Compose([
            transforms.Resize((self.resize, self.resize)),
            transforms.ToTensor(),
        ])
        label = label_transform(img)

        return {'pose': pose, 'label': label, 'name': self.path_list[item],}

    def __len__(self):

        return self.image_num


class LoadTestDataset(data.Dataset):
    def __init__(self, data_root):

        self.root = data_root
        csv = pd.read_csv(self.root + "/label.csv")
        self.path_list = csv.iloc[:, 0].to_numpy()  # image column
        self.label_list = csv.iloc[:, 1:7].to_numpy()  # label column
        self.resize = 224
        self.image_num = len(self.path_list)

    def __getitem__(self, item):

        img = Image.open(self.root + '/Image/' + self.path_list[item])
        origin_pose = self.label_list[item].astype(np.float64)

        pose = torch.tensor(origin_pose, dtype=torch.float32)

        return {'pose': pose, 'name': self.path_list[item], 'origin_pose': origin_pose}

    def __len__(self):

        return self.image_num

