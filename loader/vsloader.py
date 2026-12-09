import random
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.spatial.transform import Rotation
from torch.utils import data
from torchvision import transforms


RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)


def camera_pose_matrices(
    poses, pose_format, euler_order=None, degrees=False,
    translation_scale=1.0, world_to_pose=False, hand_eye=None
):
    poses = np.asarray(poses, dtype=np.float64)
    angles = poses[:, 3:6]
    if pose_format == "rotvec":
        vectors = np.deg2rad(angles) if degrees else angles
        rotations = Rotation.from_rotvec(vectors).as_matrix()
    elif pose_format == "euler" and euler_order:
        rotations = Rotation.from_euler(euler_order, angles, degrees=degrees).as_matrix()
    else:
        raise ValueError("Specify rotvec or euler with the dataset's Euler order")

    matrices = np.repeat(np.eye(4)[None], len(poses), axis=0)
    matrices[:, :3, :3] = rotations
    matrices[:, :3, 3] = poses[:, :3] * translation_scale

    if world_to_pose:
        matrices = np.linalg.inv(matrices)
    if hand_eye is not None:
        hand_eye = np.asarray(hand_eye, dtype=np.float64)
        if hand_eye.shape != (4, 4):
            raise ValueError("The end-effector-to-camera pose matrix must be 4 x 4")
        matrices = matrices @ hand_eye

    return matrices


def relative_pose_label(current_pose, reference_pose):
    relative_pose = np.linalg.solve(current_pose, reference_pose)
    rotation_vector = Rotation.from_matrix(relative_pose[:3, :3]).as_rotvec()
    return np.r_[relative_pose[:3, 3], rotation_vector].astype(np.float32)


class _VSPairDataset(data.Dataset):
    def __init__(
        self, data_root, pose_format, pairs_csv=None, *, euler_order=None, degrees=False,
        translation_scale=1.0, world_to_pose=False, hand_eye=None
    ):
        self.root = Path(data_root)
        labels = pd.read_csv(self.root / "label.csv")
        if labels.empty or labels.shape[1] < 7:
            raise ValueError("label.csv must contain image names and six pose components")

        self.names = labels.iloc[:, 0].astype(str).tolist()
        self.poses = labels.iloc[:, 1:7].to_numpy(dtype=np.float64)
        self.camera_poses = camera_pose_matrices(
            self.poses, pose_format, euler_order, degrees, translation_scale,
            world_to_pose, hand_eye
        )
        self.pairs = None
        if pairs_csv is not None:
            pairs = pd.read_csv(self.root / pairs_csv, dtype=str)
            if pairs.empty or not {"current", "reference"}.issubset(pairs.columns):
                raise ValueError("The pair CSV must contain current and reference columns")
            indices = {name: i for i, name in enumerate(self.names)}
            if len(indices) != len(self.names):
                raise ValueError("label.csv must contain unique image names for explicit pairs")
            self.pairs = [
                (indices[current], indices[reference])
                for current, reference in pairs[["current", "reference"]].itertuples(
                    index=False, name=None
                )
            ]

    def __len__(self):
        return len(self.pairs) if self.pairs is not None else len(self.names)

    def _pair_indices(self, item):
        if self.pairs is not None:
            return self.pairs[item]
        return item, random.randrange(len(self.names))

    def _load_image(self, index):
        with Image.open(self.root / "Image" / self.names[index]) as image:
            return image.convert("RGB")

    def _metadata(self, first, second):
        return {
            "label": relative_pose_label(self.camera_poses[first], self.camera_poses[second]),
            "name1": self.names[first],
            "name2": self.names[second],
            "pose1": self.poses[first].astype(np.float32),
            "pose2": self.poses[second].astype(np.float32),
        }


class LoadVSTrainDataset(_VSPairDataset):
    def __init__(self, data_root, pose_format, pairs_csv="train_pairs.csv", **pose_options):
        if pairs_csv is None:
            raise ValueError("Provide the training pair CSV")
        super().__init__(data_root, pose_format, pairs_csv, **pose_options)
        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.RandomErasing(p=1, scale=(0.02, 0.03), value=(255, 0, 0)),
            transforms.ColorJitter(brightness=0.3, contrast=0.1, saturation=0.1, hue=0.1),
            transforms.Normalize(mean=RGB_MEAN, std=RGB_STD),
        ])

    def __getitem__(self, item):
        first, second = self._pair_indices(item)
        sample = self._metadata(first, second)
        sample["image1"] = self.transform(self._load_image(first))
        sample["image2"] = self.transform(self._load_image(second))
        return sample


class LoadVSTestDataset(_VSPairDataset):
    def __init__(self, data_root, pose_format, pairs_csv=None, **pose_options):
        super().__init__(data_root, pose_format, pairs_csv, **pose_options)
        self.to_tensor = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
        ])
        self.normalize = transforms.Normalize(mean=RGB_MEAN, std=RGB_STD)

    def __getitem__(self, item):
        first, second = self._pair_indices(item)
        image1 = self.to_tensor(self._load_image(first))
        image2 = self.to_tensor(self._load_image(second))
        sample = self._metadata(first, second)
        sample.update({
            "image1": self.normalize(image1),
            "image2": self.normalize(image2),
            "image1_raw": image1,
            "image2_raw": image2,
        })
        return sample