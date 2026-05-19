import os
import random
import numpy as np
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torchvision.transforms.functional as TF


class StanfordBackgroundDataset(Dataset):
    def __init__(self, root="data/StanfordBackground", image_size=(256, 256), augment=False):
        self.image_dir = os.path.join(root, "images")
        self.label_dir = os.path.join(root, "labels")
        self.image_size = image_size
        self.augment = augment

        self.image_names = sorted([name for name in os.listdir(self.image_dir) if name.endswith(".jpg")])

    def __len__(self):
        return len(self.image_names)

    def __getitem__(self, idx):
        image_name = self.image_names[idx]
        base_name = image_name.replace(".jpg", "")

        image_path = os.path.join(self.image_dir, image_name)
        mask_path = os.path.join(self.label_dir, base_name + ".regions.txt")

        image = Image.open(image_path).convert("RGB")
        mask = np.loadtxt(mask_path, dtype=np.int64)

        image = TF.resize(image, self.image_size, interpolation=Image.BILINEAR)

        mask = Image.fromarray(mask.astype(np.int32), mode="I")
        mask = TF.resize(mask, self.image_size, interpolation=Image.NEAREST)

        if self.augment and random.random() < 0.5:
            image = TF.hflip(image)
            mask = TF.hflip(mask)

        image = TF.to_tensor(image)
        image = TF.normalize(image,mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])

        mask = torch.from_numpy(np.array(mask)).long()

        return image, mask


def get_dataloaders(root="data/StanfordBackground",image_size=(256, 256),batch_size=8,num_workers=4,val_ratio=0.2,seed=42):
    dataset = StanfordBackgroundDataset(root=root,image_size=image_size,augment=False)

    indices = list(range(len(dataset)))
    random.seed(seed)
    random.shuffle(indices)

    val_size = int(len(indices) * val_ratio)
    val_indices = indices[:val_size]
    train_indices = indices[val_size:]

    train_dataset = StanfordBackgroundDataset(root=root,image_size=image_size,augment=True)
    val_dataset = StanfordBackgroundDataset(root=root,image_size=image_size,augment=False)

    train_dataset = Subset(train_dataset, train_indices)
    val_dataset = Subset(val_dataset, val_indices)

    train_loader = DataLoader(train_dataset,batch_size=batch_size,shuffle=True,num_workers=num_workers,pin_memory=True)
    val_loader = DataLoader(val_dataset,batch_size=batch_size,shuffle=False,num_workers=num_workers,pin_memory=True)

    return train_loader, val_loader