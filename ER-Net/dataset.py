import os
import random
import torch
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms.functional as TF


class SIRSTDataset(Dataset):
    def __init__(self, root_dir, dataset_name='IRSTD-1K', mode='train', base_size=256):
        self.mode = mode
        self.root_dir = root_dir
        self.dataset_name = dataset_name
        self.base_size = base_size
        self.img_dir = os.path.join(root_dir, 'images')
        self.mask_dir = os.path.join(root_dir, 'masks')
        self.idx_dir = os.path.join(root_dir, 'img_idx')

        txt_name = f'train_{dataset_name}.txt' if mode == 'train' else f'test_{dataset_name}.txt'
        txt_path = os.path.join(self.idx_dir, txt_name)

        if not os.path.exists(txt_path):
            raise FileNotFoundError(f"找不到索引文件: {txt_path}")

        with open(txt_path, 'r') as f:
            self.img_ids = [line.strip() for line in f.readlines() if line.strip()]

    def __len__(self):
        return len(self.img_ids)

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_path = None
        for ext in ['.png', '.bmp', '.jpg', '.jpeg', '.PNG']:
            fname = img_id if any(
                img_id.lower().endswith(e) for e in ['.png', '.bmp', '.jpg', '.jpeg']) else img_id + ext
            temp_path = os.path.join(self.img_dir, fname)
            if os.path.exists(temp_path):
                img_path = temp_path
                break

        if img_path is None: raise FileNotFoundError(f"找不到图像: {img_id}")


        pure_name = os.path.splitext(os.path.basename(img_path))[0]


        mask_path = None
        for name in [pure_name + '.png', pure_name + '_mask.png', pure_name + '.bmp']:
            temp_path = os.path.join(self.mask_dir, name)
            if os.path.exists(temp_path):
                mask_path = temp_path
                break

        if mask_path is None: raise FileNotFoundError(f"找不到掩码: {pure_name}")

        image = Image.open(img_path).convert('L')
        mask = Image.open(mask_path).convert('L')
        image, mask = self._transform(image, mask)


        return image, mask, pure_name

    def _transform(self, image, mask):
        image = TF.resize(image, size=(self.base_size, self.base_size))
        mask = TF.resize(mask, size=(self.base_size, self.base_size), interpolation=Image.NEAREST)
        image = TF.to_tensor(image)
        mask = TF.to_tensor(mask)
        image = TF.normalize(image, mean=[0.15], std=[0.15])
        mask = (mask > 0.5).float()
        return image, mask