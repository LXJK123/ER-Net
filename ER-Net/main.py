import os
import torch
import numpy as np
import datetime
from torch.utils.data import DataLoader
from torch import optim
from tqdm import tqdm
from model import ER_Net
from dataset import SIRSTDataset
from loss import Criterion
from metric import mIoU, PD_FA



def log_message(log_path, message, print_console=True):
    if print_console:
        print(message)
    with open(log_path, "a") as f:
        f.write(f"[{datetime.datetime.now().strftime('%H:%M:%S')}] {message}\n")


def tta_predict(model, img):

    p1 = model(img)
    ph = torch.flip(model(torch.flip(img, [3])), [3])
    pv = torch.flip(model(torch.flip(img, [2])), [2])
    return (p1 + ph + pv) / 3.0


def train_model():
    cfg = {
        'root_dir': './data',
        'dataset_name': 'IRSTD-1K',
        'epochs': 1000,
        'batch_size': 4,
        'lr': 1e-3,
        'base_c': 64,
        'img_size': 256,
        'warm_epoch': 5,
        'save_dir': './checkpoints',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    os.makedirs(cfg['save_dir'], exist_ok=True)
    log_file = os.path.join(cfg['save_dir'], f"Train_Log_{datetime.datetime.now().strftime('%m%d_%H%M')}.txt")

    model = ER_Net(n_channels=1, n_classes=1, base_c=cfg['base_c']).to(cfg['device'])
    optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=1e-2)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'], eta_min=1e-6)


    criterion = Criterion(warm_epoch=cfg['warm_epoch']).to(cfg['device'])

    train_loader = DataLoader(SIRSTDataset(cfg['root_dir'], cfg['dataset_name'], 'train'),
                              batch_size=cfg['batch_size'], shuffle=True, num_workers=4, pin_memory=True)
    val_loader = DataLoader(SIRSTDataset(cfg['root_dir'], cfg['dataset_name'], 'test'),
                            batch_size=1, shuffle=False)

    log_message(log_file, f"[*] 启动训练 | 评估指标来自 metric.py | Batch Size: {cfg['batch_size']}")

    best_iou = 0.0
    for epoch in range(cfg['epochs']):
        model.train()
        train_loss = 0
        pbar = tqdm(train_loader, desc=f"Ep {epoch + 1}/{cfg['epochs']}")

        for i, (imgs, masks, names) in enumerate(pbar):
            imgs, masks = imgs.to(cfg['device']), masks.to(cfg['device'])

            optimizer.zero_grad()
            preds = model(imgs)


            loss = criterion(preds, masks, epoch + 1)

            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}")

        # === 验证环节 ===
        model.eval()
        val_miou_metric = mIoU(nclass=1)
        val_pdfa_metric = PD_FA(nclass=1, bins=10, size=cfg['img_size'])

        with torch.no_grad():
            for imgs, masks, names in val_loader:
                imgs, masks = imgs.to(cfg['device']), masks.to(cfg['device'])
                preds = tta_predict(model, imgs)

                val_miou_metric.update(preds, masks)

                preds_255 = torch.sigmoid(preds) * 255
                val_pdfa_metric.update(preds_255, masks)

        scheduler.step()
        _, miou = val_miou_metric.get()
        all_fa, all_pd = val_pdfa_metric.get(img_num=len(val_loader))
        pd = all_pd[5]
        fa = all_fa[5]

        log_message(log_file, f"Ep {epoch + 1} | mIoU: {miou * 100:.2f}% | Pd: {pd * 100:.2f}% | Fa: {fa * 1e6:.2f}")

        if miou > best_iou:
            best_iou = miou
            torch.save(model.state_dict(), os.path.join(cfg['save_dir'], 'best_gtnet.pth'))
            log_message(log_file, f"  [Best Updated] -> {best_iou * 100:.4f}%")


if __name__ == '__main__':
    train_model()