import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import rasterio
from sklearn.model_selection import train_test_split
from scipy.ndimage import median_filter
from tqdm import tqdm

from model import CLAIRE

# ── CONFIG ─────────────────────────────────────────────────────────────────────
PATCH_SIZE    = (256, 256)
BATCH_SIZE    = 8
NUM_CLASSES   = 8
EPOCHS        = 400
LEARNING_RATE = 1e-4

DATA_ROOT = r'path/to/WHU-OPT-SAR'
RGB_DIR = os.path.join(DATA_ROOT, 'rgb')
SAR_DIR = os.path.join(DATA_ROOT, 'sar')
LABEL_DIR = os.path.join(DATA_ROOT, 'labels')


MODEL_SAVE    = 'claire_model.pth'
device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on {device}")

# ── UTILITIES ──────────────────────────────────────────────────────────────────
def load_tif(path):
    with rasterio.open(path) as src:
        return np.squeeze(src.read()).astype(np.float32)

def compute_ndvi(rgb):
    if rgb.shape[0] == 4:  # Has NIR band
        return (rgb[3] - rgb[0]) / (rgb[3] + rgb[0] + 1e-6)
    else:
        # For datasets without NIR, use VARI
        return (rgb[1] - rgb[0]) / (rgb[1] + rgb[0] - rgb[2] + 1e-6)

def compute_backscatter(sar):
    return np.log10(sar + 1e-6)

def process_sample(rgb_path, sar_path, label_path):
    rgb   = load_tif(rgb_path)
    sar   = load_tif(sar_path)
    label = load_tif(label_path).astype(np.int32)
    label = np.clip(label, 0, NUM_CLASSES - 1)
    lab_t = torch.from_numpy(label).unsqueeze(0).unsqueeze(0).float()
    lab_t = F.interpolate(lab_t, size=PATCH_SIZE, mode='nearest').squeeze().long()

    sar = median_filter(sar, size=3)
    ndvi = compute_ndvi(rgb)
    backscatter = compute_backscatter(sar)
    ndvi = np.nan_to_num(ndvi, 0.0, 1.0, -1.0)
    backscatter = np.nan_to_num(backscatter, 0.0, 1.0, -1.0)

    x_rgb = np.stack([rgb[0], rgb[1], rgb[2], ndvi], axis=0) / 255.0
    x_sar = np.stack([sar, backscatter], axis=0) / 255.0
    x_rgb = np.nan_to_num(x_rgb, 0.0, 1.0, 0.0)
    x_sar = np.nan_to_num(x_sar, 0.0, 1.0, 0.0)

    x_rgb_t = torch.from_numpy(x_rgb).unsqueeze(0)
    x_sar_t = torch.from_numpy(x_sar).unsqueeze(0)
    x_rgb_t = F.interpolate(x_rgb_t, size=PATCH_SIZE, mode='bilinear', align_corners=False).squeeze(0)
    x_sar_t = F.interpolate(x_sar_t, size=PATCH_SIZE, mode='bilinear', align_corners=False).squeeze(0)

    return x_rgb_t, x_sar_t, lab_t

# ── DATASET ────────────────────────────────────────────────────────────────────
class MultiModalDataset(Dataset):
    def __init__(self, rgb_paths, sar_paths, label_paths):
        self.rgb_paths, self.sar_paths, self.label_paths = rgb_paths, sar_paths, label_paths
    def __len__(self):
        return len(self.rgb_paths)
    def __getitem__(self, idx):
        return process_sample(self.rgb_paths[idx], self.sar_paths[idx], self.label_paths[idx])

# ── LOSS & METRICS ─────────────────────────────────────────────────────────────
class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        if alpha is None:
            w = np.array([1/0.22,1/0.10,1/0.14,1/0.11,1/0.08,1/0.10,1/0.07,1/0.18])
            alpha = torch.FloatTensor(w / w.sum())
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
    def forward(self, pred, tgt):
        tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
        ce = F.cross_entropy(pred, tgt, reduction='none')
        pt = torch.exp(-ce)
        a  = self.alpha.to(pred.device).gather(0, tgt.flatten()).view_as(tgt)
        return (a * (1-pt)**self.gamma * ce).mean()

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-6):  # CORRECTED: α=0.3, β=0.7 for recall
        super().__init__(); self.alpha,self.beta,self.smooth=alpha,beta,smooth
    def forward(self, pred, tgt):
        tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
        p = F.softmax(pred,dim=1)
        t = F.one_hot(tgt,NUM_CLASSES).permute(0,3,1,2).float()
        tp = (p*t).sum((2,3)); fn=(t*(1-p)).sum((2,3)); fp=((1-t)*p).sum((2,3))
        tv = (tp+self.smooth)/(tp+self.alpha*fn+self.beta*fp+self.smooth)
        return 1-tv.mean()

class RIFTLoss(nn.Module):
    def __init__(self, alpha=0.3, beta=0.7, gamma=0.75, smooth=1e-6):
        super().__init__()
        self.alpha, self.beta, self.gamma, self.smooth = alpha, beta, gamma, smooth
    def forward(self, pred, tgt):
        tgt = torch.clamp(tgt, 0, NUM_CLASSES-1)
        p = F.softmax(pred, dim=1).clamp(1e-7, 1-1e-7)
        t = F.one_hot(tgt, NUM_CLASSES).permute(0,3,1,2).float()
        # Focal-modulated terms (Eq 26)
        # Apply the power before the one-hot mask: x**gamma has an infinite gradient at x=0
        tp_g = (p**self.gamma * t).sum((2,3))
        fn_g = ((1-p)**self.gamma * t).sum((2,3))
        fp_g = (p**self.gamma * (1-t)).sum((2,3))
        # Focal-Tversky Index (Eq 27)
        fti = (tp_g+self.smooth)/(tp_g+self.alpha*fn_g+self.beta*fp_g+self.smooth)
        return 1-fti.mean()  # RIFT Loss (Eq 28)

def dice_coefficient(pred, tgt, smooth=1e-6):
    tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
    p = F.softmax(pred,1); t = F.one_hot(tgt,NUM_CLASSES).permute(0,3,1,2).float()
    inter = (p*t).sum(); union = p.sum()+t.sum()
    return ((2*inter+smooth)/(union+smooth)).item()

def iou_coefficient(pred, tgt, smooth=1e-6):
    tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
    p = F.softmax(pred,1); t = F.one_hot(tgt,NUM_CLASSES).permute(0,3,1,2).float()
    inter=(p*t).sum(); union=p.sum()+t.sum()-inter
    return ((inter+smooth)/(union+smooth)).item()

# ── PREPARE DATA ────────────────────────────────────────────────────────────────
rgb_files   = sorted([os.path.join(RGB_DIR,f) for f in os.listdir(RGB_DIR)   if f.endswith('.tif')])
sar_files   = sorted([os.path.join(SAR_DIR,f) for f in os.listdir(SAR_DIR)   if f.endswith('.tif')])
label_files = sorted([os.path.join(LABEL_DIR,f) for f in os.listdir(LABEL_DIR) if f.endswith('.tif')])

r_tr, r_tmp, s_tr, s_tmp, l_tr, l_tmp = train_test_split(rgb_files, sar_files, label_files, test_size=0.2, random_state=42)
r_val, r_te, s_val, s_te, l_val, l_te   = train_test_split(r_tmp, s_tmp, l_tmp, test_size=0.5, random_state=42)

train_loader = DataLoader(MultiModalDataset(r_tr, s_tr, l_tr), batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
val_loader   = DataLoader(MultiModalDataset(r_val,s_val,l_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# ── TRAIN & SAVE ────────────────────────────────────────────────────────────────
model     = CLAIRE(num_classes=NUM_CLASSES).to(device)
criterion = RIFTLoss().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=50, factor=0.5)

for epoch in range(1, EPOCHS+1):
    model.train()
    t_loss = t_d = t_i = 0
    for rgb, sar, tgt in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]"):
        rgb,sar,tgt = rgb.to(device), sar.to(device), tgt.to(device)
        optimizer.zero_grad()
        out = model(rgb, sar)
        loss= criterion(out, tgt); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        t_loss += loss.item()
        t_d    += dice_coefficient(out, tgt)
        t_i    += iou_coefficient(out, tgt)
    model.eval()
    v_loss = v_d = v_i = 0
    with torch.no_grad():
        for rgb, sar, tgt in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [ Val ]"):
            rgb,sar,tgt = rgb.to(device), sar.to(device), tgt.to(device)
            out= model(rgb, sar)
            loss= criterion(out, tgt)
            v_loss += loss.item()
            v_d    += dice_coefficient(out, tgt)
            v_i    += iou_coefficient(out, tgt)
    n_tr, n_v = len(train_loader), len(val_loader)
    print(f"Epoch {epoch:3d} | Train L:{t_loss/n_tr:.4f} D:{t_d/n_tr:.4f} I:{t_i/n_tr:.4f} | Val L:{v_loss/n_v:.4f} D:{v_d/n_v:.4f} I:{v_i/n_v:.4f}")
    scheduler.step(v_loss/n_v)

torch.save(model.state_dict(), MODEL_SAVE)
print(f"Model saved to {MODEL_SAVE}")
