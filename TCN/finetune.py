from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset 
import torch.nn.functional as F
import torch
from sklearn.metrics import r2_score
import copy
import numpy as np
from .data_long import Windows
from .adaptations import SPLIT   # same 70/30 time split as lambda selection


def train_one_epoch(model, loader, optimizer, device):
    model.train()
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = F.mse_loss(model(X), y)
        loss.backward()
        optimizer.step()

def finetune(model, sessions, stats, calibration_rows, lr=1e-4, max_epochs=20, batch_size=256):  # lr 10x lower than training so one minute of data can't wreck the model
    """
    Fine-tune the whole network on the calibration rows; 
    pick epochs on a 70/30 time split, then retrain on all calibration rows.
    """
    dataset = Windows(sessions, stats["x_mean"], stats["x_scale"], 
                      stats["y_mean"], stats["y_scale"], stats["history"])
    # same window construction as predict(), so row i lines up with calibration_rows[i]
    # get list of row numbers of the calibration bins
    calibration_idx = np.where(calibration_rows)[0]
    cut = int(SPLIT * len(calibration_idx))
    # rows are in time order: first 70% fits, last 30% checks (no shuffling across the split)
    fit_idx, check_idx = calibration_idx[:cut], calibration_idx[cut:]
    fit_data = Subset(dataset, fit_idx.tolist())
    fit_loader = DataLoader(fit_data, batch_size, shuffle=True)
    check_data = Subset(dataset, check_idx.tolist())
    check_loader = DataLoader(check_data, batch_size)

    # choose the number of fine-tuning epochs
    tuned = copy.deepcopy(model)
    optimizer = AdamW(tuned.parameters(), lr=lr)
    device = next(model.parameters()).device
    best_epoch = 1
    best_r2 = -float('inf')
    for epoch in range(1, max_epochs+1):
        train_one_epoch(tuned, fit_loader, optimizer, device)
        # score the held-back 30% (standardized units are fine: only comparing epochs)
        tuned.eval()   # dropout off while scoring
        preds, targets = [], []
        with torch.no_grad():
            for X, y in check_loader:
                preds.append(tuned(X.to(device)).cpu().numpy())
                targets.append(y.numpy())
        r2 = r2_score(np.concatenate(targets), 
                      np.concatenate(preds), 
                      multioutput="variance_weighted")
        if r2 > best_r2:
            best_r2 = r2
            best_epoch = epoch

    # train best_epoch number of passes on all calibration rows
    final_model = copy.deepcopy(model)
    final_data = Subset(dataset, calibration_idx.tolist())
    final_loader = DataLoader(final_data, batch_size, shuffle=True)
    optimizer = AdamW(final_model.parameters(), lr=lr)
    for _ in range(best_epoch):
        train_one_epoch(final_model, final_loader, optimizer, device)
    final_model.eval()
    return final_model, best_epoch
