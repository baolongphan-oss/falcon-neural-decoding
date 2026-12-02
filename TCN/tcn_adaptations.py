from torch.optim import AdamW
from torch.utils.data import DataLoader, Subset , ConcatDataset
import torch.nn.functional as F
import torch, copy
from sklearn.metrics import r2_score
import numpy as np
from .data_long import Windows, SPECS
from .model import TCN
from .adaptations import SPLIT   # same 70/30 time split as lambda selection

NEW_DAY_SHARE = 0.25


def train_one_epoch(model, loader, optimizer, device, clip=None):
    model.train()
    for X, y in loader:
        X, y = X.to(device), y.to(device)
        optimizer.zero_grad()
        loss = F.mse_loss(model(X), y)
        loss.backward()
        # gradient clipping: cap the size of each update so one unusual batch can't throw training off
        # (base-model training clips at 1.0, so weighted recalibration follows to gain a fair comparison)
        if clip is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()

def finetune(model, sessions, stats, calibration_rows, lr=1e-4, max_epochs=10, batch_size=256):  # lr 10x lower than training so one minute of data can't wreck the model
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


def weighted_calibration(train_sessions, test_sessions, stats, calibration_rows,
                         epochs, seed, settings, new_day_share=NEW_DAY_SHARE):
    """Weighted recalibration: retrain a fresh TCN on the training days plus the calibration
    minute, repeating the minute omega times so it makes up roughly about 'new_day_share' of the examples.
    Same settings, seed, and epoch count as the base model; training-day input stats.
    Returns the trained model and omega."""
    # both datasets use the training days' input stats
    train_dataset = Windows(train_sessions, stats["x_mean"], stats["x_scale"], 
                            stats["y_mean"], stats["y_scale"], stats["history"])
    test_dataset = Windows(test_sessions, stats["x_mean"], stats["x_scale"], 
                                stats["y_mean"], stats["y_scale"], stats["history"])
    # keep only the test day's calibration rows (first minute's action bins)
    calibration_dataset = Subset(test_dataset, np.where(calibration_rows)[0].tolist())
    # omega = how many copies of the calibration minute to add, so it makes up about 'new_day_share'
    # of all training examples (25% by default); a fixed rule, not tuned
    omega = max(1, round((new_day_share * len(train_dataset)) / ((1-new_day_share) * len(calibration_dataset))))
    # training data = all training-day windows + omega copies of the calibration minute
    combined_ds = ConcatDataset([train_dataset] + [calibration_dataset]*omega)

    # same seed as the base model, so both start from the same random weights
    torch.manual_seed(seed)
    channels, outputs, _ = SPECS[settings['task']]
    device = settings['device']
    # fresh TCN with the base model's settings (not a copy of the trained model)
    weighted_model = TCN(channels, outputs, hidden=settings['hidden'], dropout=settings['dropout']).to(device)
    optimizer = AdamW(weighted_model.parameters(), lr=settings['lr'], weight_decay=settings['weight_decay'])
    weighted_loader = DataLoader(combined_ds, settings['batch_size'], shuffle=True)
    # train for the same number of epochs as the base model, with the same gradient clipping
    for _ in range(epochs):
        train_one_epoch(weighted_model, weighted_loader, optimizer, device, clip=1.0)
    weighted_model.eval()
    return weighted_model, omega
