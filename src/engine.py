"""Shared training / evaluation engine for Phase 4 (tuning and transfer learning).

* make_loader():   DataLoader with persistent worker processes (data augmentation runs on
                   the CPU in parallel with the GPU step) and one RNG seed per worker
* fit():           mixed-precision training loop with early stopping that can be RESUMED
                   (used by successive halving in src/tune.py)
* shifted_eval():  worst-case scores when the validation drones fly at -8 ... +8 m/s
"""
from __future__ import annotations

import time

import numpy as np
import torch
from torch.utils.data import DataLoader, get_worker_info

from src import dataset_loader as dl
from src.config import CLASSES
from src.train import VEL_PER_ROW, evaluate

SHIFTS_MS = (-8, -4, 4, 8)          # radial speeds added to validation drones in the diagnostic
MOVING = ["bird", "drone"]          # Doppler-shift augmentation only for targets that can move


def _seed_worker(worker_id: int) -> None:
    info = get_worker_info()
    ds = info.dataset
    ds.rng = np.random.default_rng(info.seed % 2 ** 32)   # different augmentation stream per worker


def make_loader(ds, batch_size: int, shuffle: bool, workers: int = 2, seed: int = 0) -> DataLoader:
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle, pin_memory=True,
                      num_workers=workers, persistent_workers=workers > 0, worker_init_fn=_seed_worker,
                      generator=g)


def per_class_f1(cm) -> dict:
    cm = np.asarray(cm, float)
    tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1)
    rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return {c: float(f1[i]) for i, c in enumerate(CLASSES)}


def shifted_eval(model, data: dict, norm, device, shifts=SHIFTS_MS) -> dict:
    """Shift ONLY the validation drones by each radial speed; report drone F1 and macro-F1.

    Worst case over the shifts = how the model does on a drone that does not hover.
    """
    out = {}
    for v in shifts:
        ds = dl.RadarSpectrogramDataset(data, "val", normalize=norm, eval_shift_rows=int(round(v / VEL_PER_ROW)),
                                        eval_shift_classes=["drone"])
        ev = evaluate(model, make_loader(ds, 64, False, workers=0), device)
        out[str(v)] = {"macro_f1": ev["macro_f1"], "drone_f1": per_class_f1(ev["cm"])["drone"],
                       "drone_recall": ev["recall"]["drone"]}
    return {"per_shift": out,
            "worst_drone_f1": min(r["drone_f1"] for r in out.values()),
            "worst_macro_f1": min(r["macro_f1"] for r in out.values())}


class Run:
    """Everything needed to train a model and to resume it later."""

    def __init__(self, model, optimizer, criterion, device, scheduler=None, train_mode_fn=None):
        self.model, self.opt, self.crit, self.device = model, optimizer, criterion, device
        self.sched = scheduler
        self.scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
        self.train_mode_fn = train_mode_fn or (lambda m: m.train())
        self.history, self.epoch, self.bad, self.train_time = [], 0, 0, 0.0
        self.best = {"macro_f1": -1.0, "epoch": 0, "state": None}

    def fit(self, train_loader, val_loader, max_epoch: int, patience: int, log: str = "") -> "Run":
        """Train until epoch `max_epoch` (absolute) or early stopping on validation macro-F1."""
        dev = self.device
        while self.epoch < max_epoch and self.bad < patience:
            self.epoch += 1
            self.train_mode_fn(self.model)
            t0 = time.time()
            loss_sum, correct, n = 0.0, 0, 0
            for x, y in train_loader:
                x = x.to(dev, non_blocking=True)
                y = y.to(dev, non_blocking=True)
                self.opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    logits = self.model(x)
                    loss = self.crit(logits, y)
                self.scaler.scale(loss).backward()
                self.scaler.step(self.opt)
                self.scaler.update()
                loss_sum += loss.item() * len(y)
                correct += (logits.argmax(1) == y).sum().item()
                n += len(y)
            v = evaluate(self.model, val_loader, dev, self.crit)
            if self.sched is not None:
                self.sched.step(v["macro_f1"])
            dt = time.time() - t0
            self.train_time += dt
            row = dict(epoch=self.epoch, train_loss=loss_sum / n, train_acc=correct / n, val_loss=v["loss"],
                       val_acc=v["acc"], val_macro_f1=v["macro_f1"], lr=self.opt.param_groups[0]["lr"], epoch_s=dt)
            self.history.append(row)
            improved = v["macro_f1"] > self.best["macro_f1"] + 1e-4
            if improved:
                self.bad = 0
                self.best = {**{k: v[k] for k in ("macro_f1", "acc", "loss", "recall", "cm")}, "epoch": self.epoch,
                             "state": {k: t.detach().cpu().clone() for k, t in self.model.state_dict().items()}}
            else:
                self.bad += 1
            print(f"  {log} ep {self.epoch:2d}  train {row['train_loss']:.3f}/{row['train_acc']:.3f}  "
                  f"val {row['val_loss']:.3f}/{row['val_acc']:.3f}  F1 {row['val_macro_f1']:.3f}"
                  f"{' *' if improved else ''}  {dt:.0f}s", flush=True)
        return self

    def load_best(self) -> None:
        self.model.load_state_dict(self.best["state"])
