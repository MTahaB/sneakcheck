"""Two-phase training loop.

Phase 1 ("head"): backbone frozen, only the heads learn — a fast linear
probe, ideal on CPU, that avoids wrecking the ImageNet weights.
Phase 2 ("finetune"): the whole network learns at a reduced learning rate.

Early stopping on validation AUC, temperature calibration on the best
checkpoint, curves and history saved to ``reports/``.
"""

from __future__ import annotations

import copy
import csv
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from ..data.dataset import SneakerDataset
from ..models.network import SneakerAuthNet, save_checkpoint
from .calibration import fit_temperature
from .metrics import binary_metrics, plot_history


def make_loader(dataset: SneakerDataset, batch_size: int, shuffle: bool,
                num_workers: int, device: torch.device) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle,
                      num_workers=num_workers,
                      pin_memory=(device.type == "cuda"),
                      persistent_workers=num_workers > 0)


class Trainer:
    def __init__(self, model: SneakerAuthNet, cfg, train_ds: SneakerDataset,
                 val_ds: SneakerDataset, device: torch.device,
                 checkpoint_dir: Path, report_dir: Path) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.train_ds = train_ds
        self.val_ds = val_ds
        self.checkpoint_dir = Path(checkpoint_dir)
        self.report_dir = Path(report_dir)
        self.report_dir.mkdir(parents=True, exist_ok=True)

        self.train_loader = make_loader(train_ds, cfg.data.batch_size, True,
                                        cfg.data.num_workers, device)
        self.val_loader = make_loader(val_ds, cfg.data.batch_size, False,
                                      cfg.data.num_workers, device)

        weights = None
        if cfg.train.use_class_weights:
            counts = train_ds.class_counts()
            total = sum(counts.values())
            weights = torch.tensor(
                [total / (2 * max(1, counts["authentic"])),
                 total / (2 * max(1, counts["counterfeit"]))],
                dtype=torch.float32, device=device)
        self.auth_criterion = nn.CrossEntropyLoss(
            weight=weights, label_smoothing=cfg.train.label_smoothing)
        # ignore_index=-1: images without a "model" label don't feed the
        # auxiliary head
        self.model_criterion = nn.CrossEntropyLoss(
            ignore_index=-1, label_smoothing=cfg.train.label_smoothing)

        self.history: list[dict] = []
        self.best_auc = -math.inf
        self.best_state: dict | None = None

    # ------------------------------------------------------------------

    def _loss(self, auth_logits, model_logits, auth_y, model_y) -> torch.Tensor:
        loss = self.auth_criterion(auth_logits, auth_y)
        if model_logits is not None and (model_y >= 0).any():
            loss = loss + (self.cfg.model.model_loss_weight
                           * self.model_criterion(model_logits, model_y))
        return loss

    def _run_epoch(self, train: bool, desc: str):
        loader = self.train_loader if train else self.val_loader
        self.model.train(train)
        total_loss, n_seen, n_correct = 0.0, 0, 0
        all_probs, all_labels, all_logits = [], [], []
        ctx = torch.enable_grad() if train else torch.no_grad()
        with ctx:
            for images, auth_y, model_y in tqdm(loader, desc=desc, leave=False):
                images = images.to(self.device, non_blocking=True)
                auth_y = auth_y.to(self.device)
                model_y = model_y.to(self.device)
                auth_logits, model_logits = self.model(images)
                loss = self._loss(auth_logits, model_logits, auth_y, model_y)
                if train:
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.model.parameters(), 5.0)
                    self.optimizer.step()
                bs = images.size(0)
                total_loss += float(loss) * bs
                n_seen += bs
                preds = auth_logits.argmax(1)
                n_correct += int((preds == auth_y).sum())
                if not train:
                    all_logits.append(auth_logits.cpu())
                    all_probs.append(F.softmax(auth_logits, 1)[:, 1].cpu())
                    all_labels.append(auth_y.cpu())
        out = {"loss": total_loss / max(1, n_seen),
               "acc": n_correct / max(1, n_seen)}
        if not train:
            out["probs"] = torch.cat(all_probs).numpy()
            out["labels"] = torch.cat(all_labels).numpy()
            out["logits"] = torch.cat(all_logits)
        return out

    def _fit_phase(self, name: str, epochs: int, lr: float,
                   patience: int) -> bool:
        """Returns False if early stopping halted everything."""
        if epochs <= 0:
            return True
        self.model.set_backbone_trainable(name == "finetune")
        params = [p for p in self.model.parameters() if p.requires_grad]
        self.optimizer = torch.optim.AdamW(
            params, lr=lr, weight_decay=self.cfg.train.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=epochs, eta_min=lr * 0.05)
        since_best = 0
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_out = self._run_epoch(True, f"[{name}] epoch {epoch}/{epochs} train")
            val_out = self._run_epoch(False, f"[{name}] epoch {epoch}/{epochs} val")
            scheduler.step()
            stats = binary_metrics(val_out["labels"], val_out["probs"])
            row = {
                "phase": name, "epoch": epoch,
                "train_loss": round(train_out["loss"], 4),
                "train_acc": round(train_out["acc"], 4),
                "val_loss": round(val_out["loss"], 4),
                "val_acc": round(stats["accuracy"], 4),
                "val_auc": round(stats["roc_auc"], 4),
                "val_f1": round(stats["f1"], 4),
                "lr": self.optimizer.param_groups[0]["lr"],
                "seconds": round(time.time() - t0, 1),
            }
            self.history.append(row)
            print(f"  [{name} {epoch:>2}/{epochs}] "
                  f"train loss {row['train_loss']:.3f} acc {row['train_acc']:.3f} | "
                  f"val loss {row['val_loss']:.3f} acc {row['val_acc']:.3f} "
                  f"auc {row['val_auc']:.3f} f1 {row['val_f1']:.3f} "
                  f"({row['seconds']}s)")
            score = stats["roc_auc"] if not math.isnan(stats["roc_auc"]) else stats["accuracy"]
            if score > self.best_auc:
                self.best_auc = score
                self.best_state = copy.deepcopy(self.model.state_dict())
                since_best = 0
            else:
                since_best += 1
                if since_best >= patience:
                    print(f"  Early stopping ({patience} epochs without progress).")
                    return False
        return True

    # ------------------------------------------------------------------

    def fit(self) -> Path:
        cfg = self.cfg
        print(f"Device: {self.device} | backbone: {self.model.backbone_name} | "
              f"train: {len(self.train_ds)} images | val: {len(self.val_ds)}")
        keep_going = self._fit_phase("head", cfg.train.epochs_head,
                                     cfg.train.lr_head,
                                     cfg.train.early_stopping_patience)
        if keep_going:
            self._fit_phase("finetune", cfg.train.epochs_finetune,
                            cfg.train.lr_finetune,
                            cfg.train.early_stopping_patience)

        if self.best_state is not None:
            self.model.load_state_dict(self.best_state)

        # temperature calibration on validation (best model)
        val_out = self._run_epoch(False, "calibration")
        temperature = fit_temperature(val_out["logits"],
                                      torch.as_tensor(val_out["labels"]))
        final_stats = binary_metrics(val_out["labels"], val_out["probs"])
        final_stats["temperature"] = temperature
        print(f"Calibration: T = {temperature:.3f} | "
              f"val AUC = {final_stats['roc_auc']:.3f}")

        best_path = self.checkpoint_dir / "best.pt"
        save_checkpoint(self.model, best_path,
                        image_size=cfg.data.image_size,
                        model_classes=self.train_ds.model_classes,
                        temperature=temperature, metrics=final_stats)

        with open(self.report_dir / "history.csv", "w", newline="",
                  encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(self.history[0].keys()))
            writer.writeheader()
            writer.writerows(self.history)
        plot_history(self.history, self.report_dir / "training_curves.png")
        print(f"Checkpoint: {best_path}")
        return best_path


def seed_everything(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
