import torch
import torch.amp
import torch.optim as optim
from torch.optim.lr_scheduler import LambdaLR, CosineAnnealingLR, StepLR
from torch.utils.data import DataLoader, DistributedSampler, Subset
from torch.utils.tensorboard import SummaryWriter
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as dist
import argparse
import os
from tqdm import tqdm
import numpy as np
from copy import deepcopy
from matplotlib import pyplot as plt
from model import FocalLoss
from binary_mode import BinaryModel
from dataset import read_data
from binary_dataset import BinaryDataset
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
    ConfusionMatrixDisplay,
)
import random


class ModelEMA:
    """Model Exponential Moving Average class"""

    def __init__(self, model, decay=0.9999):
        self.ema = deepcopy(model).eval()
        self.decay = decay
        for p in self.ema.parameters():
            p.requires_grad_(False)

    def update(self, model):
        with torch.no_grad():
            msd = model.state_dict()
            for k, ema_p in self.ema.state_dict().items():
                if ema_p.dtype.is_floating_point:
                    ema_p.mul_(self.decay).add_(msd[k], alpha=1 - self.decay)


class Trainer:
    def __init__(self, args, model, train_dataset, val_dataset=None):
        self.args = args
        self.epoch = 0
        self.best_metric = 0
        self.early_stop_counter = 0
        self.model_second_print = False
        self.model_first_print = False

        # EMA initialization
        if args.ema_decay > 0:
            self.ema = ModelEMA(model, args.ema_decay)
        else:
            self.ema = None

        # Gradient accumulation
        self.accumulation_steps = args.accumulation_steps

        self.cls_loss = FocalLoss()

        # Learning rate finder related
        self.lr_find_enabled = args.lr_find
        self.lr_find_results = []

        # Distributed training initialization
        if args.distributed:
            self._init_distributed()
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Model setup
        self.model = model.to(self.device)
        if args.distributed:
            self.model = DDP(self.model, device_ids=[args.local_rank])

        # Data loading
        self._init_dataloaders(train_dataset, val_dataset)

        # Optimizer
        self._init_optimizer()

        # Mixed precision training
        self.scaler = torch.amp.GradScaler(enabled=args.fp16)

        # Loss function
        if self.lr_find_enabled:
            self.lr_find()

        # Learning rate scheduler
        self._init_scheduler()

        # TensorBoard
        if self.args.distributed:
            self.is_main_process = torch.distributed.get_rank() == 0
        else:
            self.is_main_process = True
        if self.is_main_process:
            self.writer = SummaryWriter(log_dir=args.log_dir)

        # Early stopping mechanism
        self.early_stop = False

        # Load checkpoint
        if args.resume:
            self._load_checkpoint(args.resume)

    def _init_distributed(self):
        """Initialize distributed training"""
        dist.init_process_group(backend="nccl")
        self.local_rank = args.local_rank
        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.device)
        self.world_size = dist.get_world_size()
        self.is_main_process = self.local_rank == 0

    def _init_dataloaders(self, train_dataset, val_dataset):
        """Initialize data loaders"""
        if self.args.distributed:
            train_sampler = DistributedSampler(train_dataset, num_replicas=self.world_size, rank=self.local_rank)
        else:
            train_sampler = None

            self.train_loader = DataLoader(
                train_dataset,
                batch_size=self.args.batch_size,
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                num_workers=self.args.workers,
                pin_memory=True,
            )

            if val_dataset:
                self.val_loader = DataLoader(
                    val_dataset, batch_size=1, shuffle=False, num_workers=self.args.workers, pin_memory=True
                )
            else:
                self.val_loader = None

    def _init_optimizer(self):
        """Initialize optimizer"""
        params = self.model.parameters()

        # If in learning rate find mode, temporarily disable weight decay
        if self.lr_find_enabled:
            if self.args.optimizer == "adamw":
                self.optimizer = optim.AdamW(params, lr=self.args.lr, weight_decay=0)

            if self.args.optimizer == "adam":
                self.optimizer = optim.Adam(params, lr=self.args.lr, weight_decay=0)  # Disable weight decay
            elif self.args.optimizer == "sgd":
                self.optimizer = optim.SGD(params, lr=self.args.lr, momentum=0.9, weight_decay=0)  # Disable weight decay

        else:
            if self.args.optimizer == "adamw":
                self.optimizer = optim.AdamW(params, lr=self.args.lr, weight_decay=self.args.weight_decay)
            elif self.args.optimizer == "adam":
                self.optimizer = optim.Adam(params, lr=self.args.lr, weight_decay=self.args.weight_decay)
            elif self.args.optimizer == "sgd":
                self.optimizer = optim.SGD(params, lr=self.args.lr, momentum=0.9, weight_decay=self.args.weight_decay)

    def lr_find(self, end_lr=5e-4):
        """Learning rate finder implementation"""
        self.model.train()
        losses = []
        lrs = []

        # Save original state
        orig_state = deepcopy(self.model.state_dict())
        orig_optimizer = deepcopy(self.optimizer.state_dict())

        num_iter = len(self.train_loader) / self.accumulation_steps

        # Set learning rate exponential growth
        gamma = (end_lr / self.args.lr) ** (1 / num_iter)

        pbar = tqdm(self.train_loader, desc="LR Find")
        for batch_idx, (features, label) in enumerate(pbar):
            features, label = features.to(self.device), label.to(self.device)

            # Forward pass
            with torch.amp.autocast(enabled=self.args.fp16, device_type="cuda" if torch.cuda.is_available() else "cpu"):
                cls_res = self.model(features)
                cls_loss = self.cls_loss(cls_res.view(-1, self.model.num_classes), label.view(-1))
                loss = cls_loss / self.accumulation_steps

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient accumulation
            if (batch_idx + 1) % self.accumulation_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                # Record learning rate and loss
                lr = self.optimizer.param_groups[0]["lr"]
                losses.append(loss.item() * self.accumulation_steps)
                lrs.append(lr)

                # Update progress bar
                pbar.update(1)
                pbar.set_postfix({"lr": f"{lr:.2e}", "loss": f"{losses[-1]:.2f}"})

                # Exponentially increase learning rate
                self.optimizer.param_groups[0]["lr"] *= gamma

        pbar.close()
        losses = torch.tensor(losses)
        losses_ = losses[1:] - losses[:-1]
        min_index = losses_.argmax().item()
        min_lr = lrs[min_index]
        print(f"Min LR is: {str(min_lr)}")
        # Restore original state
        self.model.load_state_dict(orig_state)
        self.optimizer.load_state_dict(orig_optimizer)
        for param in self.optimizer.param_groups:
            param["lr"] = min_lr

        # Plot results
        plt.figure()
        plt.plot(lrs, losses)
        plt.xscale("log")
        plt.xlabel("Learning Rate")
        plt.ylabel("Loss")
        plt.savefig(os.path.join(self.args.checkpoint_dir, "lr_find.png"))
        return lrs, losses

    def _init_scheduler(self):
        """Initialize learning rate scheduler"""
        if self.args.scheduler == "cosine":
            self.scheduler = CosineAnnealingLR(self.optimizer, T_max=self.args.epochs)
        elif self.args.scheduler == "step":
            self.scheduler = StepLR(self.optimizer, step_size=self.args.step_size, gamma=self.args.gamma)
        else:
            self.scheduler = None

        # Warmup
        if self.args.warmup_epochs > 0:
            warmup_lr = lambda epoch: (epoch) / self.args.warmup_epochs
            self.warmup_scheduler = LambdaLR(self.optimizer, lr_lambda=warmup_lr)
        else:
            self.warmup_scheduler = None

    def _adjust_learning_rate(self, epoch):
        """Adjust learning rate"""
        if epoch < self.args.warmup_epochs and self.warmup_scheduler:
            self.warmup_scheduler.step()
        elif self.scheduler:
            self.scheduler.step()

    def _save_checkpoint(self, epoch, is_best=False, is_last=False):
        """Save checkpoint"""
        if not self.is_main_process:
            return

        state = {
            "epoch": epoch,
            "state_dict": self.model.module.state_dict() if self.args.distributed else self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict() if self.scheduler else None,
            "best_metric": self.best_metric,
            "ema": self.ema.ema.state_dict() if self.ema else None,
            "scaler": self.scaler.state_dict(),
        }
        if is_last:
            torch.save(state, os.path.join(self.args.checkpoint_dir, "model_last.pth"))

        if not is_best:
            torch.save(state, os.path.join(self.args.checkpoint_dir, f"checkpoint_{epoch}.pth"))
        else:
            torch.save(state, os.path.join(self.args.checkpoint_dir, "model_best.pth"))

    def _load_checkpoint(self, checkpoint_path):
        """Load checkpoint"""
        if self.is_main_process:
            print(f"=> Loading checkpoint '{checkpoint_path}'")
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        if self.ema and checkpoint["ema"]:
            self.ema.ema.load_state_dict(checkpoint["ema"], strict=False)
        self.model.load_state_dict(checkpoint["state_dict"], strict=False)
        self.optimizer.load_state_dict(checkpoint["optimizer"])
        if self.scheduler and checkpoint["scheduler"]:
            self.scheduler.load_state_dict(checkpoint["scheduler"])
        self.scaler.load_state_dict(checkpoint["scaler"])
        self.best_metric = checkpoint["best_metric"]
        self.epoch = checkpoint["epoch"] + 1

    def _log_metrics(self, metrics, epoch):
        """Log TensorBoard metrics"""
        if not self.is_main_process:
            return

        for key, value in metrics.items():
            self.writer.add_scalar(key, value, epoch)

    def train_epoch(self, epoch, gen_flag=True):
        self.model.train()
        total_loss = 0.0
        accumulated_steps = 0

        if self.args.distributed:
            self.train_loader.sampler.set_epoch(epoch)

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch+1}/{self.args.epochs}", disable=not self.is_main_process)
        for batch_idx, (features, label) in enumerate(pbar):
            features, label = features.to(self.device), label.to(self.device)

            with torch.amp.autocast(enabled=self.args.fp16, device_type="cuda" if torch.cuda.is_available() else "cpu"):
                cls_res = self.model(features)
                cls_loss = self.cls_loss(cls_res.view(-1, self.model.num_classes), label.view(-1))
                loss = cls_loss / self.accumulation_steps

            # Backward pass
            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.accumulation_steps == 0:
                # Gradient clipping (optional)
                if self.args.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)

                # Update parameters
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                accumulated_steps += 1

                # Update EMA
                if self.ema:
                    self.ema.update(deepcopy(self.model).cpu())

                # Statistics
                total_loss += loss.item() * self.accumulation_steps

                pbar.set_postfix({"loss": f"{total_loss/(batch_idx + 1):.3f}"})

            # Distributed training sync metrics
            if self.args.distributed:
                total_loss = torch.tensor(total_loss).to(self.device)
                dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
                total_loss = total_loss.item() / self.world_size

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate(self):
        if not self.val_loader:
            return 0.0, 0.0

        if self.ema and self.args.ema_eval:
            self.ema.ema.eval()
            model = self.ema.ema
        else:
            model = self.model
            model.eval()

        model.to(self.device)

        all_metrics = {}
        total_loss = 0

        cls_pre = []
        cls_lab = []

        for batch_idx, (features, label) in enumerate(tqdm(self.val_loader)):
            features, label = features.to(self.device), label.to(self.device)
            with torch.amp.autocast(enabled=self.args.fp16, device_type="cuda" if torch.cuda.is_available() else "cpu"):
                with torch.no_grad():
                    cls_res = self.model(features)
                    cls_loss = self.cls_loss(cls_res.view(-1, self.model.num_classes), label.view(-1))
                    loss = cls_loss

                    cls_pred = torch.argmax(cls_res, dim=-1)
                    cls_pre.extend(cls_pred.cpu().numpy())
                    cls_lab.extend(label.cpu().numpy())
                total_loss += loss.item()

        conf_cls_pre = np.array(cls_pre)
        conf_cls_lab = np.array(cls_lab)

        disp = ConfusionMatrixDisplay.from_predictions(
            conf_cls_lab,
            conf_cls_pre,
            display_labels=["neg (0)", "pos (1)"],
            cmap="Blues",
            colorbar=True,
            normalize=None,
        )
        disp.ax_.set_title("Binary Confusion Matrix")
        disp.figure_.savefig("confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close()

        if self.model.num_classes is not None:
            acc = accuracy_score(cls_lab, cls_pre)
            f1 = f1_score(cls_lab, cls_pre, average="weighted")
            cls_l = np.zeros(shape=(len(cls_lab), 2))
            cls_p = np.zeros(shape=(len(cls_pre), 2))
            for i in range(len(cls_lab)):
                cls_l[i, cls_lab[i].item()] = 1
                cls_p[i, cls_pre[i].item()] = 1

            auc = roc_auc_score(cls_l, cls_p, multi_class="ovo")
            plt.figure()
            for i in range(2):
                precision, recall, _ = precision_recall_curve(cls_l[:, i], cls_p[:, i])
                ap = average_precision_score(cls_l[:, i], cls_p[:, i])
                plt.plot(recall, precision, label=f"Class {i} (AP = {ap:.2f})")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title("Precision-Recall curve")
            plt.legend()
            plt.grid(True)
            plt.savefig("PR.png")
        else:
            acc = 0
            f1 = 0
        # Distributed training sync metrics
        if self.args.distributed:
            total_loss = torch.tensor(total_loss).to(self.device)
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            total_loss = total_loss.item() / self.world_size

        return total_loss / len(self.val_loader), acc, f1, auc

    def check_early_stop(self, current_metric):
        """Early stopping mechanism check"""
        if current_metric > self.best_metric:
            self.best_metric = current_metric
            self.early_stop_counter = 0
            return True  # Improvement
        else:
            self.early_stop_counter += 1
            if self.early_stop_counter >= self.args.patience:
                self.early_stop = True
            return False

    def eval(self):
        loss, acc, f1, auc = self.validate()
        print(f"{acc}\n, {f1}\n, {auc}")

    def train(self):
        for epoch in range(self.epoch, self.args.epochs):
            self.epoch = epoch

            # Adjust learning rate
            self._adjust_learning_rate(epoch)

            # Training
            train_loss = self.train_epoch(epoch)
            metrics = {}

            # Validation
            val_loss, cls_acc, cls_f1, cls_auc = self.validate()

            # Log metrics
            if self.is_main_process:
                metrics["Val/Loss"] = val_loss
                metrics["Train/Loss"] = train_loss
                metrics["Val/Accuracy"] = cls_acc
                metrics["Val/F1"] = cls_f1
                metrics["Val/AUC"] = cls_auc
                metrics["LearningRate"] = self.optimizer.param_groups[0]["lr"]

                self._log_metrics(metrics, epoch)

                # Save checkpoint
                if epoch % self.args.save_interval == 0:
                    self._save_checkpoint(epoch)

                # Early stopping check
                improved = self.check_early_stop(cls_acc)
                if improved:
                    self._save_checkpoint(epoch, is_best=True)

                # Print logs
                print(
                    f"Epoch {epoch+1}: "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Cls F1: {metrics['Val/F1']:.4f} Cls Acc: {metrics['Val/Accuracy']:.4f} Cls AUC: {metrics['Val/AUC']:.4f} | "
                    f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                )

                self._save_checkpoint(epoch, is_last=True)
            if self.early_stop:
                if self.is_main_process:
                    print(f"Early stopping at epoch {epoch+1}")
                break

        if self.is_main_process:
            self.writer.close()
            print("Training completed")


def set_seed(seed=42):
    """Set seed for all random number generators to ensure reproducibility"""
    random.seed(seed)

    # NumPy random module
    np.random.seed(seed)

    # PyTorch random module (CPU and GPU)
    torch.manual_seed(seed)

    # If using CUDA (GPU)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # Multi-GPU case

        # Enable deterministic algorithms (may reduce performance but ensures reproducibility)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_data_splits(dataset, train_ratio=0.8, train_seed=123, val_seed=456):
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = total_size - train_size

    # Use first random seed to create training indices
    with torch.random.fork_rng():
        torch.manual_seed(train_seed)
        train_indices = torch.randperm(total_size)[:train_size]

    # Use second random seed to create validation indices (from remaining data)
    with torch.random.fork_rng():
        torch.manual_seed(val_seed)
        # Get non-training indices
        remaining_indices = torch.tensor([i for i in range(total_size) if i not in train_indices])
        # Shuffle remaining indices and select validation set
        val_indices = remaining_indices[torch.randperm(len(remaining_indices))][:val_size]

    # Create subsets
    train_subset = Subset(dataset, train_indices.tolist())
    val_subset = Subset(dataset, val_indices.tolist())

    return train_subset, val_subset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # Basic training parameters
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=8)

    # System settings
    parser.add_argument("--fp16", action="store_true", help="Enable mixed precision training")
    parser.add_argument("--distributed", action="store_true", help="Enable distributed training")
    parser.add_argument("--local_rank", type=int, default=0)

    # Optimizer settings
    parser.add_argument("--optimizer", choices=["adam", "sgd", "adamw"], default="adamw")

    # Learning rate policy
    parser.add_argument("--scheduler", choices=["cosine", "step", None], default="cosine")
    parser.add_argument("--step_size", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=0)

    # Checkpoint and logging
    parser.add_argument("--checkpoint_dir", type=str, default="v1_31_only_binary_task")
    parser.add_argument("--log_dir", type=str, default="v1_31_only_binary_task")
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument(
        "--resume",
        type=str,
        default="",
    )

    # Early stopping mechanism
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")

    # Enable EMA
    parser.add_argument("--ema-decay", type=float, default=0, help="EMA decay rate")
    # Enable gradient accumulation
    parser.add_argument("--accumulation-steps", type=int, default=1, help="Gradient accumulation steps")
    # Set maximum gradient
    parser.add_argument("--max-grad-norm", type=float, default=0.0, help="Gradient clipping norm")
    # Enable initial lr find strategy
    parser.add_argument("--lr-find", action="store_true", help="Enable learning rate finder")
    # Enable EMA model for evaluation
    parser.add_argument("--ema-eval", action="store_true", help="Use EMA model for evaluation")

    # Model initialization hyperparameters
    parser.add_argument("--num-classes", type=int, default=2)

    # Data root directory location and dataset names for training and evaluation
    parser.add_argument("--data-add", type=str, default="F:/T5_fintune_set/mwr_bincls_processed.csv")

    args = parser.parse_args()

    set_seed(42)

    precision_add = args.checkpoint_dir + "_precision.txt"
    infer_res_add = args.checkpoint_dir + "_infer_res.txt"
    prefix = "F:/logs/t5_v1"
    precision_add = os.path.join(prefix, precision_add)
    infer_res_add = prefix + "/" + infer_res_add
    args.checkpoint_dir = prefix + "/" + args.checkpoint_dir
    args.log_dir = prefix + "/" + args.log_dir
    if args.resume:
        args.resume = prefix + "/" + args.resume

    # Create output directories
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    data_add = args.data_add
    num_classes = args.num_classes

    data = read_data(data_add)
    dataset = BinaryDataset(data)
    input_dim = dataset.input_dims
    trainset, valset = create_data_splits(dataset, 0.9, 537, 261)

    model = BinaryModel(input_dim)

    trainer = Trainer(args, model, trainset, valset)
    # trainer.train()
    trainer.eval()
