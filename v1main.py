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
from model import MWRModel, FocalLoss
from dataset import MWRDataset, read_data
from metrics import NLPEvaluator
from transformers import T5Tokenizer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    precision_recall_curve,
    average_precision_score,
)
import random


class ModelEMA:
    """模型指数移动平均类"""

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
    def __init__(
        self,
        args,
        model,
        train_dataset,
        val_dataset=None,
        tokenizer=None,
        eval_model_path=None,
        apply_lora=False,
        truncate=True,
        infer_add=None,
    ):
        self.args = args
        self.epoch = 0
        self.best_metric = 1e5
        self.early_stop_counter = 0
        self.truncate = truncate
        self.apply_lora = apply_lora
        self.infer_add = infer_add
        self.model_second_print = False
        self.model_first_print = False
        # EMA初始化
        if args.ema_decay > 0:
            self.ema = ModelEMA(model, args.ema_decay)
        else:
            self.ema = None

        # 梯度累积
        self.accumulation_steps = args.accumulation_steps

        self.tokenizer = tokenizer

        self.cls_loss = FocalLoss()

        # 学习率查找器相关
        self.lr_find_enabled = args.lr_find
        self.lr_find_results = []

        # 分布式训练初始化
        if args.distributed:
            self._init_distributed()
        else:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 模型设置
        self.model = model.to(self.device)
        if args.distributed:
            self.model = DDP(self.model, device_ids=[args.local_rank])

        # 数据加载
        self._init_dataloaders(train_dataset, val_dataset)

        if self.lr_find_enabled:
            self.optimizer_grouped_parameters = None
        else:
            no_decay = ["bias", "LayerNorm.weight"]
            self.optimizer_grouped_parameters = [
                {"params": [p for n, p in self.model.classifier.named_parameters()], "lr": 5e-5, "weight_decay": 1e-2},
                {"params": [p for n, p in self.model.cls_head.named_parameters()], "lr": 5e-5, "weight_decay": 1e-2},
                {
                    "params": [
                        p for n, p in self.model.pretrained_model.named_parameters() if not any(nd in n for nd in no_decay)
                    ],
                    "lr": 1e-5,
                    "weight_decay": 0.0,
                },
                {
                    "params": [
                        p for n, p in self.model.pretrained_model.named_parameters() if any(nd in n for nd in no_decay)
                    ],
                    "lr": 1e-5,
                    "weight_decay": 0.0,
                },
            ]
        self.lr_find_enabled = False
        if not self.args.tokenize:
            self.optimizer_grouped_parameters.append(
                {"params": [p for n, p in self.model.feat_embedding.named_parameters()], "lr": 2e-4, "weight_decay": 1e-2}
            )
        # 优化器
        self._init_optimizer()

        # 混合精度训练
        self.scaler = torch.amp.GradScaler(enabled=args.fp16)

        # 损失函数
        self.evaluator = NLPEvaluator(bert_model_name=eval_model_path)
        self.freeze_model()
        if self.lr_find_enabled:
            self.lr_find()

        # 学习率调度
        self._init_scheduler()

        # TensorBoard
        if self.args.distributed:
            self.is_main_process = torch.distributed.get_rank() == 0
        else:
            self.is_main_process = True
        if self.is_main_process:
            self.writer = SummaryWriter(log_dir=args.log_dir)

        # 早停机制
        self.early_stop = False

        # 加载检查点
        if args.resume:
            self._load_checkpoint(args.resume)

    def _init_distributed(self):
        """初始化分布式训练"""
        dist.init_process_group(backend="nccl")
        self.local_rank = args.local_rank
        self.device = torch.device(f"cuda:{self.local_rank}")
        torch.cuda.set_device(self.device)
        self.world_size = dist.get_world_size()
        self.is_main_process = self.local_rank == 0

    def _init_dataloaders(self, train_dataset, val_dataset):
        """初始化数据加载器"""
        if self.args.distributed:
            train_sampler = DistributedSampler(train_dataset, num_replicas=self.world_size, rank=self.local_rank)
        else:
            train_sampler = None

        if self.truncate:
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
        else:
            from dataset import collate_fn

            self.train_loader = DataLoader(
                train_dataset,
                batch_size=self.args.batch_size,
                shuffle=(train_sampler is None),
                sampler=train_sampler,
                num_workers=self.args.workers,
                pin_memory=True,
                collate_fn=collate_fn,
            )

            if val_dataset:
                self.val_loader = DataLoader(
                    val_dataset,
                    batch_size=1,
                    shuffle=False,
                    num_workers=self.args.workers,
                    pin_memory=True,
                    collate_fn=collate_fn,
                )
            else:
                self.val_loader = None

    def _init_optimizer(self):
        """初始化优化器"""
        params = self.model.parameters()
        if self.optimizer_grouped_parameters is not None:
            if self.args.optimizer == "adamw":
                self.optimizer = optim.AdamW(self.optimizer_grouped_parameters)
            elif self.args.optimizer == "adam":
                self.optimizer = optim.Adam(self.optimizer_grouped_parameters)
            elif self.args.optimizer == "sgd":
                self.optimizer = optim.SGD(self.optimizer_grouped_parameters, momentum=0.9)
        else:
            # 如果处于学习率查找模式，暂时关闭weight decay
            if self.lr_find_enabled:
                if self.args.optimizer == "adamw":
                    self.optimizer = optim.AdamW(params, lr=self.args.lr, weight_decay=0)

                if self.args.optimizer == "adam":
                    self.optimizer = optim.Adam(params, lr=self.args.lr, weight_decay=0)  # 禁用weight decay
                elif self.args.optimizer == "sgd":
                    self.optimizer = optim.SGD(params, lr=self.args.lr, momentum=0.9, weight_decay=0)  # 禁用weight decay

            else:
                if self.args.optimizer == "adamw":
                    self.optimizer = optim.AdamW(params, lr=self.args.lr, weight_decay=self.args.weight_decay)
                elif self.args.optimizer == "adam":
                    self.optimizer = optim.Adam(params, lr=self.args.lr, weight_decay=self.args.weight_decay)
                elif self.args.optimizer == "sgd":
                    self.optimizer = optim.SGD(params, lr=self.args.lr, momentum=0.9, weight_decay=self.args.weight_decay)

    def freeze_model(self):
        if self.epoch < 30:
            if self.args.apply_lora:
                for name, param in self.model.pretrained_model.encoder.named_parameters():
                    if "lora" in name.lower():
                        param.requires_grad = False
            else:
                for param in self.model.pretrained_model.encoder.parameters():
                    param.requires_grad = False
            if not self.model_first_print:
                for name, param in self.model.named_parameters():
                    print(f"{name}： {param.requires_grad}")
                self.model_first_print = True
        else:
            if self.args.apply_lora:
                for name, param in self.model.pretrained_model.named_parameters():
                    if "lora" in name.lower():
                        param.requires_grad = True
            else:
                for param in self.model.pretrained_model.parameters():
                    param.requires_grad = True
            if not self.model_second_print:
                for name, param in self.model.named_parameters():
                    print(f"{name}： {param.requires_grad}")
                self.model_second_print = True

    def lr_find(self, end_lr=5e-4):
        """学习率查找器实现"""
        self.model.train()
        losses = []
        lrs = []

        # 保存原始状态
        orig_state = deepcopy(self.model.state_dict())
        orig_optimizer = deepcopy(self.optimizer.state_dict())

        num_iter = len(self.train_loader) / self.accumulation_steps

        # 设置学习率指数增长
        gamma = (end_lr / self.args.lr) ** (1 / num_iter)

        pbar = tqdm(self.train_loader, desc="LR Find")
        for batch_idx, (features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask) in enumerate(pbar):
            features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask = (
                features.to(self.device),
                label.to(self.device),
                inp_token.to(self.device),
                inp_mask.to(self.device),
                trg_token.to(self.device),
                trg_mask.to(self.device),
                tok_mask.to(self.device),
            )

            # 前向传播
            with torch.amp.autocast(enabled=self.args.fp16, device_type="cuda" if torch.cuda.is_available() else "cpu"):
                loss, _, cls_res = self.model(features, inp_token, inp_mask, trg_token, trg_mask, tok_mask)
                if self.model.num_classes is not None:
                    cls_loss = self.cls_loss(cls_res.view(-1, self.model.num_classes), label.view(-1))
                    loss = (cls_loss + loss) / self.accumulation_steps
                else:
                    loss = loss / self.accumulation_steps

            # 反向传播
            self.scaler.scale(loss).backward()

            # 梯度累积
            if (batch_idx + 1) % self.accumulation_steps == 0:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()

                # 记录学习率和损失
                lr = self.optimizer.param_groups[0]["lr"]
                losses.append(loss.item() * self.accumulation_steps)
                lrs.append(lr)

                # 更新进度条
                pbar.update(1)
                pbar.set_postfix({"lr": f"{lr:.2e}", "loss": f"{losses[-1]:.2f}"})

                # 指数增加学习率
                self.optimizer.param_groups[0]["lr"] *= gamma

        pbar.close()
        losses = torch.tensor(losses)
        losses_ = losses[1:] - losses[:-1]
        min_index = losses_.argmax().item()
        min_lr = lrs[min_index]
        print(f"Min LR is: {str(min_lr)}")
        # 恢复原始状态
        self.model.load_state_dict(orig_state)
        self.optimizer.load_state_dict(orig_optimizer)
        for param in self.optimizer.param_groups:
            param["lr"] = min_lr

        # 绘制结果
        plt.figure()
        plt.plot(lrs, losses)
        plt.xscale("log")
        plt.xlabel("Learning Rate")
        plt.ylabel("Loss")
        plt.savefig(os.path.join(self.args.checkpoint_dir, "lr_find.png"))
        return lrs, losses

    def _init_scheduler(self):
        """初始化学习率调度器"""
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
        """调整学习率"""
        if epoch < self.args.warmup_epochs and self.warmup_scheduler:
            self.warmup_scheduler.step()
        elif self.scheduler:
            self.scheduler.step()

    def _save_checkpoint(self, epoch, is_best=False, is_last=False):
        """保存检查点"""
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
            if self.apply_lora:
                torch.save(
                    state, os.path.join(self.args.checkpoint_dir, "model_last.pth"), _use_new_zipfile_serialization=True
                )
            else:
                torch.save(state, os.path.join(self.args.checkpoint_dir, "model_last.pth"))
            return

        if self.apply_lora:
            if not is_best:
                torch.save(
                    state,
                    os.path.join(self.args.checkpoint_dir, f"checkpoint_{epoch}.pth"),
                    _use_new_zipfile_serialization=True,
                )
            else:
                torch.save(
                    state, os.path.join(self.args.checkpoint_dir, "model_best.pth"), _use_new_zipfile_serialization=True
                )

        else:
            if not is_best:
                torch.save(state, os.path.join(self.args.checkpoint_dir, f"checkpoint_{epoch}.pth"))
            else:
                torch.save(state, os.path.join(self.args.checkpoint_dir, "model_best.pth"))

    def _load_checkpoint(self, checkpoint_path):
        """加载检查点"""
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
        """记录TensorBoard指标"""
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
        for batch_idx, (features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask) in enumerate(pbar):
            features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask = (
                features.to(self.device),
                label.to(self.device),
                inp_token.to(self.device),
                inp_mask.to(self.device),
                trg_token.to(self.device),
                trg_mask.to(self.device),
                tok_mask.to(self.device),
            )

            with torch.amp.autocast(enabled=self.args.fp16, device_type="cuda" if torch.cuda.is_available() else "cpu"):
                loss, _, cls_res = self.model(features, inp_token, inp_mask, trg_token, trg_mask, tok_mask)
                if self.model.num_classes is not None:
                    if gen_flag:
                        cls_loss = self.cls_loss(cls_res.view(-1, self.model.num_classes), label.view(-1))
                        loss = (loss + cls_loss * 500) / self.accumulation_steps
                    else:
                        cls_loss = self.cls_loss(cls_res.view(-1, self.model.num_classes), label.view(-1))
                        loss = cls_loss / self.accumulation_steps
                else:
                    loss = loss / self.accumulation_steps

            # 反向传播
            self.scaler.scale(loss).backward()

            if (batch_idx + 1) % self.accumulation_steps == 0:
                # 梯度裁剪（可选）
                if self.args.max_grad_norm > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.max_grad_norm)

                # 更新参数
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                accumulated_steps += 1

                # 更新EMA
                if self.ema:
                    self.ema.update(deepcopy(self.model).cpu())

                # 统计信息
                total_loss += loss.item() * self.accumulation_steps

                pbar.set_postfix({"loss": f"{total_loss/(batch_idx + 1):.3f}"})

            # 分布式训练同步指标
            if self.args.distributed:
                total_loss = torch.tensor(total_loss).to(self.device)
                dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
                total_loss = total_loss.item() / self.world_size

        return total_loss / len(self.train_loader)

    @torch.no_grad()
    def validate_precision(self):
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

        cls_pre = []
        cls_lab = []

        for batch_idx, (features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask) in enumerate(
            tqdm(self.val_loader)
        ):
            features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask = (
                features.to(self.device),
                label.to(self.device),
                inp_token.to(self.device),
                inp_mask.to(self.device),
                trg_token.to(self.device),
                trg_mask.to(self.device),
                tok_mask.to(self.device),
            )

            with torch.amp.autocast(enabled=self.args.fp16, device_type="cuda" if torch.cuda.is_available() else "cpu"):
                with torch.no_grad():
                    logits, cls_res = model.eval_forward(features, inp_token, inp_mask, tok_mask)
                    if self.model.num_classes is not None:
                        cls_res = torch.argmax(cls_res, dim=-1) if cls_res is not None else None
                    decode_text = self.tokenizer.batch_decode(logits, skip_special_tokens=True)
                    decode_text = random.sample(decode_text, k=1)

                    cls_pre.extend(cls_res.cpu().numpy())
                    cls_lab.extend(label.cpu().numpy())
                trg_token = trg_token[trg_mask != 0][None]
                target_text = self.tokenizer.batch_decode(trg_token, skip_special_tokens=True)

            if batch_idx < 10:
                with open(self.infer_add, "a") as f:
                    f.write(f"cls_label {str(batch_idx)}: {str(label[0].item())}\n")
                    f.write(f"cls_res {str(batch_idx)}: {str(cls_res)}\n")
                    f.write(f"input {str(batch_idx)}: {self.tokenizer.batch_decode(inp_token, skip_special_tokens=True)}\n")
                    f.write(f"output {str(batch_idx)}: {decode_text}\n")
                    f.write(f"target {str(batch_idx)}: {target_text}\n")
            metrics = self.evaluator.evaluate_all(decode_text, target_text)
            for key in metrics.keys():
                if key not in all_metrics.keys():
                    all_metrics[key] = metrics[key]
                else:
                    all_metrics[key] += metrics[key]

        acc = accuracy_score(cls_lab, cls_pre)
        f1 = f1_score(cls_lab, cls_pre, average="weighted")
        auc = roc_auc_score(cls_lab, cls_pre)

        # 分布式训练同步指标
        if self.args.distributed:
            for key in all_metrics.keys():
                all_metrics[key] = torch.tensor(all_metrics[key]).to(self.device)
                dist.all_reduce(all_metrics[key], op=dist.ReduceOp.SUM)
                all_metrics[key] = all_metrics[key].item() / self.world_size

        for key in all_metrics.keys():
            all_metrics[key] /= len(self.val_loader)

        all_metrics["acc"] = acc
        all_metrics["f1"] = f1
        all_metrics["auc"] = auc
        return all_metrics

    def eval(self):
        metrics = self.validate_precision()
        for key in metrics.keys():
            print(f"{key}: {metrics[key]:.4f}\n")

        return metrics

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

        for batch_idx, (features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask) in enumerate(
            tqdm(self.val_loader)
        ):
            features, label, inp_token, inp_mask, trg_token, trg_mask, tok_mask = (
                features.to(self.device),
                label.to(self.device),
                inp_token.to(self.device),
                inp_mask.to(self.device),
                trg_token.to(self.device),
                trg_mask.to(self.device),
                tok_mask.to(self.device),
            )
            with torch.amp.autocast(enabled=self.args.fp16, device_type="cuda" if torch.cuda.is_available() else "cpu"):
                with torch.no_grad():
                    loss, _, cls_res = self.model(features, inp_token, inp_mask, trg_token, trg_mask, tok_mask)
                    if self.model.num_classes is not None:
                        cls_loss = self.cls_loss(cls_res.view(-1, self.model.num_classes), label.view(-1))
                        loss = loss + cls_loss
                        cls_pred = torch.argmax(cls_res, dim=-1)
                        cls_pre.extend(cls_pred.cpu().numpy())
                        cls_lab.extend(label.cpu().numpy())
                total_loss += loss.item()
        if self.model.num_classes is not None:
            acc = accuracy_score(cls_lab, cls_pre)
            f1 = f1_score(cls_lab, cls_pre, average="weighted")
            cls_l = np.zeros(shape=(len(cls_lab), 6))
            cls_p = np.zeros(shape=(len(cls_pre), 6))
            for i in range(len(cls_lab)):
                cls_l[i, cls_lab[i].item()] = 1
                cls_p[i, cls_pre[i].item()] = 1

            auc = roc_auc_score(cls_l, cls_p, multi_class="ovo")
            plt.figure()
            for i in range(6):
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
            auc = 0
        # 分布式训练同步指标
        if self.args.distributed:
            total_loss = torch.tensor(total_loss).to(self.device)
            dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
            total_loss = total_loss.item() / self.world_size

        return total_loss / len(self.val_loader), acc, f1, auc

    def check_early_stop(self, current_metric):
        """早停机制检查"""
        if current_metric < self.best_metric:
            self.best_metric = current_metric
            self.early_stop_counter = 0
            return True  # 有提升
        else:
            self.early_stop_counter += 1
            if self.early_stop_counter >= self.args.patience:
                self.early_stop = True
            return False

    def train(self):
        for epoch in range(self.epoch, self.args.epochs):
            self.epoch = epoch
            self.freeze_model()

            # import pdb;pdb.set_trace()
            # 调整学习率
            self._adjust_learning_rate(epoch)

            # 训练
            train_loss = self.train_epoch(epoch)
            metrics = {}
            if epoch == (self.args.epochs - 1):
                metrics = self.validate_precision()
            # 验证
            val_loss, cls_acc, cls_f1 = self.validate()

            # 记录指标
            if self.is_main_process:
                metrics["Val/Loss"] = val_loss
                metrics["Train/Loss"] = train_loss
                metrics["Val/Accuracy"] = cls_acc
                metrics["Val/F1"] = cls_f1
                metrics["LearningRate"] = self.optimizer.param_groups[0]["lr"]

                self._log_metrics(metrics, epoch)

                # 保存检查点
                if epoch % self.args.save_interval == 0:
                    self._save_checkpoint(epoch)

                # 早停检查
                improved = self.check_early_stop(val_loss)
                if improved:
                    self._save_checkpoint(epoch, is_best=True)

                # 打印日志
                if epoch == (self.args.epochs - 1):
                    print(
                        f"Epoch {epoch+1}: "
                        f"Train Loss: {train_loss:.4f} | "
                        f"Val Loss: {val_loss:.4f} | "
                        f"Bert Score F1: {metrics['bert_score_f1']:.4f} Bleu_4: {metrics['bleu_4']:.4f} Rouge_1: {metrics['rouge_1']:.4f} | "
                        f"Cls F1: {metrics['Val/F1']:.4f} Cls Acc: {metrics['Val/Accuracy']:.4f} | "
                        f"Distinct_1: {metrics['distinct_1']:.4f} Meteor: {metrics['meteor']:.4f} |"
                        f"LR: {self.optimizer.param_groups[0]['lr']:.6f}"
                    )
                else:
                    print(
                        f"Epoch {epoch+1}: "
                        f"Train Loss: {train_loss:.4f} | "
                        f"Val Loss: {val_loss:.4f} | "
                        f"Cls F1: {metrics['Val/F1']:.4f} Cls Acc: {metrics['Val/Accuracy']:.4f} | "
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
    """设置所有随机数生成器的种子以确保可重复性"""
    # Python内置随机模块
    import random

    random.seed(seed)

    # NumPy随机模块
    np.random.seed(seed)

    # PyTorch随机模块 (CPU和GPU)
    torch.manual_seed(seed)

    # 如果使用CUDA (GPU)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # 多GPU情况

        # 启用确定性算法 (会降低性能但保证结果可复现)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def create_data_splits(dataset, train_ratio=0.8, train_seed=123, val_seed=456):
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = total_size - train_size

    # 使用第一个随机种子创建训练索引
    with torch.random.fork_rng():
        torch.manual_seed(train_seed)
        train_indices = torch.randperm(total_size)[:train_size]

    # 使用第二个随机种子创建验证索引（从剩余数据中）
    with torch.random.fork_rng():
        torch.manual_seed(val_seed)
        # 获取非训练集索引
        remaining_indices = torch.tensor([i for i in range(total_size) if i not in train_indices])
        # 打乱剩余索引并选择验证集
        val_indices = remaining_indices[torch.randperm(len(remaining_indices))][:val_size]

    # 创建子集
    train_subset = Subset(dataset, train_indices.tolist())
    val_subset = Subset(dataset, val_indices.tolist())

    return train_subset, val_subset


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    # 基础训练参数
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--weight_decay", type=float, default=5e-4)
    parser.add_argument("--workers", type=int, default=8)

    # 系统设置
    parser.add_argument("--fp16", action="store_true", help="Enable mixed precision training")
    parser.add_argument("--distributed", action="store_true", help="Enable distributed training")
    parser.add_argument("--local_rank", type=int, default=0)

    # 优化器设置
    parser.add_argument("--optimizer", choices=["adam", "sgd", "adamw"], default="adamw")

    # 学习率策略
    parser.add_argument("--scheduler", choices=["cosine", "step", None], default="cosine")
    parser.add_argument("--step_size", type=int, default=30)
    parser.add_argument("--gamma", type=float, default=0.1)
    parser.add_argument("--warmup_epochs", type=int, default=0)

    # 检查点和日志
    parser.add_argument("--checkpoint_dir", type=str, default="v1_29_focal_loss_all_cls_aug")
    parser.add_argument("--log_dir", type=str, default="logs_v1_29_focal_loss_all_cls_aug")
    parser.add_argument("--save_interval", type=int, default=10)
    parser.add_argument(
        "--resume",
        type=str,
        default="v1_29_focal_loss_all_cls_aug/model_best.pth",
    )

    # 早停机制
    parser.add_argument("--patience", type=int, default=50, help="Early stopping patience")

    # 启用EMA
    parser.add_argument("--ema-decay", type=float, default=0, help="EMA decay rate")
    # 启用梯度累积
    parser.add_argument("--accumulation-steps", type=int, default=1, help="Gradient accumulation steps")
    # 设定最大梯度
    parser.add_argument("--max-grad-norm", type=float, default=0.0, help="Gradient clipping norm")
    # 启用初始lr find策略
    parser.add_argument("--lr-find", action="store_true", help="Enable learning rate finder")
    # 启用EMA模型进行评估
    parser.add_argument("--ema-eval", action="store_true", help="Use EMA model for evaluation")

    # 模型初始化超参数
    parser.add_argument("--input-dim", type=int, default=2)
    parser.add_argument("--model-path", type=str, default="F:/huddging_face_model/t5-small")
    parser.add_argument("--tokenize", type=bool, default=True)
    parser.add_argument("--freeze", type=bool, default=False)
    parser.add_argument("--apply-lora", type=bool, default=True)
    parser.add_argument("--num-classes", type=int, default=6)

    # 数据根目录所在位置及参与训练与评估的数据集名称
    parser.add_argument("--data-add", type=str, default="F:/T5_fintune_set/mwr_multcls_processed.csv")
    parser.add_argument("--truncate", type=bool, default=False)
    parser.add_argument("--filtered", type=bool, default=True)
    parser.add_argument("--mlp-nums", type=int, default=1)

    # 评估指标超参数
    parser.add_argument("--evaluate-model", type=str, default="F:/huddging_face_model/bert-base-uncased")
    parser.add_argument("--merged", type=bool, default=False)
    parser.add_argument("--decoupled", type=bool, default=False)
    parser.add_argument("--encode-fintune", type=bool, default=True)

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

    # 创建输出目录
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    os.makedirs(args.log_dir, exist_ok=True)

    evaluate_model = args.evaluate_model
    data_add = args.data_add
    model_path = args.model_path
    truncate = args.truncate
    input_dim = args.input_dim
    tokenize = args.tokenize
    freeze = args.freeze
    apply_lora = args.apply_lora
    filtered = args.filtered
    merged = args.merged
    decoupled = args.decoupled
    mlp_nums = args.mlp_nums
    encode_fintune = args.encode_fintune
    if args.num_classes != 0:
        num_classes = args.num_classes
    else:
        num_classes = None

    tokenizer = T5Tokenizer.from_pretrained(model_path, local_files_only=True)

    data = read_data(data_add)
    dataset = MWRDataset(data, tokenizer, truncate=truncate, filtered=filtered, merged=merged)
    trainset, valset = create_data_splits(dataset, 0.9, 537, 261)

    model = MWRModel(
        input_dim,
        model_path,
        tokenize,
        freeze,
        apply_lora,
        merged=merged,
        decoupled_loss=decoupled,
        mlp_nums=mlp_nums,
        encoder_fintune=encode_fintune,
        temp_size=dataset.temp_unique,
        num_classes=num_classes,
        tokenizer=dataset.tokenizer,
    )

    trainer = Trainer(
        args,
        model,
        trainset,
        valset,
        tokenizer=tokenizer,
        eval_model_path=evaluate_model,
        apply_lora=apply_lora,
        truncate=truncate,
        infer_add=infer_res_add,
    )
    # trainer.train()

    metrics = trainer.eval()
    with open(precision_add, "a") as f:
        for key in metrics.keys():
            f.writelines(f"{key}: {metrics[key]: .4f}")
