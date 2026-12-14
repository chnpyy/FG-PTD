import torch
import torch.nn as nn

from models import get_model
from training.base_model import BaseModel


class Trainer(BaseModel):
    def name(self):
        return "Trainer"

    def __init__(self, opt):
        super(Trainer, self).__init__(opt)
        self.opt = opt
        self.model = get_model(
            opt.arch,
            1,
            opt.select_k,
            True,
            use_patch_transition=opt.use_patch_transition,
            use_freq_guidance=opt.use_freq_guidance,
            use_cross_layer_freq=opt.use_cross_layer_freq,
            freq_mode=opt.freq_mode,
            patch_pool=opt.patch_pool,
            topk_patch=opt.topk_patch,
            freq_alpha=opt.freq_alpha,
            fusion_mode=opt.fusion_mode,
            detach_clip_features=opt.detach_clip_features,
            freq_proj_dim=opt.freq_proj_dim,
            use_freq_select=opt.use_freq_select,
            freq_context_dim=opt.freq_context_dim,
        )

        if opt.fix_backbone:
            params = []
            for _, p in self.model.named_parameters():
                if p.requires_grad:
                    params.append(p)
        else:
            print("Your backbone is not fixed. Are you sure you want to proceed?")
            import time

            time.sleep(3)
            params = self.model.parameters()

        if opt.optim == "adam":
            self.optimizer = torch.optim.AdamW(
                params,
                lr=opt.lr,
                betas=(opt.beta1, 0.999),
                weight_decay=opt.weight_decay,
            )
        elif opt.optim == "sgd":
            self.optimizer = torch.optim.SGD(
                params, lr=opt.lr, momentum=0.0, weight_decay=opt.weight_decay
            )
        else:
            raise ValueError("optim should be [adam, sgd]")

        self.loss_fn = nn.BCEWithLogitsLoss()
        self.model.to(self.device)

        # AMP mixed precision + gradient accumulation for 4GB GPUs
        self.use_amp = self.device.type == "cuda" and not getattr(opt, "no_amp", False)
        self.grad_accum_steps = getattr(opt, "grad_accum_steps", 1)
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        self.accum_count = 0

    def adjust_learning_rate(self, epoch, total_epochs, min_lr=1e-6):
        for param_group in self.optimizer.param_groups:
            param_group["lr"] /= 10.0
            if param_group["lr"] < min_lr:
                return False
        return True

    def set_input(self, input):
        self.input = input[0].to(self.device)
        self.label = input[1].to(self.device).float()

    def forward(self):
        self.output = self.model(self.input)
        self.output = self.output.view(-1).unsqueeze(1)

    def get_loss(self):
        return self.loss_fn(self.output.squeeze(1), self.label)

    def optimize_parameters(self):
        if self.use_amp:
            with torch.amp.autocast("cuda"):
                self.forward()
                self.loss = self.loss_fn(self.output.squeeze(1), self.label)
                self.loss = self.loss / self.grad_accum_steps

            self.scaler.scale(self.loss).backward()
            self.accum_count += 1

            if self.accum_count >= self.grad_accum_steps:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad()
                self.accum_count = 0
        else:
            self.forward()
            self.loss = self.loss_fn(self.output.squeeze(1), self.label)
            self.loss = self.loss / self.grad_accum_steps
            self.loss.backward()
            self.accum_count += 1

            if self.accum_count >= self.grad_accum_steps:
                self.optimizer.step()
                self.optimizer.zero_grad()
                self.accum_count = 0
