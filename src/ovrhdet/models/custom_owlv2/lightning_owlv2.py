import torch.linalg
from torch import optim
import lightning as L
import torchmetrics
from torch.optim import Optimizer

from ovrhdet.models.custom_owlv2.post_process import process_multi_label_for_map
from ovrhdet.models.custom_owlv2.frozen_backbone_with_owlv2_heads import (
    FrozenBackboneWithOwlv2Heads,
    FrozenBackboneWithOwlv2HeadsConfig
)


class LitCustomOWLv2Wrapper(L.LightningModule):
    def __init__(
        self,
        hparams_dict: dict,
        log_every_n_steps: int = 20,
    ):
        super().__init__()
        config = FrozenBackboneWithOwlv2HeadsConfig(**hparams_dict)
        self.model = FrozenBackboneWithOwlv2Heads(config)

        self.log_every_n_steps = log_every_n_steps

        self.config = self.model.config
        self.save_hyperparameters()

        # Freeze every parameter except the bounding-box and class estimators
        for name, child in self.model.named_children():
            for parameter in child.parameters():
                if name in ["box_head", "class_head", "layer_norm"]:
                    parameter.requires_grad_(True)
                else:
                    parameter.requires_grad_(False)

        self.val_metrics = torchmetrics.MetricCollection(
            {
                "mAP": torchmetrics.detection.MeanAveragePrecision(
                    box_format="cxcywh",
                    iou_type="bbox",
                    backend="faster_coco_eval",
                    sync_on_compute=False,
                ),
            },
            prefix="val_",
        )
        self.test_metrics = self.val_metrics.clone(prefix="test_")

    def training_step(self, batch, batch_idx):
        inp, target = batch
        batch_size = inp['pixel_values'].shape[0]

        out = self.model(**inp)
        loss = self.model.loss_fcn(out, target)

        self.log(
            "train/loss",
            loss,
            on_epoch=True,
            on_step=True,
            batch_size=batch_size,
            prog_bar=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        inp, target = batch
        batch_size = inp['pixel_values'].shape[0]

        out = self.model(**inp)
        val_loss = self.model.loss_fcn(out, target)

        map_pred, map_target = process_multi_label_for_map(
            out,
            target,
            threshold=0.2,
        )

        map_pred = [
            {k: v.detach().cpu() for k, v in pred.items()}
            for pred in map_pred
        ]
        map_target = [
            {k: v.detach().cpu() for k, v in tgt.items()}
            for tgt in map_target
        ]

        self.val_metrics.update(map_pred, map_target)

        self.log(
            "val/loss",
            val_loss,
            batch_size=batch_size,
            prog_bar=True,
        )

    def on_validation_epoch_end(self) -> None:
        epoch_eval = self.val_metrics.compute()
        self.log_dict(
            {
                "val/map": epoch_eval["val_map"],
                "val/map_50": epoch_eval["val_map_50"],
            }
        )
        self.val_metrics.reset()

    def test_step(self, batch, batch_idx):
        inp, target = batch

        batch_size = inp['pixel_values'].shape[0]

        out = self.model(**inp)
        test_loss = self.model.loss_fcn(out, target)

        map_pred, map_target = process_multi_label_for_map(
            out,
            target,
            threshold=0.2,
        )

        map_pred = [
            {k: v.detach().cpu() for k, v in pred.items()}
            for pred in map_pred
        ]
        map_target = [
            {k: v.detach().cpu() for k, v in tgt.items()}
            for tgt in map_target
        ]

        self.test_metrics.update(map_pred, map_target)

        self.log(
            "test/loss",
            test_loss,
            batch_size=batch_size,
            prog_bar=True,
        )

    def on_test_epoch_end(self) -> None:
        epoch_eval = self.test_metrics.compute()
        self.log_dict(
            {
            "test/map": epoch_eval["test_map"],
            "test/map_50": epoch_eval["test_map_50"],
            }
        )
        self.test_metrics.reset()

    def configure_optimizers(self):
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(
            trainable_params,
            lr=self.config.lr,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        return optimizer

    def on_before_optimizer_step(self, optimizer: Optimizer) -> None:
        if self.global_step % self.log_every_n_steps != 0:
            return
        else:
            stats = {}
            total_sq_norm = 0.0
            for name, param in self.model.named_parameters():
                if param.grad is None:
                    continue

                grad = param.grad.detach()

                layer_norm = torch.linalg.vector_norm(grad).item()
                stats[f"grad_norm/{name}"] = layer_norm
                total_sq_norm += layer_norm**2

            stats["grad_norm/total_sq_norm"] = total_sq_norm**0.5

        self.log_dict(stats, on_step=True, on_epoch=False)
