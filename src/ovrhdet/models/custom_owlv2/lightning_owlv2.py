import torch
from torch import optim
import lightning as L
import torchmetrics

from ovrhdet.models.custom_owlv2.post_process import process_multi_label_for_map
from ovrhdet.models.custom_owlv2.frozen_backbone_with_owlv2_heads import (
    FrozenBackboneWithOwlv2Heads,
    FrozenBackboneWithOwlv2HeadsConfig
)


class LitCustomOWLv2Wrapper(L.LightningModule):
    def __init__(
        self,
        hparams_dict: dict,
    ):
        super().__init__()
        config = FrozenBackboneWithOwlv2HeadsConfig(**hparams_dict)
        self.model = FrozenBackboneWithOwlv2Heads(config)

        # self.model = model
        self.config = self.model.config
        self.save_hyperparameters()

        # Freeze every parameter except the bounding-box and class estimators
        for name, child in self.model.named_children():
            for parameter in child.parameters():
                if name in ["box_head", "class_head", "layer_norm"]:
                    parameter.requires_grad_(True)
                else:
                    parameter.requires_grad_(False)

        self.train_metrics = torchmetrics.MetricCollection(
            {
                "mAP": torchmetrics.detection.MeanAveragePrecision(
                    box_format="cxcywh", iou_type="bbox",
                ),
            },
            prefix="train_",
        )

        self.val_metrics = self.train_metrics.clone(prefix="val_")
        self.test_metrics = self.train_metrics.clone(prefix="test_")

    def training_step(self, batch, batch_idx):
        inp, target = batch
        batch_size = inp['pixel_values'].shape[0]

        with torch.autocast(str(self.device)):
            out = self.model(**inp)

            loss = self.model.loss_fcn(out, target)

            map_pred, map_target = process_multi_label_for_map(
                out,
                target,
                threshold=0.2,
            )
            batch_eval = self.train_metrics(map_pred, map_target)

        metrics = {
            "train/map": batch_eval["train_map"],
            "train/map_50": batch_eval["train_map_50"],
            "train/loss": loss,
        }

        self.log_dict(
            metrics,
            on_epoch=True,
            on_step=True,
            batch_size=batch_size,
            prog_bar=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        inp, target = batch
        batch_size = inp['pixel_values'].shape[0]

        with torch.autocast(str(self.device)):
            out = self.model(**inp)

            val_loss = self.model.loss_fcn(out, target)

            map_pred, map_target = process_multi_label_for_map(
                out,
                target,
                threshold=0.2,
            )
            batch_eval = self.val_metrics(map_pred, map_target)

        metrics = {
            "val/map": batch_eval["val_map"],
            "val/map_50": batch_eval["val_map_50"],
            "val/loss": val_loss,
        }

        self.log_dict(
            metrics,
            batch_size=batch_size,
            prog_bar=True,
        )

    def test_step(self, batch, batch_idx):
        inp, target = batch

        batch_size = inp['pixel_values'].shape[0]

        with torch.autocast(str(self.device)):
            out = self.model(**inp)

            test_loss = self.model.loss_fcn(out, target)

            map_pred, map_target = process_multi_label_for_map(
                out,
                target,
                threshold=0.2,
            )
            batch_eval = self.test_metrics(map_pred, map_target)

        metrics = {
            "test/map": batch_eval["test_map"],
            "test/map_50": batch_eval["test_map_50"],
            "test/loss": test_loss,
        }

        self.log_dict(
            metrics,
            batch_size=batch_size,
            prog_bar=True,
        )

    def configure_optimizers(self):
        trainable_params = [p for p in self.parameters() if p.requires_grad]
        optimizer = optim.Adam(
            trainable_params,
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        return optimizer
