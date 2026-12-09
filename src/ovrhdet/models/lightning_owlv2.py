import torch
from torch import optim
import lightning as L
import torchmetrics

from ovrhdet.models.config.loaders import load_local_owlv2_model
from ovrhdet.utils.losses import HungarianLoss
from ovrhdet.models.custom_owlv2.post_process import process_multi_label_for_map


class LitOWLv2Wrapper(L.LightningModule):
    def __init__(self):
        super().__init__()

        self.model = load_local_owlv2_model()

        # Freeze every parameter except the bounding-box and class estimators
        for name, child in self.model.named_children():
            for parameter in child.parameters():
                if name in ["box_head", "class_head", "layer_norm"]:
                    parameter.requires_grad_(True)
                else:
                    parameter.requires_grad_(False)

        self.loss_fcn = HungarianLoss(
            class_cost_w=1.0,
            giou_cost_w=1.0,
            l1_cost_w=1.0,
            focal_alpha=0.3,
            focal_gamma=2.0,
            class_loss_w=1.0,
            giou_loss_w=1.0,
            l1_loss_w=1.0,
        )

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

            out = {
                "pred_logits": out.logits,
                "pred_bbox": out.pred_boxes,
            }

            loss = self.loss_fcn(out, target)

            map_pred, map_target = process_multi_label_for_map(
                out,
                target,
                threshold=0.2,
            )
            batch_eval = self.train_metrics(map_pred, map_target)

        metrics = {
            "train_map": batch_eval["train_map"],
            "train_map_50": batch_eval["train_map_50"],
            "train_loss": loss,
        }

        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=False,
            batch_size=batch_size,
            prog_bar=True,
        )
        return loss

    def validation_step(self, batch, batch_idx):
        inp, target = batch
        batch_size = inp['pixel_values'].shape[0]

        with torch.autocast(str(self.device)):
            out = self.model(**inp)

            out = {
                "pred_logits": out.logits,
                "pred_bbox": out.pred_boxes,
            }

            val_loss = self.loss_fcn(out, target)

            map_pred, map_target = process_multi_label_for_map(
                out,
                target,
                threshold=0.2,
            )
            batch_eval = self.val_metrics(map_pred, map_target)

        metrics = {
            "val_map": batch_eval["val_map"],
            "val_map_50": batch_eval["val_map_50"],
            "val_loss": val_loss,
        }

        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
            prog_bar=True,
        )

    def test_step(self, batch, batch_idx):
        inp, target = batch

        batch_size = inp['pixel_values'].shape[0]

        with torch.autocast(str(self.device)):
            out = self.model(**inp)

            out = {"pred_logits": out.logits, "pred_bbox": out.pred_boxes}

            test_loss = self.loss_fcn(out, target)

            map_pred, map_target = process_multi_label_for_map(
                out,
                target,
                threshold=0.2,
            )
            batch_eval = self.test_metrics(map_pred, map_target)

        metrics = {
            "test_map": batch_eval["test_map"],
            "test_map_50": batch_eval["test_map_50"],
            "test_loss": test_loss,
        }

        self.log_dict(
            metrics,
            on_step=True,
            on_epoch=True,
            batch_size=batch_size,
            prog_bar=True,
        )

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=1e-5)
        return optimizer

# CELU maybe for normaliz