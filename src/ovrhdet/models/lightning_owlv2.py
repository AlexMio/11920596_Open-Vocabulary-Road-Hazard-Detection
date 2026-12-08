import torch
from torch import optim
import lightning as L

from ovrhdet.models.config.loaders import load_local_owlv2_model
from ovrhdet.utils.losses import HungarianLoss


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
            class_cost_w=0.5,
            giou_cost_w=0.5,
            l1_cost_w=0.5,
            focal_alpha=0.5,
            focal_gamma=0.5,
            class_loss_w=0.5,
            giou_loss_w=0.5,
            l1_loss_w=0.5
        )

    def training_step(self, batch, batch_idx):
        inp, target = batch
        out = self.model(**inp)

        out = {
            "pred_logits": out.logits,
            "pred_bbox": out.pred_boxes
        }

        loss = self.loss_fcn(out, target)

        self.log("train_loss", loss, batch_size=inp['pixel_values'].shape[0], prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        inp, target = batch
        out = self.model(**inp)

        out = {
            "pred_logits": out.logits,
            "pred_bbox": out.pred_boxes
        }

        val_loss = self.loss_fcn(out, target)
        self.log("val_loss", val_loss, batch_size=inp['pixel_values'].shape[0], prog_bar=True)

    def test_step(self, batch, batch_idx):
        inp, target = batch

        with torch.autocast(str(self.device)):
            out = self.model(**inp)

            out = {"pred_logits": out.logits, "pred_bbox": out.pred_boxes}

            test_loss = self.loss_fcn(out, target)

        self.log("test_loss", test_loss, batch_size=inp['pixel_values'].shape[0], prog_bar=True)

    def configure_optimizers(self):
        optimizer = optim.Adam(self.parameters(), lr=1e-3)
        return optimizer
