# -- Code by Gemini https://share.gemini.google/fhGQHcu7SJ38

import torch
import torch.nn as nn
from transformers import PreTrainedConfig
from transformers.modeling_utils import PreTrainedModel

from huggingface_hub.dataclasses import strict

from ovrhdet.models.custom_owlv2.configuration_owlv2 import Owlv2Config
from ovrhdet.utils.losses import HungarianLoss
from ovrhdet.models.config.loaders import load_local_owlv2_model, load_local_owlv2_vision_backbone


@strict
class FrozenBackboneWithOwlv2HeadsConfig(PreTrainedConfig):
    model_type = "frozen_backbone_with_owlv2"
    sub_configs_defaults = {
        "owlv2_config": Owlv2Config,
    }

    owlv2_config: dict | PreTrainedConfig | None = None

    def __init__(
        self,
        backbone_name: str = "custom_owlv2-base-patch16_backbone",
        owl_name: str = "custom_owlv2-base-patch16_base",
        backbone_hidden_size: int = 768,
        has_cls_token: bool = True,
        lr: float = 5e-5,
        weight_decay: float = 1e-2,
        class_cost_coeff: float = 1.0,
        giou_cost_coeff: float = 1.0,
        l1_cost_coeff: float = 1.0,
        class_loss_coeff: float = 1.0,
        giou_loss_coeff: float = 1.0,
        l1_loss_coeff: float = 1.0,
        focal_alpha: float = 0.3,
        focal_gamma: float = 2.0,
        **kwargs,
    ):
        super().__init__(**kwargs)

        self.backbone_name = backbone_name
        self.owl_name = owl_name
        self.backbone_hidden_size = backbone_hidden_size
        self.has_cls_token = has_cls_token
        self.lr = lr
        self.weight_decay = weight_decay

        # HungarianLoss configuration
        # Cost matrix parameters
        self.class_cost_coeff = class_cost_coeff
        self.giou_cost_coeff = giou_cost_coeff
        self.l1_cost_coeff = l1_cost_coeff

        # Loss parameters
        self.class_loss_coeff = class_loss_coeff
        self.giou_loss_coeff = giou_loss_coeff
        self.l1_loss_coeff = l1_loss_coeff

        # Focal loss parameters
        self.focal_alpha = focal_alpha
        self.focal_gamma = focal_gamma


class FrozenBackboneWithOwlv2Heads(PreTrainedModel):
    config: FrozenBackboneWithOwlv2HeadsConfig

    def __init__(
        self,
        config: FrozenBackboneWithOwlv2HeadsConfig,
    ):
        super().__init__(config)

        owl = load_local_owlv2_model(config.owl_name)

        self.owl_config = owl.config
        self.has_cls_token = config.has_cls_token

        self.loss_fcn = HungarianLoss(
            class_cost_w=self.config.class_cost_coeff,
            giou_cost_w=self.config.giou_cost_coeff,
            l1_cost_w=self.config.l1_cost_coeff,
            focal_alpha=self.config.focal_alpha,
            focal_gamma=self.config.focal_gamma,
            class_loss_w=self.config.class_loss_coeff,
            giou_loss_w=self.config.giou_loss_coeff,
            l1_loss_w=self.config.l1_loss_coeff,
        )

        # 1. Frozen vision backbone
        self.backbone = load_local_owlv2_vision_backbone(config.backbone_name)
        for param in self.backbone.parameters():
            param.requires_grad = False
        self.backbone.eval()

        # 2. Reuse OWLv2 text encoder & heads (trainable)
        self.text_model = owl.owlv2.text_model
        self.text_projection = owl.owlv2.text_projection
        self.class_head = owl.class_head
        self.box_head = owl.box_head
        self.objectness_head = owl.objectness_head

        self.sigmoid = nn.Sigmoid()

        self.box_bias = owl.box_bias

        owl_vision_dim = self.owl_config.vision_config.hidden_size

        if config.backbone_hidden_size == owl_vision_dim:
            self.backbone_layer_norm = owl.owlv2.vision_model.post_layernorm
        else:
            self.backbone_layer_norm = nn.LayerNorm(
                config.backbone_hidden_size,
                eps=self.owl_config.vision_config.layer_norm_eps
            )

        self.layer_norm = owl.layer_norm

        self.patch_proj = (
            nn.Identity()
            if config.backbone_hidden_size == owl_vision_dim
            else nn.Linear(config.backbone_hidden_size, owl_vision_dim)
        )

    def train(self, mode: bool = True):
        super().train(mode)
        # Keep frozen backbone in eval mode
        self.backbone.eval()
        return self

    def encode_patches(self, pixel_values: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            outputs = self.backbone(pixel_values=pixel_values)

        image_embeds = outputs.last_hidden_state
        image_embeds = self.backbone_layer_norm(image_embeds)

        if self.has_cls_token:
            class_token_out = torch.broadcast_to(
                image_embeds[:, :1, :],
                image_embeds[:, :-1].shape
            )

            # Merge image embedding with class tokens
            image_embeds = image_embeds[:, 1:, :] * class_token_out

        image_embeds = self.patch_proj(image_embeds)
        image_embeds = self.layer_norm(image_embeds)

        return image_embeds

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ):
        batch_size = pixel_values.shape[0]
        device = pixel_values.device

        patch_embeds = self.encode_patches(pixel_values)

        text_outputs = self.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        text_embeds = self.text_projection(text_outputs.pooler_output)
        text_embeds_norm = text_embeds / torch.linalg.norm(
            text_embeds,
            ord=2,
            dim=-1,
            keepdim=True
        )

        # Reshape from [batch_size * max_text_queries, hidden_dim] -> [batch_size, max_text_queries, hidden_dim]
        max_text_queries = input_ids.shape[0] // batch_size
        text_embeds_norm = text_embeds_norm.reshape(
            batch_size,
            max_text_queries,
            text_embeds_norm.shape[-1]
        )

        input_ids = input_ids.reshape(batch_size, max_text_queries, input_ids.shape[-1])
        query_mask = input_ids[..., 0] > 0

        pred_boxes = self.box_head(patch_embeds)
        pred_boxes += self.box_bias.to(device=device)
        pred_boxes = self.sigmoid(pred_boxes)

        objectness_logits = self.objectness_head(patch_embeds.detach())[..., 0]

        pred_logits, _ = self.class_head(patch_embeds, text_embeds_norm, query_mask)

        return {
            "pred_logits": pred_logits,
            "pred_bbox": pred_boxes,
            "objectness_logits": objectness_logits,
        }

# -- /Code by Gemini https://share.gemini.google/fhGQHcu7SJ38
