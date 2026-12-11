from pathlib import Path

from transformers import AutoProcessor
from ovrhdet.models.custom_owlv2.modeling_owlv2 import (
    Owlv2ForObjectDetection,
    Owlv2VisionTransformer
)


HERE = Path(__file__).resolve().parent


def load_local_owlv2_model(
    model_path: str = "custom_owlv2-base-patch16_base",
) -> Owlv2ForObjectDetection:
    """
    Loads the custom OWLv2 model locally with original configurations.
    :param model_path: The path to the configuration directory relative to this file
                       path.
    :return: OWLv2 model.
    """
    model_dir = HERE.joinpath(model_path)
    return Owlv2ForObjectDetection.from_pretrained(model_dir, local_files_only=True)


def load_local_owlv2_vision_backbone(
    model_path: str = "custom_owlv2-base-patch16_backbone",
) -> Owlv2VisionTransformer:
    """
    Loads the custom OWLV2 vision backbone locally with original configurations.

    :param model_path: The path to the configuration directory relative to this file
                       path.
    :return: OWLv2 model.
    """
    model_dir = HERE.joinpath(model_path)
    return Owlv2VisionTransformer.from_pretrained(model_dir, local_files_only=True)


def load_local_owlv2_processor(
    processor_path: str = "custom_owlv2-base-patch16_processor",
):
    """
    Loads the original OWLv2 processor locally with original configurations.
    :param processor_path: The path to the configuration directory relative to this file
                           path.
    :return: OWLv2 processor.
    """
    proc_dir = HERE.joinpath(processor_path)
    return AutoProcessor.from_pretrained(proc_dir, local_files_only=True)
