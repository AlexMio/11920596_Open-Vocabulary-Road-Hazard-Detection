from importlib.resources import as_file, files
from transformers import AutoProcessor
from ovrhdet.models.custom_owlv2.modeling_owlv2 import Owlv2ForObjectDetection


def load_local_owlv2_model(model_path="custom_owlv2-base-patch16_base"):
    model_dir = files(__package__).joinpath(model_path)
    with as_file(model_dir) as local_dir:
        return Owlv2ForObjectDetection.from_pretrained(local_dir, local_files_only=True)


def load_local_owlv2_processor(processor_path="custom_owlv2-base-patch16_processor"):
    processor_dir = files(__package__).joinpath(processor_path)
    with as_file(processor_dir) as local_dir:
        return AutoProcessor.from_pretrained(local_dir, local_files_only=True)
