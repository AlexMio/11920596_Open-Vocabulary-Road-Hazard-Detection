from importlib.resources import as_file, files
from transformers import AutoProcessor


def load_local_owlv2_processor():
    processor_dir = files(__package__).joinpath("custom_owlv2-base-patch16_processor")
    with as_file(processor_dir) as local_dir:
        return AutoProcessor.from_pretrained(local_dir, local_files_only=True)
