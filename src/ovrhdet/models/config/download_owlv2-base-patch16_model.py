from ovrhdet.models.config.fetch_dir import fetch_dir
# from transformers import Owlv2ForObjectDetection
from ovrhdet.models.custom_owlv2.modeling_owlv2 import Owlv2ForObjectDetection


if __name__ == '__main__':
    model = Owlv2ForObjectDetection.from_pretrained('google/owlv2-base-patch16')

    with fetch_dir('custom_owlv2-base-patch16_base') as local_dir:
        model.save_pretrained(local_dir)
