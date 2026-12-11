from pathlib import Path
from ovrhdet.models.custom_owlv2.modeling_owlv2 import Owlv2ForObjectDetection

HERE = Path(__file__).resolve().parent

if __name__ == '__main__':
    model = Owlv2ForObjectDetection.from_pretrained('google/owlv2-base-patch16')

    model.save_pretrained(HERE.joinpath('custom_owlv2-base-patch16_base'))
    model.owlv2.vision_model.save_pretrained(
        HERE.joinpath('custom_owlv2-base-patch16_backbone'),
    )
