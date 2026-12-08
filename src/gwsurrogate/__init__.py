"""Neural surrogate and latent-space inverse modelling for 2-D steady groundwater flow."""

from .models import EDCNN, DualDecoderCNN, count_parameters, load_dual_decoder, load_edcnn

__all__ = ["EDCNN", "DualDecoderCNN", "count_parameters", "load_edcnn", "load_dual_decoder"]
__version__ = "1.0.0"
