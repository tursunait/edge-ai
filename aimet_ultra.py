"""AIMET quantized-module definitions for Ultralytics leaf modules AIMET does not know."""
import torch
from aimet_torch.nn import QuantizationMixin
from ultralytics.nn.modules.conv import Concat

@QuantizationMixin.implements(Concat)
class QuantizedConcat(QuantizationMixin, Concat):
    def __quant_init__(self):
        super().__quant_init__()
        self.input_quantizers = torch.nn.ModuleList([None])
        self.output_quantizers = torch.nn.ModuleList([None])
    def forward(self, x):
        ret = super().forward(x)
        if self.output_quantizers[0]:
            ret = self.output_quantizers[0](ret)
        return ret
