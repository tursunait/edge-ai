"""Inspect AIMET weight quantizer shapes: per-tensor = 1 scale, per-channel = 1 scale per output channel."""
import warnings, torch; warnings.filterwarnings("ignore")
from pathlib import Path
import aimet_torch, aimet_ultra
from aimet_torch.quantsim import QuantizationSimModel
from aimet_torch.common.defs import QuantScheme
from quant_robustness import load_detector
net, _ = load_detector("yolov9t_squirrel_best.pt")
htp = str(Path(aimet_torch.__file__).parent / "common" / "quantsim_config" / "htp_quantsim_config_v75.json")
for name, cfg in [("default", None), ("htp_v75", htp)]:
    sim = QuantizationSimModel(net, dummy_input=torch.rand(1,3,416,416), quant_scheme=QuantScheme.post_training_tf_enhanced,
                               default_param_bw=4, default_output_bw=8, config_file=cfg)
    shapes = {}
    for mname, m in sim.model.named_modules():
        pq = getattr(m, "param_quantizers", None)
        if pq is not None and "weight" in pq and pq["weight"] is not None:
            shapes[mname] = tuple(pq["weight"].shape)
    per_ch = sum(1 for s in shapes.values() if len(s) and max(s) > 1)
    print(name, "weight quantizers:", len(shapes), "per-channel:", per_ch, "example:", list(shapes.items())[:2])
