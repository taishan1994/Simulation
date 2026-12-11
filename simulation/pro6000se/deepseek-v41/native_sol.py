"""Run checked-in AISimulate's DeepSeek-V4.1 operator SOL on PRO 6000 SE."""

from functools import lru_cache
from pathlib import Path


PCIE_BYTES_PER_S = 64e9
TP = 4
HIDDEN = 5120
LAYERS = 40
DMA_MIN_BYTES = 6 * 1024**2


class Sol:
    def __init__(self, root):
        import aisim_core
        from aisim_core.sdk import ForwardPassPerfModelConfig, RustForwardPassPerfModel
        system = "rtx_pro_6000_server"
        filename = system + ".yaml"
        systems = Path(aisim_core.__file__).resolve().parent / "systems"
        yaml = (systems / filename).read_text(encoding="utf-8")
        yaml = yaml.replace("1792000000000", "1597000000000", 1)
        yaml = yaml.replace("gpu:\n", "gpu:\n  fp32_flops: 120000000000000\n", 1)
        (Path(root) / filename).write_text(yaml, encoding="utf-8")
        for phase in ("prefill", "decode"):
            cfg = ForwardPassPerfModelConfig(
                model="deepseek-ai/DeepSeek-V4.1-Flash", system=system,
                backend="vllm", worker_type=phase, backend_version="0.1.dev21832+g54e054785",
                tp=TP, moe_tp_size=TP, moe_ep_size=1, estimation_mode="op_level",
                database_mode="SOL", systems_paths=(str(root),),
                gemm_quant_mode="fp8_block", moe_quant_mode="w4a8_mxfp4_mxfp8",
                fmha_quant_mode="fp8", kvcache_quant_mode="fp8", comm_quant_mode="half",
            )
            setattr(self, phase, RustForwardPassPerfModel.best_available(cfg))

    @lru_cache(maxsize=None)
    def prefill_ms(self, prompt, chunk=8192, dma=False):
        latency = 0.0
        for prefix in range(0, prompt, chunk):
            stop = min(prompt, prefix + chunk)
            latency += self.prefill.predict_prefill_latency(1, stop, prefix)
            elements = (stop - prefix) * HIDDEN
            if dma and 2 * elements >= DMA_MIN_BYTES:
                # Only the two hidden-size reductions per decoder layer.
                # Keep AISim's ring/link assumption and replace BF16 with
                # INT8 plus one BF16 scale per 32 values.
                saved = elements * (2 - (1 + 2 / 32))
                latency -= 2 * LAYERS * (2 * (TP - 1) / TP) * saved / PCIE_BYTES_PER_S * 1000
        return latency

    @lru_cache(maxsize=None)
    def decode_ms(self, batch, context):
        return self.decode.predict_decode_latency_total(batch, batch * context)
