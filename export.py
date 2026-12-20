"""Exporta o Chronos-Bolt-Tiny (Amazon, Apache-2.0) para ONNX, para prever sem PyTorch.

    python export.py      (precisa de requirements-export.txt)

Gera model/chronos-bolt-tiny-int8.onnx (pesos em 8 bits: 9 MB em vez de 35, mesmo erro):
  entrada "context" [lote, 1024] com o histórico de preços (NaN à esquerda quando a série é mais curta)
  saída "quantiles" [lote, 9, 64]: quantis 10%..90% dos próximos 64 passos, já na escala do preço.
"""

import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
from chronos import BaseChronosPipeline

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "model" / "chronos-bolt-tiny-int8.onnx"
CONTEXT = 1024  # ~4 anos de pregões; múltiplo do tamanho de patch (16)


def onnx_safe_norm(self, x, loc_scale=None):
    """InstanceNorm do Chronos-Bolt sem torch.nanmean, que o exportador ONNX não suporta. Mesma conta."""
    x = x.to(torch.float32)
    if loc_scale is None:
        valid = ~torch.isnan(x)
        count = valid.sum(dim=-1, keepdim=True).clamp(min=1)
        filled = torch.where(valid, x, torch.zeros_like(x))
        loc = filled.sum(dim=-1, keepdim=True) / count
        var = torch.where(valid, (x - loc).square(), torch.zeros_like(x)).sum(dim=-1, keepdim=True) / count
        scale = var.sqrt()
        scale = torch.where(scale == 0, torch.full_like(scale, self.eps), scale)
    else:
        loc, scale = loc_scale
    scaled = (x - loc) / scale
    if self.use_arcsinh:
        scaled = torch.arcsinh(scaled)
    return scaled, (loc, scale)


def onnx_safe_patch(self, x):
    """Patch do Chronos-Bolt sem unfold: o exportador ONNX troca os eixos do unfold. Com passo = tamanho e
    contexto múltiplo de 16 (sempre aqui), cortar em blocos é só um reshape."""
    assert self.patch_stride == self.patch_size and x.shape[-1] % self.patch_size == 0
    return x.reshape(*x.shape[:-1], -1, self.patch_size)


def cast_embedding_ids(path):
    """O Chronos cria os ids de token (registro e início do decoder) com torch.full(..., inteiro) sem dtype;
    no rastreamento eles saem float e o ONNX fica inválido (Gather com índice float). Põe um Cast int64 antes."""
    model = onnx.load(str(path))
    graph = model.graph
    nodes = []
    for node in graph.node:
        if node.op_type == "Gather" and ("/shared/" in node.name or "/embed_tokens/" in node.name):
            cast_out = node.input[1] + "_int64"
            nodes.append(helper.make_node("Cast", [node.input[1]], [cast_out], to=TensorProto.INT64, name=node.name + "_cast"))
            node.input[1] = cast_out
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model)
    onnx.save(model, str(path))


class Quantiles(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, context):
        return self.model(context).quantile_preds


def main():
    pipe = BaseChronosPipeline.from_pretrained("amazon/chronos-bolt-tiny", device_map="cpu", torch_dtype=torch.float32)
    wrapper = Quantiles(pipe.model).eval()

    # Série de teste com NaN à esquerda, como model.py manda quando há pouco histórico
    rng = np.random.default_rng(0)
    series = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, CONTEXT)))
    series[:300] = np.nan
    sample = torch.tensor(np.stack([series, series * 2]), dtype=torch.float32)

    with torch.no_grad():
        expected = wrapper(sample).numpy()  # com a normalização original do Chronos
    norm = pipe.model.instance_norm
    norm.forward = onnx_safe_norm.__get__(norm)
    patch = pipe.model.patch
    patch.forward = onnx_safe_patch.__get__(patch)

    full = Path(tempfile.mkdtemp()) / "chronos-bolt-tiny.onnx"
    torch.onnx.export(
        wrapper, (sample,), str(full), input_names=["context"], output_names=["quantiles"],
        dynamic_axes={"context": {0: "batch"}, "quantiles": {0: "batch"}}, opset_version=17, dynamo=False,
    )
    cast_embedding_ids(full)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(str(full), str(OUT), weight_type=QuantType.QInt8)

    got = ort.InferenceSession(str(OUT)).run(None, {"context": sample.numpy()})[0]
    diff = np.mean(np.abs(got - expected) / np.abs(expected))
    assert got.shape == (2, 9, 64) and diff < 0.02, diff  # 8 bits: diferença média de décimos de %
    print(f"salvo em {OUT} ({OUT.stat().st_size / 1e6:.1f} MB), diferença média para o PyTorch: {diff:.2%}")


if __name__ == "__main__":
    main()
