"""Export the checkpoint to ONNX for fast CPU inference / deployment.

Usage:
    python scripts/export_onnx.py [--checkpoint models/checkpoints/best.pt]
"""

import _bootstrap  # noqa: F401

import argparse
from pathlib import Path

import torch
from torch import nn

from sneakcheck.models.network import load_checkpoint


class ExportWrapper(nn.Module):
    """Output: calibrated counterfeit probability (B,) + model probabilities."""

    def __init__(self, model, temperature: float):
        super().__init__()
        self.model = model
        self.temperature = temperature

    def forward(self, x):
        auth_logits, model_logits = self.model(x)
        fake_prob = torch.softmax(auth_logits / self.temperature, dim=1)[:, 1]
        if model_logits is None:
            return fake_prob
        return fake_prob, torch.softmax(model_logits, dim=1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="models/checkpoints/best.pt")
    parser.add_argument("--out", default="models/checkpoints/sneakcheck.onnx")
    args = parser.parse_args()

    model, payload = load_checkpoint(args.checkpoint)
    wrapper = ExportWrapper(model, payload.get("temperature", 1.0)).eval()
    size = payload.get("image_size", 224)
    dummy = torch.randn(1, 3, size, size)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    outputs = ["fake_prob"] + (["model_probs"] if model.model_head else [])
    torch.onnx.export(wrapper, dummy, str(out_path),
                      input_names=["image"], output_names=outputs,
                      dynamic_axes={"image": {0: "batch"}},
                      opset_version=17)
    print(f"ONNX export: {out_path}")
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(out_path))
        res = sess.run(None, {"image": dummy.numpy()})
        print(f"onnxruntime check OK — fake_prob={float(res[0][0]):.3f}")
    except ImportError:
        print("(pip install onnxruntime to verify the export)")


if __name__ == "__main__":
    main()
