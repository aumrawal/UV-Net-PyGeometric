"""
Per-face machining-feature prediction for a single STEP file with a trained UV-Net checkpoint.

    python demo/infer.py part.step --checkpoint results/mfcadpp/<run>/best.pt

Prints one line per B-rep face: index, predicted class and confidence. The app in demo/app.py uses
`Predictor` the same way and then draws the result.
"""
import argparse
import pathlib
import sys
from dataclasses import dataclass

import numpy as np
import torch
from torch_geometric.data import Data

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "process"))

from datasets.mfcadpp import MFCADPP_CLASSES  # noqa: E402
from step_to_pyg import build_graph, read_step_with_labels  # noqa: E402
from uvnet_pyg.models import UVNetSegmenter  # noqa: E402

# Readable names for the 25 MFCAD++ classes, in label order
CLASS_NAMES = [
    "Chamfer", "Through hole", "Triangular passage", "Rectangular passage", "6-sided passage",
    "Triangular through slot", "Rectangular through slot", "Circular through slot",
    "Rectangular through step", "2-sided through step", "Slanted through step", "O-ring",
    "Blind hole", "Triangular pocket", "Rectangular pocket", "6-sided pocket", "Circular end pocket",
    "Rectangular blind slot", "Vertical circular end blind slot", "Horizontal circular end blind slot",
    "Triangular blind step", "Circular blind step", "Rectangular blind step", "Round", "Stock",
]
assert len(CLASS_NAMES) == len(MFCADPP_CLASSES)


@dataclass
class Prediction:
    solid: object          # occwl Solid, in the STEP file's own coordinates
    faces: list            # occwl Face per graph node, in node order
    probs: np.ndarray      # num_faces x num_classes softmax probabilities
    labels: np.ndarray     # num_faces ground-truth labels from the file, -1 where absent

    @property
    def pred(self):
        return self.probs.argmax(1)

    @property
    def confidence(self):
        return self.probs.max(1)

    @property
    def has_labels(self):
        return bool((self.labels >= 0).all())


def to_model_input(data):
    """Same tensor layout as datasets/mfcadpp.py: channels-first grids and a single-graph batch."""
    out = Data(edge_index=data.edge_index, num_nodes=data.num_nodes)
    out.x = data.x.float().permute(0, 3, 1, 2).contiguous()          # F x 7 x U x V
    out.edge_attr = data.edge_attr.float().permute(0, 2, 1).contiguous()  # E x 6 x U
    out.batch = torch.zeros(data.num_nodes, dtype=torch.long)
    out.num_graphs = 1
    return out


class Predictor:
    def __init__(self, checkpoint, device="cpu"):
        ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
        self.num_classes = ckpt["num_classes"]
        if self.num_classes != len(CLASS_NAMES):
            raise ValueError(f"Checkpoint has {self.num_classes} classes; this demo expects the 25 MFCAD++ classes")
        self.device = torch.device(device)
        self.model = UVNetSegmenter(num_classes=self.num_classes).to(self.device)
        self.model.load_state_dict(ckpt["model"])
        self.model.eval()
        self.epoch = ckpt.get("epoch")

    @torch.no_grad()
    def predict(self, step_path):
        solid, labels = read_step_with_labels(step_path)
        faces = []
        data = build_graph(solid, labels, 10, 10, 10, require_labels=False, faces_out=faces)
        batch = to_model_input(data).to(self.device)
        logits = self.model(batch)
        probs = torch.softmax(logits, dim=1).cpu().numpy()
        labels = data.y.numpy().copy()
        labels[(labels < 0) | (labels >= self.num_classes)] = -1   # other exporters may name faces with numbers
        return Prediction(solid=solid, faces=faces, probs=probs, labels=labels)


def main():
    p = argparse.ArgumentParser("Predict machining features for one STEP file")
    p.add_argument("step", type=str)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    result = Predictor(args.checkpoint, args.device).predict(args.step)
    for i, (c, conf) in enumerate(zip(result.pred, result.confidence)):
        truth = f"  (file label: {CLASS_NAMES[result.labels[i]]})" if result.labels[i] >= 0 else ""
        print(f"face {i:3d}  {CLASS_NAMES[c]:36s} {conf:6.1%}{truth}")
    if result.has_labels:
        print(f"Accuracy against the labels in the file: {(result.pred == result.labels).mean():.1%}")


if __name__ == "__main__":
    main()
