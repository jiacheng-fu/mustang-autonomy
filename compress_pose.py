"""How small can the car finder get? Three ways of shrinking it, measured on a session it never saw.

    python compress_pose.py data/calib/auto_*/frames --test _1258 --empty data/frames/background*.png

1. Narrower copies, trained from the labels alone and again with the full-size
   network as a teacher (distillation).
2. Pruning: the smallest weights of the full-size network set to zero, then a
   short retraining.
3. Quantization: 8-bit integers in place of 32-bit floats, through ONNX Runtime.

Speed is always measured the same way: ONNX Runtime on the CPU, four threads,
one 640x360 frame at a time, which is how it would run next to the car.
Writes the networks and results.json to data/models/compression/, and the
table and chart to docs/compression.md and docs/compression.png.
"""
import argparse
import gzip
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils import prune

import train_pose
from mustang.posenet import HALF, PoseNet, decode

OUT = Path("data/models/compression")
SHAPE = (1, 3, 360, 640)


def weights_kb(net):
    """Size of the saved weights, and the same gzipped (zeros from pruning compress away)."""
    buf = io.BytesIO()
    torch.save(net.state_dict(), buf)
    return len(buf.getvalue()) / 1024, len(gzip.compress(buf.getvalue())) / 1024


def export(net, path):
    net = net.cpu().eval()
    torch.onnx.export(net, torch.rand(SHAPE), str(path), input_names=["frame"], output_names=["map"],
                      opset_version=17, dynamo=False)


def session(path, threads=4):
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def cpu_ms(path, runs=40):
    s = session(path)
    x = np.random.rand(*SHAPE).astype(np.float32)
    for _ in range(5):
        s.run(None, {"frame": x})
    began = time.perf_counter()
    for _ in range(runs):
        s.run(None, {"frame": x})
    return (time.perf_counter() - began) / runs * 1000


def score_onnx(path, images, poses, every=2):
    """Accuracy of an exported network, run by ONNX Runtime (needed for the 8-bit ones)."""
    s = session(path)
    conf, ex, eh = [], [], []
    for i in range(0, len(images), every):
        x = images[i].permute(2, 0, 1)[None].contiguous().float().numpy() / 255
        c, px, py, hd = decode(torch.from_numpy(s.run(None, {"frame": x})[0]))
        p = poses[i]
        conf.append(c.item())
        ex.append(float(torch.hypot(px - p[0], py - p[1])) * HALF)
        d = hd - p[2]
        eh.append(float(torch.atan2(torch.sin(d), torch.cos(d)).abs().rad2deg()))
    return train_pose.summary(np.array(conf), np.array(ex), np.array(eh))


def quantize(path, out, images):
    """8-bit weights and activations, with ranges measured on 200 training frames."""
    from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static

    class Frames(CalibrationDataReader):
        def __init__(self):
            pick = torch.linspace(0, len(images) - 1, 200).long()
            self.it = iter([{"frame": images[i].permute(2, 0, 1)[None].contiguous().float().cpu().numpy() / 255}
                            for i in pick])

        def get_next(self):
            return next(self.it, None)

    quantize_static(str(path), str(out), Frames(), quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--test", default="", help="folders containing this text are held out for scoring")
    ap.add_argument("--empty", nargs="*", default=[])
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--widths", type=int, nargs="+", default=[48, 24, 12])
    ap.add_argument("--retime", action="store_true",
                    help="only measure the saved networks' speed again (on an idle machine) and redraw")
    args = ap.parse_args()
    if args.retime:
        rows = json.load(open(OUT / "results.json"))
        if args.folders:
            # Also make 8-bit copies of the plainly trained narrower networks, if they are missing.
            held = [f for f in args.folders if args.test and args.test in f]
            images = torch.from_numpy(train_pose.load([f for f in args.folders if f not in held])[0])
            ti, tp = (torch.from_numpy(v) for v in train_pose.load(held))
            for r in list(rows):
                out = OUT / f"{r['name']}_int8.onnx"
                if r["kind"] == "narrower" and not out.exists():
                    quantize(OUT / f"{r['name']}.onnx", out, images)
                    rows.append({"name": f"{r['name']}_int8", "kind": "8-bit", "note": "", "ms": 0.0,
                                 "file_kb": out.stat().st_size / 1024, **score_onnx(out, ti, tp)})
        for r in rows:
            r["ms"] = min(cpu_ms(OUT / f"{r['name']}.onnx") for _ in range(3))
            print(f"{r['name']:28s} {r['ms']:6.2f} ms  pos {r['pos_95']:.1f} px  heading {r['heading_90']:.1f} deg", flush=True)
        json.dump(rows, open(OUT / "results.json", "w"), indent=1)
        return report(rows)
    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    OUT.mkdir(parents=True, exist_ok=True)

    held = [f for f in args.folders if args.test in f]
    images, poses = train_pose.load([f for f in args.folders if f not in held])
    empty = train_pose.load_empty(args.empty, images.shape[1:3])
    images = torch.from_numpy(np.concatenate([images, empty])).to(device)
    poses = torch.from_numpy(np.concatenate([poses, np.full((len(empty), 3), np.nan, np.float32)])).to(device)
    ti, tp = (torch.from_numpy(v) for v in train_pose.load(held))
    print(f"{len(images)} training frames, {len(ti)} held out, on {device}", flush=True)
    quiet = lambda *a, **k: None
    rows = []

    def record(name, kind, net, path=None, onnx_scored=False, note=""):
        """Measure one network and add it to the table. path: an already exported .onnx file."""
        net = net.cpu().eval() if net is not None else None
        if path is None:
            path = OUT / f"{name}.onnx"
            export(net, path)
            torch.save(net.state_dict(), OUT / f"{name}.pt")
        if onnx_scored:
            acc = score_onnx(path, ti, tp)
        else:
            acc = train_pose.summary(*train_pose.score(net.to(device), ti, tp, device))
        row = {"name": name, "kind": kind, "note": note, "ms": cpu_ms(path),
               "file_kb": Path(path).stat().st_size / 1024, **acc}
        if net is not None:
            row["params"] = sum(p.numel() for p in net.parameters())
            row["nonzero"] = int(sum((p != 0).sum() for p in net.parameters()))
            row["weights_kb"], row["weights_gz_kb"] = weights_kb(net)
        rows.append(row)
        print(f"{name:28s} {row['ms']:6.1f} ms  {row['file_kb']:7.0f} kB  found {row['found']:.1%}  "
              f"pos {row['pos_median']:.1f}/{row['pos_95']:.1f} px  heading {row['heading_median']:.1f}/"
              f"{row['heading_90']:.1f} deg", flush=True)
        json.dump(rows, open(OUT / "results.json", "w"), indent=1)
        return path

    # The full-size network: the reference, and the teacher for the smaller ones.
    teacher = train_pose.fit(PoseNet(96), images, poses, args.epochs, 64, device, log=quiet)
    full = record("width96", "full size", teacher)
    teacher_state = {k: v.clone() for k, v in teacher.state_dict().items()}

    # 1. Narrower copies, without and with the teacher.
    small = {}
    for width in args.widths:
        net = train_pose.fit(PoseNet(width), images, poses, args.epochs, 64, device, log=quiet)
        record(f"width{width}", "narrower", net)
        teacher.load_state_dict(teacher_state)
        net = train_pose.fit(PoseNet(width), images, poses, args.epochs, 64, device, teacher=teacher.to(device),
                             log=quiet)
        small[width] = record(f"width{width}_distilled", "narrower, distilled", net)

    # 2. Pruning the full-size network: zero the smallest weights everywhere, retrain briefly.
    for share in (0.5, 0.75, 0.9):
        net = PoseNet(96)
        net.load_state_dict(teacher_state)
        convs = [(m, "weight") for m in net.modules() if isinstance(m, torch.nn.Conv2d)]
        prune.global_unstructured(convs, prune.L1Unstructured, amount=share)
        net = train_pose.fit(net, images, poses, 8, 64, device, log=quiet)
        for m, name in convs:
            prune.remove(m, name)
        record(f"width96_pruned{int(share * 100)}", "pruned", net, note=f"{int(share * 100)}% of weights zero")

    # 3. Eight-bit integers, for the full-size network and each distilled one.
    for name, path in [("width96", full)] + [(f"width{w}_distilled", p) for w, p in small.items()]:
        out = OUT / f"{name}_int8.onnx"
        quantize(path, out, images)
        record(f"{name}_int8", "8-bit", None, path=out, onnx_scored=True)

    report(rows)


def report(rows):
    """docs/compression.md (table) and docs/compression.png (accuracy against speed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lines = ["| Network | CPU time per frame | File | Car found | Position, median / 95% | Heading, median / 90% |",
             "|---|---|---|---|---|---|"]
    for r in rows:
        size = f"{r['file_kb']:.0f} kB" + (f" ({r['weights_gz_kb']:.0f} kB zipped)" if r["kind"] == "pruned" else "")
        lines.append(f"| {r['name']} | {r['ms']:.1f} ms | {size} | {r['found']:.1%} | "
                     f"{r['pos_median']:.1f} / {r['pos_95']:.1f} px | "
                     f"{r['heading_median']:.1f} / {r['heading_90']:.1f} deg |")
    Path("docs/compression_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")

    colours = {"full size": "#222222", "narrower": "#9aa5b1", "narrower, distilled": "#1f77b4",
               "pruned": "#d98a00", "8-bit": "#c0392b"}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, key, label in ((axes[0], "pos_95", "Position: 95% of frames within (px)"),
                           (axes[1], "heading_90", "Heading: 90% of frames within (degrees)")):
        for kind, colour in colours.items():
            pts = [r for r in rows if r["kind"] == kind and r["found"] > 0.5]
            ax.scatter([r["ms"] for r in pts], [r[key] for r in pts], color=colour, label=kind, s=46, zorder=3)
            for r in pts:
                ax.annotate(r["name"].replace("_distilled", "").replace("width", "w").replace("_int8", "")
                            .replace("_pruned", " p"), (r["ms"], r[key]), textcoords="offset points",
                            xytext=(5, 4), fontsize=7.5, color=colour)
        ax.set_xlabel("CPU time per frame (ms), ONNX Runtime, 4 threads")
        ax.set_ylabel(label)
        ax.set_xscale("log")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle("Car finder: error on an unseen session against speed (lower left is better)", fontsize=10.5)
    fig.tight_layout()
    fig.savefig("docs/compression.png", dpi=140)


if __name__ == "__main__":
    main()
