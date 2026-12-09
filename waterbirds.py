"""Waterbirds checkpoint experiment. See README.md for the experiment protocol."""

import argparse
import hashlib
import json
import os
import random
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18
from torchvision.transforms import InterpolationMode

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEEDS = (0, 1, 2)
STAGES = (0, 1, 2, 5, 10, 20)
ARMS = ("head", "full")
RATES = (0.001, 0.01)
CORRECTION_EPOCHS = 20
BATCH = 64
GROUPS = (0, 1, 2, 3)  # 2 * y + place, where 1 means water for either field
GROUP_NAMES = ("landbird on land", "landbird on water", "waterbird on land", "waterbird on water")


def fresh_directory(path):
    path.mkdir(parents=True, exist_ok=False)
    return path


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def audit(data, out):
    meta = pd.read_csv(data / "metadata.csv")
    cols = ["img_filename", "y", "place", "split"]
    missing = set(cols) - set(meta.columns)
    if missing:
        raise ValueError(f"Missing metadata columns: {sorted(missing)}")
    meta = meta[cols].copy()
    if meta.isna().any().any() or meta.img_filename.duplicated().any():
        raise ValueError("Expected one complete row per unique image filename.")
    for field, allowed in (("y", {0, 1}), ("place", {0, 1}), ("split", {0, 1, 2})):
        if set(meta[field]) != allowed:
            raise ValueError(f"Unexpected {field} values: {meta[field].unique()}")
        meta[field] = meta[field].astype(int)
    for name in meta.img_filename:
        path = (data / name).resolve()
        if not path.is_relative_to(data) or not path.is_file():
            raise ValueError(f"Missing or invalid image path: {name}")
    meta["group"] = 2 * meta.y + meta.place
    counts = pd.crosstab(meta["split"], meta["group"]).reindex(columns=GROUPS, fill_value=0)
    if counts.min().min() < 2:
        raise ValueError("Each official split must contain all four groups.")
    train = counts.loc[0]
    aligned = (train[0] / (train[0] + train[1]), train[3] / (train[2] + train[3]))
    if any(abs(fraction - 0.95) > 0.02 for fraction in aligned):
        raise ValueError(f"Expected Waterbirds-95 training skew. Observed {aligned}.")

    meta["role"] = meta["split"].map({0: "train", 1: "monitor", 2: "test"})
    val = meta[meta.split == 1]
    quota = int(val.groupby("group").size().min()) // 2
    rng = np.random.default_rng(42)
    for _, group in val.groupby("group", sort=True):
        ids = rng.permutation(group.sort_values("img_filename").index)
        pool = ids[:len(ids) // 2]
        meta.loc[pool, "role"] = "unused"
        meta.loc[pool[:quota], "role"] = "correct"
    dest = fresh_directory(out / "audit")
    counts.columns = GROUP_NAMES
    counts.to_csv(dest / "official_counts.csv")
    role_counts = pd.crosstab(meta.role, meta.group).reindex(columns=GROUPS, fill_value=0)
    role_counts.columns = GROUP_NAMES
    role_counts.to_csv(dest / "role_counts.csv")
    meta.to_csv(dest / "manifest.csv", index=False)
    print(role_counts.to_string())


class Birds(Dataset):
    def __init__(self, data, rows, train=False):
        self.data = data
        self.rows = list(rows[["img_filename", "y", "group"]].itertuples(index=False, name=None))
        steps = [transforms.Resize(256, interpolation=InterpolationMode.BILINEAR),
                 transforms.CenterCrop(224)]
        if train:
            steps.append(transforms.RandomHorizontalFlip())
        steps.extend([transforms.ToTensor(),
                      transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])
        self.transform = transforms.Compose(steps)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        name, label, group = self.rows[index]
        with Image.open(self.data / name) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, label, group, name


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def loader(args, meta, role, *, shuffle=False, seed=0):
    dataset = Birds(args.data, meta[meta.role == role], train=(role == "train"))
    return DataLoader(dataset, batch_size=BATCH, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed),
                      num_workers=args.workers, pin_memory=args.device.type == "cuda")


def make_model(pretrained=False):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


def checkpoint(root, seed, stage):
    return root / f"seed-{seed}" / f"epoch-{stage}.pt"


def save_weights(model, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(model.state_dict(), tmp)
    os.replace(tmp, path)


def restore(path, device):
    model = make_model()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.to(device)


def train_epoch(model, batches, optimizer, device):
    for images, labels, _, _ in batches:
        optimizer.zero_grad(set_to_none=True)
        logits = model(images.to(device))
        loss = nn.functional.cross_entropy(logits, labels.to(device))
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Non-finite training loss.")
        loss.backward()
        optimizer.step()


@torch.inference_mode()
def predict(model, batches, device, seed, stage, arm, rate):
    model.eval()
    rows = []
    for images, labels, groups, names in batches:
        predictions = model(images.to(device)).argmax(1).cpu().tolist()
        rows.extend(zip(names, labels.tolist(), groups.tolist(), predictions))
    frame = pd.DataFrame(rows, columns=["image", "y", "group", "prediction"])
    return frame.assign(seed=seed, stage=stage, arm=arm, head_lr=rate)


def summarize(predictions, weights):
    accuracy = predictions.prediction.eq(predictions.y).groupby(predictions.group).mean()
    n = predictions.groupby("group").size()
    if set(accuracy.index) != set(GROUPS):
        raise ValueError("A group is absent from this evaluation.")
    result = {f"acc_{g}": 100 * accuracy[g] for g in GROUPS}
    result.update({f"n_{g}": int(n[g]) for g in GROUPS})
    land = result["acc_0"] - result["acc_1"]
    water = result["acc_3"] - result["acc_2"]
    return dict(**result, worst=min(result[f"acc_{g}"] for g in GROUPS),
                weighted=100 * float(accuracy.dot(weights)),
                land_gap=land, water_gap=water, gap=(land + water) / 2)


def baseline(args, meta, root, seed, stages):
    seed_all(seed)
    model = make_model(pretrained=True).to(args.device)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0001)
    train = loader(args, meta, "train", shuffle=True, seed=seed)
    monitor = loader(args, meta, "monitor")
    frames = []
    for epoch in range(max(stages) + 1):
        if epoch:
            model.train()
            train_epoch(model, train, opt, args.device)
        if epoch in stages:
            save_weights(model, checkpoint(root, seed, epoch))
        frames.append(predict(model, monitor, args.device, seed, epoch, "baseline", 0.0))
    pd.concat(frames, ignore_index=True).to_csv(root / f"seed-{seed}" / "monitor.csv.gz", index=False)


def fit_dir(root, seed, stage, arm, rate):
    return root / f"seed-{seed}" / f"epoch-{stage}-{arm}-lr-{rate:g}"


def correction(args, meta, root, seed, stage, arm, rate, pilot=False):
    model = restore(checkpoint(root, seed, stage), args.device)
    paired_seed = 1000 + seed * 100 + stage
    seed_all(paired_seed)
    model.fc = nn.Linear(model.fc.in_features, 2).to(args.device)
    backbone = [p for name, p in model.named_parameters() if not name.startswith("fc.")]
    for param in backbone:
        param.requires_grad_(arm == "full")
    # ResNet-18 has no dropout. Eval mode fixes BN buffers and still permits gradients.
    model.eval()
    params = [{"params": model.fc.parameters(), "lr": rate}]
    if arm == "full":
        params.append({"params": backbone, "lr": rate / 10})
    opt = torch.optim.SGD(params, lr=rate, momentum=0.9, weight_decay=0.0001)
    batches = loader(args, meta, "correct", shuffle=True, seed=paired_seed)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()} if pilot else {}
    for _ in range(CORRECTION_EPOCHS):
        train_epoch(model, batches, opt, args.device)
    if pilot:
        changed = {k for k, v in model.state_dict().items() if not torch.equal(v.cpu(), before[k])}
        if "fc.weight" not in changed:
            raise RuntimeError("Pilot found an unchanged classifier.")
        feature_updates = changed - {"fc.weight", "fc.bias"}
        if bool(feature_updates) != (arm == "full"):
            raise RuntimeError(f"Unexpected backbone updates in {arm} arm.")
        if changed.intersection(dict(model.named_buffers())):
            raise RuntimeError("Batch normalization buffers changed during correction.")
    dest = fit_dir(root, seed, stage, arm, rate)
    save_weights(model, dest / "weights.pt")
    frame = predict(model, loader(args, meta, "monitor"), args.device, seed, stage, arm, rate)
    frame.to_csv(dest / "monitor.csv.gz", index=False)
    return frame


def manifest_hash(out):
    return hashlib.sha256((out / "audit" / "manifest.csv").read_bytes()).hexdigest()


def train_matrix(args, meta, weights, pilot):
    # A failed attempt cannot masquerade as a locked, complete experiment.
    root = fresh_directory(args.out / ("pilot" if pilot else "matrix"))
    start = time.monotonic()
    seeds, stages = ((0,), (1,)) if pilot else (SEEDS, STAGES)
    rates = RATES[:1] if pilot else RATES
    manifest_id = manifest_hash(args.out)
    summaries = []
    for seed in seeds:
        baseline(args, meta, root, seed, stages)
        for stage in stages:
            for arm in ARMS:
                for rate in rates:
                    print(f"seed={seed} epoch={stage} arm={arm} lr={rate}", flush=True)
                    frame = correction(args, meta, root, seed, stage, arm, rate, pilot)
                    summaries.append(dict(seed=seed, stage=stage, arm=arm, head_lr=rate,
                                          **summarize(frame, weights)))
    scores = pd.DataFrame(summaries)
    scores.to_csv(root / "monitor_scores.csv", index=False)
    ranking = scores.groupby(["arm", "head_lr"], as_index=False).worst.mean()
    ranking = ranking.sort_values(["worst", "head_lr"], ascending=[False, True])
    selected = ranking.drop_duplicates("arm").set_index("arm").head_lr.to_dict()
    write_json(root / ("pilot_summary.json" if pilot else "locked.json"),
               dict(selected=selected, manifest_sha256=manifest_id, seeds=seeds, stages=stages,
                    seconds=round(time.monotonic() - start, 1), torch=str(torch.__version__),
                    device=str(args.device)))


def evaluate(args, meta, weights):
    root = args.out / "matrix"
    lock = json.loads((root / "locked.json").read_text())
    if lock["manifest_sha256"] != manifest_hash(args.out):
        raise ValueError("Manifest has changed since model selection.")
    dest = fresh_directory(args.out / "test")
    batches = loader(args, meta, "test")
    scores = []
    for seed in lock["seeds"]:
        for stage in lock["stages"]:
            for arm in ("baseline", *ARMS):
                rate = lock["selected"].get(arm, 0.0)
                path = (checkpoint(root, seed, stage) if arm == "baseline" else
                        fit_dir(root, seed, stage, arm, rate) / "weights.pt")
                model = restore(path, args.device)
                frame = predict(model, batches, args.device, seed, stage, arm, rate)
                frame.to_csv(dest / f"seed-{seed}-epoch-{stage}-{arm}.csv.gz", index=False)
                scores.append(dict(seed=seed, stage=stage, arm=arm, head_lr=rate,
                                   **summarize(frame, weights)))
    pd.DataFrame(scores).to_csv(dest / "scores.csv", index=False)


def plot_curves(frame, value, series, ylabel, path):
    fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
    for label, group in frame.groupby(series, sort=False):
        wide = group.pivot(index="stage", columns="seed", values=value).sort_index()
        line, = ax.plot(wide.index, wide.mean(axis=1), marker="o", label=label)
        ax.plot(wide.index, wide.to_numpy(), color=line.get_color(), alpha=0.2, linewidth=1)
    ax.axhline(0, color="grey", linewidth=0.7)
    ax.set(xlabel="Baseline training epoch", ylabel=ylabel)
    ax.legend()
    fig.savefig(path, dpi=180)
    plt.close(fig)


def report(args, weights):
    scores = pd.read_csv(args.out / "test" / "scores.csv")
    dest = fresh_directory(args.out / "report")
    baseline_rows = []
    for seed in SEEDS:
        frame = pd.read_csv(args.out / "matrix" / f"seed-{seed}" / "monitor.csv.gz")
        for epoch, group in frame.groupby("stage"):
            baseline_rows.append(dict(seed=seed, stage=epoch, **summarize(group, weights)))
    baseline_scores = pd.DataFrame(baseline_rows)
    baseline_scores.to_csv(dest / "baseline_monitor.csv", index=False)
    gaps = baseline_scores.melt(id_vars=["seed", "stage"], value_vars=["land_gap", "water_gap", "gap"],
                                var_name="curve", value_name="points")
    gaps["curve"] = gaps.curve.map({"land_gap": "Landbirds", "water_gap": "Waterbirds", "gap": "Mean"})
    plot_curves(gaps, "points", "curve", "Usual minus unusual background accuracy (pp)",
                dest / "background_gap.png")
    paired = scores.pivot(index=["seed", "stage"], columns="arm", values="worst")
    gains = pd.DataFrame({"Head minus baseline": paired["head"] - paired["baseline"],
                          "Full minus baseline": paired["full"] - paired["baseline"],
                          "Full minus head": paired["full"] - paired["head"]}).reset_index()
    gains.to_csv(dest / "paired_gains.csv", index=False)
    curves = gains.melt(id_vars=["seed", "stage"], var_name="comparison", value_name="points")
    plot_curves(curves, "points", "comparison", "Worst-group accuracy difference (pp)",
                dest / "correction_gains.png")
    by_stage = gains.pivot(index="seed", columns="stage", values="Full minus head")
    contrast = (by_stage[20] - by_stage[1]).rename("late_minus_early_pp").to_frame()
    contrast.loc["mean"] = contrast.mean()
    contrast.to_csv(dest / "stage_comparison.csv")
    table = scores[scores.stage.isin([1, 20])].copy()
    table.rename(columns={f"acc_{g}": f"{name} (%)" for g, name in enumerate(GROUP_NAMES)},
                 inplace=True)
    table.to_csv(dest / "epoch_1_and_20.csv", index=False)
    print(contrast.to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["audit", "pilot", "train", "evaluate", "report"])
    parser.add_argument("--data", type=Path, required=True, help="Directory containing metadata.csv")
    parser.add_argument("--out", type=Path, default=Path("runs/waterbirds"))
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    args.data = args.data.resolve()
    if args.phase == "audit":
        audit(args.data, args.out)
        return
    meta = pd.read_csv(args.out / "audit" / "manifest.csv")
    weights = meta.loc[meta.role == "train", "group"].value_counts(normalize=True).sort_index()
    if args.phase == "report":
        report(args, weights)
        return
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    args.device = torch.device(args.device)
    if args.phase == "evaluate":
        evaluate(args, meta, weights)
    else:
        train_matrix(args, meta, weights, pilot=args.phase == "pilot")


if __name__ == "__main__":
    main()
