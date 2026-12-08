"""Food-101 trainer for PDC Assignment 2 (FA23-BCS-103).

Runs on Kaggle (GPU T4 x2) via `kaggle kernels push -p kaggle/`.

Two cases, decided automatically:
  * FIRST RUN  (checkpoint dataset has no model.pt):
        ImageNet-pretrained ResNet-50, all of train.txt, 15-20 epochs,
        DistributedDataParallel on both T4s. Also times one epoch on 1 GPU
        so the report can show the 1-GPU vs 2-GPU speedup.
  * RETRAIN    (checkpoint dataset has model.pt):
        load model.pt, train 5 epochs on the new batch rows + 30,000 random
        train.txt images, evaluate on test.txt.

Outputs in /kaggle/working: model.pt, metrics.json (+ train.txt, test.txt,
timing.json). Accuracy is always top-1 on test.txt; test images are never
used for training.
"""
import os
import sys
import csv
import json
import math
import time
import random
import socket
import subprocess
from pathlib import Path

# Count GPUs through NVML, never by initialising CUDA in the parent process,
# because the training processes are forked from it.
os.environ.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")

# ----------------------------------------------------------------------------
# Settings
# ----------------------------------------------------------------------------
STUDENT_ID = "FA23-BCS-103"
SEED = 418557132              # from config/FA23-BCS-103.json
TRAIN_FRAC, TEST_FRAC = 0.70, 0.20

INPUT_ROOT = Path(os.environ.get("KAGGLE_INPUT", "/kaggle/input"))
OUT = Path(os.environ.get("KAGGLE_OUT", "/kaggle/working"))

IMG = 224
BATCH_PER_GPU = 64
EVAL_BATCH_PER_GPU = 128
BASE_LR = 0.04                # for a global batch of 128 (SGD, nesterov)
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

FIRST_MIN_EPOCHS, FIRST_MAX_EPOCHS = 15, 20
FIRST_TARGET_MINUTES = 55     # epochs are chosen after epoch 1 to land near 1 h
TIME_ONE_GPU_EPOCH = True     # first run only: time one epoch on 1 GPU

RETRAIN_EPOCHS = 5
RETRAIN_EXTRA = 30000
RETRAIN_LR = 0.004
RETRAIN_WARMUP_STEPS = 50


def log(*a):
    print(time.strftime("[%H:%M:%S]"), *a, flush=True)


# ----------------------------------------------------------------------------
# Data discovery and the split (same logic as split.py in the repo root)
# ----------------------------------------------------------------------------
def split(seed, food_dir, tr=0.70, te=0.20):
    meta = Path(food_dir) / "meta"
    classes = [l.strip() for l in open(meta / "classes.txt") if l.strip()]
    per = {c: [] for c in classes}
    for name in ("train.txt", "test.txt"):                 # all 1000 images per class
        for l in open(meta / name):
            if l.strip(): per[l.strip().split("/")[0]].append(l.strip())
    train, test, reserved = [], [], []
    for ci, c in enumerate(sorted(classes)):
        ids = sorted(per[c])
        random.Random(seed * 1000 + ci).shuffle(ids)       # stratified, deterministic
        a, b = round(len(ids) * tr), round(len(ids) * (tr + te))
        train += ids[:a]; test += ids[a:b]; reserved += ids[b:]
    return train, test, reserved


def find_inputs(root):
    """Walk the input folder once (skipping the 101k images) and return
    (food101_dir, checkpoint_dir_or_None, batch_dir_or_None)."""
    food = ckpt = batch = None
    for dirpath, dirnames, filenames in os.walk(root):
        d = Path(dirpath)
        if "meta" in dirnames and "images" in dirnames and \
                (d / "meta" / "classes.txt").exists() and food is None:
            food = d
        if "images" in dirnames:           # never walk into the images
            dirnames.remove("images")
        if "model.pt" in filenames and ckpt is None:
            ckpt = d
        if "latest.txt" in filenames and batch is None:
            batch = d
    if food is None:
        raise SystemExit(f"Food-101 (meta/classes.txt + images/) not found under {root}")
    return food, ckpt, batch


def read_batch(batch_dir, cls_idx, food, test_set):
    """Rows of the newest batch csv as (image_id, class_index); name of the batch."""
    if batch_dir is None:
        return [], "none"
    name = (batch_dir / "latest.txt").read_text().strip()
    csvs = sorted(batch_dir.glob("*.csv"))
    if not name or name == "none" or not csvs:
        return [], "none"
    path = batch_dir / f"{name}.csv"
    if not path.exists():
        path = csvs[-1]
        name = path.stem
    rows, skipped = [], 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            iid = (r.get("image_id") or "").strip()
            lab = (r.get("label") or "").strip()
            if iid.endswith(".jpg"):
                iid = iid[:-4]
            if lab not in cls_idx or not iid or iid in test_set or \
                    not (food / "images" / f"{iid}.jpg").exists():
                skipped += 1
                continue
            rows.append((iid, cls_idx[lab]))        # class always from `label`
    log(f"batch {name}: {len(rows)} usable rows, {skipped} skipped ({path.name})")
    return rows, name


def count_gpus():
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30).stdout
        lines = [l for l in out.splitlines() if l.startswith("GPU ")]
        for l in lines:
            log(l)
        return len(lines)
    except Exception:
        return 0


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


# ----------------------------------------------------------------------------
# Model, dataset, training process (one process per GPU)
# ----------------------------------------------------------------------------
def build_model(num_classes, pretrained):
    import torch.nn as nn
    from torchvision import models
    w = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    m = models.resnet50(weights=w)
    m.fc = nn.Linear(m.fc.in_features, num_classes)
    return m


def make_dataset(food, items, train):
    import torch
    from PIL import Image
    from torchvision import transforms as T

    if train:
        tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.25, 1.0)),
                        T.RandomHorizontalFlip(), T.PILToTensor()])
    else:   # identical to the preprocessing in app/app.py
        tf = T.Compose([T.Resize(256), T.CenterCrop(IMG), T.PILToTensor()])

    class FoodDS(torch.utils.data.Dataset):
        def __len__(self):
            return len(items)

        def __getitem__(self, i):
            iid, y = items[i]
            with Image.open(food / "images" / f"{iid}.jpg") as im:
                if train:
                    im.draft("RGB", (160, 160))   # fast reduced-size JPEG decode
                x = tf(im.convert("RGB"))
            return x, y
    return FoodDS()


def worker(rank, world, job):
    import torch
    import torch.distributed as dist
    import torch.nn as nn
    from torch.nn.parallel import DistributedDataParallel as DDP
    from torch.utils.data import DataLoader, DistributedSampler

    cuda = torch.cuda.is_available()
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(job["port"])
    dist.init_process_group("nccl" if cuda else "gloo", rank=rank, world_size=world)
    if cuda:
        torch.cuda.set_device(rank)
    dev = torch.device(f"cuda:{rank}" if cuda else "cpu")
    torch.manual_seed(SEED + rank)
    torch.backends.cudnn.benchmark = True
    main = rank == 0

    food = Path(job["food"])
    n_cls = len(job["classes"])
    model = build_model(n_cls, pretrained=job["init"] is None)
    if job["init"]:
        ck = torch.load(job["init"], map_location="cpu")
        model.load_state_dict(ck["state_dict"])
    model = model.to(dev, memory_format=torch.channels_last)
    ddp = DDP(model, device_ids=[rank] if cuda else None)

    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1) * 255
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1) * 255

    def prep(x):
        x = x.to(dev, non_blocking=True).float()
        return ((x - mean) / std).contiguous(memory_format=torch.channels_last)

    workers = max(1, (os.cpu_count() or 4) // world)
    train_ds = make_dataset(food, job["train_items"], True)
    sampler = DistributedSampler(train_ds, num_replicas=world, rank=rank,
                                 shuffle=True, seed=job["shuffle_seed"], drop_last=True)
    loader = DataLoader(train_ds, batch_size=BATCH_PER_GPU, sampler=sampler,
                        num_workers=workers, pin_memory=cuda, drop_last=True,
                        persistent_workers=True, prefetch_factor=4)

    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]
    peak = job["lr"] * (BATCH_PER_GPU * world) / 128
    opt = torch.optim.SGD([{"params": decay, "weight_decay": WEIGHT_DECAY},
                           {"params": no_decay, "weight_decay": 0.0}],
                          lr=peak, momentum=0.9, nesterov=True)
    scaler = torch.amp.GradScaler("cuda", enabled=cuda)
    crit = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING)

    spe = len(loader)
    epochs = job["epochs"]
    warmup = spe if job["warmup"] == "epoch" else min(job["warmup"], spe)

    def lr_at(step, total):
        if step < warmup:
            return peak * (step + 1) / warmup
        return 0.5 * peak * (1 + math.cos(math.pi * min(1.0, (step - warmup) / max(1, total - warmup))))

    if main:
        log(f"[{job['mode']}] world={world} workers/proc={workers} imgs={len(train_ds)} "
            f"steps/epoch={spe} peak_lr={peak:.4f} epochs={epochs}")
    step, epoch_times = 0, []
    ep = 0
    train_start = time.time()
    while ep < epochs:
        sampler.set_epoch(ep)
        ddp.train()
        dist.barrier()
        t0 = time.time()
        run_loss, seen = 0.0, 0
        for i, (x, y) in enumerate(loader):
            for g in opt.param_groups:
                g["lr"] = lr_at(step, epochs * spe)
            x, y = prep(x), y.to(dev, non_blocking=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
                loss = crit(ddp(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            step += 1
            run_loss += loss.item() if i % 20 == 0 else 0.0
            seen += 1 if i % 20 == 0 else 0
            if main and i % 200 == 0:
                log(f"  epoch {ep+1} step {i}/{spe} loss {loss.item():.3f}")
        if cuda:
            torch.cuda.synchronize()
        dist.barrier()
        dt = time.time() - t0
        epoch_times.append(dt)
        if main:
            log(f"epoch {ep+1}/{epochs} done in {dt:.1f}s "
                f"({len(train_ds)/dt:.0f} img/s on {world} GPU(s)), loss~{run_loss/max(1,seen):.3f}")
        if job["mode"] == "bench":
            break
        if ep == 0 and job.get("adaptive"):
            # choose total epochs from the measured epoch time (rank 0 decides)
            t = torch.tensor([0], device=dev)
            if main:
                want = round(FIRST_TARGET_MINUTES * 60 / dt)
                t[0] = max(FIRST_MIN_EPOCHS, min(FIRST_MAX_EPOCHS, want))
            dist.broadcast(t, 0)
            epochs = int(t.item())
            if main:
                log(f"epoch time {dt/60:.2f} min -> training for {epochs} epochs")
        ep += 1

    result = {"epoch_seconds": epoch_times, "epochs": len(epoch_times), "world": world}
    if job["mode"] != "bench":
        # ---- evaluation on test.txt, sharded over the GPUs, exact counts ----
        test_items = job["test_items"][rank::world]
        test_ds = make_dataset(food, test_items, False)
        tl = DataLoader(test_ds, batch_size=EVAL_BATCH_PER_GPU, shuffle=False,
                        num_workers=workers, pin_memory=cuda)
        ddp.eval()
        correct = torch.zeros(2, device=dev)
        with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=cuda):
            for x, y in tl:
                y = y.to(dev, non_blocking=True)
                pred = model(prep(x)).argmax(1)
                correct[0] += (pred == y).sum()
                correct[1] += y.numel()
        dist.all_reduce(correct)
        acc = (correct[0] / correct[1]).item()
        result.update(accuracy=acc, test_images=int(correct[1].item()),
                      train_seconds=time.time() - train_start)
        if main:
            log(f"TEST top-1 accuracy = {acc:.4f} on {int(correct[1].item())} images")
            sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
            torch.save({"arch": "resnet50", "img_size": IMG, "classes": job["classes"],
                        "state_dict": sd}, OUT / "model.pt")
    if main:
        Path(job["result"]).write_text(json.dumps(result))
    dist.barrier()
    dist.destroy_process_group()


def launch(world, job):
    import torch.multiprocessing as mp
    job = dict(job, port=free_port())
    Path(job["result"]).unlink(missing_ok=True)
    # 'fork' works no matter how Kaggle starts this script; CUDA is untouched here.
    mp.start_processes(worker, args=(world, job), nprocs=world, join=True, start_method="fork")
    return json.loads(Path(job["result"]).read_text())


# ----------------------------------------------------------------------------
def main():
    t_run = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    n_gpu = count_gpus()
    log(f"GPU count = {n_gpu}")
    world = max(1, min(2, n_gpu))
    if n_gpu < 2:
        log("WARNING: fewer than 2 GPUs visible - push with --accelerator NvidiaTeslaT4 (GPU T4 x2)")

    food, ckpt_dir, batch_dir = find_inputs(INPUT_ROOT)
    log(f"food-101: {food}\ncheckpoint: {ckpt_dir}\nbatch dir: {batch_dir}")

    classes = sorted(l.strip() for l in open(food / "meta" / "classes.txt") if l.strip())
    cls_idx = {c: i for i, c in enumerate(classes)}
    train_ids, test_ids, _ = split(SEED, food, TRAIN_FRAC, TEST_FRAC)
    (OUT / "train.txt").write_text("\n".join(train_ids))
    (OUT / "test.txt").write_text("\n".join(test_ids))
    log(f"split: train={len(train_ids)} test={len(test_ids)} classes={len(classes)}")
    lab = lambda iid: cls_idx[iid.split("/")[0]]
    train_items = [(i, lab(i)) for i in train_ids]
    test_items = [(i, lab(i)) for i in test_ids]
    test_set = set(test_ids)

    base = dict(food=str(food), classes=classes, test_items=test_items,
                result=str(OUT / "_result.json"))
    first = ckpt_dir is None
    timing = {}

    if first:
        log("=== FIRST RUN: ImageNet-pretrained ResNet-50 on all of train.txt ===")
        if TIME_ONE_GPU_EPOCH and n_gpu >= 2:
            log("--- timing one epoch on 1 GPU (for the speedup section) ---")
            r1 = launch(1, dict(base, mode="bench", init=None, train_items=train_items,
                                epochs=1, lr=BASE_LR, warmup="epoch", shuffle_seed=SEED))
            timing["epoch_seconds_1gpu"] = round(r1["epoch_seconds"][0], 1)
        t0 = time.time()
        r = launch(world, dict(base, mode="first", init=None, train_items=train_items,
                               epochs=FIRST_MAX_EPOCHS, adaptive=True, lr=BASE_LR,
                               warmup="epoch", shuffle_seed=SEED))
        train_minutes = round((time.time() - t0) / 60, 1)
        timing[f"epoch_seconds_{world}gpu"] = round(r["epoch_seconds"][0], 1)
        timing["epoch_seconds_all"] = [round(s, 1) for s in r["epoch_seconds"]]
        if "epoch_seconds_1gpu" in timing:
            timing["speedup_2gpu_vs_1gpu"] = round(timing["epoch_seconds_1gpu"] / r["epoch_seconds"][0], 2)
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": "build-0",
                   "trained_on_batch": "none", "gpus": world,
                   "train_minutes": train_minutes, "student_id": STUDENT_ID}
    else:
        log("=== RETRAIN: model.pt from checkpoint + new batch + 30,000 train images ===")
        old = {}
        if (ckpt_dir / "metrics.json").exists():
            old = json.loads((ckpt_dir / "metrics.json").read_text())
        rows, batch_name = read_batch(batch_dir, cls_idx, food, test_set)
        rng = random.Random(int(time.time()))
        extra = rng.sample(train_items, min(RETRAIN_EXTRA, len(train_items)))
        items = rows + extra
        log(f"retrain set: {len(rows)} batch rows + {len(extra)} train.txt images")
        t0 = time.time()
        r = launch(world, dict(base, mode="retrain", init=str(ckpt_dir / "model.pt"),
                               train_items=items, epochs=RETRAIN_EPOCHS, lr=RETRAIN_LR,
                               warmup=RETRAIN_WARMUP_STEPS, shuffle_seed=rng.randrange(10**9)))
        timing["retrain_minutes"] = round((time.time() - t0) / 60, 1)
        timing["epoch_seconds_all"] = [round(s, 1) for s in r["epoch_seconds"]]
        metrics = {"accuracy": round(r["accuracy"], 4), "model_version": "retrain",
                   "trained_on_batch": batch_name,
                   "gpus": old.get("gpus", world),                 # first-run values stay
                   "train_minutes": old.get("train_minutes", timing["retrain_minutes"]),
                   "student_id": STUDENT_ID}
        if "accuracy" in old:
            log(f"previous accuracy {old['accuracy']} -> new {metrics['accuracy']}")

    timing["kaggle_run_minutes"] = round((time.time() - t_run) / 60, 1)
    timing["gpus_used"] = world
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (OUT / "timing.json").write_text(json.dumps(timing, indent=2))
    Path(base["result"]).unlink(missing_ok=True)
    log("metrics.json: " + json.dumps(metrics))
    log("timing.json: " + json.dumps(timing))


if __name__ == "__main__":
    main()
