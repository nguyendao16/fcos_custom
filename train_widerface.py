"""
Minimal training script for your YOLO-like face detector on WIDER FACE.

Expected files:
  data/widerface/
    WIDER_train/images/...
    wider_face_split/wider_face_train_bbx_gt.txt

Run:
  python train_widerface.py --data_root data/widerface --epochs 20 --batch_size 16 --img_size 256
"""

import argparse
import json
from pathlib import Path

import cv2
import torch
import torch.nn as nn
from torchvision.datasets import WIDERFace
from torch.utils.data import Dataset, DataLoader

from cnn.lossfunction import DetectionLoss
from cnn.facedetector import FaceDetector


LEVEL_STRIDES = [8, 16, 32]
DEFAULT_CONFIG_PATH = Path(__file__).with_name("train_config.json")


def load_train_config(config_path):
    config_path = Path(config_path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        config = json.load(f)

    if not isinstance(config, dict):
        raise ValueError("Config file must contain a JSON object at top level")

    return config


def _cfg(config, key, default_value):
    return config.get(key, default_value)


def _is_widerface_ready(data_root: Path) -> bool:
    train_ann = data_root / "wider_face_split" / "wider_face_train_bbx_gt.txt"
    train_imgs = data_root / "WIDER_train" / "images"
    return train_ann.is_file() and train_imgs.is_dir()


def ensure_widerface_data(data_root):
    data_root = Path(data_root)

    if _is_widerface_ready(data_root):
        return data_root

    print(f"WIDERFace data not found at: {data_root}")
    print("Attempting automatic download via torchvision.datasets.WIDERFace...")

    if data_root.name.lower() == "widerface":
        download_parent = data_root.parent
        expected_root = data_root
    else:
        download_parent = data_root
        expected_root = data_root / "widerface"

    for split in ("train", "val"):
        WIDERFace(root=str(download_parent), split=split, download=True)

    if _is_widerface_ready(expected_root):
        print(f"WIDERFace ready at: {expected_root}")
        return expected_root

    if _is_widerface_ready(data_root):
        print(f"WIDERFace ready at: {data_root}")
        return data_root

    raise RuntimeError(
        "Auto-download completed but expected WIDERFace structure was not found. "
        "Please check download integrity and path settings."
    )

def parse_wider_face(annotation_file, images_dir):
    """
    WIDER line format:
      image_relative_path.jpg
      num_faces
      x y w h blur expression illumination invalid occlusion pose
      ...

    Returns:
      list of {"image_path": str, "boxes": [[x1,y1,x2,y2], ...]}
    """
    annotation_file = Path(annotation_file)
    images_dir = Path(images_dir)

    records = []
    with open(annotation_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]

    i = 0
    while i < len(lines):
        rel_path = lines[i]
        i += 1
        if not rel_path:
            continue

        num_faces = int(lines[i])
        i += 1

        boxes = []

        # WIDER FACE has one dummy all-zero line when num_faces == 0
        if num_faces == 0:
            i += 1
        else:
            for _ in range(num_faces):
                parts = lines[i].split()
                i += 1

                x, y, w, h = map(float, parts[:4])

                x1 = x
                y1 = y
                x2 = x + w
                y2 = y + h
                boxes.append([x1, y1, x2, y2])

        records.append({
            "image_path": str(images_dir / rel_path),
            "boxes": boxes,
        })

    return records


# Encode boxes to p3/p4/p5 targets
def make_empty_targets(img_size):
    targets = []
    for stride in LEVEL_STRIDES:
        h = img_size // stride
        w = img_size // stride
        targets.append({
            "obj": torch.zeros(1, h, w, dtype=torch.float32),
            "box": torch.zeros(4, h, w, dtype=torch.float32),
            "area": torch.full((1, h, w), float("inf"), dtype=torch.float32),
        })
    return targets


def choose_level(box):
    x1, y1, x2, y2 = box
    face_size = max(x2 - x1, y2 - y1)

    # Simple scale assignment.
    if face_size <= 64:
        return 0, 8
    elif face_size <= 128:
        return 1, 16
    else:
        return 2, 32


def encode_targets(boxes, img_size):
    """
    boxes: Tensor/List [N, 4] in resized image pixel coordinates: x1,y1,x2,y2.

    For one bbox, mark the grid cell containing the bbox center as positive.
    box target = l,t,r,b distance from grid-center to bbox sides, divided by stride.
    This keeps values smaller and easier to train.
    """
    targets = make_empty_targets(img_size)

    for box in boxes:
        x1, y1, x2, y2 = [v for v in box]
        bw = x2 - x1
        bh = y2 - y1
        if bw <= 1 or bh <= 1:
            continue

        level_idx, stride = choose_level([x1, y1, x2, y2])
        h = img_size // stride
        w = img_size // stride

        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        gx = int(cx / stride)
        gy = int(cy / stride)

        if gx < 0 or gx >= w or gy < 0 or gy >= h:
            continue

        area = bw * bh
        old_area = targets[level_idx]["area"][0, gy, gx]

        # If two faces fall into the same cell, keep the smaller one.
        if area >= old_area:
            continue
 
        grid_cx = (gx + 0.5) * stride
        grid_cy = (gy + 0.5) * stride

        l = (grid_cx - x1) / stride
        t = (grid_cy - y1) / stride
        r = (x2 - grid_cx) / stride
        b = (y2 - grid_cy) / stride

        if min(l, t, r, b) <= 0:
            continue

        targets[level_idx]["obj"][0, gy, gx] = 1.0
        targets[level_idx]["box"][:, gy, gx] = torch.tensor([l, t, r, b], dtype=torch.float32)
        targets[level_idx]["area"][0, gy, gx] = area

    # remove helper key before returning
    for level_idx in range(len(targets)):
        targets[level_idx].pop("area")

    return targets


class WiderFace(Dataset):
    def __init__(self, data_root, split="train", img_size=256):
        self.data_root = Path(data_root)
        self.split = split
        self.img_size = img_size

        if split not in ["train", "val"]:
            raise ValueError("This training dataset supports split='train' or split='val'")

        annotation_file = self.data_root / "wider_face_split" / f"wider_face_{split}_bbx_gt.txt"
        images_dir = self.data_root / f"WIDER_{split}" / "images"

        self.records = parse_wider_face(annotation_file, images_dir)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        record = self.records[idx]
        image_path = record["image_path"]

        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

        old_h, old_w = img.shape[:2]
        img = cv2.resize(img, (self.img_size, self.img_size))

        # [1, H, W], normalized to 0..1
        img_tensor = torch.from_numpy(img).float().unsqueeze(0) / 255.0

        boxes = []
        scale_x = self.img_size / old_w
        scale_y = self.img_size / old_h

        for x1, y1, x2, y2 in record["boxes"]:
            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y

            x1 = max(0, min(self.img_size - 1, x1))
            y1 = max(0, min(self.img_size - 1, y1))
            x2 = max(0, min(self.img_size - 1, x2))
            y2 = max(0, min(self.img_size - 1, y2))

            if x2 - x1 > 1 and y2 - y1 > 1:
                boxes.append([x1, y1, x2, y2])

        targets = encode_targets(boxes, self.img_size)
        return img_tensor, targets


def collate_fn(batch):
    images = torch.stack([item[0] for item in batch], dim=0)

    targets_batch = [item[1] for item in batch]
    num_levels = len(targets_batch[0])

    targets = []
    for level_idx in range(num_levels):
        targets.append({
            "obj": torch.stack(
                [sample_targets[level_idx]["obj"] for sample_targets in targets_batch],
                dim=0,
            ),
            "box": torch.stack(
                [sample_targets[level_idx]["box"] for sample_targets in targets_batch],
                dim=0,
            ),
        })

    return images, targets


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    data_root = ensure_widerface_data(args.data_root)

    dataset = WiderFace(
        data_root=data_root,
        split="train",
        img_size=args.img_size,
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=True,
    )

    model = FaceDetector(
        img_size=args.img_size,
        stage_num=args.stage_num,
        neck_channels=args.neck_channels,
        base_channels=args.base_channels,
        neck_start_level=args.neck_start_level,
        num_neck_levels=args.num_neck_levels,
    ).to(device)

    criterion = DetectionLoss(lambda_box=args.lambda_box)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    model.train()
    for epoch in range(args.epochs):
        running_loss = 0.0

        for step, (images, targets) in enumerate(loader):
            images = images.to(device)

            for level_idx in range(len(targets)):
                targets[level_idx]["obj"] = targets[level_idx]["obj"].to(device)
                targets[level_idx]["box"] = targets[level_idx]["box"].to(device)

            preds = model(images)
            loss, loss_dict = criterion(preds, targets)

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=10.0)
            optimizer.step()

            running_loss += loss.item()

            if step % args.log_interval == 0:
                print(
                    f"epoch {epoch+1:03d}/{args.epochs} "
                    f"step {step:05d}/{len(loader)} "
                    f"loss {loss.item():.4f} "
                    f"obj {loss_dict['obj_loss'].item():.4f} "
                    f"box {loss_dict['box_loss'].item():.4f} "
                    f"pos {int(loss_dict['num_pos'].item())}"
                )

        avg_loss = running_loss / max(len(loader), 1)
        print(f"Epoch {epoch+1} average loss: {avg_loss:.4f}")

        Path(args.save_dir).mkdir(parents=True, exist_ok=True)
        ckpt_path = Path(args.save_dir) / f"face_detector_epoch_{epoch+1}.pth"
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "epoch": epoch + 1,
                "img_size": args.img_size,
                "config": vars(args),
            },
            ckpt_path,
        )
        print("Saved:", ckpt_path)


if __name__ == "__main__":
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    bootstrap_args, _ = bootstrap.parse_known_args()

    config = load_train_config(bootstrap_args.config)

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=bootstrap_args.config)
    parser.add_argument("--data_root", type=str, default=_cfg(config, "data_root", "data/widerface"))
    parser.add_argument("--img_size", type=int, default=_cfg(config, "img_size", 256))
    parser.add_argument("--epochs", type=int, default=_cfg(config, "epochs", 20))
    parser.add_argument("--batch_size", type=int, default=_cfg(config, "batch_size", 16))
    parser.add_argument("--num_workers", type=int, default=_cfg(config, "num_workers", 4))
    parser.add_argument("--stage_num", type=int, default=_cfg(config, "stage_num", 4))
    parser.add_argument("--neck_channels", type=int, default=_cfg(config, "neck_channels", 32))
    parser.add_argument("--base_channels", type=int, default=_cfg(config, "base_channels", 8))
    parser.add_argument("--neck_start_level", type=int, default=_cfg(config, "neck_start_level", 2))
    parser.add_argument("--num_neck_levels", type=int, default=_cfg(config, "num_neck_levels", 3))
    parser.add_argument("--lr", type=float, default=_cfg(config, "lr", 1e-4))
    parser.add_argument("--weight_decay", type=float, default=_cfg(config, "weight_decay", 1e-4))
    parser.add_argument("--lambda_box", type=float, default=_cfg(config, "lambda_box", 5.0))
    parser.add_argument("--log_interval", type=int, default=_cfg(config, "log_interval", 50))
    parser.add_argument("--save_dir", type=str, default=_cfg(config, "save_dir", "checkpoints"))
    args = parser.parse_args()

    train(args)
