#!/usr/bin/env python3
"""Train the posture detector (YOLO, 3 classes: normal / sitting_floor / lying_floor).

    python3 tools/train.py --data ~/tb4_help_data/sim_v1/data.yaml --name posture_sim       # M1: sim only
    python3 tools/train.py --data ~/tb4_help_data/real_v1/data.yaml --name posture_real     # M2: real only
    python3 tools/train.py --data ~/tb4_help_data/real_v1/data.yaml --name posture_sim2real \\
        --model ~/tb4_help_data/models/posture_sim.pt --epochs 30                             # M3: fine-tune M1

The best weights are copied to ~/tb4_help_data/models/<name>.pt.
"""
import argparse
import os
import shutil

from ultralytics import YOLO


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", default="~/tb4_help_data/models/yolo11n.pt",
                    help="COCO-pretrained YOLO (downloaded once by ultralytics) or weights to fine-tune")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--project", default=os.path.expanduser("~/tb4_help_data/runs"))
    a = ap.parse_args()

    model = YOLO(os.path.expanduser(a.model))
    model.train(data=os.path.expanduser(a.data), epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=a.device,
                workers=a.workers, project=a.project, name=a.name, exist_ok=True, patience=15, seed=0,
                # the camera is fixed and low: no vertical flips; colour augmentations
                # for robustness (and for the later sim -> real fine-tuning)
                fliplr=0.5, flipud=0.0, degrees=2.0, translate=0.05, scale=0.25, shear=0.0, perspective=0.0,
                hsv_h=0.02, hsv_s=0.5, hsv_v=0.4, mosaic=0.7, mixup=0.0, close_mosaic=8, plots=True, verbose=False)
    best = os.path.join(a.project, a.name, "weights", "best.pt")
    out_dir = os.path.expanduser("~/tb4_help_data/models")
    os.makedirs(out_dir, exist_ok=True)
    shutil.copy(best, os.path.join(out_dir, a.name + ".pt"))
    print("weights:", os.path.join(out_dir, a.name + ".pt"))


if __name__ == "__main__":
    main()
