#!/usr/bin/env python3
"""Fine-tune YOLO for aerial (nadir) person detection on the simulator dataset.

  python3 tools/make_detector_dataset.py            # ~25 min, writes ~/.cache/disaster_relief_uav/dataset
  python3 tools/train_detector.py [--epochs 60]     # ~20 min on a laptop RTX GPU, hours on CPU

Starts from COCO-pretrained yolov8n and trains one class, 'person'. The augmentations
suit a downward camera: vertical flips and any rotation are valid views from above.
The best weights go to weights/relief_person_yolov8n.pt in this package. The
human_detector uses that file by default once the package is rebuilt (colcon build).
"""
import argparse
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
CACHE = os.path.expanduser('~/.cache/disaster_relief_uav')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data', default=os.path.join(CACHE, 'dataset', 'data.yaml'))
    ap.add_argument('--base', default=os.path.join(CACHE, 'weights', 'yolov8n.pt'), help='starting weights')
    ap.add_argument('--epochs', type=int, default=60)
    ap.add_argument('--imgsz', type=int, default=960)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--device', default='auto', help="'auto', 'cpu', '0', ...")
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--out', default=os.path.join(PKG, 'weights', 'relief_person_yolov8n.pt'))
    a = ap.parse_args()

    import torch
    from ultralytics import YOLO

    device = a.device
    if device == 'auto':
        device = '0' if torch.cuda.is_available() else 'cpu'
    if not os.path.exists(a.data):
        raise SystemExit('dataset not found: %s (run tools/make_detector_dataset.py first)' % a.data)
    base = a.base if os.path.exists(a.base) else 'yolov8n.pt'
    print('Training from %s on %s (device %s, imgsz %d, %d epochs)' % (base, a.data, device, a.imgsz, a.epochs))

    model = YOLO(base)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch, device=device, workers=a.workers,
                project=os.path.join(CACHE, 'runs'), name='relief_person', exist_ok=True,
                single_cls=True, patience=20, cos_lr=True, close_mosaic=10,
                degrees=180.0, flipud=0.5, fliplr=0.5, scale=0.35, translate=0.1, mosaic=1.0,
                hsv_h=0.015, hsv_s=0.5, hsv_v=0.35, plots=True, verbose=False)
    best = os.path.join(CACHE, 'runs', 'relief_person', 'weights', 'best.pt')
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    shutil.copy(best, a.out)
    metrics = YOLO(a.out).val(data=a.data, imgsz=a.imgsz, device=device, verbose=False, plots=False)
    print('Saved %s  (val mAP50 %.3f, mAP50-95 %.3f, precision %.3f, recall %.3f)'
          % (a.out, metrics.box.map50, metrics.box.map, metrics.box.mp, metrics.box.mr))
    print('Rebuild the package (colcon build) so human_detector picks it up.')


if __name__ == '__main__':
    main()
