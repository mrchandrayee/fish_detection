import argparse
from .pipeline import KoiVideoPipeline
from .classifier import KoiClassifier


def build_parser():
    p = argparse.ArgumentParser(
        description="Koi fish detection, ByteTrack tracking and trail visualization."
    )
    p.add_argument("--weights", required=True, help="YOLO fish detection .pt weights")
    p.add_argument("--source", required=True, help="Input video path, image stream, or webcam index")
    p.add_argument("--output", default="output/koi_result.mp4")
    p.add_argument("--conf", type=float, default=0.40)
    p.add_argument("--iou", type=float, default=0.45)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="auto", help="auto, cpu, 0, cuda:0, etc.")
    p.add_argument("--tracker", default="bytetrack.yaml")
    p.add_argument("--trail-len", type=int, default=25)
    p.add_argument("--trail-thickness", type=int, default=5)
    p.add_argument("--max-box-ratio", type=float, default=0.80)
    p.add_argument("--merge-iou", type=float, default=0.75)
    p.add_argument("--no-trails", action="store_true")
    p.add_argument("--no-display", action="store_true")
    p.add_argument("--save-frames", action="store_true")
    p.add_argument("--frames-dir", default="output/frames")
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--use-cls", action="store_true")
    p.add_argument("--cls-weights", default=None)
    p.add_argument("--cls-names", default="koi,showa,sanke,ogon,other",
                   help="Comma-separated classifier labels")
    p.add_argument("--cls-conf", type=float, default=0.5,
                   help="Reserved confidence threshold for classifier extensions")
    return p


def main():
    args = build_parser().parse_args()
    classifier = None
    if args.use_cls:
        if not args.cls_weights:
            raise SystemExit("--use-cls requires --cls-weights")
        classifier = KoiClassifier(
            args.cls_weights, args.cls_names.split(","), args.device
        )
    KoiVideoPipeline(args, classifier).run()
