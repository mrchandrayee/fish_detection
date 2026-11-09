"""Video detection, tracking, optional classification and visualization."""
from pathlib import Path
import cv2
from ultralytics import YOLO
from .geometry import merge_overlapping_boxes, valid_box
from .trails import TrailManager


def parse_source(source):
    return int(source) if str(source).isdigit() else source


class KoiVideoPipeline:
    def __init__(self, args, classifier=None):
        self.args = args
        self.model = YOLO(args.weights)
        self.classifier = classifier
        self.trails = TrailManager(args.trail_len)

    def _extract_detections(self, result, width, height):
        detections = []
        boxes = result.boxes
        if boxes is None:
            return detections
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        classes = boxes.cls.cpu().numpy().astype(int)
        ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)
        names = result.names
        for box, conf, cls_id, track_id in zip(xyxy, confs, classes, ids):
            if not valid_box(box, width, height, self.args.max_box_ratio):
                continue
            detections.append({
                "xyxy": box.tolist(), "conf": float(conf), "cls": int(cls_id),
                "track_id": int(track_id), "name": names.get(int(cls_id), str(cls_id))
            })
        return merge_overlapping_boxes(detections, self.args.merge_iou)

    def _annotate(self, frame, detections):
        h, w = frame.shape[:2]
        for det in detections:
            x1, y1, x2, y2 = map(int, det["xyxy"])
            tid = det["track_id"]
            cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
            if tid >= 0:
                self.trails.update(tid, cx, cy)
                color = self.trails.color(tid)
            else:
                color = (0, 220, 0)

            label = f"ID {tid}" if tid >= 0 else det["name"]
            if self.classifier is not None:
                crop = frame[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
                cls_name, cls_conf = self.classifier.predict(crop)
                if cls_name:
                    label += f" | {cls_name} {cls_conf:.2f}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            top = max(0, y1 - th - baseline - 7)
            cv2.rectangle(frame, (x1, top), (x1 + tw + 8, top + th + baseline + 7), color, -1)
            cv2.putText(frame, label, (x1 + 4, top + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)

        if not self.args.no_trails:
            self.trails.draw(frame, self.args.trail_thickness)
        return frame

    def run(self):
        source = parse_source(self.args.source)
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video source: {self.args.source}")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 1 or fps > 240:
            fps = 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480

        output = Path(self.args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(
            str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
        )
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"Could not create output video: {output}")

        frames_dir = Path(self.args.frames_dir)
        if self.args.save_frames:
            frames_dir.mkdir(parents=True, exist_ok=True)

        frame_index = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                results = self.model.track(
                    frame, persist=True, tracker=self.args.tracker,
                    conf=self.args.conf, iou=self.args.iou,
                    imgsz=self.args.imgsz, device=self.args.device,
                    verbose=False
                )
                detections = self._extract_detections(results[0], width, height)
                annotated = self._annotate(frame, detections)

                status = f"Koi Fish Detection | fish/tracks: {len(detections)}"
                cv2.putText(annotated, status, (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 100), 2, cv2.LINE_AA)
                writer.write(annotated)

                if self.args.save_frames:
                    cv2.imwrite(str(frames_dir / f"frame_{frame_index:06d}.jpg"), annotated)
                if not self.args.no_display:
                    cv2.imshow("Koi Fish Detection", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

                frame_index += 1
                if self.args.max_frames and frame_index >= self.args.max_frames:
                    break
        finally:
            cap.release()
            writer.release()
            cv2.destroyAllWindows()
        print(f"Finished. Processed {frame_index} frames.")
        print(f"Saved result: {output.resolve()}")
