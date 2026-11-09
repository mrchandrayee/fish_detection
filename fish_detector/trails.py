"""Per-track position history and trail rendering."""
from collections import deque
import colorsys
import cv2


class TrailManager:
    def __init__(self, trail_len=25):
        self.trail_len = max(2, int(trail_len))
        self.trails = {}
        self.colors = {}

    @staticmethod
    def _color(track_id):
        hue = (int(track_id) * 0.61803398875) % 1.0
        r, g, b = colorsys.hsv_to_rgb(hue, 0.88, 1.0)
        return int(b * 255), int(g * 255), int(r * 255)

    def update(self, track_id, cx, cy):
        track_id = int(track_id)
        if track_id not in self.trails:
            self.trails[track_id] = deque(maxlen=self.trail_len)
            self.colors[track_id] = self._color(track_id)
        self.trails[track_id].append((int(cx), int(cy)))

    def get_trail(self, track_id):
        return list(self.trails.get(int(track_id), []))

    def draw(self, frame, thickness=5):
        overlay = frame.copy()
        for track_id, points in self.trails.items():
            if len(points) < 2:
                continue
            color = self.colors[track_id]
            n = len(points)
            for i in range(1, n):
                ratio = i / max(1, n - 1)
                width = max(1, int(thickness * ratio))
                cv2.line(overlay, points[i - 1], points[i], color, width, cv2.LINE_AA)
            cv2.circle(overlay, points[-1], max(2, thickness), color, -1, cv2.LINE_AA)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    def color(self, track_id):
        return self.colors.get(int(track_id), (0, 255, 0))
