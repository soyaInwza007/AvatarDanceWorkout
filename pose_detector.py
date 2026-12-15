"""กล้อง + AI จับท่าหลายคน ทำงานใน thread แยก เพื่อไม่ให้ avatar กระตุก

ทดสอบเฉพาะกล้อง:  python pose_detector.py   (กด q เพื่อออก)
"""
import os
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from players import MAX_PLAYERS, PlayerList

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "pose_landmarker/pose_landmarker_lite/float16/1/"
    "pose_landmarker_lite.task"
)
MODEL_PATH = Path(__file__).with_name("pose_landmarker_lite.task")
PREVIEW_WIDTH = 640

# สีประจำตัว P1-P4 (RGB)
PLAYER_COLORS = [(255, 95, 120), (75, 175, 255), (95, 215, 130), (255, 185, 60)]

CONNECTIONS = [
    (11, 12), (11, 13), (13, 15), (12, 14), (14, 16),
    (11, 23), (12, 24), (23, 24),
    (23, 25), (25, 27), (24, 26), (26, 28),
]


def load_model():
    if not MODEL_PATH.exists():
        print("Downloading AI Pose Model...")
        temp = MODEL_PATH.with_suffix(".tmp")
        urllib.request.urlretrieve(MODEL_URL, temp)
        os.replace(temp, MODEL_PATH)
    return MODEL_PATH.read_bytes()


def draw_player(frame, player, number):
    h, w = frame.shape[:2]
    color = PLAYER_COLORS[number][::-1]
    points = [(int(p.x * w), int(p.y * h)) if p.visibility > 0.5 else None
              for p in player.landmarks]
    for a, b in CONNECTIONS:
        if points[a] and points[b]:
            cv2.line(frame, points[a], points[b], color, 3, cv2.LINE_AA)
    origin = (int(player.x * w) - 18, int(player.y * w) + 34)
    cv2.putText(frame, f"P{number + 1}", origin, cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 6, cv2.LINE_AA)
    cv2.putText(frame, f"P{number + 1}", origin, cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2, cv2.LINE_AA)


@dataclass
class PlayerView:
    move: str
    angles: dict
    face: np.ndarray


@dataclass
class TrackResult:
    frame: np.ndarray   # ภาพ BGR กลับกระจกแล้ว พร้อมโครงร่าง
    players: list       # PlayerView เรียงตาม P1, P2, ...
    locked: bool
    fps: float
    time: float


class PoseTracker(threading.Thread):
    def __init__(self, source=0):
        super().__init__(daemon=True)
        self.latest = None   # TrackResult ล่าสุด (แทนที่ทั้งก้อน จึงอ่านข้าม thread ได้)
        self.error = None
        self.lock_players = False   # เกมตั้งเป็น True เพื่อล็อกรายชื่อผู้เล่น
        self._stop_event = threading.Event()

        self.camera = cv2.VideoCapture(source)
        if not self.camera.isOpened():
            raise RuntimeError("Cannot open webcam")
        # ภาพกว้าง 16:9 เก็บคนได้มากกว่า และหน้าคมขึ้น
        self.camera.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def run(self):
        try:
            self._track()
        except Exception as e:
            self.error = str(e)
        finally:
            self.camera.release()

    def _track(self):
        vision = mp.tasks.vision
        options = vision.PoseLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=load_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=MAX_PLAYERS,
        )
        roster = PlayerList()
        start = previous = time.perf_counter()
        timestamp = -1
        fps = 0

        with vision.PoseLandmarker.create_from_options(options) as detector:
            while not self._stop_event.is_set():
                ok, frame = self.camera.read()
                if not ok:
                    raise RuntimeError("Lost webcam signal")

                frame = cv2.flip(frame, 1)
                image = mp.Image(image_format=mp.ImageFormat.SRGB,
                                 data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                now = time.perf_counter()
                timestamp = max(int((now - start) * 1000), timestamp + 1)
                result = detector.detect_for_video(image, timestamp)

                now = time.perf_counter()
                roster.update(result.pose_landmarks, frame, now)
                if self.lock_players and not roster.locked:
                    roster.lock(now)
                elif not self.lock_players and roster.locked:
                    roster.unlock()

                height = round(PREVIEW_WIDTH * frame.shape[0] / frame.shape[1])
                preview = cv2.resize(frame, (PREVIEW_WIDTH, height), interpolation=cv2.INTER_AREA)
                players = roster.ready(now)
                for number, player in enumerate(players):
                    if player.last_seen == now:
                        draw_player(preview, player, number)

                fps = fps * 0.9 + 0.1 / max(now - previous, 0.001)
                previous = now
                self.latest = TrackResult(
                    preview, [PlayerView(p.move, p.angles, p.face) for p in players],
                    roster.locked, fps, now)

    def stop(self):
        self._stop_event.set()
        if self.is_alive():
            self.join(timeout=2)


def main():
    tracker = PoseTracker()
    tracker.start()
    while tracker.is_alive():
        result = tracker.latest
        if result:
            frame = result.frame.copy()
            for i, player in enumerate(result.players):
                cv2.putText(frame, f"P{i + 1}: {player.move}", (15, 30 + i * 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, PLAYER_COLORS[i][::-1], 2)
            cv2.putText(frame, f"FPS: {result.fps:.0f}", (15, frame.shape[0] - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("AI Tracking Test", frame)
        if cv2.waitKey(15) & 0xFF == ord("q"):
            break
    tracker.stop()
    cv2.destroyAllWindows()
    if tracker.error:
        print("ERROR:", tracker.error)


if __name__ == "__main__":
    main()
