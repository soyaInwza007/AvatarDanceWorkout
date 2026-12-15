"""จำว่าใครคือผู้เล่นคนไหน แม้ AI จะคืนรายชื่อคนสลับลำดับหรือหลุดไปชั่วคราว"""
import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from motion_analyzer import analyze_pose, joint_angles

MAX_PLAYERS = 4
FACE_SIZE = 192
JOIN_AFTER = 0.5      # ต้องเห็นต่อเนื่องกี่วินาทีจึงนับเป็นผู้เล่น
FORGET_AFTER = 1.0    # ก่อนเริ่มเกม: หายไปนานเท่านี้ถือว่าออก
MATCH_DISTANCE = 0.15  # ขยับได้ไกลสุดต่อเฟรม (สัดส่วนของความกว้างภาพ)

# ตำแหน่งตาซ้าย ตาขวา และปาก ในภาพหน้า (0-1 จากมุมซ้ายบน)
FACE_POINTS = np.float32([[.345, .40], [.655, .40], [.5, .735]])


@dataclass
class Player:
    x: float              # จุดกลางไหล่ (หน่วย = ความกว้างภาพ)
    y: float
    size: float           # ความกว้างไหล่
    landmarks: list
    first_seen: float = 0
    last_seen: float = 0
    move: str = "NO BODY"
    angles: dict = field(default_factory=dict)
    face: np.ndarray = None        # BGR จัดตำแหน่งตาและปากแล้ว
    face_shape: np.ndarray = None
    face_error: np.ndarray = None
    face_age: int = 0


def detect(landmarks, aspect):
    a, b = landmarks[11], landmarks[12]
    return Player(x=(a.x + b.x) / 2, y=(a.y + b.y) / 2 / aspect,
                  size=math.hypot(a.x - b.x, (a.y - b.y) / aspect), landmarks=landmarks)


def distance(p, q):
    return math.hypot(p.x - q.x, p.y - q.y)


# ตำแหน่งตาและปากในกรอบหน้าของตัวตรวจจับหน้า OpenCV
BOX_POINTS = np.float32([[.28, .38], [.72, .38], [.5, .81]])
FACE_CHECK_EVERY = 4    # เฟรม


def load_face_finder():
    try:
        finder = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
        return None if finder.empty() else finder
    except AttributeError:   # OpenCV บางรุ่นไม่มีมาให้ ใช้จุดจาก AI จับท่าอย่างเดียว
        return None


face_finder = load_face_finder()


def find_face(frame, center, face_height):
    """หาตาและปากให้แม่นขึ้น ในบริเวณรอบ ๆ ที่ AI จับท่าบอกมา"""
    half = face_height * 2.6
    x0, y0 = (max(int(c - half), 0) for c in center)
    x1, y1 = (int(c + half) for c in center)
    area = frame[y0:y1, x0:x1]
    if min(area.shape[:2]) < 20:
        return None
    scale = 200 / (2 * half)
    gray = cv2.cvtColor(cv2.resize(area, None, fx=scale, fy=scale), cv2.COLOR_BGR2GRAY)
    boxes = face_finder.detectMultiScale(cv2.equalizeHist(gray), 1.1, 4, minSize=(50, 50))
    if not len(boxes):
        return None
    x, y, w, h = max(boxes, key=lambda box: box[2])
    return (np.float32([x, y]) + BOX_POINTS * [w, h]) / scale + [x0, y0]


def cut_face(player, frame):
    """ตัดหน้าออกจากภาพ โดยดัดให้ตาและปากตรงตำแหน่งบนหัว 3D"""
    h, w = frame.shape[:2]
    lm = player.landmarks
    if lm[0].visibility < .5:
        return  # หันหลัง/ถูกบัง ใช้หน้าล่าสุดไปก่อน
    eyes = sorted(((lm[i].x * w, lm[i].y * h) for i in (2, 5)))
    mouth = ((lm[9].x + lm[10].x) / 2 * w, (lm[9].y + lm[10].y) / 2 * h)
    points = np.float32([*eyes, mouth])
    eye_width = np.hypot(*(points[1] - points[0]))
    face_height = np.hypot(*(points[2] - (points[0] + points[1]) / 2))
    if face_height < 3 or not .55 < eye_width / face_height < 1.8:
        return  # หันข้าง ภาพจะบิดเบี้ยว ใช้หน้าล่าสุดไปก่อน

    center = points.mean(axis=0)
    if face_finder and player.face_age % FACE_CHECK_EVERY == 0:
        better = find_face(frame, center, face_height)
        if better is not None:
            # จำไว้ว่าจุดของ AI คลาดไปเท่าไร (เทียบกับขนาดหน้า) แล้วใช้ชดเชยในเฟรมถัด ๆ ไป
            error = (better - points) / face_height
            player.face_error = error if player.face_error is None else player.face_error * .6 + error * .4
    player.face_age += 1
    if player.face_error is not None:
        points = np.float32(points + player.face_error * face_height)

    # ตำแหน่งตามทันที แต่รูปทรงเกลี่ยให้นิ่ง หน้าจึงไม่สั่น
    center = points.mean(axis=0)
    shape = points - center
    player.face_shape = shape if player.face_shape is None else player.face_shape * .7 + shape * .3
    matrix = cv2.getAffineTransform(np.float32(player.face_shape + center), FACE_POINTS * FACE_SIZE)
    player.face = cv2.warpAffine(frame, matrix, (FACE_SIZE, FACE_SIZE), borderMode=cv2.BORDER_REPLICATE)


class PlayerList:
    def __init__(self):
        self.slots = []
        self.locked = False

    def lock(self, now):
        """ล็อกรายชื่อผู้เล่นตอนเริ่มเกม P1 = ซ้ายสุดของจอ"""
        self.slots = self.ready(now)
        self.locked = True

    def unlock(self):
        self.locked = False

    def ready(self, now):
        return [p for p in self.slots if self.locked or now - p.first_seen >= JOIN_AFTER]

    def update(self, poses, frame, now):
        aspect = frame.shape[1] / frame.shape[0]
        found = []
        for landmarks in poses:
            new = detect(landmarks, aspect)
            # AI บางครั้งคืนคนเดิมซ้ำ
            if all(distance(new, other) > .5 * max(new.size, other.size) for other in found):
                found.append(new)

        # จับคู่คนที่ใกล้ตำแหน่งเดิมที่สุดก่อน
        pairs = sorted(((distance(old, new), i, j) for i, old in enumerate(self.slots)
                        for j, new in enumerate(found)), key=lambda pair: pair[0])
        used_old, used_new = set(), set()
        for dist, i, j in pairs:
            lost = now - self.slots[i].last_seen > FORGET_AFTER
            if i in used_old or j in used_new or (dist > MATCH_DISTANCE and not (self.locked and lost)):
                continue
            used_old.add(i)
            used_new.add(j)
            old, new = self.slots[i], found[j]
            old.x, old.y, old.size, old.landmarks = new.x, new.y, new.size, new.landmarks
            old.last_seen = now

        if not self.locked:
            self.slots = [p for p in self.slots if now - p.last_seen < FORGET_AFTER]
            for j, new in enumerate(found):
                if j not in used_new and len(self.slots) < MAX_PLAYERS:
                    new.first_seen = new.last_seen = now
                    self.slots.append(new)
            self.slots.sort(key=lambda p: p.x)

        for player in self.slots:
            if player.last_seen == now:
                player.move, _ = analyze_pose(player.landmarks, aspect)
                player.angles = joint_angles(player.landmarks, aspect)
                cut_face(player, frame)
            else:
                player.move, player.angles = "NO BODY", {}
