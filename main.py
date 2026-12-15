"""Avatar Dance Workout - แข่งพร้อมกัน 1-4 คนหน้ากล้องตัวเดียว

รัน: python main.py    (Space = เริ่ม, 1-4 = เปลี่ยนตัวละคร, R = เลือกผู้เล่นใหม่, Q / Esc = ออก)
"""
import math
import time

import cv2
import numpy as np
from ursina import Entity, Text, Ursina, Vec3, application, camera, destroy, window

from avatar_3d import IDLE, LOOKS, Avatar, LiveImage, load_human, rgb, setup_scene
from players import FACE_SIZE
from pose_detector import PLAYER_COLORS, PoseTracker
from workout_timer import WorkoutTimer

CAMERA_ID = 0
WORKOUT_DURATION = 60
COUNTDOWN = 5
MOVE_SECONDS = 5
POINTS_PER_SECOND = 10
DANCE_MOVES = ["RAISE HANDS", "T POSE", "LEFT ARM UP", "RIGHT ARM UP"]
# กางแขนพร้อมกันหลายคนจะชนกัน จึงตัดท่านี้ออกเมื่อเล่นตั้งแต่กี่คนขึ้นไป
NO_T_POSE_FROM = 3

WHITE, YELLOW, GREY = rgb(255, 255, 255), rgb(255, 225, 90), rgb(170, 180, 215)
GREEN, RED = rgb(90, 240, 140), rgb(255, 110, 110)

STAGE_Y = 2.95         # ความสูงเวทีของโค้ช
PLAYER_SPACING = 2.4
ARM_HOLD = .5
VIEW_CENTER, VIEW_HEIGHT, VIEW_DISTANCE = 2.4, 6.9, 20

# ตัดรูปหน้าให้เป็นวงกลม
PORTRAIT_MASK = cv2.circle(np.zeros((FACE_SIZE, FACE_SIZE), np.uint8), (FACE_SIZE // 2,) * 2,
                           FACE_SIZE // 2 - 2, 255, -1, cv2.LINE_AA)


class PlayerCard:
    """avatar + คะแนนของผู้เล่นหนึ่งคน"""

    def __init__(self, number, count, look):
        color = rgb(*PLAYER_COLORS[number])
        self.name = f'P{number + 1}'
        self.x = (number - (count - 1) / 2) * PLAYER_SPACING
        self.color = color
        self.avatar = None
        self.face = None
        self.set_look(look)
        self.portrait_ring = Entity(parent=camera.ui, model='circle', color=color, scale=.1, z=.02, enabled=False)
        self.portrait = LiveImage(parent=camera.ui, scale=.09, z=.01)
        self.score_text = Text(self.name, origin=(0, 0), scale=1.7, color=color)
        self.status_text = Text('', origin=(0, 0), scale=1)
        self.score = self.matched_time = self.played_time = 0
        self.arm_seen = {'left': 0, 'right': 0}

    def set_look(self, look):
        if self.avatar:
            destroy(self.avatar)
        self.avatar = Avatar(look, shirt=self.color, speed=16, bounce=.15, x=self.x)

    @property
    def accuracy(self):
        return 100 * self.matched_time / self.played_time if self.played_time else 0

    def place_text(self):
        x = self.x / VIEW_HEIGHT
        self.portrait.x = self.portrait_ring.x = x - .10
        self.portrait.y = self.portrait_ring.y = -.405
        self.score_text.position = (x + .04, -.385)
        self.status_text.position = (x + .04, -.43)

    def show_face(self, view):
        if view.face is not None:
            self.avatar.set_face(view.face)
            if view.face is not self.face:
                self.face = view.face
                self.portrait.show(np.dstack((view.face, PORTRAIT_MASK)))
                self.portrait_ring.enabled = True

    def show(self, view):
        self.show_face(view)
        self.avatar.set_angles(view.angles)
        now = time.time()
        for side in self.arm_seen:
            if f'{side}_shoulder' in view.angles:
                self.arm_seen[side] = now
            elif now - self.arm_seen[side] > ARM_HOLD:  # มองไม่เห็นแขนนานไป ให้ห้อยลง
                self.avatar.set_angles({key: IDLE[key] for key in (f'{side}_shoulder', f'{side}_elbow')})

    def remove(self):
        for item in (self.avatar, self.portrait, self.portrait_ring, self.score_text, self.status_text):
            destroy(item)


class Game(Entity):
    """สถานะ: loading -> lobby -> countdown -> playing -> finished"""

    def __init__(self, tracker, duration=WORKOUT_DURATION):
        super().__init__()
        self.tracker = tracker
        self.timer = WorkoutTimer(duration)
        self.cards = []
        self.state = 'loading'

        Entity(model='cube', scale=(3, STAGE_Y, 1.5), position=(0, STAGE_Y / 2, 2.5),
               color=rgb(38, 43, 72))
        Entity(model='cube', scale=(3.1, .08, 1.6), position=(0, STAGE_Y, 2.5),
               color=rgb(95, 110, 170))
        self.looks = list(range(4))   # ตัวละครของ P1-P4
        self.coach = Avatar(LOOKS[0], shirt=rgb(238, 238, 242), bounce=1, position=(0, STAGE_Y + .04, 2.5))

        self.webcam = LiveImage(parent=camera.ui)
        self.title = Text('Starting camera...', scale=2, color=YELLOW)
        self.info = Text('', scale=1.2)
        self.hint = Text('', origin=(0, 0), y=-.475, color=GREY)
        self.layout()

    # ---------- หน้าจอ ----------
    def layout(self):
        """จัดตามสัดส่วนหน้าต่าง (ทำทุกเฟรม เพราะผู้เล่นปรับขนาดหน้าต่างได้)"""
        aspect = window.aspect_ratio
        fov = math.degrees(2 * math.atan(VIEW_HEIGHT * aspect / 2 / VIEW_DISTANCE))
        if abs(camera.fov - fov) > .01:
            camera.fov = fov
        left = -aspect / 2 + .03
        self.title.position = (left, .46)
        self.info.position = (left, .385)
        if self.webcam.shape:
            h, w = self.webcam.shape[:2]
            width = min(.56, aspect / 2 - .2)
            self.webcam.scale = (width, width * h / w)
            self.webcam.position = (aspect / 2 - .03 - width / 2, .46 - width * h / w / 2)
        for card in self.cards:
            card.place_text()

    def set_player_count(self, count):
        if count != len(self.cards):
            for card in self.cards:
                card.remove()
            self.cards = [PlayerCard(i, count, LOOKS[self.looks[i]]) for i in range(count)]

    # ---------- เปลี่ยนสถานะ ----------
    def go_lobby(self):
        self.tracker.lock_players = False
        self.state = 'lobby'
        self.set_player_count(0)
        self.coach.set_pose('IDLE')
        self.title.text = 'JOIN THE DANCE'

    def go_countdown(self):
        self.go_lobby()
        self.state = 'countdown'
        self.countdown_end = time.time() + COUNTDOWN

    def go_playing(self, count):
        self.set_player_count(count)
        self.moves = [m for m in DANCE_MOVES if count < NO_T_POSE_FROM or m != 'T POSE']
        self.timer.start()
        self.start_time = self.last_time = time.time()
        self.state = 'playing'

    def go_finished(self):
        self.state = 'finished'
        self.coach.set_pose('IDLE')
        best = max(int(card.score) for card in self.cards)
        winners = [card for card in self.cards if int(card.score) == best]
        if best == 0:
            self.title.text = 'TIME UP!'
        elif len(self.cards) == 1:
            self.title.text = 'COMPLETE!'
        elif len(winners) == 1:
            self.title.text = f'{winners[0].name} WINS!'
        else:
            self.title.text = 'DRAW!  ' + ' '.join(card.name for card in winners)
        self.info.text = ''
        for card in self.cards:
            card.avatar.set_pose('RAISE_HANDS' if card in winners and best else 'IDLE')
            card.status_text.text = f'{self.rank(card)}   {card.accuracy:.0f}%'
            card.status_text.color = YELLOW if card in winners and best else WHITE
        self.hint.text = 'SPACE  Play again      Q  Quit'

    def rank(self, card):
        place = 1 + sum(int(other.score) > int(card.score) for other in self.cards)
        return ('1st', '2nd', '3rd', '4th')[place - 1]

    # ---------- ทุกเฟรม ----------
    def update(self):
        self.layout()
        if self.tracker.error:
            self.state = 'error'
            self.title.text = 'ERROR'
            self.info.text = self.tracker.error
            self.hint.text = 'Q  Quit'
            return
        result = self.tracker.latest
        if result is None:
            return
        self.webcam.show(result.frame)
        if self.state == 'loading':
            self.go_lobby()
        if self.state in ('lobby', 'countdown'):
            self.wait_for_players(result)
        elif self.state == 'playing':
            self.play(result)
        elif self.state == 'finished':
            for card, view in zip(self.cards, result.players):
                card.show_face(view)

    def wait_for_players(self, result):
        if self.state == 'countdown':
            left = self.countdown_end - time.time()
            if left <= 0:
                self.tracker.lock_players = True   # thread กล้องจะล็อกให้ในเฟรมถัดไป
                if not result.locked:
                    return
                if not result.players:
                    self.go_lobby()
                    return
                self.go_playing(len(result.players))
                return
            self.title.text = f'START IN {math.ceil(left)}'
        if result.locked:
            return  # รอ thread กล้องปลดล็อกจากเกมก่อน

        self.set_player_count(len(result.players))
        for card, view in zip(self.cards, result.players):
            card.show(view)
            card.status_text.text = 'READY'
            card.status_text.color = GREEN
        self.info.text = (f'Players  {len(result.players)} / 4\n'
                          'Stand where the camera\ncan see your arms\n\n'
                          'Keys 1-4  change character')
        self.hint.text = 'SPACE  Start      Q  Quit'

    def play(self, result):
        now = time.time()
        dt = min(now - self.last_time, .1)
        self.last_time = now

        target = self.moves[int((now - self.start_time) // MOVE_SECONDS) % len(self.moves)]
        self.coach.set_pose(target.replace(' ', '_'))

        stale = time.perf_counter() - result.time > .5   # กล้องค้าง ไม่ให้คะแนนจากผลเก่า
        for card, view in zip(self.cards, result.players):
            move = 'NO BODY' if stale else view.move
            card.show(view)
            card.played_time += dt
            if move == target:
                card.matched_time += dt
                card.score += POINTS_PER_SECOND * dt
            place = f'{self.rank(card)}  ' if len(self.cards) > 1 and card.score >= 1 else ''
            card.status_text.text = place + {target: 'GREAT!', 'NO BODY': "CAN'T SEE"}.get(move, '...')
            card.status_text.color = {target: GREEN, 'NO BODY': RED}.get(move, WHITE)

        for card in self.cards:
            card.score_text.text = f'{card.name}  {int(card.score)}'

        remaining = self.timer.get_remaining()
        self.title.text = target
        self.info.text = (f'Time  {remaining // 60:02d}:{remaining % 60:02d}\n'
                          f'AI FPS  {result.fps:.0f}')
        self.hint.text = 'R  Choose players again      Q  Quit'
        if self.timer.is_finished():
            self.go_finished()

    def input(self, key):
        if key == 'space' and self.state in ('lobby', 'finished'):
            self.go_countdown()
        elif key == 'r' and self.state in ('countdown', 'playing', 'finished'):
            self.go_lobby()
        elif key in ('1', '2', '3', '4') and self.state in ('lobby', 'countdown'):
            number = int(key) - 1
            if number < len(self.cards):
                self.looks[number] = (self.looks[number] + 1) % len(LOOKS)
                self.cards[number].set_look(LOOKS[self.looks[number]])
        elif key in ('q', 'escape'):
            application.quit()


def build(source=CAMERA_ID, duration=WORKOUT_DURATION):
    tracker = PoseTracker(source)
    app = Ursina(title='Avatar Dance Workout', borderless=False,
                 fullscreen=False, development_mode=False)
    for look in LOOKS:
        load_human(look['model'])   # โหลดล่วงหน้า กันกระตุกตอนผู้เล่นเข้ามา
    setup_scene()
    camera.position = (0, VIEW_CENTER, -VIEW_DISTANCE)
    camera.look_at(Vec3(0, VIEW_CENTER, 0))
    game = Game(tracker, duration)
    tracker.start()
    return app, game


def main():
    try:
        app, game = build()
    except RuntimeError as e:
        raise SystemExit(f'ERROR: {e}')
    try:
        app.run()
    finally:
        game.tracker.stop()
        for card in game.cards:
            print(f'{card.name}  Score: {int(card.score)}   Accuracy: {card.accuracy:.1f}%')


if __name__ == '__main__':
    main()
