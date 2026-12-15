import math

# MediaPipe: (ไหล่, ศอก, ข้อมือ) ของแขนแต่ละข้าง
ARMS = ((11, 13, 15), (12, 14, 16))

# มุมแขนเทียบกับแนวดิ่ง: 0 = ห้อยลง, 90 = กางระดับไหล่, 180 = ชูตรงขึ้น
ARM_UP_MIN = 130
T_POSE_MIN, T_POSE_MAX = 65, 115
# ถ้าขึ้น CAN'T SEE บ่อยทั้งที่ยืนชัด ลองลดเหลือ 0.3
MIN_VISIBILITY = 0.5


def outward_angle(a, b, side, aspect):
    """มุมของท่อน a->b  side: -1 = แขนฝั่งซ้ายของจอ, 1 = ฝั่งขวา  ค่าบวก = กางออกนอกตัว"""
    # x, y ของ MediaPipe ถูกย่อเป็น 0-1 แยกกัน ต้องคูณสัดส่วนภาพก่อนคิดมุม
    angle = math.degrees(math.atan2((b.x - a.x) * aspect * side, b.y - a.y))
    return angle + 360 if angle < -90 else angle


def get_arms(landmarks):
    """คืน (แขนซ้าย, แขนขวา) ตามฝั่งบนจอ ซึ่งตรงกับแขนจริงของผู้เล่นในภาพกระจก

    ในภาพกระจก MediaPipe เรียกซ้าย/ขวาสลับกับตัวจริง จึงดูจากตำแหน่งบนจอแทน
    """
    arms = [tuple(landmarks[i] for i in arm) for arm in ARMS]
    return sorted(arms, key=lambda arm: arm[0].x)


def analyze_pose(landmarks, aspect=4 / 3):
    """คืนค่า (ชื่อท่า, คะแนนความตรง)  ภาพต้องกลับซ้ายขวาแบบกระจกมาแล้ว"""
    if not landmarks:
        return "NO BODY", 0

    arms = get_arms(landmarks)
    if any(p.visibility < MIN_VISIBILITY for s, _, w in arms for p in (s, w)):
        return "NO BODY", 0

    left, right = (abs(outward_angle(s, w, side, aspect))
                   for (s, _, w), side in zip(arms, (-1, 1)))
    # แขนที่ชูเลยแนวดิ่งเข้าหาหัว (181-270) ให้นับเป็นชูเหมือนกัน
    left, right = (360 - a if a > 180 else a for a in (left, right))

    left_up = left >= ARM_UP_MIN
    right_up = right >= ARM_UP_MIN

    if left_up and right_up:
        return "RAISE HANDS", 100
    if all(T_POSE_MIN <= a <= T_POSE_MAX for a in (left, right)):
        return "T POSE", 100
    if left_up:
        return "LEFT ARM UP", 100
    if right_up:
        return "RIGHT ARM UP", 100
    return "KEEP MOVING", 0


def joint_angles(landmarks, aspect=4 / 3):
    """มุมข้อต่อแขนสำหรับ Avatar.set_angles (เฉพาะแขนข้างที่กล้องเห็นชัด)"""
    angles = {}
    for (s, e, w), name, side in zip(get_arms(landmarks), ('left', 'right'), (-1, 1)):
        if min(s.visibility, e.visibility, w.visibility) < MIN_VISIBILITY:
            continue
        upper = outward_angle(s, e, side, aspect)
        bend = outward_angle(e, w, side, aspect) - upper
        angles[f'{name}_shoulder'] = upper
        angles[f'{name}_elbow'] = (bend + 180) % 360 - 180
    return angles
