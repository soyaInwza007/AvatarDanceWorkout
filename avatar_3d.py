"""Avatar มนุษย์ 3D สำหรับ Avatar Dance Workout

รันตรง ๆ เพื่อทดสอบ:      python avatar_3d.py
เรียกใช้จากไฟล์อื่น:        from avatar_3d import Avatar, setup_scene

โมเดลใน assets/ สร้างจาก MakeHuman (สัญญาอนุญาต CC0) ด้วย tools/build_humans.py
"""
import math
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from panda3d.core import (Geom, GeomEnums, GeomNode, GeomTriangles, GeomVertexArrayFormat,
                          GeomVertexData, GeomVertexFormat, InternalName, OmniBoundingVolume,
                          PTA_LMatrix4f, Shader, Texture as PandaTexture)
from ursina import Color, Entity, Text, Ursina, Vec3, Vec4, camera, time, window

from players import FACE_POINTS

ASSETS = Path(__file__).with_name('assets')


def rgb(r, g, b, a=255):
    """สีแบบ 0-255 (color.rgb ของ Ursina รุ่นใหม่รับค่า 0-1)"""
    return Color(r / 255, g / 255, b / 255, a / 255)


# ---------- ท่า ----------
# *_shoulder: 0 = แขนห้อยลง, 90 = กางออกข้าง, 180 = ชูขึ้น   *_elbow: ค่าบวก = งอต่อไปในทิศที่กาง
# left / right = ซ้าย / ขวาของจอ (แบบกระจกเงา ผู้เล่นทำตามได้ทันที)
IDLE = dict(left_shoulder=13, right_shoulder=13, left_elbow=-6, right_elbow=-6)

POSES = {
    'IDLE': IDLE,
    'RAISE_HANDS': dict(left_shoulder=158, right_shoulder=158, left_elbow=8, right_elbow=8),
    'T_POSE': dict(left_shoulder=90, right_shoulder=90, left_elbow=0, right_elbow=0),
    'LEFT_ARM_UP': {**IDLE, 'left_shoulder': 165, 'left_elbow': 6},
    'RIGHT_ARM_UP': {**IDLE, 'right_shoulder': 165, 'right_elbow': 6},
}

# ---------- หน้าตา ----------
BROWN, BLACK, AUBURN = rgb(62, 42, 32), rgb(30, 26, 28), rgb(112, 62, 36)
JEANS, CHARCOAL, KHAKI = rgb(58, 78, 118), rgb(50, 52, 62), rgb(150, 132, 104)
LOOKS = [
    dict(model='male', hair=BLACK, pants=JEANS),
    dict(model='female', hair=BROWN, pants=CHARCOAL),
    dict(model='male', hair=BROWN, pants=KHAKI),
    dict(model='female', hair=AUBURN, pants=JEANS),
]
SKIN = rgb(226, 172, 142)


VERTEX = '''#version 150
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
uniform mat4 bones[19];
in vec4 p3d_Vertex;
in vec3 p3d_Normal;
in vec4 joint;
in vec4 weight;
in vec4 misc;
out vec3 bind;
out vec3 bind_normal;
out vec3 normal;
out vec4 info;
out vec3 local;
void main() {
    mat4 m = bones[int(joint.x)] * weight.x + bones[int(joint.y)] * weight.y
           + bones[int(joint.z)] * weight.z + bones[int(joint.w)] * weight.w;
    vec4 p = m * vec4(p3d_Vertex.xyz, 1.0);
    gl_Position = p3d_ModelViewProjectionMatrix * vec4(p.xyz, 1.0);
    normal = mat3(p3d_ModelMatrix) * (mat3(m) * p3d_Normal);
    bind = p3d_Vertex.xyz;
    bind_normal = p3d_Normal;
    info = misc;
    local = p.xyz;
}
'''

FRAGMENT = '''#version 150
uniform sampler2D face_texture;
uniform vec4 face_u, face_v;      // ตำแหน่งบนหัว -> พิกัดภาพหน้า
uniform float face_live;          // 1 = ภาพจากกล้อง, 0 = หน้าที่วาดไว้
uniform vec4 skin, shirt, pants, hair;
in vec3 bind;
in vec3 bind_normal;
in vec3 normal;
in vec4 info;                     // วัสดุ, ขอบตัด, uv
in vec3 local;
out vec4 fragColor;

float hash(vec3 p) { p = fract(p * .3183099 + .1); p *= 17.0; return fract(p.x * p.y * p.z * (p.x + p.y + p.z)); }
float noise(vec3 x) {
    vec3 i = floor(x), f = fract(x); f = f * f * (3.0 - 2.0 * f);
    return mix(mix(mix(hash(i), hash(i + vec3(1,0,0)), f.x), mix(hash(i + vec3(0,1,0)), hash(i + vec3(1,1,0)), f.x), f.y),
               mix(mix(hash(i + vec3(0,0,1)), hash(i + vec3(1,0,1)), f.x), mix(hash(i + vec3(0,1,1)), hash(i + vec3(1,1,1)), f.x), f.y), f.z);
}
float folds(vec3 p) { return noise(p * vec3(1.5, .55, 1.5)) + .35 * noise(p * vec3(2.2, 2.6, 2.2)); }

void main() {
    if (info.y < 0.0) discard;
    int material = int(info.x + .5);
    if (material == 6 && face_live > .5) discard;

    vec3 n = normalize(normal);
    vec3 view = vec3(0.0, 0.0, -1.0);
    if (n.z > 0.0 && (material == 5 || material == 4 || material == 6)) n = -n;   // แผ่นผมสองด้าน
    vec3 key = normalize(vec3(-.45, .65, -.75));
    vec3 base; float wrap = .25, shine = 0.0, gloss = 20.0;

    if (material == 1 || material == 2) {
        float e = .06, h = folds(bind);
        vec3 slope = vec3(folds(bind + vec3(e,0,0)) - h, folds(bind + vec3(0,e,0)) - h, 0.0) / e;
        n = normalize(n - slope * vec3(1.0, 1.0, 0.0) * (material == 1 ? .17 : .15));
        base = material == 1 ? shirt.rgb : pants.rgb;
        base *= .95 + .08 * noise(bind * 24.0);
        if (material == 2) base *= .96 + .06 * sin(bind.x * 90.0 + bind.y * 60.0);
        base *= mix(.78, 1.0, smoothstep(.0, .07, info.y));                        // ตะเข็บขอบ
        shine = .05; gloss = 8.0;
    } else if (material == 3) {
        base = info.z < .30 ? vec3(.93) : vec3(.20, .21, .25);
        shine = .15; gloss = 16.0;
    } else if (material == 4) {
        float strand = noise(vec3(info.z * 26.0, info.w * 1.6, 1.0)) * .6 + noise(vec3(info.z * 60.0, info.w * 2.5, 4.0)) * .4;
        base = hair.rgb * (.62 + .75 * strand);
        if (info.y < .10 && strand * .10 > info.y) discard;                        // ปลายผมไม่เป็นเส้นตรง
        n.x += (strand - .5) * .5; n = normalize(n);
        shine = .22 * strand; gloss = 14.0;
    } else if (material == 5) {
        float r = length(info.zw);
        base = r < .20 ? vec3(.03) : r < .47 ? mix(vec3(.28,.17,.10), vec3(.14,.08,.05), smoothstep(.30,.47,r)) : vec3(.90,.88,.86);
        base *= .85; shine = .7; gloss = 90.0;
    } else if (material == 6) {
        base = vec3(.05, .04, .04);
    } else {
        base = skin.rgb * (.97 + .05 * noise(bind * 14.0));
        wrap = .42; shine = .09; gloss = 14.0;
    }

    float photo = 0.0;
    if (material == 0 || material == 5) {
        vec3 q = vec3(bind.xy, 1.0);
        vec2 uv = vec2(dot(face_u.xyz, q), dot(face_v.xyz, q));
        float front = smoothstep(.12, .55, material == 5 ? 1.0 : bind_normal.z);
        if (uv.x > 0.0 && uv.x < 1.0 && uv.y > 0.0 && uv.y < 1.0 && bind.z > 0.0) {
            vec4 t = texture(face_texture, vec2(uv.x, 1.0 - uv.y));
            float oval = 1.0 - smoothstep(.72, 1.0, length((uv - vec2(.5, .57)) / vec2(.43, .42)));
            photo = t.a * front * (face_live > .5 ? oval : (material == 5 ? 0.0 : 1.0));
            base = mix(base, t.rgb, photo);
        }
    }
    photo *= face_live;

    float d = dot(n, key);
    float diffuse = clamp((d + wrap) / (1.0 + wrap), 0.0, 1.0);
    float sky = .5 + .5 * n.y;
    vec3 light = vec3(1.0, .96, .90) * diffuse * .78 + mix(vec3(.24, .22, .27), vec3(.42, .46, .56), sky);
    if (material == 0) light += vec3(.16, .04, .02) * smoothstep(.35, .0, abs(d + .12));   // แสงทะลุผิว
    float ao = material == 0 ? mix(.72, 1.0, smoothstep(-.9, -.1, n.y)) : 1.0;
    vec3 c = base * light * ao;
    c = mix(c, base * (.80 + .25 * diffuse), photo);        // ภาพถ่ายมีแสงของตัวเองอยู่แล้ว
    c += shine * (1.0 - photo) * pow(max(dot(n, normalize(key + view)), 0.0), gloss);
    float rim = pow(1.0 - clamp(-n.z, 0.0, 1.0), 3.0);
    c += rim * vec3(.16, .20, .34) * (1.0 - photo) * (material == 5 ? 0.0 : 1.0);
    fragColor = vec4(c, 1.0);
}
'''


@lru_cache
def human_shader():
    return Shader.make(Shader.SL_GLSL, VERTEX, FRAGMENT)


class Human:
    """mesh + โครงกระดูก โหลดครั้งเดียวแล้วใช้ร่วมกันทุกตัว"""

    def __init__(self, name):
        data = np.load(ASSETS / f'human_{name}.npz')
        self.pivot = data['pivot'].astype(float)
        self.index = {bone: i for i, bone in enumerate(data['bones'])}
        self.ground = float(data['ground'])
        self.height = float(data['position'][:, 1].max()) - self.ground
        self.tip = dict(zip('LR', data['tip'].astype(float)))
        self.node = self._make_node(data)

        # affine: ตำแหน่งบนหัว -> พิกัดภาพหน้า
        points = np.c_[data['face'], np.ones(3)]
        self.face_u, self.face_v = np.linalg.solve(points, FACE_POINTS).T

    @staticmethod
    def _make_node(data):
        rows = np.concatenate([data[k] for k in ('position', 'normal', 'joint', 'weight', 'misc')], axis=1)
        layout = GeomVertexArrayFormat()
        for column, size, kind in (('vertex', 3, Geom.C_point), ('normal', 3, Geom.C_normal),
                                   ('joint', 4, Geom.C_other), ('weight', 4, Geom.C_other),
                                   ('misc', 4, Geom.C_other)):
            layout.addColumn(InternalName.make(column), size, Geom.NT_float32, kind)
        fmt = GeomVertexFormat()
        fmt.addArray(layout)
        vertices = GeomVertexData('human', GeomVertexFormat.registerFormat(fmt), Geom.UH_static)
        vertices.uncleanSetNumRows(len(rows))
        vertices.modifyArrayHandle(0).copyDataFrom(rows.astype('f4').tobytes())

        triangles = GeomTriangles(Geom.UH_static)
        triangles.setIndexType(GeomEnums.NT_uint32)
        index = triangles.modifyVertices()
        index.uncleanSetNumRows(data['triangle'].size)
        index.modifyHandle().copyDataFrom(data['triangle'].tobytes())
        geom = Geom(vertices)
        geom.addPrimitive(triangles)
        node = GeomNode('human')
        node.addGeom(geom)
        node.setBounds(OmniBoundingVolume())   # ท่าทางคิดบนการ์ดจอ Panda จึงไม่รู้ขอบเขตจริง
        node.setFinal(True)
        return node


@lru_cache
def load_human(name):
    return Human(name)


def unit_vector(v):
    return v / np.linalg.norm(v)


def rotation_between(a, b):
    """เมทริกซ์หมุนที่สั้นที่สุดจากทิศ a ไปทิศ b"""
    a, b = unit_vector(a), unit_vector(b)
    v, c = np.cross(a, b), a @ b
    if c < -.9999:
        return np.diag([-1., -1., 1.])
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k / (1 + c)


def rotation(axis, degrees):
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array({'x': [[1, 0, 0], [0, c, -s], [0, s, c]],
                     'y': [[c, 0, s], [0, 1, 0], [-s, 0, c]],
                     'z': [[c, -s, 0], [s, c, 0], [0, 0, 1]]}[axis])


def arm_direction(angle, side):
    """ทิศของแขน (x = ขวาจอ, y = ขึ้น, z = เข้าหาคนดู)"""
    out = math.sin(math.radians(angle))
    forward = .10 + .75 * max(0, -out)   # แขนพาดหน้าลำตัว ให้ยื่นออกมาไม่ทะลุตัว
    return np.array([side * out, -math.cos(math.radians(angle)), forward])


@lru_cache
def painted_face():
    """คิ้ว ปาก แก้ม สำหรับตัวที่ไม่ได้ใช้หน้าจากกล้อง"""
    size = 512
    image = np.zeros((size, size, 4), np.uint8)

    def stroke(draw, color, alpha, blur):
        mask = np.zeros((size, size), np.uint8)
        draw(mask)
        mask = cv2.GaussianBlur(mask, (0, 0), blur).astype(float) / 255 * alpha
        old = image[..., 3] / 255
        total = mask + old * (1 - mask)
        for c in range(3):
            image[..., c] = (color[c] * mask + image[..., c] * old * (1 - mask)) / np.maximum(total, 1e-6)
        image[..., 3] = total * 255

    def px(x, y):
        return int(x * size), int(y * size)

    for s in (-1, 1):
        stroke(lambda m: cv2.circle(m, px(.5 + s * .20, .60), 42, 255, -1), (120, 125, 215), .30, 20)
        brow = np.array([px(.5 + s * x, y) for x, y in
                         ((.07, .325), (.13, .302), (.20, .290), (.255, .312), (.20, .303), (.13, .322), (.072, .345))])
        stroke(lambda m: cv2.fillPoly(m, [brow], 255), (35, 42, 58), .85, 2.5)
    stroke(lambda m: cv2.ellipse(m, px(.5, .735), (56, 19), 0, 0, 360, 255, -1), (98, 92, 188), .60, 6)
    return image


class LiveTexture:
    """texture ที่เปลี่ยนภาพได้ทุกเฟรม รับ numpy BGR หรือ BGRA"""

    def __init__(self):
        self.texture = PandaTexture('live')
        self.texture.setWrapU(PandaTexture.WM_clamp)
        self.texture.setWrapV(PandaTexture.WM_clamp)
        self.shape = self.shown = None

    def show(self, image):
        if image is self.shown:
            return False
        if image.shape != self.shape:
            h, w, channels = image.shape
            fmt = PandaTexture.F_rgba if channels == 4 else PandaTexture.F_rgb
            self.texture.setup2dTexture(w, h, PandaTexture.T_unsigned_byte, fmt)
            self.shape = image.shape
        self.texture.setRamImage(image[::-1].tobytes())  # Panda3D เก็บภาพจากล่างขึ้นบน
        self.shown = image
        return True


class LiveImage(Entity):
    """แผ่นภาพแบน ใช้แสดงภาพกล้องและรูปหน้า"""

    def __init__(self, **kwargs):
        super().__init__(model='quad', enabled=False, **kwargs)
        self.live = LiveTexture()
        self.model.setTexture(self.live.texture, 1)

    @property
    def shape(self):
        return self.live.shape

    def show(self, image):
        self.live.show(image)
        self.enabled = True


class Avatar(Entity):
    HEIGHT = 2.25
    HEAD_SIZE = 1.2     # ขยายหัวเล็กน้อยให้เห็นหน้าผู้เล่นชัด

    def __init__(self, look=LOOKS[0], shirt=rgb(235, 75, 85), speed=9, bounce=0, **kwargs):
        super().__init__(**kwargs)
        self.human = load_human(look['model'])
        self.speed = speed      # ยิ่งมากยิ่งเปลี่ยนท่าเร็ว
        self.bounce = bounce    # 0 = ยืนนิ่ง, 1 = ย่อเข่าตามจังหวะ
        self.pose = 'IDLE'
        self.target = dict(IDLE)
        self.angles = dict(IDLE)
        self.clock = 0
        self.skin = np.array([SKIN.r, SKIN.g, SKIN.b])
        self.bones = PTA_LMatrix4f.emptyArray(len(self.human.pivot))
        self.face = LiveTexture()
        self.face.show(painted_face())

        # เงาใต้เท้า
        Entity(parent=self, model='circle', rotation_x=90, y=.02, scale=(1.25, .8),
               color=rgb(10, 12, 24, 150))
        # copy เฉพาะ node (mesh ข้างในยังใช้ร่วมกัน) ไม่งั้นทุกตัวจะได้สี หน้า และท่าเดียวกัน
        self.mesh = self.attachNewNode(self.human.node.makeCopy())
        self.mesh.setTwoSided(True)
        self.mesh.setShader(human_shader())
        self.mesh.setShaderInputs(
            bones=self.bones, shirt=Vec4(*shirt), pants=Vec4(*look['pants']),
            hair=Vec4(*look['hair']), skin=Vec4(*self.skin, 1), face_texture=self.face.texture,
            face_live=0.0, face_u=Vec4(*self.human.face_u, 0), face_v=Vec4(*self.human.face_v, 0))
        self._apply()

    # ---------- ใช้จากเกม ----------
    def set_pose(self, name):
        if name not in POSES:
            raise ValueError(f'ไม่รู้จักท่า {name!r} มีแค่ {list(POSES)}')
        self.pose = name
        self.target = dict(POSES[name])

    def set_angles(self, angles):
        """ขยับแขนตามมุมจริงของผู้เล่น ข้อต่อที่ไม่ได้ส่งมาจะค้างท่าเดิม"""
        self.target.update(angles)

    def set_face(self, image):
        """ฉายหน้าผู้เล่น (BGR จัดตาและปากตรงกับ FACE_POINTS แล้ว) ลงบนหัว 3D"""
        first = self.face.shape is None or self.face.shape[2] == 4
        if not self.face.show(image):
            return
        # ปรับสีผิวทั้งตัวให้เข้ากับแก้มของผู้เล่น
        h, w = image.shape[:2]
        cheeks = np.concatenate([image[int(h * .52):int(h * .62), int(w * a):int(w * b)].reshape(-1, 3)
                                 for a, b in ((.26, .38), (.62, .74))])
        color = np.median(cheeks, axis=0)[::-1] / 255
        self.skin = color if first else self.skin + (color - self.skin) * .05
        self.mesh.setShaderInputs(face_live=1.0, skin=Vec4(*self.skin, 1))

    # ---------- อนิเมชัน (Ursina เรียก update ทุกเฟรม) ----------
    def update(self):
        self.clock += time.dt
        blend = 1 - math.exp(-self.speed * time.dt)  # ลื่นเท่ากันทุก FPS
        for name, target in self.target.items():
            self.angles[name] += (target - self.angles[name]) * blend
        self._apply()

    def _apply(self):
        human, pivot, index = self.human, self.human.pivot, self.human.index
        beat = .5 - .5 * math.cos(self.clock * 2 * math.pi * 1.6)
        sway = math.sin(self.clock * math.pi * 1.6)
        rot, pos = {}, {}

        def place(bone, parent, r):
            rot[bone] = r
            pos[bone] = pos[parent] + rot[parent] @ (pivot[index[bone]] - pivot[index[parent]])

        def rest(a, b):
            return pivot[index[b]] - pivot[index[a]]

        pos['hips'] = pivot[index['hips']] + [sway * .10 * self.bounce, 0, 0]
        rot['hips'] = rotation('z', sway * 2 * self.bounce)
        breath = math.sin(self.clock * 1.9)
        place('spine', 'hips', rotation('z', -sway * 1.5 * self.bounce))
        place('chest', 'spine', rotation('z', -sway * 2 * self.bounce) @ rotation('x', -.5 * breath))
        place('neck', 'chest', rotation('x', .3 * breath))
        place('head', 'neck', rotation('z', sway * 2.5 * self.bounce))

        for name, s, side in (('left', '.R', -1), ('right', '.L', 1)):
            upper = self.angles[f'{name}_shoulder']
            fore = upper + self.angles[f'{name}_elbow']
            lift = max(0, min(1, (upper - 35) / 130))
            place('clav' + s, 'chest', rot['chest'] @ rotation('z', side * 26 * lift))
            r = rot['clav' + s]
            r = rotation_between(r @ rest('arm' + s, 'fore' + s), arm_direction(upper, side)) @ r
            place('arm' + s, 'clav' + s, r)
            r = rotation_between(r @ rest('fore' + s, 'hand' + s), arm_direction(fore, side)) @ r
            place('fore' + s, 'arm' + s, r)
            hand = human.tip[s[1]] - pivot[index['hand' + s]]
            r = rotation_between(r @ hand, arm_direction(fore, side) + [0, 0, .12]) @ r
            place('hand' + s, 'fore' + s, r)

            knee = math.radians(4 + 24 * beat * self.bounce)
            r = rotation_between(rest('thigh' + s, 'shin' + s),
                                 np.array([side * .10, -math.cos(knee), math.sin(knee)]))
            place('thigh' + s, 'hips', r)
            r = rotation_between(rest('shin' + s, 'foot' + s),
                                 np.array([side * .05, -math.cos(knee), -math.sin(knee)]))
            place('shin' + s, 'thigh' + s, r)
            place('foot' + s, 'shin' + s, rotation('y', side * 6))

        # ให้เท้าติดพื้นเสมอ
        foot = index['foot.L']
        drop = pivot[foot][1] - (pos['foot.L'][1] + pos['foot.R'][1]) / 2

        scale = self.HEIGHT / human.height
        axes = np.diag([scale, scale, -scale])   # MakeHuman หันหน้าไป +z ส่วนกล้องเกมอยู่ฝั่ง -z
        out = np.zeros((len(pivot), 4, 4), 'f4')
        for bone, i in index.items():
            turn = rot[bone] * (self.HEAD_SIZE if bone == 'head' else 1)
            move = pos[bone] - turn @ pivot[i] + [0, drop - human.ground, 0]
            out[i, :3, :3] = (axes @ turn).T    # Panda3D เก็บเมทริกซ์แบบแถว
            out[i, 3, :3] = axes @ move
            out[i, 3, 3] = 1
        self.bones.setData(out.tobytes())
        self.mesh.setShaderInput('bones', self.bones)


def setup_scene():
    """กล้องและพื้น เรียกหนึ่งครั้งหลังสร้าง Ursina()"""
    window.color = rgb(25, 28, 45)
    camera.position = (0, 1.9, -8)
    camera.fov = 36
    camera.look_at(Vec3(0, 1.25, 0))

    Entity(model='plane', scale=20, color=rgb(45, 50, 75))
    for i in range(-10, 11):
        Entity(model='cube', position=(i, .005, 0), scale=(.02, .01, 20), color=rgb(70, 82, 125))
        Entity(model='cube', position=(0, .005, i), scale=(20, .01, .02), color=rgb(70, 82, 125))


KEYS = {'0': 'IDLE', '1': 'RAISE_HANDS', '2': 'T_POSE',
        '3': 'LEFT_ARM_UP', '4': 'RIGHT_ARM_UP'}


def main():
    app = Ursina(title='Avatar Dance Workout - 3D Avatar',
                 borderless=False, fullscreen=False, development_mode=False)
    setup_scene()
    avatars = [Avatar(LOOKS[0], rgb(75, 150, 235), x=-1.25, bounce=1),
               Avatar(LOOKS[1], rgb(235, 85, 110), x=1.25, bounce=1)]
    label = Text('IDLE', origin=(-.5, .5), position=(-.75, .45), scale=2)
    Text('1 Raise Hands   2 T Pose   3 Left Arm Up   4 Right Arm Up   0 Idle',
         origin=(0, 0), y=-.45)

    def on_key(key):
        if key in KEYS:
            for avatar in avatars:
                avatar.set_pose(KEYS[key])
            label.text = KEYS[key].replace('_', ' ')

    controller = Entity()
    controller.input = on_key
    return app, avatars


if __name__ == '__main__':
    main()[0].run()
