"""สร้าง assets/human_*.npz จากข้อมูล MakeHuman (CC0)  ไม่ต้องรันเพื่อเล่นเกม

git clone --depth 1 https://github.com/makehumancommunity/makehuman
python tools/build_humans.py makehuman/makehuman/data
"""
import json
import sys
from pathlib import Path

import numpy as np

DATA = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent.parent / "assets"
SKIN, SHIRT, PANTS, SHOE, HAIR, EYE, LASH = range(7)
BONES = ["hips", "spine", "chest", "neck", "head",
         "clav.L", "arm.L", "fore.L", "hand.L", "clav.R", "arm.R", "fore.R", "hand.R",
         "thigh.L", "shin.L", "foot.L", "thigh.R", "shin.R", "foot.R"]
PREFIX = [("pelvis", "hips"), ("root", "hips"), ("spine05", "spine"), ("spine04", "spine"),
          ("spine03", "spine"), ("spine", "chest"), ("breast", "chest"), ("neck", "neck"),
          ("clavicle", "clav"), ("shoulder", "clav"), ("upperarm", "arm"), ("lowerarm", "fore"),
          ("wrist", "hand"), ("metacarpal", "hand"), ("finger", "hand"),
          ("upperleg", "thigh"), ("lowerleg", "shin"), ("foot", "foot"), ("toe", "foot")]


def group_of(bone):
    for prefix, group in PREFIX:
        if bone.startswith(prefix):
            side = bone[-2:] if group + ".L" in BONES else ""
            return BONES.index(group + side)
    return BONES.index("head")


def load_obj():
    verts, faces, current = [], {}, None
    for line in open(DATA / "3dobjs/base.obj"):
        if line.startswith("v "):
            verts.append([float(x) for x in line.split()[1:4]])
        elif line.startswith("g "):
            current = line[2:].strip()
        elif line.startswith("f "):
            faces.setdefault(current, []).append([int(x.split("/")[0]) - 1 for x in line.split()[1:]])
    return np.array(verts), {k: np.array(v) for k, v in faces.items()}


def morph(verts, recipe):
    verts = verts.copy()
    for name, amount in recipe.items():
        for line in open(DATA / "targets" / f"{name}.target"):
            if line[0] != "#" and line.strip():
                i, *delta = line.split()
                verts[int(i)] += amount * np.array(delta, float)
    return verts


def normals(v, f):
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 2]] - v[f[:, 0]], v[f[:, 3]] - v[f[:, 1]])
    for k in range(4):
        np.add.at(n, f[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)


def edges(f):
    e = np.sort(np.concatenate([f[:, [i, (i + 1) % 4]] for i in range(4)]), axis=1)
    return np.unique(e, axis=0, return_inverse=True, return_counts=True)


def smooth(v, f, times, amount=.5):
    e, _, count = edges(f)
    rim = np.unique(e[count == 1])
    v = v.copy()
    for _ in range(times):
        total, degree = np.zeros_like(v), np.zeros(len(v))
        for a, b in ((0, 1), (1, 0)):
            np.add.at(total, e[:, a], v[e[:, b]])
            np.add.at(degree, e[:, a], 1)
        new = v + amount * (total / np.maximum(degree, 1)[:, None] - v)
        new[rim] = v[rim]
        v = new
    return v


def subdivide(v, w, f):
    """Catmull-Clark หนึ่งรอบ"""
    nv, (e, inv, count) = len(v), edges(f)
    inv = inv.reshape(4, -1)
    fp, fw = v[f].mean(1), w[f].mean(1)
    mid, ew = v[e].mean(1), w[e].mean(1)
    esum = np.zeros_like(mid)
    for k in range(4):
        np.add.at(esum, inv[k], fp)
    inner = count == 2
    ep = mid.copy()
    ep[inner] = (mid[inner] + esum[inner] / 2) / 2
    fsum, msum, deg = np.zeros_like(v), np.zeros_like(v), np.zeros(nv)
    for k in range(4):
        np.add.at(fsum, f[:, k], fp)
        np.add.at(deg, f[:, k], 1)
    edeg = np.zeros(nv)
    for k in (0, 1):
        np.add.at(msum, e[:, k], mid)
        np.add.at(edeg, e[:, k], 1)
    n = np.maximum(deg, 1)[:, None]
    new = (fsum / n + 2 * msum / np.maximum(edeg, 1)[:, None] + (n - 3) * v) / n
    rim = np.unique(e[~inner])
    rsum, rdeg = np.zeros_like(v), np.zeros(nv)
    for k in (0, 1):
        np.add.at(rsum, e[~inner, k], mid[~inner])
        np.add.at(rdeg, e[~inner, k], 1)
    new[rim] = v[rim] / 2 + rsum[rim] / rdeg[rim, None] / 2
    ei, fi = nv + inv, nv + len(e) + np.arange(len(f))
    quads = [np.stack([f[:, k], ei[k], fi, ei[k - 1]], 1) for k in range(4)]
    return np.concatenate([new, ep, fp]), np.concatenate([w, ew, fw]), np.concatenate(quads)


def build(name, recipe, long_hair):
    base, faces = load_obj()
    verts = morph(base, recipe)
    rig = json.load(open(DATA / "rigs/default.mhskel"))
    weights = np.zeros((len(verts), len(BONES)))
    for bone, pairs in json.load(open(DATA / "rigs/default_weights.mhw"))["weights"].items():
        for i, w in pairs:
            weights[i, group_of(bone)] += w

    def joint(bone, end="head"):
        return verts[rig["joints"][rig["bones"][bone][end]]].mean(0)

    pivots = {"hips": joint("root"), "spine": joint("spine05"), "chest": joint("spine02"),
              "neck": joint("neck01"), "head": joint("head")}
    for s in (".L", ".R"):
        pivots |= {"clav" + s: joint("clavicle" + s), "arm" + s: joint("upperarm01" + s),
                   "fore" + s: joint("lowerarm01" + s), "hand" + s: joint("wrist" + s),
                   "thigh" + s: joint("upperleg01" + s), "shin" + s: joint("lowerleg01" + s),
                   "foot" + s: joint("foot" + s)}
    tips = np.array([joint("finger3-3" + s, "tail") for s in (".L", ".R")])

    def part(f):
        ids, f = np.unique(f, return_inverse=True)
        w = weights[ids]
        missing = w.sum(1) < .01
        w[missing, BONES.index("head")] = 1
        return verts[ids], w / w.sum(1, keepdims=True), f.reshape(-1, 4)

    # ค่าบอกตำแหน่งบนลำตัว ใช้ตัดขอบเสื้อผ้าให้เรียบ
    def along(v, a, b):
        axis = pivots[b] - pivots[a]
        return (v - pivots[a]) @ axis / (axis @ axis)

    hip_y, knee_y = pivots["thigh.L"][1], pivots["shin.L"][1]
    neck_y, neck_z = pivots["neck"][1], pivots["neck"][2]

    def shirt_edge(v, w):
        """> 0 = มีเสื้อคลุม"""
        arm = np.full(len(v), 9.)
        on_arm = w[:, [6, 7, 8, 10, 11, 12]].sum(1) > .3
        for s in (".L", ".R"):
            side = on_arm & (v[:, 0] * (1 if s == ".L" else -1) > 0)
            arm[side] = (.62 - along(v, "arm" + s, "fore" + s))[side] * 2
        collar = neck_y - .12 - (v[:, 2] - neck_z) * .42 - v[:, 1]
        collar[on_arm] = 9
        hem = v[:, 1] - (hip_y - .42)
        hem[on_arm] = 9
        return np.minimum(np.minimum(arm, collar), hem)

    def pants_edge(v, w):
        ankle = v[:, 1] - (pivots["foot.L"][1] + .12)
        waist = hip_y + .75 - v[:, 1]
        arms = w[:, [5, 6, 7, 8, 9, 10, 11, 12]].sum(1)
        return np.where(arms > .3, -9, np.minimum(ankle, waist))

    out = []   # (pos, normal, weights, quads, material, cut, uv)

    def add(v, w, f, material, cut=None, uv=None, n=None):
        n = normals(v, f) if n is None else n
        cut = np.full(len(v), 9.) if cut is None else cut
        uv = v[:, :2] if uv is None else uv
        keep = (cut[f] > 0).any(1)
        out.append((v, n, w, f[keep], material, cut, uv))

    # ---------- ผิวหนัง ซ่อนส่วนที่อยู่ใต้เสื้อผ้า ----------
    v, w, f = part(faces["body"])
    foot = w[:, [15, 18]].sum(1)
    hidden = np.maximum.reduce([shirt_edge(v, w) - .24, pants_edge(v, w) - .12, foot - .5])
    add(v, w, f, SKIN, -hidden)
    body_v, body_w, body_f, body_n = v, w, f, normals(v, f)

    # ---------- เสื้อ กางเกง รองเท้า จากชั้นแนบตัวของ MakeHuman ----------
    v, w, f = part(faces["helper-tights"])
    v, w, f = subdivide(v, w, f)

    soft = smooth(v, f, 14)
    n = normals(soft, f)
    drop = np.clip((neck_y - soft[:, 1]) / (neck_y - hip_y), 0, 1.1)
    sleeve = np.clip(np.abs(soft[:, 0]) - abs(pivots["arm.L"][0]), 0, 1)
    loose = .07 + .12 * drop ** 2 + .10 * sleeve
    add(soft + n * loose[:, None], w, f, SHIRT, shirt_edge(v, w))

    soft = smooth(v, f, 10)
    n = normals(soft, f)
    leg = np.clip((hip_y - soft[:, 1]) / (hip_y - pivots["foot.L"][1]), 0, 1)
    loose = .05 + .05 * np.clip(leg * 4, 0, 1) + .20 * np.clip((leg - .45) / .55, 0, 1)
    add(soft + n * loose[:, None], w, f, PANTS, pants_edge(v, w))

    soft = smooth(v, f, 8)
    n = normals(soft, f)
    shoe = soft + n * .09
    ground = v[:, 1].min() - .08
    near = np.clip((ground + .45 - shoe[:, 1]) / .45, 0, 1)
    shoe[:, 1] = np.where(v[:, 1] < ground + .30, ground + (shoe[:, 1] - ground) * .55, shoe[:, 1])
    shoe += n * near[:, None] * .03
    add(shoe, w, f, SHOE, pivots["foot.L"][1] + .22 - v[:, 1], np.stack([shoe[:, 1] - ground, shoe[:, 2]], 1))

    # ---------- ผม ----------
    head = pivots["head"]
    eyes = verts[np.unique(faces["helper-l-eye"])].mean(0)
    top = body_v[:, 1].max()
    scale = top - eyes[1]
    y = (body_v[:, 1] - eyes[1]) / scale          # 0 = ตา, 1 = กลางกระหม่อม
    z = (body_v[:, 2] - head[2]) / scale
    x = np.abs(body_v[:, 0]) / scale
    front = np.clip((z - .25) / .6, 0, 1)
    hairline = -.62 + 1.17 * front ** .55 - .06 * np.cos(x * 5) * front
    ear = (x > .60) & (y < .12) & (y > -.75) & (z > -.25) & (z < .45)
    edge = np.where(ear, -1, y - hairline)
    edge[body_w[:, 4] < .5] = -1
    strands = (np.sin(body_v[:, 0] * 23 + np.sin(body_v[:, 2] * 9) * 2) +
               np.sin(body_v[:, 2] * 19 + body_v[:, 1] * 7)) * .012
    thick = (.10 + .30 * np.clip(y, 0, 1)) if not long_hair else (.10 + .16 * np.clip(y, 0, 1))
    grow = np.clip(edge / .28, 0, 1) ** .6
    scalp = smooth(body_v, body_f, 3)
    hv = scalp + body_n * (.01 + (thick + strands) * grow)[:, None]
    used = (edge[body_f] > -.15).all(1)
    ids, hf = np.unique(body_f[used], return_inverse=True)
    hv2, hw2, hf2 = subdivide(np.c_[hv[ids], edge[ids]], body_w[ids], hf.reshape(-1, 4))
    add(hv2[:, :3], hw2, hf2, HAIR, hv2[:, 3], np.stack([hv2[:, 0], hv2[:, 1] - hv2[:, 2]], 1))
    if long_hair:
        v, w, f = part(faces["helper-hair"])
        v, w, f = subdivide(*subdivide(v, w, f))
        length = pivots["neck"][1] + .05
        wave = np.sin(v[:, 0] * 5 + v[:, 2] * 4) * .16
        # เปิดหน้า: ตัดปอยผมที่ห้อยบังหน้า
        face_side = eyes[0] * 2.45
        in_front = v[:, 2] > head[2] + scale * .30
        veil = np.where(in_front & (v[:, 1] > pivots["neck"][1] - .3),
                        (np.abs(v[:, 0]) - face_side) * 1.5, 9)
        head_only = np.zeros_like(w)
        head_only[:, 4] = 1
        add(v, head_only, f, HAIR, np.minimum(v[:, 1] - length - wave, veil), np.stack([v[:, 0] + v[:, 2], v[:, 1]], 1))

    # ---------- ตา ขนตา ----------
    for s in "lr":
        v, w, f = part(faces[f"helper-{s}-eye"])
        v, w, f = subdivide(v, w, f)
        c = (v.min(0) + v.max(0)) / 2
        r = (v.max(0) - v.min(0))[1] / 2
        add(v, w, f, EYE, uv=(v[:, :2] - c[:2]) / r)
        for k in "12":
            add(*part(faces[f"helper-{s}-eyelashes-{k}"]), LASH)

    # ---------- รวมและย่อ ----------
    pos, nor, jnt, wgt, misc, tri, offset = [], [], [], [], [], [], 0
    for v, n, w, f, material, cut, uv in out:
        ids, f = np.unique(f, return_inverse=True)
        f = f.reshape(-1, 4)
        top4 = np.argsort(-w[ids], axis=1)[:, :4]
        w4 = np.take_along_axis(w[ids], top4, 1)
        pos.append(v[ids]); nor.append(n[ids]); jnt.append(top4)
        wgt.append(w4 / w4.sum(1, keepdims=True))
        misc.append(np.c_[np.full(len(ids), material), cut[ids], uv[ids]])
        tri.append(np.concatenate([f[:, [0, 1, 2]], f[:, [0, 2, 3]]]) + offset)
        offset += len(ids)

    mouth = (joint("oris05") + joint("oris01")) / 2
    face = np.array([[-eyes[0], eyes[1]], [eyes[0], eyes[1]], [0, mouth[1]]])
    OUT.mkdir(exist_ok=True)
    np.savez_compressed(
        OUT / f"human_{name}.npz",
        position=np.concatenate(pos).astype("f4"), normal=np.concatenate(nor).astype("f4"),
        joint=np.concatenate(jnt).astype("f4"), weight=np.concatenate(wgt).astype("f4"),
        misc=np.concatenate(misc).astype("f4"), triangle=np.concatenate(tri).astype("u4"),
        bones=np.array(BONES), pivot=np.array([pivots[b] for b in BONES], "f4"),
        tip=tips.astype("f4"), face=face.astype("f4"), ground=np.float32(ground))
    print(name, offset, "vertices", sum(map(len, tri)), "triangles", "ground", ground, "top", top)


def recipe(sex, muscle, weight):
    m = "macrodetails/"
    body = f"{sex}-young-{muscle}-{weight}"
    return {f"{m}universal-{body}": 1, f"{m}proportions/{body}-idealproportions": .6,
            f"{m}asian-{sex}-young": .5, f"{m}caucasian-{sex}-young": .5,
            "expression/units/asian/mouth-corner-puller": .25,
            "expression/units/caucasian/mouth-corner-puller": .25}


build("male", recipe("male", "averagemuscle", "averageweight"), False)
female = recipe("female", "averagemuscle", "averageweight")
female["breast/female-young-averagemuscle-averageweight-averagecup-averagefirmness"] = 1
build("female", {k: v for k, v in female.items() if (DATA / "targets" / f"{k}.target").exists()}, True)
