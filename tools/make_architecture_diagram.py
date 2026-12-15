#!/usr/bin/env python3
"""產生「繞箱子任務」的 GRaD-Nav++ 訓練／推論架構圖（draw.io 檔，8 頁），並做版面自動檢查。

所有方塊座標與連線轉角都在這裡寫死（連線是 edgeStyle=none 的折線），所以輸出是確定的；
檢查項目：連線穿過非起訖方塊、文字壓到方塊或連線、方塊互相重疊、連線互相交叉、超出頁面。

用法：
  python tools/make_architecture_diagram.py                       # 產生 .drawio 並檢查
  python tools/make_architecture_diagram.py --export              # 另外用 draw.io 桌面版匯出每頁 PNG 與 SVG
輸出：presentation/diagram/grad_nav_orbit_architecture.drawio（與 page*.png / page*.svg）

內容對應的程式碼（2026-09-22 讀過）：repos/grad_nav/envs/drone_vla_orbit.py、envs/drone_vla_long_task.py、
algorithms/gradnav_vla_moe.py、models/{actor_vla_moe,clip,squeeze_net,vae,moe}.py。
2026-09-28 更新：獎勵與觀測分 v1／v2（notes/10-orbit-task-grad-nav.md §10）；新增「②-2 為什麼 v2 能繞滿一圈」
「②-3 v1 vs v2 實測」兩頁（數字來自 notes/eval_sunny_baseball_field/ 的評估 JSON 與 score_check_v2/）；
「⑤ 推論」改成 2026-09-23 已實作的 deploy/orbit_policy/（orbit_flight_node.py，見其 README.md）。
同日：「① 訓練・前向」的主迴圈加上執行順序編號 1～10（深色實心圓，和代表頁碼的 ①②③ 區分）。
"""
import argparse
import base64
import hashlib
import math
import os
import subprocess
import sys
from xml.sax.saxutils import quoteattr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(ROOT, "presentation", "diagram")
OUT = os.path.join(OUT_DIR, "grad_nav_orbit_architecture.drawio")
THUMB = os.path.join(OUT_DIR, "onboard_thumb.jpg")
EVAL_DIR = os.path.join(ROOT, "notes", "eval_sunny_baseball_field")
# ②-3 的俯視軌跡：從 tools/eval_orbit_policy.py 的評估圖裁出左上那張（同條件：16 台、隨機化全開）
TRAJ = {
    "v1": (os.path.join(EVAL_DIR, "policy_eval_final_policy_dr_init.png"), os.path.join(OUT_DIR, "traj_v1.jpg")),
    "v2": (os.path.join(EVAL_DIR, "policy_eval_v2_final_policy_v2_dr_init.png"), os.path.join(OUT_DIR, "traj_v2.jpg")),
}
DRAWIO = os.path.expanduser("~/Applications/drawio-x86_64-31.4.5.AppImage")

W, H = 1920, 1080
FONT = "Noto Sans CJK TC"

STYLES = {  # fill, stroke, dashed
    "env":    ("#e8f5e9", "#43a047", 0),
    "frozen": ("#eceff1", "#78909c", 0),
    "train":  ("#e3f2fd", "#1e88e5", 0),
    "data":   ("#fffde7", "#f9a825", 0),
    "reward": ("#fff3e0", "#ef6c00", 0),
    "grad":   ("#ffebee", "#d32f2f", 0),
    "gradoff": ("#f5f5f5", "#9e9e9e", 1),
    "proc":   ("#ffffff", "#546e7a", 0),
    "hw":     ("#f3e5f5", "#8e24aa", 0),
    "plan":   ("#ffffff", "#8e24aa", 1),
    "plantrain": ("#e3f2fd", "#1e88e5", 1),
    "note":   ("#fafafa", "#9e9e9e", 1),
    "container": ("none", "#90a4ae", 1),
    "container_hw": ("none", "#8e24aa", 1),
}
EDGE = {
    "fwd":    "strokeColor=#37474f;strokeWidth=2;",
    "grad":   "strokeColor=#d32f2f;strokeWidth=2.5;dashed=1;dashPattern=8 4;",
    "const":  "strokeColor=#9e9e9e;strokeWidth=2;dashed=1;dashPattern=2 3;",
    "plan":   "strokeColor=#8e24aa;strokeWidth=2;dashed=1;dashPattern=6 4;",
    "vec":    "strokeColor=#37474f;strokeWidth=2;",
}
# 步驟編號：深色實心圓＋白字，和標題、內文裡代表頁碼的 ①②③ 區分
BADGE = ("ellipse;aspect=fixed;whiteSpace=wrap;fillColor=#263238;strokeColor=#ffffff;strokeWidth=2;"
         "fontColor=#ffffff;fontStyle=1;align=center;verticalAlign=middle;spacing=0;")


class Page:
    def __init__(self, name):
        self.name = name
        self.cells = []      # XML 字串
        self.boxes = {}      # id -> (x, y, w, h, flags)
        self.texts = []      # (id, x, y, w, h)
        self.edges = []      # (id, points, src, tgt, allowed)
        self.fit = []        # (id, w, h, html, size)
        self.n = 0

    def _id(self, prefix):
        self.n += 1
        return f"{prefix}{self.n}"

    # ---- 方塊
    def box(self, id, x, y, w, h, label, kind, size=15, align="center", valign="middle", container=False,
            extra="", check_fit=True):
        fill, stroke, dashed = STYLES[kind]
        style = (f"rounded=1;arcSize={4 if max(w, h) > 300 else 8};whiteSpace=wrap;html=1;fontFamily={FONT};"
                 f"fontSize={size};fillColor={fill};strokeColor={stroke};strokeWidth={2 if container else 1.6};"
                 f"align={align};verticalAlign={valign};spacingLeft=8;spacingRight=8;spacingTop=4;spacingBottom=4;"
                 f"fontColor=#212121;dashed={dashed};{extra}")
        if container:
            style += "container=0;fontStyle=1;"
        self.cells.append(_vertex(id, label, style, x, y, w, h))
        self.boxes[id] = (x, y, w, h, {"container": container})
        if check_fit and not container:
            self.fit.append((id, w, h, label, size))
        return id

    def text(self, x, y, w, h, label, size=14, align="center", bg="#ffffff", bold=False, color="#212121",
             valign="middle", id=None, obstacle=True):
        id = id or self._id("t")
        style = (f"text;html=1;whiteSpace=wrap;fontFamily={FONT};fontSize={size};align={align};"
                 f"verticalAlign={valign};fontColor={color};spacing=2;"
                 + (f"fillColor={bg};" if bg else "fillColor=none;") + ("fontStyle=1;" if bold else ""))
        self.cells.append(_vertex(id, label, style, x, y, w, h))
        if obstacle:
            self.texts.append((id, x, y, w, h))
        self.fit.append((id, w, h, label, size))
        return id

    def image(self, id, x, y, w, h, path, stroke="#43a047"):
        b64 = base64.b64encode(open(path, "rb").read()).decode()
        style = (f"shape=image;html=1;imageAspect=0;aspect=fixed;image=data:image/jpeg,{b64};"
                 f"imageBorder={stroke};strokeWidth=2;")
        self.cells.append(_vertex(id, "", style, x, y, w, h))
        self.boxes[id] = (x, y, w, h, {"container": False})
        return id

    def shape(self, id, x, y, w, h, style, label="", obstacle=False):
        """裝飾用圖形（圓、示意方塊），預設不列入碰撞檢查。"""
        self.cells.append(_vertex(id, label, style + f"fontFamily={FONT};html=1;", x, y, w, h))
        if obstacle:
            self.boxes[id] = (x, y, w, h, {"container": False})
        return id

    def badge(self, cx, cy, n, r=18, size=17):
        """步驟編號，圓心 (cx, cy)；通常壓在方塊左上角。不列入碰撞檢查。"""
        return self.shape(self._id("bd"), cx - r, cy - r, 2 * r, 2 * r, BADGE + f"fontSize={size};", label=str(n))

    # ---- 連線：pts 為絕對座標（起點在來源方塊邊上、終點在目標方塊邊上）
    def edge(self, pts, src=None, tgt=None, kind="fwd", arrow=True, allowed=(), id=None, start_arrow=False):
        id = id or self._id("e")
        style = (f"edgeStyle=none;rounded=1;arcSize=10;html=1;endArrow={'block' if arrow else 'none'};endFill=1;"
                 f"endSize=7;startArrow={'block' if start_arrow else 'none'};startFill=1;startSize=7;"
                 f"jumpStyle=none;" + EDGE[kind])
        geo = ""
        if src:
            x, y, w, h, _ = self.boxes[src]
            style += f"exitX={(pts[0][0]-x)/w:.4f};exitY={(pts[0][1]-y)/h:.4f};exitDx=0;exitDy=0;exitPerimeter=0;"
        if tgt:
            x, y, w, h, _ = self.boxes[tgt]
            style += f"entryX={(pts[-1][0]-x)/w:.4f};entryY={(pts[-1][1]-y)/h:.4f};entryDx=0;entryDy=0;entryPerimeter=0;"
        inner = "".join(f'<mxPoint x="{px}" y="{py}"/>' for px, py in pts[1:-1])
        geo_pts = (f'<mxPoint x="{pts[0][0]}" y="{pts[0][1]}" as="sourcePoint"/>'
                   f'<mxPoint x="{pts[-1][0]}" y="{pts[-1][1]}" as="targetPoint"/>')
        geo = f'<mxGeometry relative="1" as="geometry">{geo_pts}' + (f'<Array as="points">{inner}</Array>' if inner else "") + "</mxGeometry>"
        attrs = f'id="{id}" style={quoteattr(style)} edge="1" parent="1"'
        if src:
            attrs += f' source="{src}"'
        if tgt:
            attrs += f' target="{tgt}"'
        self.cells.append(f"<mxCell {attrs}>{geo}</mxCell>")
        self.edges.append((id, pts, src, tgt, set(allowed)))
        return id

    def title(self, main, sub):
        self.text(40, 16, 1840, 44, main, size=30, align="left", bold=True, bg=None, id="title")
        self.text(40, 60, 1840, 30, sub, size=17, align="left", bg=None, color="#455a64", id="subtitle")

    def legend(self, x, y, items, w=250, title="圖例", row=34):
        rows = len(items)
        h = 44 + rows * row
        cid = self.box(self._id("lg"), x, y, w, h, title, "container", size=15, valign="top", container=True)
        for i, (kind, label) in enumerate(items):
            yy = y + 40 + i * row
            if kind.startswith("line:"):
                ek = kind.split(":")[1]
                self.edge([(x + 14, yy + 12), (x + 48, yy + 12)], kind=ek)
            elif kind == "step":
                self.badge(x + 31, yy + 12, 1, r=12, size=13)
            else:
                fill, stroke, dashed = STYLES[kind]
                self.shape(self._id("sw"), x + 14, yy + 2, 34, 20,
                           f"rounded=1;arcSize=15;fillColor={fill};strokeColor={stroke};strokeWidth=1.6;dashed={dashed};")
            self.text(x + 56, yy - 2, w - 64, 28, label, size=14, align="left", bg=None)
        return cid

    def xml(self):
        body = "".join(self.cells)
        return (f'<diagram id="{hashlib.md5(self.name.encode()).hexdigest()[:10]}" name={quoteattr(self.name)}>'
                f'<mxGraphModel dx="1920" dy="1080" grid="0" gridSize="10" guides="1" tooltips="1" connect="1" '
                f'arrows="1" fold="1" page="1" pageScale="1" pageWidth="{W}" pageHeight="{H}" background="#ffffff" '
                f'math="0" shadow="0"><root><mxCell id="0"/><mxCell id="1" parent="0"/>{body}</root></mxGraphModel></diagram>')


def _vertex(id, label, style, x, y, w, h):
    return (f'<mxCell id="{id}" value={quoteattr(label)} style={quoteattr(style)} vertex="1" parent="1">'
            f'<mxGeometry x="{x}" y="{y}" width="{w}" height="{h}" as="geometry"/></mxCell>')


# ======================================================================
# 版面檢查
# ======================================================================
def _seg_hits_rect(p, q, r, eps=1.5):
    """線段 p-q 是否穿過矩形 r=(x,y,w,h) 的內部（內縮 eps）。Liang–Barsky。"""
    x0, y0 = r[0] + eps, r[1] + eps
    x1, y1 = r[0] + r[2] - eps, r[1] + r[3] - eps
    if x1 <= x0 or y1 <= y0:
        return False
    dx, dy = q[0] - p[0], q[1] - p[1]
    t0, t1 = 0.0, 1.0
    for pp, qq in ((-dx, p[0] - x0), (dx, x1 - p[0]), (-dy, p[1] - y0), (dy, y1 - p[1])):
        if pp == 0:
            if qq < 0:
                return False
        else:
            t = qq / pp
            if pp < 0:
                t0 = max(t0, t)
            else:
                t1 = min(t1, t)
    return t0 < t1 - 1e-9


def _rects_overlap(a, b, eps=0.5):
    return (a[0] + eps < b[0] + b[2] and b[0] + eps < a[0] + a[2] and
            a[1] + eps < b[1] + b[3] and b[1] + eps < a[1] + a[3])


def _inside(pt, r, eps=1.5):
    return r[0] + eps < pt[0] < r[0] + r[2] - eps and r[1] + eps < pt[1] < r[1] + r[3] - eps


def _seg_cross(a, b, c, d):
    """兩線段是否在內部交叉（不含端點相接、不含共線重疊）。"""
    def orient(p, q, r):
        v = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        return 0 if abs(v) < 1e-9 else (1 if v > 0 else -1)
    o1, o2, o3, o4 = orient(a, b, c), orient(a, b, d), orient(c, d, a), orient(c, d, b)
    return o1 * o2 < 0 and o3 * o4 < 0


def _text_lines(html, size, width):
    """粗估 HTML 文字在寬度內要幾行（中日韓字寬 ≈ 字級，其他 ≈ 0.56 字級）。"""
    import re
    s = re.sub(r"<br\s*/?>", "\n", html)
    s = re.sub(r"<[^>]+>", "", s)
    for ent, ch in (("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&")):
        s = s.replace(ent, ch)
    n = 0
    for line in s.split("\n"):
        wpx = sum(size * (1.0 if ord(ch) > 0x2E80 else 0.56) for ch in line)
        n += max(1, math.ceil(wpx / max(width, 1)))
    return n


def check(page):
    errs, warns = [], []
    boxes = {k: v for k, v in page.boxes.items() if not v[4]["container"]}
    # 1. 方塊重疊
    ids = list(boxes)
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            if _rects_overlap(boxes[ids[i]][:4], boxes[ids[j]][:4]):
                errs.append(f"方塊重疊 {ids[i]} / {ids[j]}")
    # 2. 連線穿過方塊
    for eid, pts, src, tgt, allowed in page.edges:
        segs = list(zip(pts[:-1], pts[1:]))
        for k, (p, q) in enumerate(segs):
            for bid, b in boxes.items():
                if bid in allowed:
                    continue
                r = b[:4]
                if bid == src and k == 0:
                    if _inside(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), r):
                        errs.append(f"{eid} 第一段往來源 {bid} 內部走")
                    continue
                if bid == tgt and k == len(segs) - 1:
                    if _inside(((p[0] + q[0]) / 2, (p[1] + q[1]) / 2), r):
                        errs.append(f"{eid} 最後一段從目標 {bid} 內部進來")
                    continue
                if _seg_hits_rect(p, q, r):
                    errs.append(f"連線 {eid}（{src}->{tgt}）穿過方塊 {bid}")
            for tid, *tr in page.texts:
                if _seg_hits_rect(p, q, tr, eps=0.5):
                    errs.append(f"連線 {eid}（{src}->{tgt}）壓到文字 {tid}")
        # 起訖點要在方塊邊上
        for end, bid in ((pts[0], src), (pts[-1], tgt)):
            if bid:
                x, y, w, h, _ = page.boxes[bid]
                on_edge = (abs(end[0] - x) < 0.6 or abs(end[0] - x - w) < 0.6 or abs(end[1] - y) < 0.6 or abs(end[1] - y - h) < 0.6)
                if not on_edge:
                    errs.append(f"{eid} 端點 {end} 不在 {bid} 的邊上")
    # 3. 文字壓到方塊或其他文字
    for tid, *tr in page.texts:
        for bid, b in boxes.items():
            if _rects_overlap(tr, b[:4]):
                errs.append(f"文字 {tid} 壓到方塊 {bid}")
    for i in range(len(page.texts)):
        for j in range(i + 1, len(page.texts)):
            if _rects_overlap(page.texts[i][1:], page.texts[j][1:]):
                errs.append(f"文字重疊 {page.texts[i][0]} / {page.texts[j][0]}")
    # 4. 連線互相交叉
    for i in range(len(page.edges)):
        for j in range(i + 1, len(page.edges)):
            a, b = page.edges[i], page.edges[j]
            for p, q in zip(a[1][:-1], a[1][1:]):
                for r, s in zip(b[1][:-1], b[1][1:]):
                    if _seg_cross(p, q, r, s):
                        warns.append(f"連線交叉 {a[0]}（{a[2]}->{a[3]}） × {b[0]}（{b[2]}->{b[3]}） 於 {p}-{q}")
    # 5. 超出頁面
    for bid, b in page.boxes.items():
        if b[0] < 0 or b[1] < 0 or b[0] + b[2] > W or b[1] + b[3] > H:
            errs.append(f"方塊 {bid} 超出頁面")
    for tid, *tr in page.texts:
        if tr[0] < 0 or tr[1] < 0 or tr[0] + tr[2] > W or tr[1] + tr[3] > H:
            errs.append(f"文字 {tid} 超出頁面")
    # 6. 字塞不塞得下（粗估）
    for fid, w, h, html, size in page.fit:
        lines = _text_lines(html, size, w - 18)
        need = lines * size * 1.3 + 8
        if need > h + 1:
            warns.append(f"{fid} 可能塞不下：估 {lines} 行、需 {need:.0f}px，高 {h}px")
    return errs, warns


# ======================================================================
# 第 0 頁：總覽
# ======================================================================
def page_overview():
    P = Page("0 總覽")
    P.title("總覽：在模擬器裡訓練，在真機上用同一個 policy 推論",
            "任務：無人機機頭一直對著紙箱，沿半徑 2.5 m、高度 1.0 m 的圓以 0.5 m/s 繞行；語言指令決定順時針或逆時針")
    P.box("L", 40, 110, 880, 620, "訓練（在模擬器裡）", "container", size=19,
          valign="top", container=True)
    P.box("R", 1000, 110, 880, 620, "推論（真機：Jetson Orin Nano Super + Pixhawk 6X）", "container_hw", size=19,
          valign="top", container=True)
    P.box("scene", 80, 170, 320, 110, "<b>公制 3DGS 場景</b><br>手機影片 + ArUco 定尺度（FiGS）<br>sunny_baseball_field", "env")
    P.box("env", 80, 330, 320, 170, "<b>模擬環境</b><br>3DGS 渲染畫面<br>+ 可微分物理模擬器<br>+ 障礙物點雲", "env")
    P.box("pol", 560, 330, 320, 170, "<b>Policy</b>（訓練中）<br>MoE Actor + VAE<br>＋凍結的 SqueezeNet、CLIP", "train")
    P.box("rew", 80, 560, 320, 110, "<b>獎勵函數</b>（見 ②）<br>繞圈進度（v2 新增）、對準箱子、<br>跟著圓走、平穩", "reward")
    P.box("upd", 560, 560, 320, 110, "<b>可微分 RL 更新</b>（見 ③ ④）<br>梯度穿過物理模擬器", "grad")
    P.edge([(240, 280), (240, 330)], "scene", "env")
    P.edge([(400, 385), (560, 385)], "env", "pol")
    P.text(404, 350, 152, 30, "觀測（畫面、狀態）", size=14)
    P.edge([(560, 445), (400, 445)], "pol", "env")
    P.text(404, 452, 152, 30, "動作", size=14)
    P.edge([(240, 500), (240, 560)], "env", "rew")
    P.edge([(400, 615), (560, 615)], "rew", "upd")
    P.edge([(720, 560), (720, 500)], "upd", "pol", kind="grad")
    P.text(728, 516, 110, 28, "更新權重", size=14, color="#c62828")

    P.box("in", 1040, 170, 320, 110, "<b>真實輸入</b><br>Gemini 2 相機畫面、PX4 狀態<br>語言指令（兩句之一）", "hw")
    P.box("pol2", 1040, 330, 320, 170, "<b>同一個 Policy</b>（權重固定）<br>直接用平均動作 μ，不取樣<br>在 Jetson 上執行<br>（目前部署的是 v1 權重）", "train")
    P.box("px4", 1520, 330, 320, 170, "<b>Pixhawk 6X（PX4）</b><br>OFFBOARD 模式<br>角速度控制 → 4 顆馬達", "hw")
    P.box("sup", 1040, 560, 320, 110, "<b>繞圈監督</b>（飛行程式內）<br>機頭累計 360° → 煞停、懸停、降落", "proc")
    P.edge([(1200, 280), (1200, 330)], "in", "pol2")
    P.edge([(1360, 415), (1520, 415)], "pol2", "px4")
    P.text(1364, 380, 152, 30, "動作（換算後）", size=14)
    P.edge([(1680, 330), (1680, 225), (1360, 225)], "px4", "in")
    P.text(1420, 190, 250, 30, "無人機移動 → 新畫面、新狀態", size=14)
    P.edge([(1360, 615), (1680, 615), (1680, 500)], "sup", "px4")
    P.text(1420, 580, 200, 30, "繞完一圈就接手", size=14)

    P.edge([(880, 470), (1040, 470)], "pol", "pol2", kind="fwd")
    P.text(884, 478, 152, 50, "權重打包<br>複製到 Jetson", size=14)

    P.box("same", 40, 770, 900, 270,
          "<b>兩邊完全一樣的部分</b><br>• 觀測格式：73 維（高度、速度、姿態、動作、視覺特徵、latent；<br>　v2 的姿態與速度改成以機頭為準）<br>"
          "• 動作格式：3 軸角速度 + 推力<br>• 相機內參與安裝位置（Gemini 2 實測值）<br>"
          "• 語言指令：訓練過的那兩句（順時針／逆時針）", "note", align="left", size=19)
    P.box("diff", 980, 770, 900, 270,
          "<b>只在訓練時有</b><br>• 獎勵、Critic、梯度、權重更新<br>• 動作的隨機雜訊、觀測雜訊<br>"
          "• 質量與推力隨機化（讓 policy 不挑機體）<br><b>只在真機有</b>：推力換算、高度對齊 0.313 m、<br>繞圈監督、手飛起飛與安全機制", "note",
          align="left", size=19)
    return P


# ======================================================================
# 第 1 頁：訓練・前向
# ======================================================================
def page_forward():
    P = Page("1 訓練・前向")
    P.title("① 訓練・前向：每 0.05 秒的一步裡發生什麼",
            "128 台無人機在同一張 GPU 上同時跑（v1：pro_6000，v2：本機 5070 Ti）；每台隨機抽一句指令；一個回合最多 700 步（35 秒）")
    P.box("lang", 680, 100, 580, 80,
          "<b>語言指令</b>（每台隨機抽一句，整個回合不變）<br>"
          "[Task 0] Fly a CLOCKWISE circle around the box while facing it<br>"
          "[Task 1] Fly a COUNTERCLOCKWISE circle around the box while facing it",
          "data", size=14)
    P.box("gs", 40, 200, 260, 150, "<b>3DGS 渲染器</b>（gsplat）<br>場景 sunny_baseball_field<br>相機：Gemini 2 內參<br>＋安裝外參 T_r2d", "env")
    P.image("img", 360, 196, 250, 141, THUMB)
    P.text(360, 342, 250, 48, "<b>環境輸出的畫面</b>（RGB）<br>640×360 → 縮成 224×224", size=14, bg=None)
    P.box("clip", 680, 200, 260, 96, "<b>❄ CLIP ViT-B/16</b>（凍結）<br>影像 + 文字 → VLM 特徵<br>投影層固定、不訓練", "frozen", size=14)
    P.box("sqz", 680, 316, 260, 84, "<b>❄ SqueezeNet</b>（凍結）<br>影像 → 視覺特徵 32 維", "frozen", size=14)
    P.box("st", 40, 450, 260, 250,
          "<b>物理模擬器的輸出</b><br><b>無人機狀態 s<sub>t+1</sub></b>（真實值）<br>• 位置 p = (x, y, z)<br>• 速度 v、加速度<br>"
          "• 姿態 q（四元數）<br>• 角速度 ω", "data", align="left")
    P.box("obs", 1000, 450, 260, 260,
          "<b>Policy 觀測 o<sub>t</sub></b>（73 維）<br>• 高度 z、垂直速度 v<sub>z</sub><br>• 姿態、速度（v2 改以機頭為準）<br>"
          "• 前兩步的動作（已執行過）<br>• 視覺特徵 32 維<br>• VAE latent 24 維<br>加少量雜訊；<b>不含 x、y</b>", "data", align="left")
    P.box("vae", 680, 580, 260, 110, "<b>VAE 編碼器</b>（訓練中）<br>讀過去 5 步的觀測<br>→ latent 24 維", "train")
    P.box("actor", 1320, 450, 250, 260,
          "<b>MoE Actor π<sub>θ</sub></b><br>（訓練中）<br>2 個 expert + gate<br>輸入：o<sub>t</sub>（先正規化）<br>＋ VLM 特徵<br>輸出：動作平均 μ（4 維）", "train")
    P.box("smp", 1630, 450, 250, 260,
          "<b>取樣 → tanh → 濾波</b><br>μ + σ·ε（重參數化，<br>梯度可以通過）<br>tanh 壓到 −1～1<br>低通濾波 α = 0.5<br>讓動作平滑", "proc")
    P.box("sim", 40, 810, 260, 150, "<b>物理模擬器</b>（可微分）<br>輸入：動作 a<sub>t</sub> + 狀態<br>內部 200 Hz 積分 10 次<br>質量、推力每回合隨機", "env")
    P.box("pc", 360, 810, 250, 150, "<b>障礙物點雲</b><br>v1：77,751 點（含地面）<br>v2：14,967 點（0.30 m 以上）<br>鏡頭前 120° 錐內<br>最近障礙的距離 d", "env", size=14)
    P.box("rew", 680, 810, 580, 150,
          "<b>獎勵 r<sub>t</sub> 與結束條件</b>（細節見 ②）<br>r<sub>t</sub> = 8（存活）+ 繞圈進度（v2）− 沒對準箱子 − 偏離繞圈速度<br>"
          "　　− 半徑、高度誤差 − 晃動 − 動作不平順 + 避障<br>提前結束：高度 &lt;0.3 或 &gt;3 m、離箱子 &lt;1 或 &gt;5 m、角速度 &gt;15 rad/s", "reward", size=14)
    P.box("critic", 1320, 810, 250, 150, "<b>Critic V(s)</b>（訓練中）<br>輸入：特權觀測<br>（真實位置、對準程度）<br>＋ VLM 特徵<br>輸出：未來總獎勵的估計", "train", size=14)
    P.box("action", 1630, 810, 250, 150, "<b>動作 a<sub>t</sub></b>（4 維）<br>3 軸角速度指令<br>（最大 0.5 rad/s）<br>推力指令（懸停約 0.24）", "data")

    P.edge([(810, 180), (810, 200)], "lang", "clip")
    P.edge([(300, 266), (360, 266)], "gs", "img")
    P.edge([(610, 248), (680, 248)], "img", "clip")
    P.edge([(610, 310), (645, 310), (645, 358), (680, 358)], "img", "sqz")
    P.edge([(170, 450), (170, 350)], "st", "gs")
    P.text(178, 368, 118, 64, "相機位姿<br>（位置、姿態）", size=13)
    P.edge([(940, 230), (1380, 230), (1380, 450)], "clip", "actor")
    P.text(990, 196, 384, 28, "VLM 特徵 512 維（每 10 步更新一次）", size=14)
    P.edge([(940, 358), (1060, 358), (1060, 450)], "sqz", "obs")
    P.edge([(300, 490), (1000, 490)], "st", "obs")
    P.text(360, 458, 300, 28, "z、v<sub>z</sub>、姿態、速度（加雜訊）", size=14)
    P.edge([(940, 640), (1000, 640)], "vae", "obs")
    P.text(944, 610, 54, 26, "latent", size=13)
    P.edge([(1130, 710), (1130, 745), (810, 745), (810, 690)], "obs", "vae")
    P.text(840, 716, 150, 24, "過去 5 步的觀測", size=13)
    P.edge([(1260, 580), (1320, 580)], "obs", "actor")
    P.text(1266, 548, 48, 26, "o<sub>t</sub>", size=14)
    P.edge([(1570, 580), (1630, 580)], "actor", "smp")
    P.text(1580, 548, 40, 26, "μ", size=14)
    P.edge([(1755, 710), (1755, 810)], "smp", "action")
    P.text(1765, 746, 60, 26, "a<sub>t</sub>", size=14)
    # 2026-09-30 補：動作 a_t 存起來，下一步當觀測的一部分（觀測裡放的是前一步 a_(t-1) 與前兩步 a_(t-2)，共 8 維，都已執行過）。
    # 對應程式：orbit_runtime.py 的 _build_obs（self.actions、self.prev_actions）
    P.edge([(1630, 830), (1600, 830), (1600, 730), (1200, 730), (1200, 710)], "action", "obs")
    P.text(1205, 736, 300, 26, "a<sub>t</sub> 存起來，下一步才進觀測（8 維）", size=13)
    P.edge([(1755, 960), (1755, 1012), (170, 1012), (170, 960)], "action", "sim")
    P.text(660, 1018, 600, 30, "動作送回物理模擬器 → 進入下一步 t+1（每步 0.05 秒）", size=15, bold=True)
    P.edge([(170, 810), (170, 700)], "sim", "st")
    P.text(178, 742, 60, 26, "輸出", size=13)
    P.edge([(300, 670), (330, 670), (330, 775), (1445, 775), (1445, 810)], "st", "critic")
    P.edge([(300, 670), (330, 670), (330, 775), (760, 775), (760, 810)], "st", "rew")
    P.edge([(300, 670), (330, 670), (330, 885), (360, 885)], "st", "pc")
    P.text(360, 744, 330, 26, "真實狀態（無雜訊）→ 獎勵、Critic、避障", size=13)
    P.edge([(610, 885), (680, 885)], "pc", "rew")
    P.text(620, 854, 50, 26, "d", size=14)

    # 主迴圈的執行順序（2026-09-28 加）：從無人機狀態出發，順時針繞一圈回到它。
    # 對應程式：重置或上一步留下的狀態 → calculateObservations（渲染、SqueezeNet、CLIP、組觀測）
    # → actor → tanh → 低通濾波 → env.step（動作換算、物理模擬）→ 新狀態。CLIP 與 SqueezeNet 同一步，共用 4
    for n, (cx, cy) in enumerate([(40, 450), (40, 200), (360, 196), (680, 200), (1000, 450), (1320, 450),
                                  (1630, 450), (1630, 810), (1450, 1012), (40, 810)], start=1):
        P.badge(cx, cy, n)
    P.badge(680, 316, 4)

    P.legend(1630, 100, [("env", "模擬環境"), ("frozen", "❄ 凍結，不訓練"), ("train", "訓練中的網路"),
                         ("data", "資料／訊號"), ("reward", "獎勵"), ("proc", "處理步驟"), ("line:fwd", "資料流（前向）"),
                         ("step", "執行順序（從 1 開始）")])
    return P


# ======================================================================
# 第 2 頁：獎勵函數
# ======================================================================
def page_reward():
    P = Page("2 獎勵函數")
    P.title("② 獎勵函數：每一步怎麼給分（v1 → v2）",
            "只用物理模擬器的真實狀態計算（不看影像）；每一項都可微分，梯度才能從獎勵一路傳回 policy（見 ③）；★ = v2 改的地方")
    P.box("panel", 40, 110, 700, 640, "俯視示意圖（向量長度放大，非實際比例）", "container", size=16, valign="top",
          container=True)
    cx, cy, S = 390, 435, 92.0          # 箱子中心、每公尺像素
    R = 2.5 * S
    P.shape("circle", cx - R, cy - R, 2 * R, 2 * R, "ellipse;fillColor=none;strokeColor=#90a4ae;strokeWidth=2;dashed=1;")
    P.shape("boxc", cx - 24, cy - 24, 48, 48, "rounded=0;fillColor=#d7b98e;strokeColor=#795548;strokeWidth=2;", obstacle=True)
    P.text(cx - 26, cy + 28, 52, 24, "箱子", size=14, bg=None)
    P.text(cx + R * 0.72 - 10, cy - R * 0.72 - 40, 190, 26, "預定路線 R = 2.5 m", size=14, color="#546e7a", align="left")

    # --- 無人機 A：繞圈速度場（在圓外 0.45 m，示範半徑修正）
    phi = math.radians(-35)             # 數學角度（y 向上）
    rA = 2.95
    ax, ay = cx + rA * S * math.cos(phi), cy - rA * S * math.sin(phi)
    rhat = (math.cos(phi), -math.sin(phi))                  # 螢幕座標
    that = (math.sin(phi), math.cos(phi))                   # 順時針切線（螢幕座標，y 向下）
    VS = 200.0                          # 每 m/s 像素
    t_end = (ax + 0.5 * VS * that[0], ay + 0.5 * VS * that[1])
    corr = max(-0.5, min(0.5, 1.0 * (2.5 - rA)))
    c_end = (ax + corr * VS * rhat[0], ay + corr * VS * rhat[1])
    v_end = (ax + (0.5 * that[0] + corr * rhat[0]) * VS, ay + (0.5 * that[1] + corr * rhat[1]) * VS)
    P.edge([(cx, cy), (ax, ay)], kind="const", arrow=False, allowed={"boxc"})
    P.edge([(ax, ay), t_end], kind="vec")
    P.edge([(ax, ay), c_end], kind="vec")
    P.edge([(ax, ay), v_end], id="vdes", kind="vec")
    P.cells[-1] = P.cells[-1].replace("strokeColor=#37474f;strokeWidth=2;", "strokeColor=#2e7d32;strokeWidth=4;")
    P.shape("droneA", ax - 12, ay - 12, 24, 24, "ellipse;fillColor=#263238;strokeColor=#ffffff;strokeWidth=2;")
    P.text(ax + 16, ay - 6, 116, 26, "無人機 A", size=14, align="left", bg=None, bold=True)
    P.text(t_end[0] + 34, t_end[1] - 40, 150, 44, "切線 0.5 m/s<br>（此例為順時針）", size=14, align="left", bg=None)
    P.text(c_end[0] - 112, c_end[1] + 10, 104, 26, "拉回圓上", size=14, align="left", bg=None)
    P.text(v_end[0] - 190, v_end[1] - 14, 180, 28, "v<sub>des</sub>（目標速度）", size=15, align="right", bg=None,
           color="#2e7d32", bold=True)
    nrm = (rhat[1], -rhat[0])                     # 垂直於 r 的方向（往右上）
    rp = (cx + 90 * rhat[0] + 18 * nrm[0], cy + 90 * rhat[1] + 18 * nrm[1])
    P.text(rp[0], rp[1] - 26, 150, 26, "r（離箱子距離）", size=14, align="left", bg=None, color="#546e7a")

    # --- 無人機 B：機頭對準
    phi_b = math.radians(145)
    bx, by = cx + R * math.cos(phi_b), cy - R * math.sin(phi_b)
    to_box = ((cx - bx) / R, (cy - by) / R)
    alpha = math.radians(28)
    hd = (to_box[0] * math.cos(alpha) - to_box[1] * math.sin(alpha), to_box[0] * math.sin(alpha) + to_box[1] * math.cos(alpha))
    P.edge([(bx, by), (cx, cy)], kind="const", arrow=True, allowed={"boxc"})
    tip = (bx + 120 * hd[0], by + 120 * hd[1])
    P.edge([(bx, by), tip], id="head", kind="vec")
    P.cells[-1] = P.cells[-1].replace("strokeColor=#37474f;strokeWidth=2;", "strokeColor=#1565c0;strokeWidth=4;")
    P.shape("droneB", bx - 12, by - 12, 24, 24, "ellipse;fillColor=#263238;strokeColor=#ffffff;strokeWidth=2;")
    P.text(bx - 110, by - 44, 120, 26, "無人機 B", size=14, align="left", bg=None, bold=True)
    P.text(tip[0] - 100, tip[1] - 4, 92, 26, "機頭方向", size=14, align="right", bg=None, color="#1565c0", bold=True)
    P.text(bx + 42, by + 50, 22, 22, "α", size=16, bg=None, bold=True)
    nb = (to_box[1], -to_box[0])                  # 垂直於「指向箱子」、往右上
    lp = (bx + 110 * to_box[0] + 16 * nb[0], by + 110 * to_box[1] + 16 * nb[1])
    P.text(lp[0], lp[1] - 26, 90, 26, "指向箱子", size=14, align="left", bg=None, color="#757575")

    P.text(56, 682, 668, 64,
           "v<sub>des</sub> = 0.5 m/s × 切線方向 + 半徑修正 + 高度修正（track 用）<br>"
           "修正量 = 1.0 × 誤差，上限 0.5 m/s；方向（順／逆時針）由語言指令決定<br>"
           "★ v2 的繞圈進度只看速度沿「切線方向」的分量，算到 0.5 m/s 為止",
           size=14, align="left", bg=None)

    rows = [  # 類別、項目、怎麼算、v1 權重、v2 權重、是否 v2 改的
        ("任務", "存活", "每活過一步就給", "+8", "+8", 0),
        ("任務", "★ 繞圈進度（v2 新增）", "指令方向的切線速度 ÷ 0.5，限制在 −1～1（完美繞圈 1、停住 0）", "—", "+2", 1),
        ("任務", "機頭對準箱子", "1 − cos α（α：機頭與「指向箱子」的夾角）", "−3", "−3", 0),
        ("任務", "跟著繞圈速度走（track）", "‖v − v<sub>des</sub>‖²", "−2", "−2", 0),
        ("任務", "半徑誤差", "(r − 2.5 m)²", "−2", "−2", 0),
        ("任務", "高度誤差", "(z − 1.0 m)²", "−1.5", "−1.5", 0),
        ("平穩", "上下移動", "v<sub>z</sub>²", "−0.5", "−0.5", 0),
        ("平穩", "機身傾斜", "1 − cos(傾斜角)，只看 roll、pitch", "−0.5", "−0.5", 0),
        ("平穩", "速度變化", "‖v<sub>t</sub> − v<sub>t−1</sub>‖²", "−0.75", "−0.75", 0),
        ("平穩", "垂直加速度", "a<sub>z</sub>²", "−0.1", "−0.1", 0),
        ("動作", "動作大小", "角速度指令² + 2 ×（推力 − 懸停推力）²", "−1", "−1", 0),
        ("動作", "動作變化", "‖a<sub>t</sub> − a<sub>t−1</sub>‖²（推力項 ×2）", "−1", "−1", 0),
        ("動作", "動作不平滑", "‖a<sub>t</sub> − 2a<sub>t−1</sub> + a<sub>t−2</sub>‖²（推力項 ×2）", "−0.75", "−0.75", 0),
        ("安全", "★ 避障（門檻 0.95 m）", "鏡頭前最近點 d &lt; 0.95 m 時給 +d；v1 含地面，v2 只算 0.30 m 以上的點", "+1", "+1", 1),
    ]
    colors = {"任務": "#fff3e0", "平穩": "#e8f5e9", "動作": "#e3f2fd", "安全": "#ffebee"}
    pad = "padding:6px 9px"
    tr = "".join(
        f'<tr style="background:{colors[c]}"><td style="{pad}">{c}</td>'
        f'<td style="{pad}{";color:#bf360c" if ch else ""}"><b>{n}</b></td>'
        f'<td style="{pad}">{f}</td><td style="{pad};text-align:right"><b>{w1}</b></td>'
        f'<td style="{pad};text-align:right{";color:#bf360c" if ch else ""}"><b>{w2}</b></td></tr>'
        for c, n, f, w1, w2, ch in rows)
    table = ('<div style="font-size:21px;margin:4px 0 8px 0"><b>r<sub>t</sub> = Σ 權重 × 項目</b>（每台、每步各算一次）</div>'
             '<table style="border-collapse:collapse;width:1064px;font-size:16px" border="1" bordercolor="#bdbdbd">'
             f'<tr style="background:#eeeeee"><th style="{pad}">類別</th><th style="{pad}">項目</th>'
             f'<th style="{pad}">每一步怎麼算</th><th style="{pad}">v1 權重</th><th style="{pad}">v2 權重</th></tr>'
             + tr + "</table>")
    P.box("table", 780, 110, 1100, 640, table, "proc", size=17, valign="top", align="left", check_fit=False,
          extra="spacingLeft=14;spacingTop=10;")
    P.box("term", 40, 780, 700, 270,
          "<b>提前結束（這台重置，之後不再得分）</b><br>• 高度 &lt; 0.3 m 或 &gt; 3 m<br>• 離箱子 &lt; 1 m 或 &gt; 5 m<br>"
          "• 角速度 &gt; 15 rad/s<br>• 數值出錯（NaN）<br>• 滿 700 步（35 秒）＝正常結束", "note", align="left", size=18)
    P.box("why", 780, 780, 1100, 270,
          "<b>v1 → v2 改了什麼</b>（為什麼這樣就能繞滿一圈，見 ②-2）<br>"
          "• v1：只有 track（速度誤差的平方）鼓勵繞圈，停在圓上不動每步也只少 0.5 分<br>"
          "• v1：避障把地面算進去，飛低 15 cm 每步白拿 +0.83 → 最高分是「飛低」，不是繞圈<br>"
          "• v2：加上繞圈進度（完美繞圈每步 +2）、避障只算 0.30 m 以上的點 → 最高分變成完美繞圈<br>"
          "• 其他 12 項的公式與權重，兩版完全相同；Policy 都看不到 x、y，要靠畫面判斷自己在哪裡",
          "note", align="left", size=18)
    return P


# ======================================================================
# 第 2-2、2-3 頁：v1 → v2（2026-09-28 新增）。數字直接讀評估 JSON，不手抄
# ======================================================================
def _load_eval(name):
    import json
    return json.load(open(os.path.join(EVAL_DIR, name)))["rows"]


def _score_check():
    """tools/eval_orbit_policy.py --source scripted --scripted-* 的打分檢查（notes/10 §10.1），回傳 [(飛法, v1, v2)]。"""
    import statistics as st
    items = [("orbit", "完美繞圈（0.5 m/s、高 1.0 m、半徑 2.5 m）"),
             ("low_h0.85", "速度正常，但飛低 15 cm"),
             ("slowlow_v0.24_h0.85", "慢飛 0.24 m/s ＋ 飛低 15 cm（v1 policy 的樣子）"),
             ("close_r1.5", "貼近箱子繞（半徑 1.5 m）"),
             ("hover_v0", "停在圓上不動"),
             ("reverse_v-0.5", "反方向繞")]
    out = []
    for key, zh in items:
        v = [st.mean(r["reward_per_step"] for r in _load_eval(f"score_check_v2/policy_eval_score_{key}{suf}.json"))
             for suf in ("", "_v2")]
        out.append((zh, v[0], v[1]))
    return out


def _metrics(rows):
    """評估 JSON → 顯示用字串，一律「16 台平均（最小–最大）」；另附數值給內文引用。"""
    import statistics as st
    def agg(k, fmt, scale=1.0, absval=False, unit=""):
        vals = [(abs(r[k]) if absval else r[k]) * scale for r in rows]
        m, lo, hi = st.mean(vals), min(vals), max(vals)
        rng = f"（{fmt.format(lo)}–{fmt.format(hi)}）" if fmt.format(lo) != fmt.format(hi) else ""
        return f"{fmt.format(m)}{unit}{rng}", m
    laps = [r["lap_time_s"] for r in rows if r["lap_time_s"] is not None]
    n = len(rows)
    out, num = {}, {}
    out["lap"] = f"{len(laps)}/{n}" + (f"（平均 {st.mean(laps):.1f} s）" if laps else "")
    for key, k, fmt, sc, ab, unit in (("swept", "swept_deg", "{:.0f}", 1, True, "°"), ("speed", "speed_mean", "{:.2f}", 1, False, " m/s"),
                                      ("look", "look_mean_deg", "{:.1f}", 1, False, "°"), ("height", "height_rms_cm", "{:.0f}", 1, False, " cm"),
                                      ("radius", "radius_rms_cm", "{:.0f}", 1, False, " cm"), ("obst", "obst_on_frac", "{:.0f}", 100, False, "%")):
        out[key], num[key] = agg(k, fmt, sc, ab, unit)
    for key, k in (("hbias", "height_bias_cm"), ("rbias", "radius_bias_cm")):
        num[key] = st.mean(r[k] for r in rows)
        out[key] = f"{num[key]:+.1f} cm"
    out["dir"] = f"{sum(r['dir_ok'] for r in rows)}/{n}"
    out["full"] = f"{sum(r['steps'] == 700 for r in rows)}/{n}"
    out["num"] = num
    return out


def page_why():
    P = Page("2-2 為什麼 v2 能繞一圈")
    P.title("②-2 為什麼 v1 繞不滿一圈、v2 可以",
            "兩版的網路、訓練超參數、訓練輪數（1000 輪）都相同，只改了下面三件事：前兩件是獎勵，第三件是 policy 看到的輸入")
    m1 = _metrics(_load_eval("policy_eval_final_policy_dr_init.json"))
    m2 = _metrics(_load_eval("policy_eval_v2_final_policy_v2_dr_init.json"))
    push = ('<table style="border-collapse:collapse;font-size:17px;margin-top:6px" border="1" bordercolor="#bdbdbd">'
            '<tr style="background:#eeeeee"><th style="padding:5px 12px">目前速度</th><th style="padding:5px 12px">track 的推力</th>'
            '<th style="padding:5px 12px">繞圈進度的推力</th></tr>'
            + "".join(f'<tr><td style="padding:5px 12px">{a}</td><td style="padding:5px 12px;text-align:center">{b}</td>'
                      f'<td style="padding:5px 12px;text-align:center">{c}</td></tr>'
                      for a, b, c in (("0 m/s（停住）", "2.0", "4"), ("0.24 m/s（v1 最後）", "1.0", "4"),
                                      ("0.45 m/s", "0.2", "4"), ("0.5 m/s 以上", "0 → 往回拉", "0")))
            + "</table>")
    P.box("c1", 40, 110, 595, 545,
          "<b style='font-size:23px'>原因 1　繞圈太不值錢</b>（獎勵）<br><br>"
          "<b>v1 的問題</b><br>只有 track（速度誤差的平方）在鼓勵繞圈。停在圓上完全不動，每步也只少 0.5 分。"
          "而且平方越接近目標，推力越弱：飛到 0.24 m/s 時推力只剩一半，policy 就停在那裡。<br><br>"
          "<b>v2 的修正</b><br>新增<b>繞圈進度</b> = 2 × 指令方向的切線速度 ÷ 0.5（最多每步 +2）。"
          "整回合加起來就是繞過的距離，等於把「繞一圈的獎勵」拆成每一步發。"
          "「繞完一圈才給」不行：這套方法靠梯度學，繞完之前那個獎勵一直是 0，梯度也是 0。<br><br>"
          "<b>推力比較</b>（速度每多 1 m/s，分數多幾分）" + push,
          "reward", size=18, align="left", valign="top", check_fit=False, extra="spacingLeft=16;spacingTop=12;")
    P.box("c2", 662, 110, 596, 545,
          "<b style='font-size:23px'>原因 2　飛低白拿分</b>（獎勵的漏洞）<br><br>"
          "<b>v1 的問題</b><br>避障：鏡頭前 0.95 m 內有點，就給 +d。門檻從上游的 0.5 m 改大之後，<b>地面也被算成障礙物</b>。"
          "飛低 15 cm，每步白拿 +0.83，比繞圈的好處（0.45）還大。<br>"
          f"→ v1 policy 平均 {m1['num']['obst']:.0f}% 的時間在拿這個分數，高度平均偏低 {-m1['num']['hbias']:.0f} cm。<br><br>"
          "<b>v2 的修正</b><br>避障用的點雲，去掉 0.30 m 以下的點（地面、草、地面下的 3DGS 雜點）："
          "77,751 → 14,967 點。箱子 0.30 m 以上的部分保留，所以真正的避障還在。<br><br>"
          f"<b>結果</b>（16 台平均）<br>• 避障觸發：{m1['num']['obst']:.0f}% → {m2['num']['obst']:.0f}%<br>"
          f"• 高度誤差：{m1['num']['height']:.1f} cm → {m2['num']['height']:.1f} cm",
          "reward", size=18, align="left", valign="top", check_fit=False, extra="spacingLeft=16;spacingTop=12;")
    P.box("c3", 1285, 110, 595, 545,
          "<b style='font-size:23px'>原因 3　繞過 0° 看到沒見過的輸入</b>（觀測）<br><br>"
          "<b>v1 的問題</b><br>姿態用世界座標的四元數（4 個數字表示機身朝向）。同一個朝向有 q 和 −q 兩種寫法；"
          "繞一圈，數字會從 q 慢慢變成 −q。訓練起點全部是 w ≤ 0，繞過箱子正東方（0°）後變成 w &gt; 0，"
          "是 policy 沒看過的數字 → 走到 0° 附近就減速、卡住。<br><br>"
          "<b>v2 的修正</b><br>姿態改成<b>去掉機頭方向的四元數</b>（只剩傾斜，統一 w ≥ 0），"
          "速度改成<b>以機頭為準</b>（前、左、上）。圓上任何位置，理想繞圈時 policy 看到的數字都一樣，"
          "箱子在哪裡只靠畫面判斷。<br><br>"
          "<b>結果</b><br>• v1：軌跡在 0° 附近纏成一團（見 ②-3）<br>• v2：16 台都繞了 497° 以上，每台都穿過 0°",
          "train", size=18, align="left", valign="top", check_fit=False, extra="spacingLeft=16;spacingTop=12;")

    sc = _score_check()
    b1 = max(range(len(sc)), key=lambda i: sc[i][1])
    b2 = max(range(len(sc)), key=lambda i: sc[i][2])
    cell = "padding:8px 12px"
    hi = "background:#c8e6c9;font-weight:bold"
    tr = "".join(
        f'<tr><td style="{cell}">{zh}</td>'
        f'<td style="{cell};text-align:center;{hi if i == b1 else ""}">{v1:.2f}{"（最高）" if i == b1 else ""}</td>'
        f'<td style="{cell};text-align:center;{hi if i == b2 else ""}">{v2:.2f}{"（最高）" if i == b2 else ""}</td></tr>'
        for i, (zh, v1, v2) in enumerate(sc))
    P.box("score", 40, 685, 1180, 375,
          "<b style='font-size:22px'>打分檢查：獎勵的最高分落在哪一種飛法？</b><br>"
          "用手寫控制器照固定方式飛（8 台 × 35 秒），分別用 v1、v2 的獎勵打分；數字是每一步的平均分數"
          '<table style="border-collapse:collapse;width:1150px;font-size:18px;margin-top:10px" border="1" bordercolor="#bdbdbd">'
          f'<tr style="background:#eeeeee"><th style="{cell}">飛法</th><th style="{cell}">v1 獎勵</th><th style="{cell}">v2 獎勵</th></tr>'
          + tr + "</table>",
          "proc", size=18, align="left", valign="top", check_fit=False, extra="spacingLeft=14;spacingTop=10;")
    P.box("concl", 1250, 685, 630, 375,
          "<b style='font-size:22px'>結論</b><br>"
          "• 兩版訓練都有收斂（總分穩定上升、不發散）。差別在「收斂到哪裡」：policy 會學到<b>獎勵最高分</b>的飛法<br>"
          "• v1 的最高分是「飛低」，完美繞圈只排第三 → 學會慢慢飛、貼低<br>"
          "• v2 的最高分是完美繞圈 → 學會繞圈<br>"
          f"• v2「飛低 15 cm」只少 0.08：高度懲罰本來就輕，不是新漏洞（實測高度誤差平均 {m2['num']['height']:.1f} cm）<br>"
          "• 原因 3 跟獎勵無關：獎勵對了，v1 的輸入在 0° 還是會卡住，所以三件一起修",
          "note", size=19, align="left", valign="top", check_fit=False, extra="spacingLeft=14;spacingTop=10;")
    return P


def page_results():
    P = Page("2-3 v1 vs v2 實測")
    P.title("②-3 v1 vs v2 實測：同樣條件各飛 16 台、35 秒",
            "8 台順時針 + 8 台逆時針；質量與推力隨機化、起點擾動都開；policy 用平均動作 μ（不取樣）。圓點 = 起點，0° = 箱子右邊（東）")
    m1 = _metrics(_load_eval("policy_eval_final_policy_dr_init.json"))
    m2 = _metrics(_load_eval("policy_eval_v2_final_policy_v2_dr_init.json"))
    ms = _metrics(_load_eval("policy_eval_scripted_dr_init.json"))
    P.text(40, 108, 560, 38, f"<b>v1</b>：繞滿一圈 {m1['lap']}；東邊（0°）附近纏成一團 = 卡住", size=16, align="left", bg=None)
    P.text(620, 108, 560, 38, f"<b>v2</b>：繞滿一圈 {m2['lap']}", size=16, align="left", bg=None)
    P.image("img1", 40, 150, 560, 512, TRAJ["v1"][1], stroke="#9e9e9e")
    P.image("img2", 620, 150, 560, 512, TRAJ["v2"][1], stroke="#43a047")
    cell = "padding:7px 8px"
    rows = [("繞滿一圈（35 秒內）", "lap"), ("35 秒繞了幾度", "swept"), ("繞行速度（目標 0.5）", "speed"),
            ("機頭偏離箱子", "look"), ("高度誤差（RMS）", "height"), ("高度平均偏差", "hbias"),
            ("半徑誤差（RMS）", "radius"), ("半徑平均偏差", "rbias"), ("避障觸發比例", "obst"),
            ("方向正確", "dir"), ("撐滿 700 步", "full")]
    tr = "".join(f'<tr><td style="{cell}"><b>{zh}</b></td><td style="{cell}">{m1[k]}</td>'
                 f'<td style="{cell};background:#e8f5e9">{m2[k]}</td><td style="{cell};color:#616161">{ms[k]}</td></tr>'
                 for zh, k in rows)
    P.box("tbl", 1210, 108, 670, 556,
          "<b style='font-size:20px'>逐項比較</b>（16 台平均；括號內是 16 台的最小–最大）"
          '<table style="border-collapse:collapse;width:644px;font-size:15px;margin-top:8px" border="1" bordercolor="#bdbdbd">'
          f'<tr style="background:#eeeeee"><th style="{cell}">指標</th><th style="{cell}">v1</th>'
          f'<th style="{cell}">v2</th><th style="{cell}">手寫控制器</th></tr>' + tr + "</table>",
          "proc", size=15, align="left", valign="top", check_fit=False, extra="spacingLeft=12;spacingTop=10;")
    P.box("train", 40, 700, 1140, 360,
          "<b style='font-size:24px'>訓練過程也不一樣</b>（v2 起每一輪都記錄逐項獎勵，可在 wandb 看）<br>"
          "• 第 90 輪的回合長度：v1 139 步、v2 452 步（上限 700）<br>"
          "• v2 先學會「往前繞」，再學會「對準箱子」：第 90 輪繞圈進度已經 +1.76（滿分 +2），"
          "但機頭對準 −1.06（平均偏約 50°）；約第 230 輪才收斂，第 1000 輪 −0.009（約偏 4°）<br>"
          "• v2 的避障項全程約 0：飛低的漏洞確實關掉了<br>"
          "• 訓練時間：v1 在 pro_6000 9.5 小時；v2 在本機 5070 Ti 12.4 小時（兩版程式速度相同，差在 GPU）",
          "note", size=22, align="left", valign="top", check_fit=False, extra="spacingLeft=16;spacingTop=12;")
    P.box("todo", 1210, 700, 670, 360,
          "<b style='font-size:24px'>還不完美的地方</b><br>"
          f"• 繞得比目標快約 20%（{m2['num']['speed']:.2f} m/s）：繞圈進度在 0.5 m/s 截頂，超速只剩 track 的小懲罰"
          "（0.6 m/s 每步只扣 0.02）<br>"
          f"• 圓穩定偏內約 {-m2['num']['rbias']:.0f} cm（原因未查）；半徑誤差和 v1 差不多<br>"
          "• 以上都是模擬結果。Jetson 上目前還是 v1 權重；v2 的觀測格式不同，部署程式要先改",
          "note", size=22, align="left", valign="top", check_fit=False, extra="spacingLeft=16;spacingTop=12;")
    return P


# ======================================================================
# 第 3 頁：反向更新
# ======================================================================
def page_backward():
    P = Page("3 訓練・反向")
    P.title("③ 訓練・反向：梯度怎麼穿過物理模擬器更新 Actor",
            "每一輪：讓 128 台各飛 32 步（1.6 秒）→ 算損失 L → 反向傳播 → 更新 Actor 權重 θ（Short-Horizon Actor-Critic）")
    sw, pw, mw, Y, BH = 76, 104, 120, 210, 60
    sx = [60, 480, 900, 1050, 1470]              # s0, s1, s2, s31, s32
    steps = [(0, 60, 176, 320, 480), (1, 480, 596, 740, 900), (31, 1050, 1166, 1310, 1470)]
    names = {60: "0", 480: "1", 900: "2", 1050: "31", 1470: "32"}
    YB = 600

    P.box("const", 176, 110, 1094, 50,
          "❄ 常數輸入（反向時不傳梯度）：3DGS 畫面 → SqueezeNet／CLIP 特徵、VAE latent（每步都重新算）", "gradoff", size=15)
    P.box("loss", 60, 440, 1740, 76,
          "<b>Actor 損失</b>　L = − (1 ⁄ (32 × 128)) × Σ<sub>128 台</sub> [ r<sub>0</sub> + γ r<sub>1</sub> + … + γ<sup>31</sup> r<sub>31</sub>"
          " + γ<sup>32</sup> V′(s<sub>32</sub>) ]，γ = 0.99　　（某台中途結束：在那一步用 V′ 收尾，重新累加）", "reward", size=16)
    P.box("theta", 60, 740, 1740, 76,
          "<b>∂L/∂θ</b>：32 步 × 128 台的梯度加總（同一組權重 θ 在每一步都被用到）→ 梯度長度裁剪到 1.0 → "
          "<b>AdamW 更新 Actor</b>（學習率 1e-4，餘弦遞減）<br>另外加上 0.5 × MoE 輔助損失（讓 gate 分工明確）的梯度", "grad", size=15)
    for x in sx:
        k = names[x]
        P.box(f"s{k}", x, Y, sw, BH, f"s<sub>{k}</sub>", "data", size=18)
        P.box(f"g{k}", x, YB, sw, BH, f"∂L/∂s<sub>{k}</sub>" + ("<br>到此為止" if k == "0" else ""),
              "gradoff" if k == "0" else "grad", size=14, extra="spacingLeft=1;spacingRight=1;")
    for t, s0, px, mx, s1 in steps:
        P.box(f"p{t}", px, Y, pw, BH, "π<sub>θ</sub>", "train", size=18)
        P.box(f"m{t}", mx, Y, mw, BH, "物理模擬器", "env", size=15)
        P.box(f"gp{t}", px, YB, pw, BH, "π<sub>θ</sub> 的導數", "grad", size=14)
        P.box(f"gm{t}", mx, YB, mw, BH, "模擬器的導數", "grad", size=14)
        a, b = names[s0], names[s1]
        cy = Y + BH / 2
        # 前向
        P.edge([(s0 + sw, cy), (px, cy)], f"s{a}", f"p{t}")
        P.text(s0 + sw + 3, Y + 2, 34, 24, f"o<sub>{t}</sub>", size=13, bg=None)
        P.edge([(px + pw, cy), (mx, cy)], f"p{t}", f"m{t}")
        P.text(px + pw + 3, Y + 2, 34, 24, f"a<sub>{t}</sub>", size=13, bg=None)
        P.edge([(mx + mw, cy), (s1, cy)], f"m{t}", f"s{b}")
        P.edge([(s0 + 0.7 * sw, Y + BH), (s0 + 0.7 * sw, Y + BH + 28), (mx + mw / 2, Y + BH + 28), (mx + mw / 2, Y + BH)],
               f"s{a}", f"m{t}")
        P.edge([(px + pw / 2, 160), (px + pw / 2, Y)], "const", f"p{t}", kind="const")
        # 獎勵
        P.box(f"r{t}", s1, 340, sw, 46, f"r<sub>{t}</sub>", "reward", size=17)
        P.edge([(s1 + 0.3 * sw, Y + BH), (s1 + 0.3 * sw, 340)], f"s{b}", f"r{t}")
        P.edge([(s1 + sw / 2, 386), (s1 + sw / 2, 440)], f"r{t}", "loss")
        # 反向
        gy = YB + BH / 2
        P.edge([(s1, gy), (mx + mw, gy)], f"g{b}", f"gm{t}", kind="grad")
        P.edge([(mx, gy), (px + pw, gy)], f"gm{t}", f"gp{t}", kind="grad")
        P.text(px + pw + 2, YB + 2, 38, 24, f"∂a<sub>{t}</sub>", size=12, bg=None, color="#c62828")
        P.edge([(px, gy), (s0 + sw, gy)], f"gp{t}", f"g{a}", kind="grad")
        P.edge([(mx + mw / 2, YB), (mx + mw / 2, YB - 28), (s0 + 0.7 * sw, YB - 28), (s0 + 0.7 * sw, YB)],
               f"gm{t}", f"g{a}", kind="grad")
        P.edge([(s1 + 0.3 * sw, 516), (s1 + 0.3 * sw, YB)], "loss", f"g{b}", kind="grad")
        P.edge([(px + pw / 2, YB + BH), (px + pw / 2, 740)], f"gp{t}", "theta", kind="grad")
    # 省略號
    P.edge([(976, Y + BH / 2), (1050, Y + BH / 2)], "s2", "s31", kind="const")
    P.text(980, Y + 2, 66, 24, "⋯ 共 32 步", size=12, bg=None)
    P.edge([(1050, YB + BH / 2), (976, YB + BH / 2)], "g31", "g2", kind="grad")
    P.text(980, YB + 2, 66, 24, "⋯", size=14, bg=None, color="#c62828")
    P.text(140, Y + BH + 32, 240, 24, "s<sub>t</sub> 也是模擬器的輸入", size=13, bg=None)
    P.text(150, YB - 54, 220, 24, "傳到更早的步驟（跨步）", size=13, bg=None, color="#c62828")
    # 終端價值
    P.box("vt", 1600, Y, 200, BH, "V′(s<sub>32</sub>)<br>估計 32 步之後的獎勵", "train", size=14)
    P.edge([(1546, Y + BH / 2), (1600, Y + BH / 2)], "s32", "vt")
    P.edge([(1700, Y + BH), (1700, 440)], "vt", "loss")
    P.box("gv", 1600, YB, 200, BH, "V′ 的導數<br>（V′ 權重此時不動）", "grad", size=14)
    P.edge([(1700, 516), (1700, YB)], "loss", "gv", kind="grad")
    P.edge([(1600, YB + BH / 2), (1546, YB + BH / 2)], "gv", "g32", kind="grad")

    P.text(1812, Y - 6, 100, 72, "<b>前向</b><br>黑色實線", size=14, bg=None)
    P.text(1812, YB - 6, 100, 72, "<b>反向</b><br>紅色虛線", size=14, bg=None, color="#c62828")
    P.box("plain", 60, 846, 1740, 214,
          "<b>白話說明</b><br>1. 先讓每台飛 32 步，把獎勵照時間打折後加起來；32 步之後還會拿多少分，由 Target Critic 估計（V′）。<br>"
          "2. 物理模擬器每一個計算都寫成 PyTorch 運算，所以可以對它微分：能算出「權重改一點點，總獎勵會怎麼變」。<br>"
          "3. 紅色虛線就是這個計算倒著走：獎勵 → 狀態 → 物理模擬器 → 動作 → Actor，而且會經過狀態一路傳回更早的步驟。<br>"
          "4. 一般 RL（例如 PPO）只看獎勵的數值來猜該往哪改；可微分 RL 直接算出該往哪改（梯度），這是 GRaD-Nav++ 的核心。",
          "note", align="left", size=18)
    return P


# ======================================================================
# 第 4 頁：一輪訓練的順序
# ======================================================================
def page_iteration():
    P = Page("4 一輪訓練")
    P.title("④ 一輪訓練（iteration）的完整順序：三個網路各自怎麼更新",
            "共 1000 輪，每輪都照下面 1 → 7 的順序做。v1：pro_6000 約 34 秒／輪、9.5 小時；v2：本機 5070 Ti 約 45 秒／輪、12.4 小時")
    steps = [
        ("data", "<b>1. 前向 32 步</b>（見 ①）<br>128 台 × 32 步；存下觀測、特權觀測、VLM 特徵、獎勵、是否結束"),
        ("grad", "<b>2. 更新 Actor</b>（見 ③）<br>L + 0.5 × MoE 輔助損失 → 反向穿過模擬器 → 裁剪 → AdamW"),
        ("train", "<b>3. 更新 VAE</b><br>由過去 5 步觀測重建下一步觀測（誤差 + KL）→ AdamW"),
        ("reward", "<b>4. 算 Critic 的目標值</b><br>TD(λ)：混合 32 步的實際獎勵與 V′ 的估計（γ 0.99、λ 0.95）"),
        ("train", "<b>5. 更新 Critic</b><br>16 輪 × 4 小批，讓 V(s) 接近目標值（平方誤差）→ AdamW"),
        ("train", "<b>6. 軟更新 Target Critic</b><br>θ′ ← 0.2 θ′ + 0.8 θ（慢慢跟上 Critic）"),
        ("proc", "<b>7. 記錄與存檔</b><br>學習率遞減、寫入 wandb（v2 起含逐項獎勵）；分數創新高就存 best_policy.pt"),
    ]
    y0, bh, gap = 120, 88, 22
    for i, (kind, label) in enumerate(steps):
        y = y0 + i * (bh + gap)
        P.box(f"k{i}", 90, y, 700, bh, label, kind, size=17, align="left")
        if i:
            P.edge([(440, y - gap), (440, y)], f"k{i-1}", f"k{i}")
    last_y = y0 + 6 * (bh + gap)
    P.edge([(90, last_y + bh / 2), (50, last_y + bh / 2), (50, y0 + bh / 2), (90, y0 + bh / 2)], "k6", "k0")
    P.text(90, last_y + bh + 10, 700, 30, "↻ 回到 1，下一輪（共 1000 輪）", size=16, bold=True, align="left", bg=None)

    rows = [
        ("MoE Actor π<sub>θ</sub>", "−（32 步折扣獎勵 + V′）<br>+ MoE 輔助損失", "穿過可微分物理模擬器，<br>最多往回 32 步", "每輪 1 次"),
        ("Critic V", "(V(s) − TD(λ) 目標)²", "只在 Critic 內部", "每輪 16 × 4 次"),
        ("Target Critic V′", "不直接學", "—", "每輪軟更新 1 次"),
        ("VAE", "重建誤差 + KL", "只在 VAE 內部", "每輪 1 次"),
        ("SqueezeNet、CLIP", "不學（凍結）", "—", "—"),
    ]
    tr = "".join(f'<tr><td style="padding:14px 10px"><b>{a}</b></td><td style="padding:14px 10px">{b}</td>'
                 f'<td style="padding:14px 10px">{c}</td><td style="padding:14px 10px">{d}</td></tr>' for a, b, c, d in rows)
    table = ('<div style="font-size:21px;margin:4px 0 10px 0"><b>每個網路怎麼學</b></div>'
             '<table style="border-collapse:collapse;width:996px;font-size:17px" border="1" bordercolor="#bdbdbd">'
             '<tr style="background:#eeeeee"><th style="padding:8px 10px">網路</th><th style="padding:8px 10px">損失</th>'
             '<th style="padding:8px 10px">梯度走哪裡</th><th style="padding:8px 10px">多久更新</th></tr>' + tr + "</table>")
    P.box("tbl", 850, 120, 1030, 440, table, "proc", size=17, valign="top", align="left", check_fit=False, extra="spacingLeft=14;spacingTop=10;")
    P.box("expl", 850, 590, 1030, 400,
          "<b>Critic 是什麼</b>：一個神經網路，輸入目前狀態，輸出「從這裡開始，未來大概還能拿多少獎勵」。<br><br>"
          "<b>為什麼需要</b>：Actor 每次只往前看 32 步（1.6 秒），一個回合卻有 700 步。32 步之後的部分由 Critic 估計，Actor 才不會短視。<br><br>"
          "<b>Critic 看得比 Actor 多</b>：它看特權觀測（真實位置、機頭對準程度等），這些 Actor 看不到。只在訓練時用，真機不需要 Critic。<br><br>"
          "<b>Target Critic</b>：Critic 的慢速複本，用來算目標值，避免「自己追自己的估計」而不穩定。",
          "note", align="left", size=19)
    return P


# ======================================================================
# 第 5 頁：推論（真機）
# ======================================================================
def page_inference():
    P = Page("5 推論・真機")
    P.title("⑤ 推論：訓練好的 policy 在真機上怎麼跑",
            "2026-09-23 完成（deploy/orbit_policy/），離線測試通過、尚未實飛；目前 Jetson 上是 v1 權重。"
            "Jetson 與 Pixhawk 以 USB（/dev/ttyACM0）連接，透過 MAVROS 溝通")
    P.box("jet", 380, 110, 1080, 740, "機載電腦 Jetson Orin Nano Super（orbit_flight_node.py；policy 在子行程）", "container_hw",
          size=17, valign="top", container=True)
    P.box("lang", 40, 120, 290, 110, "<b>語言指令</b><br>啟動參數 instruction:=0／1<br>→ 訓練過的兩句之一<br>（麥克風輸入：規劃中）", "proc", size=14)
    P.box("cam", 40, 270, 290, 100, "<b>Gemini 2 彩色相機</b><br>640×360，內參與模擬相同", "hw", size=14)
    P.box("px", 40, 570, 290, 140, "<b>Pixhawk 6X（PX4）</b><br>狀態估計：高度、速度、<br>姿態、角速度", "hw", size=14)
    P.box("clip", 420, 150, 240, 100, "<b>❄ CLIP + 固定投影</b><br>→ VLM 特徵 512 維<br>（每 0.5 秒，背景執行緒）", "frozen", size=14)
    P.box("sqz", 420, 290, 240, 100, "<b>❄ SqueezeNet</b><br>→ 視覺特徵 32 維", "frozen", size=14)
    P.box("state", 420, 570, 240, 140, "<b>狀態轉換</b><br>MAVROS → 場景座標<br>高度 + 0.313 m<br>v1：yaw 對齊、四元數 w ≤ 0<br>v2：以機頭為準（待改）", "proc", size=14)
    P.box("obs", 720, 300, 240, 240, "<b>觀測組裝</b><br>73 維，不加雜訊<br>+ VAE 編碼器<br>（過去 5 步）<br>+ obs_rms 正規化", "train", size=14)
    P.box("act", 1000, 300, 220, 200, "<b>MoE Actor</b><br>（權重固定）<br>直接用平均 μ<br>→ tanh → 低通濾波<br>一步約 34 ms", "train", size=14)
    P.box("conv", 1000, 570, 220, 140, "<b>動作換算</b><br>角速度 × 0.5 rad/s<br>推力 → PX4 油門<br>（懸停 0.24 ↔ 0.65）", "proc", size=14)
    P.box("mav", 1260, 570, 180, 140, "<b>MAVROS</b><br>setpoint_raw/<br>attitude<br>角速度 + 推力", "proc", size=14)
    P.box("sup", 1260, 740, 180, 96, "<b>繞圈監督</b><br>機頭累計 360°<br>→ 煞停、懸停、降落", "proc", size=14)
    P.box("px4c", 1500, 570, 380, 140, "<b>PX4 OFFBOARD 模式</b><br>角速度控制器 → 電變 → 4 顆 EA4014 馬達", "hw", size=15)
    P.box("drone", 1500, 740, 380, 90, "<b>無人機實際運動</b>", "hw", size=15)
    P.box("safe", 1500, 120, 380, 190,
          "<b>安全機制</b>（繼承 ~/drone_ws_jeremy）<br>• 飛手手動起飛；撥 OFFBOARD 後條件連續 2 s 成立才接手<br>"
          "• 撥 POSITION／Land 或動搖桿 → 立刻停止所有指令<br>• kill switch、斷線、超出範圍 → 先拉平再 AUTO.LAND<br>"
          "• 預設影子模式：policy 只算、不送", "note", align="left", size=15)
    P.box("ckpt", 1500, 340, 380, 190,
          "<b>部署包 bundle/weights.pt</b><br>（export_bundle.py 從 checkpoint 匯出）<br>• Actor、VAE、obs_rms<br>"
          "• SqueezeNet 與 CLIP 的投影層<br>• Critic 不需要<br>• 與訓練環境逐步比對：差 ≤ 2e-6", "note",
          align="left", size=15)

    P.edge([(330, 175), (420, 175)], "lang", "clip")
    P.edge([(330, 300), (365, 300), (365, 230), (420, 230)], "cam", "clip")
    P.edge([(330, 340), (420, 340)], "cam", "sqz")
    P.edge([(660, 340), (720, 340)], "sqz", "obs")
    P.edge([(660, 195), (1110, 195), (1110, 300)], "clip", "act")
    P.text(740, 162, 300, 28, "VLM 特徵（語言 + 畫面）", size=14)
    P.edge([(330, 640), (420, 640)], "px", "state")
    P.edge([(660, 640), (840, 640), (840, 540)], "state", "obs")
    P.edge([(960, 420), (1000, 420)], "obs", "act")
    P.edge([(1110, 500), (1110, 570)], "act", "conv")
    P.edge([(1220, 640), (1260, 640)], "conv", "mav")
    P.edge([(1440, 640), (1500, 640)], "mav", "px4c")
    P.edge([(540, 710), (540, 790), (1260, 790)], "state", "sup")
    P.text(700, 796, 300, 26, "累計機頭轉角", size=13)
    P.edge([(1350, 740), (1350, 710)], "sup", "mav")
    P.edge([(1690, 710), (1690, 740)], "px4c", "drone")
    P.edge([(1690, 830), (1690, 872), (20, 872), (20, 640), (40, 640)], "drone", "px")
    P.edge([(1690, 830), (1690, 872), (20, 872), (20, 320), (40, 320)], "drone", "cam")
    P.text(600, 876, 720, 28, "閉迴路：飛行改變了相機看到的畫面與飛控的感測值（每 0.05 秒一輪）", size=14, bg=None)
    P.box("diff", 40, 912, 1840, 148,
          "<b>和訓練時的差別</b>：沒有獎勵、沒有 Critic、不算梯度、權重不更新；動作直接用 μ；觀測不加雜訊；"
          "畫面來自真實相機而不是 3DGS 渲染；角速度控制由 PX4 做（訓練時由物理模擬器近似，含 0.7 的延遲係數）。<br>"
          "<b>流程</b>：飛手 Position 起飛到 0.55–0.95 m、機頭對準箱子 → 撥 OFFBOARD → 程式檢查 2 秒後接手 → "
          "影子模式（預設，只記錄）或實飛模式 → 繞滿一圈 → 懸停 → 降落。<br>"
          "<b>還沒做</b>：地面乾跑（真 MAVROS＋相機）→ 影子模式實飛 → 拆槳測試 → 實飛；推力換算與反應延遲待辨識飛行；"
          "換成 v2 權重要先改觀測格式。",
          "note", align="left", size=16)
    P.legend(40, 388, [("hw", "真機硬體"), ("frozen", "❄ 凍結網路"), ("train", "訓練好的網路"),
                       ("proc", "機載程式")], w=290, title="圖例", row=30)
    return P


def make_thumb():
    """第 1 頁的「環境輸出的畫面」：從 render_orbit_video.py 的第一格裁出機載畫面（避開左上角標題列）。"""
    if os.path.exists(THUMB):
        return
    from PIL import Image
    src = os.path.join(ROOT, "presentation", "orbit_cw_scripted_first.png")
    if not os.path.exists(src):
        sys.exit(f"缺 {src}：先跑 python tools/render_orbit_video.py --task 0 --out {ROOT}/presentation/orbit_cw_scripted.mp4")
    os.makedirs(OUT_DIR, exist_ok=True)
    Image.open(src).convert("RGB").crop((100, 60, 1180, 668)).resize((400, 225), Image.LANCZOS).save(THUMB, quality=88)


def make_traj():
    """②-3 的俯視軌跡：從評估圖（2000×1200）裁出左上的俯視軌跡（不含 matplotlib 標題），每次重做。"""
    from PIL import Image
    os.makedirs(OUT_DIR, exist_ok=True)
    for src, dst in TRAJ.values():
        if not os.path.exists(src):
            sys.exit(f"缺 {src}：先跑 tools/eval_orbit_policy.py（見 notes/10-orbit-task-grad-nav.md §7、§10.6）")
        Image.open(src).convert("RGB").crop((20, 70, 610, 610)).save(dst, quality=90)


def build():
    make_thumb()
    make_traj()
    pages = [page_overview(), page_forward(), page_reward(), page_why(), page_results(), page_backward(),
             page_iteration(), page_inference()]
    xml = ('<mxfile host="drawio" agent="make_architecture_diagram.py" version="31.4.5">'
           + "".join(p.xml() for p in pages) + "</mxfile>")
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(xml)
    ok = True
    for p in pages:
        errs, warns = check(p)
        print(f"[{p.name}] 錯誤 {len(errs)}、警告 {len(warns)}")
        for e in errs:
            print("   ✗", e)
        for w in warns:
            print("   !", w)
        ok &= not errs
    print("寫出", OUT)
    return pages, ok


def export(pages):
    env = dict(os.environ)
    env.setdefault("DISPLAY", ":1")
    for i, p in enumerate(pages, start=1):
        for fmt in ("png", "svg"):
            out = os.path.join(OUT_DIR, f"page{i - 1}.{fmt}")
            cmd = [DRAWIO, "--no-sandbox", "--export", "--format", fmt, "--page-index", str(i), "--size", "page",
                   "--output", out]
            if fmt == "png":
                cmd += ["--scale", "2"]
            else:
                cmd += ["--embed-svg-images"]
            cmd.append(OUT)
            r = subprocess.run(cmd, env=env, capture_output=True, text=True)
            if r.returncode != 0 or not os.path.exists(out):
                print("匯出失敗", out, r.stderr[-500:])
                sys.exit(1)
    print("匯出完成", OUT_DIR)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export", action="store_true", help="用 draw.io 桌面版匯出每頁 PNG 與 SVG")
    a = ap.parse_args()
    pages, ok = build()
    if a.export:
        export(pages)
    sys.exit(0 if ok else 1)
