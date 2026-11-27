# =====================================================================
# HELIOS-BUILD — Humanoid Construction Material Handling Digital Twin
# Single-file Streamlit app. Auto-starts a live simulation on load.
# Run:  streamlit run app.py
# =====================================================================
import io
import math
import heapq
import random
from collections import deque

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Circle
from PIL import Image

st.set_page_config(page_title="HELIOS-BUILD · Humanoid Construction Twin",
                   page_icon="🏗️", layout="wide")

# ----------------------------- constants -----------------------------
CELL = 0.5          # metres per grid cell
DT = 0.25           # sim seconds per tick
GW, GH = 48, 30     # grid size  (24 m x 15 m site)

MATS = {
    "panel":  dict(label="Lightweight Panel",  w=8.0,  color="#60a5fa"),
    "block":  dict(label="Concrete Block",     w=18.0, color="#9ca3af"),
    "crate":  dict(label="Tool Crate",         w=12.0, color="#fbbf24"),
    "bundle": dict(label="Steel Pipe Bundle",  w=38.0, color="#f87171"),
}
ZONES = {
    "A":     dict(x=3,  y=3,  w=8, h=7, label="STORAGE A",   color="#3b82f6"),
    "C":     dict(x=3,  y=20, w=8, h=7, label="STORAGE C",   color="#8b5cf6"),
    "DEPOT": dict(x=14, y=9,  w=5, h=4, label="TOOL DEPOT",  color="#64748b"),
    "B":     dict(x=36, y=12, w=7, h=7, label="STAGING B",   color="#22c55e"),
    "W1":    dict(x=20, y=7,  w=7, h=5, label="WORK ZONE W1",color="#f59e0b"),
}
DOCK = (12, 15)

# ----------------------------- pathfinding ---------------------------
def astar(blocked, cost, start, goal):
    if start == goal:
        return [start]
    if blocked[goal[1], goal[0]]:
        return None
    def h(a):
        dx, dy = abs(a[0]-goal[0]), abs(a[1]-goal[1])
        return max(dx, dy) + 0.414*min(dx, dy)
    openh = [(h(start), 0.0, start)]
    g = {start: 0.0}
    came = {}
    closed = set()
    while openh:
        _, gc, cur = heapq.heappop(openh)
        if cur in closed:
            continue
        closed.add(cur)
        if cur == goal:
            path = [cur]
            while cur in came:
                cur = came[cur]
                path.append(cur)
            return path[::-1]
        x, y = cur
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x+dx, y+dy
                if not (0 <= nx < GW and 0 <= ny < GH):
                    continue
                if blocked[ny, nx]:
                    continue
                if dx and dy and (blocked[y, nx] or blocked[ny, x]):
                    continue
                step = (1.414 if dx and dy else 1.0) * cost[ny, nx]
                ng = gc + step
                nxt = (nx, ny)
                if ng < g.get(nxt, 1e18):
                    g[nxt] = ng
                    came[nxt] = cur
                    heapq.heappush(openh, (ng + h(nxt), ng, nxt))
    return None

# ----------------------------- simulation ----------------------------
class Sim:
    def __init__(self, seed=7):
        self.seed = seed
        self.rng = random.Random(seed)
        self.t = 0.0
        self.ticks = 0
        self.terrain = np.ones((GH, GW))
        self.base_blocked = np.zeros((GH, GW), dtype=bool)
        self.restricted = set()
        self.wall_cells = []
        self.containers = []
        self.pallets = []
        self.scatter = []
        self.items = []
        self.workers = []
        self.dyn = []
        self.dyn_timer = self.rng.randint(50, 100)
        self.used_slots = set()
        self.tasks = []
        self.task_seq = 0
        self.ledger = []
        self.events = []          # event log list (NOT named 'log' -> avoids shadowing the method)
        self.reports = []
        self.frames = deque(maxlen=120)
        self.stop_dist = 1.4
        self.cap = 25.0
        self.metrics = dict(distance=0.0, replans=0, dyn_avoided=0, safety_stops=0,
                            hold_time=0.0, pick_attempts=0, pick_success=0,
                            places=0, verified=0, tasks_completed=0, tasks_blocked=0,
                            violations=0, items_delivered=0, task_times=[])
        # robot
        self.x, self.y = 11.0, 15.0
        self.heading = 0.0
        self.state = "IDLE"
        self.mode = "WORK"
        self.path = None
        self.path_key = None
        self.carry = None
        self.target = None
        self.task = None
        self.timer = 0
        self.retries = 0
        self.nav_fail = 0
        self.battery = 82.0
        self.grip = "single"
        self.place_slot = None
        self.safety_hold = False
        self.hold_reason = ""
        self.slow = False
        self.detections = []
        self.depth_min = 6.0
        self.depth_bearing = 0.0
        self.imu = (0.0, 0.0)
        self.joints = []
        self.grid = self.base_blocked.copy()
        self._build()

    # ------------------------- layout -------------------------
    def _block_rect(self, x, y, w, h):
        for j in range(y, y+h):
            for i in range(x, x+w):
                if 0 <= i < GW and 0 <= j < GH:
                    self.base_blocked[j, i] = True

    def _build(self):
        r = self.rng
        # uneven terrain blobs
        for _ in range(6):
            cx, cy = r.randint(14, 32), r.randint(3, 27)
            rx, ry = r.randint(2, 5), r.randint(2, 4)
            c = r.uniform(1.8, 3.4)
            for j in range(GH):
                for i in range(GW):
                    if ((i-cx)/rx)**2 + ((j-cy)/ry)**2 <= 1:
                        self.terrain[j, i] = max(self.terrain[j, i], c)
        # building frame (right side) with door gap on lane
        for i in range(34, 47):
            for j in range(6, 25):
                edge = (i in (34, 46)) or (j in (6, 24))
                if edge:
                    if i == 34 and 14 <= j <= 16:
                        continue  # door
                    self.base_blocked[j, i] = True
                    self.wall_cells.append((i, j))
        for j in list(range(7, 11)) + list(range(20, 24)):  # interior studs
            self.base_blocked[j, 40] = True
            self.wall_cells.append((40, j))
        # containers
        presets = [(16, 3, 4, 2), (23, 3, 4, 2), (16, 26, 4, 2), (24, 26, 3, 2)]
        for (x, y, w, h) in r.sample(presets, 3):
            self.containers.append((x, y, w, h))
            self._block_rect(x, y, w, h)
        # restricted: crane swing + excavation
        for j in range(GH):
            for i in range(GW):
                if math.hypot(i-25, j-20) <= 3.2:
                    self.base_blocked[j, i] = True
                    self.restricted.add((i, j))
        self._block_rect(28, 22, 4, 5)
        for j in range(22, 27):
            for i in range(28, 32):
                self.restricted.add((i, j))
        # pallets  (DEPOT pallets give crates a physical pickup spot)
        for p in [(4, 4), (7, 4), (4, 8), (7, 8)]:
            self.pallets.append((p[0], p[1], "A"))
        for p in [(4, 21), (7, 21), (4, 25), (7, 25)]:
            self.pallets.append((p[0], p[1], "C"))
        for p in [(15, 10), (17, 11)]:
            self.pallets.append((p[0], p[1], "DEPOT"))
        for (x, y, z) in self.pallets:
            self.base_blocked[y, x] = True
        # scattered blocks (some unstable)
        def in_zone(i, j, pad=1):
            for z in ZONES.values():
                if z["x"]-pad <= i < z["x"]+z["w"]+pad and z["y"]-pad <= j < z["y"]+z["h"]+pad:
                    return True
            return False
        tries = 0
        while len(self.scatter) < 12 and tries < 400:
            tries += 1
            i, j = r.randint(14, 32), r.randint(3, 27)
            if self.base_blocked[j, i] or in_zone(i, j):
                continue
            if 13 <= j <= 17 or 10 <= i <= 14:      # keep lanes clear
                continue
            if j in (12, 18) or i in (15, 31):      # forklift loop
                continue
            if math.hypot(i-25, j-20) <= 4.5 or (27 <= i <= 32 and 21 <= j <= 27):
                continue
            self.base_blocked[j, i] = True
            self.scatter.append(dict(x=i, y=j, unstable=r.random() < 0.3))
        # guarantee corridors
        for j in range(14, 17):
            for i in range(2, 34):
                self.base_blocked[j, i] = False
        for i in range(11, 14):
            for j in range(2, 28):
                self.base_blocked[j, i] = False
        for j in range(14, 17):
            self.base_blocked[j, 34] = False
        # materials on pallets
        n = 0
        def add_items(kind, count, zone, unstable_n=0):
            nonlocal n
            pal = [p for p in self.pallets if p[2] == zone]
            z = ZONES[zone]
            fb = (z["x"] + 1, z["y"] + 1)          # defensive fallback coord
            for k in range(count):
                n += 1
                p = pal[k % len(pal)] if pal else fb   # never modulo by 0
                self.items.append(dict(
                    id=f"{kind[0].upper()}-{n:02d}", type=kind,
                    weight=round(MATS[kind]["w"] * r.uniform(0.9, 1.1), 1),
                    stable=(k >= unstable_n), loc=zone, pos=(p[0], p[1])))
        add_items("panel", 12, "A", unstable_n=2)
        add_items("block", 10, "C")
        add_items("crate", 6, "DEPOT")
        add_items("bundle", 3, "C")
        # staging slots per zone
        self.slots = {}
        for key, z in ZONES.items():
            cells = [(i, j) for j in range(z["y"], z["y"]+z["h"])
                     for i in range(z["x"], z["x"]+z["w"])
                     if not self.base_blocked[j, i]]
            self.slots[key] = cells
        # workers
        self.workers = [
            dict(name="W1 · M. Alvarez", wp=[(21, 8), (26, 8), (26, 11), (21, 11)],
                 idx=0, x=21.0, y=8.0, spd=0.5, pause=0),
            dict(name="W2 · J. Chen", wp=[(22, 10), (25, 9)],
                 idx=0, x=22.0, y=10.0, spd=0.4, pause=0),
            dict(name="W3 · S. Okafor", wp=[(10, 15), (33, 15)],
                 idx=0, x=10.0, y=15.0, spd=0.7, pause=0),
            dict(name="W4 · R. Silva", wp=[(41, 8), (45, 8), (45, 22), (41, 22)],
                 idx=0, x=41.0, y=8.0, spd=0.5, pause=0),
        ]
        self.forklift = dict(wp=[(15, 12), (31, 12), (31, 18), (15, 18)],
                             idx=0, x=15.0, y=12.0, spd=1.1, heading=0.0)
        self.grid = self.occupancy()

    # ------------------------- helpers -------------------------
    def cell(self):
        return (int(round(self.x)), int(round(self.y)))

    def occupancy(self):
        g = self.base_blocked.copy()
        for o in self.dyn:
            g[o["y"], o["x"]] = True
        for w in self.workers:
            g[int(round(w["y"])), int(round(w["x"]))] = True
        fx, fy = int(round(self.forklift["x"])), int(round(self.forklift["y"]))
        g[fy, fx] = True
        hx = fx + int(round(math.cos(self.forklift["heading"])))
        hy = fy + int(round(math.sin(self.forklift["heading"])))
        if 0 <= hx < GW and 0 <= hy < GH:
            g[hy, hx] = True
        return g

    def find_path(self, a, b):
        return astar(self.grid, self.terrain, a, b)

    def log(self, sev, module, msg):
        self.events.append(dict(t=round(self.t, 1), sev=sev, module=module, msg=msg))
        if len(self.events) > 300:
            self.events.pop(0)

    def alert(self, module, msg):
        self.log("ALERT", module, msg)

    # ------------------------- tasks -------------------------
    def add_task(self, kind, qty, src, dst, priority=2, supervisor="Site Supervisor"):
        self.task_seq += 1
        checks = []
        avail = sum(1 for it in self.items if it["loc"] == src and it["type"] == kind)
        checks.append(("Material available at source", avail >= qty, f"{avail}/{qty} units"))
        mw = max([it["weight"] for it in self.items
                  if it["loc"] == src and it["type"] == kind], default=0)
        checks.append(("Payload within robot limit", mw <= self.cap, f"{mw:.1f} kg vs {self.cap:.0f} kg"))
        free = sum(1 for c in self.slots.get(dst, [])
                   if c not in self.used_slots and not self.base_blocked[c[1], c[0]])
        checks.append(("Destination capacity", free >= qty, f"{free} free slots"))
        pal = next((p for p in self.pallets if p[2] == src), None)
        ok_route = False
        if pal:
            adj = self._adjacent_free((pal[0], pal[1]))
            dslot = next((c for c in self.slots.get(dst, [])
                          if c not in self.used_slots and not self.base_blocked[c[1], c[0]]), None)
            ok_route = bool(adj and dslot and self.find_path(self.cell(), adj)
                            and self.find_path(adj, dslot))
        checks.append(("Route feasible", ok_route, "A* reachability"))
        ok = all(c[1] for c in checks)
        task = dict(id=f"T-{self.task_seq:02d}", kind=kind, qty=qty, src=src, dst=dst,
                    priority=priority, status="CONFIRMED" if ok else "REJECTED",
                    delivered=0, created=self.t, start=None, end=None,
                    checks=checks, skip=set(), supervisor=supervisor, blocked_at=None)
        self.tasks.append(task)
        self.log("OK" if ok else "WARN", "TaskPlanner",
                 f"{task['id']} {'confirmed' if ok else 'REJECTED'}: move {qty} "
                 f"{MATS[kind]['label']} {src}→{dst} (P{priority})")
        return task

    def _adjacent_free(self, p):
        cands = [(p[0]+dx, p[1]+dy) for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
        cands = [c for c in cands if 0 <= c[0] < GW and 0 <= c[1] < GH
                 and not self.grid[c[1], c[0]]]
        if not cands:
            return None
        return min(cands, key=lambda c: math.hypot(c[0]-self.x, c[1]-self.y))

    def _choose_slot(self, zone):
        for c in self.slots.get(zone, []):
            if c not in self.used_slots and not self.base_blocked[c[1], c[0]] \
               and not self.grid[c[1], c[0]]:
                return c
        return None

    def _acquire_target(self):
        t = self.task
        self.target = next((it for it in self.items
                            if it["loc"] == t["src"] and it["type"] == t["kind"]
                            and it["id"] not in t["skip"]), None)
        self.path = None
        self.path_key = None
        self.retries = 0
        if self.target is None:
            if t["delivered"] >= t["qty"]:
                self._complete_task()
            else:
                self._block_task("insufficient material at source")
        elif not self.target["stable"]:
            self.alert("Safety", f"Unstable object {self.target['id']} — two-hand grip, reduced speed")

    def _complete_task(self):
        t = self.task
        t["status"] = "COMPLETE"
        t["end"] = self.t
        dur = self.t - (t["start"] or self.t)
        self.metrics["tasks_completed"] += 1
        self.metrics["task_times"].append(dur)
        self.reports.append(dict(task=t["id"], material=MATS[t["kind"]]["label"],
                                 qty=t["qty"], route=f"{t['src']}→{t['dst']}",
                                 duration_s=round(dur, 1),
                                 verified_pct=round(100*self.metrics["verified"] /
                                                    max(1, self.metrics["places"]), 1)))
        self.log("OK", "TaskPlanner", f"✅ {t['id']} COMPLETE — {t['qty']} units delivered & verified in {dur:.0f}s")
        self.task = None
        self.state = "IDLE"
        self.path = None

    def _block_task(self, reason):
        t = self.task
        t["status"] = "BLOCKED"
        t["blocked_at"] = self.t
        self.metrics["tasks_blocked"] += 1
        self.alert("Recovery", f"{t['id']} BLOCKED ({reason}) — will retry / requeue")
        self.task = None
        self.target = None
        self.state = "IDLE"
        self.path = None

    # ------------------------- agents -------------------------
    def _patrol(self, a):
        if a.get("pause", 0) > 0:
            a["pause"] -= 1
            return
        tx, ty = a["wp"][a["idx"]]
        dx, dy = tx-a["x"], ty-a["y"]
        d = math.hypot(dx, dy)
        step = a["spd"]*DT/CELL
        if d <= step:
            a["x"], a["y"] = float(tx), float(ty)
            a["idx"] = (a["idx"]+1) % len(a["wp"])
            if self.rng.random() < 0.25:
                a["pause"] = self.rng.randint(2, 10)
        else:
            a["x"] += dx/d*step
            a["y"] += dy/d*step
            a["heading"] = math.atan2(dy, dx)

    def update_agents(self):
        for w in self.workers:
            self._patrol(w)
        self._patrol(self.forklift)

    def update_dyn(self):
        for o in self.dyn:
            o["ttl"] -= 1
        self.dyn = [o for o in self.dyn if o["ttl"] > 0]
        self.dyn_timer -= 1
        if self.dyn_timer <= 0:
            self.dyn_timer = self.rng.randint(50, 110)
            self.inject_obstacle(random_lane=True)

    def inject_obstacle(self, random_lane=False):
        if random_lane:
            x, y = self.rng.randint(18, 30), self.rng.randint(14, 16)
        else:
            x = min(GW-2, int(round(self.x))+3)
            y = int(round(self.y))
        if self.base_blocked[y, x]:
            return
        self.dyn.append(dict(x=x, y=y, ttl=90))
        self.alert("ObstacleMgr", f"Unplanned obstacle (fallen plank) at ({x},{y}) — replanning")
        if self.path and (x, y) in self.path:
            self.path = None
            self.metrics["replans"] += 1
            self.metrics["dyn_avoided"] += 1

    def spawn_worker(self):
        x = min(GW-2, self.x+2)
        y = self.y
        self.workers.append(dict(name=f"W{len(self.workers)+1} · temp crew",
                                 wp=[(x, y), (x, min(GH-2, y+4)), (x-2, min(GH-2, y+4))],
                                 idx=0, x=float(x), y=float(y), spd=0.6, pause=0))
        self.alert("Safety", "Additional worker entered robot corridor — proximity monitoring active")

    # ------------------------- perception -------------------------
    def perceive(self):
        self.detections = []
        for it in self.items:
            if it["loc"] in ("ROBOT",):
                continue
            d = math.hypot(it["pos"][0]-self.x, it["pos"][1]-self.y)*CELL
            if d < 3.0:
                self.detections.append(dict(kind=MATS[it["type"]]["label"], id=it["id"],
                                            dist_m=round(d, 2),
                                            conf=round(self.rng.uniform(0.86, 0.99), 2)))
        for w in self.workers:
            d = math.hypot(w["x"]-self.x, w["y"]-self.y)*CELL
            if d < 4.5:
                self.detections.append(dict(kind="PERSON", id=w["name"],
                                            dist_m=round(d, 2),
                                            conf=round(self.rng.uniform(0.9, 0.99), 2)))
        self.detections.sort(key=lambda r: r["dist_m"])
        best, bear = 6.0, 0.0
        for k in range(16):
            ang = k*math.pi/8
            for s in range(1, 13):
                px, py = self.x+math.cos(ang)*s*0.5, self.y+math.sin(ang)*s*0.5
                i, j = int(round(px)), int(round(py))
                if not (0 <= i < GW and 0 <= j < GH) or self.grid[j, i]:
                    if s*0.5*CELL < best:
                        best, bear = s*0.5*CELL, math.degrees(ang)
                    break
        self.depth_min, self.depth_bearing = round(best, 2), round(bear, 0)
        c = self.terrain[self.cell()[1], self.cell()[0]]
        pitch = (c-1)*2.2 + self.rng.uniform(-0.6, 0.6) + (0.8 if self.carry else 0)
        roll = self.rng.uniform(-1.2, 1.2)
        self.imu = (round(roll, 1), round(pitch, 1))
        load = self.carry["weight"] if self.carry else 0
        self.joints = [dict(joint=j, temp_c=round(36+load*0.25+self.rng.uniform(0, 3), 1),
                            torque_nm=round(load*0.4+self.rng.uniform(2, 8), 1))
                       for j in ("shoulder_R", "elbow_R", "hip_R", "knee_R")]

    # ------------------------- safety -------------------------
    def safety(self):
        prev, prev_reason = self.safety_hold, self.hold_reason
        hd = min(math.hypot(w["x"]-self.x, w["y"]-self.y)*CELL for w in self.workers)
        reason = None
        if hd < self.stop_dist:
            reason = "HUMAN PROXIMITY"
        elif prev and prev_reason == "HUMAN PROXIMITY" and hd < self.stop_dist+0.8:
            reason = "HUMAN PROXIMITY"
        if self.cell() in self.restricted:
            reason = "RESTRICTED ZONE"
            self.metrics["violations"] += 1
        if abs(self.imu[1]) > 8.5 and self.carry:
            reason = "UNSAFE TILT / TERRAIN"
        self.slow = hd < 2.5
        if reason and not prev:
            self.metrics["safety_stops"] += 1
            self.alert("Safety", f"⛔ STOP — {reason} (nearest human {hd:.2f} m)")
        if not reason and prev:
            self.log("OK", "Safety", "▶ Resume — hazard cleared")
        self.safety_hold, self.hold_reason = bool(reason), reason or ""

    # ------------------------- motion -------------------------
    def _speed(self):
        v = 1.2
        if self.carry:
            v *= 0.8
            if not self.carry["stable"]:
                v *= 0.6
        if self.slow:
            v *= 0.5
        c = self.terrain[self.cell()[1], self.cell()[0]]
        if c >= 2.5:
            v *= 0.6
        return v

    def move(self):
        if not self.path:
            return True
        nx, ny = self.path[0]
        if self.grid[ny, nx]:
            self.path = None
            self.metrics["replans"] += 1
            return False
        dx, dy = nx-self.x, ny-self.y
        d = math.hypot(dx, dy)
        v = self._speed()
        step = v*DT/CELL
        if d <= step:
            self.x, self.y = float(nx), float(ny)
            self.path.pop(0)
        else:
            self.x += dx/d*step
            self.y += dy/d*step
        self.heading = math.atan2(dy, dx)
        self.metrics["distance"] += v*DT
        self.battery = max(0.0, self.battery-0.028)
        return len(self.path) == 0

    # ------------------------- FSM -------------------------
    def plan(self):
        if self.task is None:
            pend = [t for t in self.tasks if t["status"] == "CONFIRMED"]
            if not pend:
                for t in self.tasks:
                    if t["status"] == "BLOCKED" and self.t-(t["blocked_at"] or 0) > 120:
                        t["status"] = "CONFIRMED"
                        self.log("INFO", "Recovery", f"{t['id']} requeued for retry")
                pend = [t for t in self.tasks if t["status"] == "CONFIRMED"]
            if pend:
                pend.sort(key=lambda t: (t["priority"], t["created"]))
                self.task = pend[0]
                self.task["status"] = "ACTIVE"
                self.task["start"] = self.t
                self.state = "TO_PICK"
                self.log("INFO", "TaskPlanner", f"▶ Executing {self.task['id']} (P{self.task['priority']})")
                self._acquire_target()

    def fsm(self):
        t = self.task
        if t is None:
            self.state = "IDLE"
            self.battery = max(0, self.battery-0.004)
            return
        if self.state == "TO_PICK":
            it = self.target
            if it is None:
                self._acquire_target()
                return
            pc = self._adjacent_free(it["pos"])
            if pc is None:
                t["skip"].add(it["id"])
                self.alert("Manipulation", f"{it['id']} unreachable — skipped")
                self.target = None
                return
            key = ("P", it["id"], pc)
            if self.path is None or self.path_key != key:
                p = self.find_path(self.cell(), pc)
                if p is None:
                    self.nav_fail += 1
                    if self.nav_fail > 24:
                        self._block_task("no route to pick point")
                    return
                self.nav_fail = 0
                self.path, self.path_key = p, key
            self.move()
            if math.hypot(it["pos"][0]-self.x, it["pos"][1]-self.y) <= 1.6:
                self.grip = "two-hand" if (not it["stable"] or it["weight"] > 15) else "single"
                self.timer = 9 if self.grip == "two-hand" else 6
                self.state = "PICKING"
                self.metrics["pick_attempts"] += 1
                self.log("INFO", "Manipulation", f"Gripping {it['id']} ({it['weight']} kg, {self.grip})")
        elif self.state == "PICKING":
            self.timer -= 1
            self.battery = max(0, self.battery-0.015)
            if self.timer <= 0:
                it = self.target
                p = 0.82 if not it["stable"] else (0.93 if self.grip == "two-hand" else 0.97)
                if self.rng.random() < p:
                    self.metrics["pick_success"] += 1
                    it["loc"] = "ROBOT"
                    self.carry = it
                    self.ledger.append(dict(t=round(self.t, 1), item=it["id"],
                                            frm=t["src"], to="ROBOT"))
                    self.place_slot = self._choose_slot(t["dst"])
                    if self.place_slot is None:
                        self._block_task("destination full")
                        return
                    self.state = "TO_PLACE"
                    self.path = None
                    self.path_key = None
                    self.log("OK", "Manipulation", f"✔ Picked {it['id']} — en route to {t['dst']}")
                else:
                    self.retries += 1
                    self.alert("Manipulation", f"Grip slip on {it['id']} — recovery retry {self.retries}/3")
                    if self.retries >= 3:
                        t["skip"].add(it["id"])
                        self.target = None
                    self.state = "TO_PICK"
        elif self.state == "TO_PLACE":
            key = ("D", self.place_slot)
            if self.path is None or self.path_key != key:
                p = self.find_path(self.cell(), self.place_slot)
                if p is None:
                    self.nav_fail += 1
                    if self.nav_fail > 24:
                        self._block_task("no route to staging")
                    return
                self.nav_fail = 0
                self.path, self.path_key = p, key
            self.move()
            if math.hypot(self.place_slot[0]-self.x, self.place_slot[1]-self.y) <= 0.7:
                self.state = "PLACING"
                self.timer = 5
        elif self.state == "PLACING":
            self.timer -= 1
            self.battery = max(0, self.battery-0.015)
            if self.timer <= 0:
                it = self.carry
                verified = self.rng.random() < 0.98
                self.metrics["places"] += 1
                self.metrics["verified"] += int(verified)
                self.metrics["items_delivered"] += 1
                it["loc"] = t["dst"]
                it["pos"] = self.place_slot
                self.used_slots.add(self.place_slot)
                self.base_blocked[self.place_slot[1], self.place_slot[0]] = True
                self.carry = None
                t["delivered"] += 1
                self.ledger.append(dict(t=round(self.t, 1), item=it["id"],
                                        frm="ROBOT", to=t["dst"]))
                if not verified:
                    self.alert("Perception", f"Verification mismatch on {it['id']} — recount logged")
                self.log("OK", "Delivery", f"📦 {it['id']} placed at {t['dst']} "
                                           f"({t['delivered']}/{t['qty']}) verified={verified}")
                if t["delivered"] >= t["qty"]:
                    self._complete_task()
                else:
                    higher = [p for p in self.tasks if p["status"] == "CONFIRMED"
                              and p["priority"] < t["priority"]]
                    if higher:
                        t["status"] = "CONFIRMED"
                        self.log("INFO", "TaskPlanner",
                                 f"⤴ Preempting {t['id']} for higher-priority {higher[0]['id']}")
                        self.task = None
                        self.state = "IDLE"
                    else:
                        self.state = "TO_PICK"
                        self._acquire_target()

    def do_charge(self):
        key = ("C", DOCK)
        if self.path is None or self.path_key != key:
            p = self.find_path(self.cell(), DOCK)
            if p is None:
                return
            self.path, self.path_key = p, key
        self.move()
        if math.hypot(DOCK[0]-self.x, DOCK[1]-self.y) <= 0.6:
            self.battery = min(100, self.battery+1.5)
            if self.battery >= 90:
                self.mode = "WORK"
                self.path = None
                self.path_key = None
                self.log("OK", "Recovery", "🔋 Charged to 90% — resuming task")

    # ------------------------- tick -------------------------
    def tick(self):
        self.ticks += 1
        self.t += DT
        self.update_agents()
        self.update_dyn()
        self.grid = self.occupancy()
        self.perceive()
        self.safety()
        if self.safety_hold:
            self.metrics["hold_time"] += DT
            self.battery = max(0, self.battery-0.004)
            return
        if self.mode != "CHARGE" and self.battery < 12:
            self.mode = "CHARGE"
            self.path = None
            self.path_key = None
            self.alert("Recovery", "Battery < 12% — autonomous detour to charging dock")
        if self.mode == "CHARGE":
            self.do_charge()
            return
        self.plan()
        self.fsm()

    def all_done(self):
        return self.task is None and all(
            t["status"] in ("COMPLETE", "BLOCKED", "REJECTED") for t in self.tasks)

    def rates(self):
        m = self.metrics
        done, blocked = m["tasks_completed"], m["tasks_blocked"]
        return dict(
            navigation=100*done/max(1, done+blocked),
            accuracy=100*m["verified"]/max(1, m["places"]),
            handling=100*m["pick_success"]/max(1, m["pick_attempts"]),
            safety=100.0 if m["violations"] == 0 else max(0, 100-25*m["violations"]))

    def scenario_row(self, spec):
        t = self.tasks[0]
        r = self.rates()
        return dict(seed=self.seed, material=MATS[spec["kind"]]["label"], qty=spec["qty"],
                    status=t["status"], sim_time_s=round(self.t, 1),
                    delivered=t["delivered"], replans=self.metrics["replans"],
                    safety_stops=self.metrics["safety_stops"],
                    nav_pct=round(r["navigation"], 1), acc_pct=round(r["accuracy"], 1),
                    handle_pct=round(r["handling"], 1), safety_pct=round(r["safety"], 1))

# ----------------------------- rendering -----------------------------
def render_map(sim):
    fig, ax = plt.subplots(figsize=(10, 6.25), dpi=100)
    ax.imshow(sim.terrain, origin="lower", extent=(-0.5, GW-0.5, -0.5, GH-0.5),
              cmap="YlOrBr", vmin=1, vmax=4, alpha=0.35, interpolation="nearest")
    for key, z in ZONES.items():
        ax.add_patch(Rectangle((z["x"]-0.5, z["y"]-0.5), z["w"], z["h"],
                               facecolor=z["color"], alpha=0.18, edgecolor=z["color"], lw=1.2))
        ax.text(z["x"]+0.1, z["y"]+z["h"]-0.7, z["label"], fontsize=7,
                color=z["color"], fontweight="bold")
    ax.add_patch(Circle((25, 20), 3.2, facecolor="#ef4444", alpha=0.20, edgecolor="#ef4444"))
    ax.text(23.2, 20, "CRANE\nRESTRICTED", fontsize=6, color="#b91c1c", fontweight="bold")
    ax.add_patch(Rectangle((27.5, 21.5), 4, 5, facecolor="#ef4444", alpha=0.20,
                           edgecolor="#ef4444", hatch="//"))
    ax.text(28, 24, "EXCAVATION", fontsize=6, color="#b91c1c", fontweight="bold")
    for (i, j) in sim.wall_cells:
        ax.add_patch(Rectangle((i-0.5, j-0.5), 1, 1, facecolor="#8a5a2b", edgecolor="#5b3a17", lw=0.4))
    for (x, y, w, h) in sim.containers:
        ax.add_patch(Rectangle((x-0.5, y-0.5), w, h, facecolor="#475569", edgecolor="#1e293b"))
        ax.text(x+0.2, y+0.4, "CONTAINER", fontsize=5.5, color="white")
    for (x, y, z) in sim.pallets:
        cnt = sum(1 for it in sim.items if it["loc"] == z and it["pos"] == (x, y))
        ax.add_patch(Rectangle((x-0.45, y-0.45), 0.9, 0.9, facecolor="#a16207", edgecolor="#713f12"))
        ax.text(x-0.3, y-0.15, str(cnt), fontsize=6, color="white", fontweight="bold")
    for s in sim.scatter:
        col = "#f59e0b" if s["unstable"] else "#6b7280"
        ax.add_patch(Rectangle((s["x"]-0.35, s["y"]-0.35), 0.7, 0.7, facecolor=col, edgecolor="#374151"))
        if s["unstable"]:
            ax.text(s["x"]-0.15, s["y"]-0.2, "!", fontsize=7, color="black", fontweight="bold")
    pal_coords = [(p[0], p[1]) for p in sim.pallets]
    for it in sim.items:
        if it["loc"] in ZONES and it["pos"] not in pal_coords:
            ax.add_patch(Rectangle((it["pos"][0]-0.3, it["pos"][1]-0.3), 0.6, 0.6,
                                   facecolor=MATS[it["type"]]["color"], edgecolor="#111827", lw=0.4))
    ax.text(DOCK[0]-0.4, DOCK[1]-0.2, "CHG", fontsize=6, color="#16a34a", fontweight="bold")
    ax.add_patch(Circle(DOCK, 0.55, fill=False, edgecolor="#16a34a", ls="--"))
    for o in sim.dyn:
        ax.plot([o["x"]-0.4, o["x"]+0.4], [o["y"]-0.4, o["y"]+0.4], color="#dc2626", lw=2)
        ax.plot([o["x"]-0.4, o["x"]+0.4], [o["y"]+0.4, o["y"]-0.4], color="#dc2626", lw=2)
    f = sim.forklift
    ax.add_patch(Rectangle((f["x"]-0.7, f["y"]-0.45), 1.4, 0.9, facecolor="#fb923c", edgecolor="#7c2d12"))
    ax.text(f["x"]-0.5, f["y"]-0.15, "FORK", fontsize=5.5, color="#7c2d12", fontweight="bold")
    for w in sim.workers:
        ax.add_patch(Circle((w["x"], w["y"]), 0.42, facecolor="#fde047", edgecolor="#854d0e"))
        ax.add_patch(Circle((w["x"], w["y"]), 0.16, facecolor="#854d0e"))
    if sim.path:
        xs = [sim.x] + [p[0] for p in sim.path]
        ys = [sim.y] + [p[1] for p in sim.path]
        ax.plot(xs, ys, color="#06b6d4", lw=1.6, ls="--", alpha=0.9)
        ax.plot(xs[-1], ys[-1], marker="*", color="#06b6d4", ms=10)
    ring = "#dc2626" if sim.safety_hold else "#f97316"
    ax.add_patch(Circle((sim.x, sim.y), 0.62, facecolor="white", edgecolor=ring, lw=2))
    ax.arrow(sim.x, sim.y, math.cos(sim.heading)*0.9, math.sin(sim.heading)*0.9,
             head_width=0.4, color=ring, length_includes_head=True)
    if sim.carry:
        ax.add_patch(Rectangle((sim.x-0.25, sim.y+0.35), 0.5, 0.4,
                               facecolor=MATS[sim.carry["type"]]["color"], edgecolor="black", lw=0.5))
    status = sim.hold_reason if sim.safety_hold else ("CHARGING" if sim.mode == "CHARGE" else sim.state)
    ax.set_title(f"SITE 07 · t={sim.t:6.1f}s · HX-07 'BUILDER' · {status}",
                 fontsize=10, fontweight="bold")
    ax.set_xlim(-0.5, GW-0.5)
    ax.set_ylim(-0.5, GH-0.5)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.plot([2, 12], [1, 1], color="black", lw=2)
    ax.text(2, 1.5, "5 m", fontsize=6)
    fig.tight_layout()
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba()))
    plt.close(fig)
    return img

# ----------------------------- session bootstrap -----------------------------
def build_sim(seed):
    sim = Sim(seed)
    sim.add_task("panel", 5, "A", "B", priority=1)
    sim.add_task("block", 3, "C", "B", priority=2)
    sim.add_task("crate", 2, "DEPOT", "B", priority=3)
    sim.log("OK", "System", "Demo scenario auto-loaded — simulation running")
    st.session_state.sim = sim
    st.session_state.running = True

if "sim" not in st.session_state:
    st.session_state.seed = 7
    st.session_state.speed = 2
    st.session_state.step_req = 0
    st.session_state.stop_dist = 1.4
    st.session_state.cap = 25.0
    st.session_state.gif = None
    st.session_state.lab = None
    build_sim(7)

# ----------------------------- sidebar -----------------------------
with st.sidebar:
    st.markdown("## 🏗️ HELIOS-BUILD")
    st.caption("Humanoid material handling · simulation-first digital twin · ROS 2-ready architecture")
    c1, c2 = st.columns(2)
    if c1.button("⏸ Pause" if st.session_state.running else "▶ Run", use_container_width=True):
        st.session_state.running = not st.session_state.running
    if c2.button("⏭ Step", use_container_width=True):
        st.session_state.step_req += 1
    st.select_slider("Simulation speed", options=[1, 2, 4, 8], key="speed")
    st.number_input("Layout seed", min_value=1, max_value=99999, key="seed")
    c3, c4 = st.columns(2)
    if c3.button("↺ Reset", use_container_width=True):
        build_sim(int(st.session_state.seed))
    if c4.button("🎲 Randomize", use_container_width=True):
        st.session_state.seed = random.randint(1, 99999)
        build_sim(int(st.session_state.seed))
    st.divider()
    st.markdown("**Inject events (failure-recovery demo)**")
    if st.button("🪵 Drop unplanned obstacle", use_container_width=True):
        st.session_state.sim.inject_obstacle()
    if st.button("👷 Spawn worker near robot", use_container_width=True):
        st.session_state.sim.spawn_worker()
    st.slider("Human stop distance (m)", 1.0, 2.5, 1.4, 0.1, key="stop_dist")
    st.slider("Robot payload limit (kg)", 15, 40, 25, 1, key="cap")
    st.divider()
    with st.form("add_task"):
        st.markdown("**Supervisor: queue a task**")
        kind = st.selectbox("Material", list(MATS.keys()), format_func=lambda k: MATS[k]["label"])
        src = st.selectbox("From", ["A", "C", "DEPOT"])
        dst = st.selectbox("To", ["B", "A", "C"])
        qty = st.number_input("Quantity", 1, 8, 3)
        pri = st.selectbox("Priority", [1, 2, 3], index=1)
        if st.form_submit_button("➕ Submit for confirmation", use_container_width=True):
            t = st.session_state.sim.add_task(kind, int(qty), src, dst, int(pri))
            st.toast(f"{t['id']} {t['status']}", icon="✅" if t["status"] == "CONFIRMED" else "⚠️")
    st.caption("No API key required · everything runs locally.")

# ----------------------------- live fragment -----------------------------
@st.fragment(run_every=0.4)
def live():
    sim = st.session_state.sim
    sim.stop_dist = st.session_state.stop_dist
    sim.cap = float(st.session_state.cap)
    if st.session_state.running:
        for _ in range(2*int(st.session_state.speed)):
            sim.tick()
    while st.session_state.step_req > 0:
        sim.tick()
        st.session_state.step_req -= 1
    img = render_map(sim)
    sim.frames.append(img.resize((560, 350), Image.Resampling.LANCZOS).convert("RGB"))

    st.markdown("""
    <style>
    .hero{background:linear-gradient(90deg,#0f172a,#1e3a8a,#f97316);padding:14px 20px;
          border-radius:12px;color:white;margin-bottom:10px}
    .dot{display:inline-block;width:10px;height:10px;border-radius:50%;background:#22c55e;
         animation:p 1s infinite}
    @keyframes p{0%{opacity:1}50%{opacity:.25}100%{opacity:1}}
    </style>
    <div class="hero"><b>🏗️ HELIOS-BUILD · Humanoid Construction Material Handling</b>
    &nbsp;<span class="dot"></span>&nbsp; LIVE SIMULATION — auto-started, interactive</div>
    """, unsafe_allow_html=True)

    m = sim.metrics
    active = sim.task
    k = st.columns(6)
    k[0].metric("Sim clock", f"{sim.t:.0f}s")
    k[1].metric("Active task", f"{active['id']} {active['delivered']}/{active['qty']}" if active else "—")
    k[2].metric("Battery", f"{sim.battery:.0f}%")
    k[3].metric("Safety stops", m["safety_stops"])
    k[4].metric("Items delivered", m["items_delivered"])
    k[5].metric("Nav replans", m["replans"])

    if sim.safety_hold:
        st.error(f"⛔ SAFETY HOLD — {sim.hold_reason}. Robot paused; auto-resume when clear.")
    elif sim.mode == "CHARGE":
        st.warning("🔋 Recovery: autonomous charging detour in progress.")
    else:
        st.success(f"✅ NOMINAL — state {sim.state} · grip {sim.grip} · "
                   f"load {sim.carry['weight'] if sim.carry else 0:.1f} kg · "
                   f"{'SLOW ZONE' if sim.slow else 'full speed'}")

    tabs = st.tabs(["🗺️ Live Site", "📦 Tasks & Inventory", "📡 Sensors & Safety",
                    "🧪 Performance Lab", "📚 Docs"])

    # ---------------- Live site ----------------
    with tabs[0]:
        left, right = st.columns([2.1, 1])
        with left:
            st.image(img, use_container_width=True)
            c1, c2 = st.columns([1, 1])
            if c1.button("🎬 Export demo clip (GIF)", use_container_width=True):
                if len(sim.frames) > 4:
                    buf = io.BytesIO()
                    fr = list(sim.frames)
                    fr[0].save(buf, format="GIF", save_all=True, append_images=fr[1:],
                               duration=350, loop=0)
                    st.session_state.gif = buf.getvalue()
            if st.session_state.gif:
                c2.download_button("⬇️ Download live demo video", st.session_state.gif,
                                   "helios_build_demo.gif", "image/gif", use_container_width=True)
        with right:
            st.markdown("**🤖 Robot HX-07 'BUILDER'**")
            st.progress(sim.battery/100)
            st.caption(f"pos ({sim.x:.1f}, {sim.y:.1f}) · heading {math.degrees(sim.heading):.0f}° · "
                       f"speed {sim._speed():.2f} m/s · mode {sim.mode}")
            st.markdown("**🚨 Safety alerts**")
            al = [l for l in sim.events if l["sev"] == "ALERT"][-5:]
            st.dataframe(pd.DataFrame(al[::-1] or [dict(t=0, sev="—", module="—", msg="none")]),
                         hide_index=True, use_container_width=True, height=170)
            st.markdown("**📜 Event log**")
            st.dataframe(pd.DataFrame(sim.events[-10:][::-1]), hide_index=True,
                         use_container_width=True, height=230)

    # ---------------- Tasks & inventory ----------------
    with tabs[1]:
        st.markdown("**Task queue (priority-scheduled, supervisor-confirmed)**")
        tdf = pd.DataFrame([dict(id=t["id"], material=MATS[t["kind"]]["label"], qty=t["qty"],
                                 route=f"{t['src']}→{t['dst']}", priority=t["priority"],
                                 status=t["status"], delivered=t["delivered"],
                                 supervisor=t["supervisor"]) for t in sim.tasks])
        st.dataframe(tdf, hide_index=True, use_container_width=True)
        if sim.tasks:
            last = sim.tasks[-1]
            with st.expander(f"🧾 Requirement confirmation — {last['id']} ({last['status']})", expanded=True):
                st.dataframe(pd.DataFrame([dict(check=c[0], ok="✅" if c[1] else "❌", detail=c[2])
                                           for c in last["checks"]]),
                             hide_index=True, use_container_width=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Material inventory by location**")
            inv = pd.DataFrame([dict(id=i["id"], type=MATS[i["type"]]["label"], kg=i["weight"],
                                     stable="✅" if i["stable"] else "⚠️", location=i["loc"],
                                     pos=str(i["pos"])) for i in sim.items])
            st.dataframe(inv, hide_index=True, use_container_width=True, height=300)
            st.dataframe(inv.groupby(["location", "type"]).size().rename("count").reset_index(),
                         hide_index=True, use_container_width=True)
        with c2:
            st.markdown("**Movement ledger**")
            st.dataframe(pd.DataFrame(sim.ledger[-14:][::-1] or [dict(t=0, item="—", frm="—", to="—")]),
                         hide_index=True, use_container_width=True, height=200)
            st.markdown("**Completion reports**")
            st.dataframe(pd.DataFrame(sim.reports or [dict(task="—", material="—", qty=0,
                                                           route="—", duration_s=0, verified_pct=0)]),
                         hide_index=True, use_container_width=True)

    # ---------------- Sensors & safety ----------------
    with tabs[2]:
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**📷 Camera detections (simulated)**")
            st.dataframe(pd.DataFrame(sim.detections[:8] or
                         [dict(kind="—", id="—", dist_m=0, conf=0)]),
                         hide_index=True, use_container_width=True, height=220)
        with c2:
            st.markdown("**📏 Depth / IMU / nav sensors**")
            st.metric("Depth nearest obstacle", f"{sim.depth_min} m", f"{sim.depth_bearing:.0f}°")
            st.metric("IMU roll / pitch", f"{sim.imu[0]}° / {sim.imu[1]}°")
            st.metric("Path length", f"{len(sim.path) if sim.path else 0} wp")
            st.metric("Distance travelled", f"{m['distance']:.1f} m")
        with c3:
            st.markdown("**🦾 Joint sensors**")
            st.dataframe(pd.DataFrame(sim.joints), hide_index=True, use_container_width=True)
            st.markdown("**Safety rule status**")
            hd = min(math.hypot(w["x"]-sim.x, w["y"]-sim.y)*CELL for w in sim.workers)
            st.dataframe(pd.DataFrame([
                dict(rule="Human proximity", trigger=f"< {sim.stop_dist} m", now=f"{hd:.2f} m",
                     state="⛔" if sim.hold_reason == "HUMAN PROXIMITY" else "✅"),
                dict(rule="Restricted zones", trigger="crane / excavation", now="outside",
                     state="✅" if sim.cell() not in sim.restricted else "⛔"),
                dict(rule="Unstable objects", trigger="two-hand grip", now=sim.grip, state="✅"),
                dict(rule="Unplanned obstacles", trigger="replan", now=f"{len(sim.dyn)} active", state="✅"),
                dict(rule="Unsafe tilt / terrain", trigger="> 8.5°", now=f"{sim.imu[1]}°",
                     state="⛔" if sim.hold_reason == "UNSAFE TILT / TERRAIN" else "✅"),
            ]), hide_index=True, use_container_width=True)

    # ---------------- Performance lab ----------------
    with tabs[3]:
        st.markdown("**Randomized layout & scenario evaluation** — headless fast-forward runs "
                    "measure navigation success, delivery accuracy, handling reliability, "
                    "obstacle avoidance, completion time and safety performance.")
        c1, c2, c3 = st.columns([1, 1, 1])
        n = c1.slider("Scenarios", 4, 24, 10)
        mt = c2.slider("Max ticks / scenario", 1500, 6000, 3000, 500)
        run = c3.button("🚀 Run evaluation", use_container_width=True)
        if run:
            rows = []
            prog = st.progress(0.0)
            rr = random.Random()
            for i in range(n):
                s = Sim(rr.randint(1, 99999))
                kind = rr.choice(["panel", "panel", "block", "crate", "bundle"])
                src = {"panel": "A", "block": "C", "crate": "DEPOT", "bundle": "C"}[kind]
                spec = dict(kind=kind, qty=rr.randint(3, 6))
                s.add_task(kind, spec["qty"], src, "B", priority=rr.randint(1, 3))
                while s.ticks < mt and not s.all_done():
                    s.tick()
                rows.append(s.scenario_row(spec))
                prog.progress((i+1)/n)
            st.session_state.lab = pd.DataFrame(rows)
        if st.session_state.lab is not None:
            df = st.session_state.lab
            a = st.columns(4)
            a[0].metric("Navigation success", f"{df.nav_pct.mean():.0f}%")
            a[1].metric("Delivery accuracy", f"{df.acc_pct.mean():.0f}%")
            a[2].metric("Handling reliability", f"{df.handle_pct.mean():.0f}%")
            a[3].metric("Safety performance", f"{df.safety_pct.mean():.0f}%")
            fig, axs = plt.subplots(1, 2, figsize=(11, 3.2))
            axs[0].bar(["Navigation", "Accuracy", "Handling", "Safety"],
                       [df.nav_pct.mean(), df.acc_pct.mean(), df.handle_pct.mean(), df.safety_pct.mean()],
                       color=["#06b6d4", "#22c55e", "#f59e0b", "#ef4444"])
            axs[0].set_ylim(0, 105)
            axs[0].set_title("Mean performance (%)")
            done = df[df.status == "COMPLETE"].sim_time_s
            if len(done):
                axs[1].hist(done, bins=8, color="#3b82f6")
            axs[1].set_title("Task completion time (s)")
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            st.dataframe(df, hide_index=True, use_container_width=True)
            st.caption(f"Obstacle replans total: {df.replans.sum()} · safety stops total: {df.safety_stops.sum()}")

    # ---------------- Docs ----------------
    with tabs[4]:
        st.markdown("""
### Architecture — 13 modules, one file
| Module | Implementation |
|---|---|
| Construction simulation environment | `Sim._build`, terrain cost field, zones, agents |
| Robot model | HX-07 state (pose, battery, payload, grip, joints) |
| Material inventory | `Sim.items`, ledger, grouped inventory |
| Material perception | `Sim.perceive` (camera confidences, depth rays, IMU) |
| Navigation module | A* on dynamic occupancy grid + replanning |
| Task planner | priority queue, supervisor confirmation, preemption |
| Material handling planner | payload / stability / grip / speed constraints |
| Manipulation module | PICKING / PLACING timers, grip-slip recovery |
| Obstacle management | workers, forklift, fallen-plank events, replans |
| Construction layout model | seeded randomized generator |
| Safety manager | proximity stop + hysteresis, restricted zones, tilt |
| Dashboard | this Streamlit console (live fragment @ 2.5 fps) |
| Performance evaluator | Performance Lab randomized batch runs |

### ROS 2 integration path
This app is the **simulation-first digital twin / supervisor console**. Its node boundaries
mirror a ROS 2 graph: `perception_node` (sensor_msgs/Image, JointState), `nav_node`
(nav_msgs/Path, geometry_msgs/Pose, Nav2-style replan + recovery behaviors), `task_planner_node`,
`safety_node` (stop / resume latching), `inventory_node`. To deploy on hardware, wrap the same
planners as ROS 2 lifecycle nodes and bridge poses / paths over rosbridge; the FSM and safety
semantics are already Nav2-behavior-tree compatible. No ROS 2 install is needed for this demo.

### How to run
The demo auto-loads Site 07, confirms *“Move 5 lightweight panels A → B”*, and starts moving
immediately. Use the sidebar to pause, change speed, inject hazards, queue tasks, randomize
layouts, run the randomized Performance Lab, and export a live GIF demo clip.
""")

live()