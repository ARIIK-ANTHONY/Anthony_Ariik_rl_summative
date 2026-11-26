"""
Pixel-art pygame renderer for ClassroomTutorEnv.

You watch a tutor cart walk around a Juba classroom. Six learners sit at their
desks; a "?" bubble appears over a learner who is struggling and a red "!" over
one who is about to give up and leave. When the tutor stands next to a learner
and helps, the points fly from that learner to the points counter. The tutor
has a battery and the only charger is the mat in the bottom-left corner, which
only works while the power is on.

Art: Kenney's CC0 "Roguelike Characters" and "Roguelike Indoor" packs
(see environment/assets/CREDITS.txt). Learners and the tutor are assembled from
the pack's body, clothing and hair pieces.
"""
from __future__ import annotations

import math
import os

import numpy as np

ASSETS_DIR = os.path.join(os.path.dirname(__file__), "assets")

WIDTH, HEIGHT = 1000, 640
TILE = 64                  # one 16px sprite tile drawn at 4x
MAP_X, MAP_Y = 20, 104
PANEL_X, PANEL_Y = 690, 104
HUD_Y = 562
WALK_SPEED = 0.2          # cells per frame while the tutor walks

WALL = (232, 214, 172)
WAINSCOT = (150, 108, 76)
FLOOR_A = (196, 150, 102)
FLOOR_B = (186, 140, 94)
FLOOR_LINE = (160, 116, 76)
PANEL = (66, 48, 40)
PANEL_LIGHT = (92, 68, 54)
GOLD = (252, 208, 60)
GREEN = (96, 190, 100)
RED = (224, 76, 66)
BLUE = (96, 170, 240)
CHALK = (238, 238, 228)

# learner look: (skin row, skin col, top (col,row), hair (col,row))
LOOKS = [
    (2, 0, (10, 0), (19, 0)),
    (2, 1, (8, 0), (20, 0)),
    (1, 0, (11, 0), (23, 4)),
    (2, 0, (16, 0), (20, 1)),
    (1, 1, (10, 0), (23, 5)),
    (2, 1, (13, 0), (19, 2)),
]
TUTOR_LOOK = (2, 0, (15, 0), (20, 1))


def _lerp(a, b, t):
    t = float(np.clip(t, 0.0, 1.0))
    return tuple(int(a[i] + (b[i] - a[i]) * t) for i in range(3))


class ClassroomRenderer:
    def __init__(self, env):
        os.environ.setdefault("SDL_VIDEO_CENTERED", "1")
        import pygame

        self._pg = pygame
        pygame.init()
        pygame.font.init()
        self.env = env
        self.screen = None
        self._sprites_ready = False
        mono = "menlo,couriernew,consolas,dejavusansmono"
        self.f_big = pygame.font.SysFont(mono, 38, bold=True)
        self.f_mid = pygame.font.SysFont(mono, 20, bold=True)
        self.f_ui = pygame.font.SysFont(mono, 15, bold=True)
        self.f_small = pygame.font.SysFont(mono, 12, bold=True)
        self.f_chalk = pygame.font.SysFont("chalkboard,markerfelt,comicsansms," + mono, 22, bold=True)
        self.clock = pygame.time.Clock()
        self._t = 0
        self._pos = [float(env.agent[0]), float(env.agent[1])]     # drawn tutor position, eases toward the real one
        self._seen_step = -1
        self._queue = []       # cells the tutor is still walking through
        self._pending = None   # (learner, points) to pop up once the tutor has arrived
        self._popups = []      # floating "+1.8" texts
        self._stars = []       # points flying from a learner to the counter
        self._shown_points = 0.0
        self._shown_battery = float(env.battery)
        self._flash = 0

    # ------------------------------------------------------------------ sprites
    def _load_sprites(self):
        pg = self._pg
        def load(name):
            img = pg.image.load(os.path.join(ASSETS_DIR, name))
            # convert_alpha needs a display; in rgb_array mode there is none, so keep it as loaded
            return img.convert_alpha() if pg.display.get_surface() is not None else img

        chars = load("roguelikeChar_transparent.png")
        indoor = load("roguelikeIndoor_transparent.png")

        def tile(sheet, c, r, scale=4):
            sub = sheet.subsurface((c * 17, r * 17, 16, 16)).copy()
            return pg.transform.scale(sub, (16 * scale, 16 * scale))

        def compose(look, scale=4):
            skin_row, skin_col, top, hair = look
            s = pg.Surface((16, 16), pg.SRCALPHA)
            for part in (chars.subsurface((skin_col * 17, skin_row * 17, 16, 16)),
                         chars.subsurface((top[0] * 17, top[1] * 17, 16, 16)),
                         chars.subsurface((hair[0] * 17, hair[1] * 17, 16, 16))):
                s.blit(part, (0, 0))
            return pg.transform.scale(s, (16 * scale, 16 * scale))

        self.learner_sprites = [compose(look) for look in LOOKS]
        self.learner_small = [compose(look, 2) for look in LOOKS]
        tutor = compose(TUTOR_LOOK)
        # the tablet in her hands, drawn in code on top of the sprite
        pg.draw.rect(tutor, (40, 44, 56), (38, 34, 18, 24), border_radius=3)
        pg.draw.rect(tutor, (130, 205, 255), (41, 37, 12, 17), border_radius=2)
        self.tutor_sprite = tutor
        self.desk = pg.transform.scale(tile(indoor, 5, 3), (TILE, 38))
        self.chair = tile(indoor, 0, 2)
        self.plant = tile(indoor, 16, 0)
        self.plant2 = tile(indoor, 17, 0)
        self.poster = tile(indoor, 18, 0)
        self.painting = tile(indoor, 16, 12)
        self._sprites_ready = True

    # ------------------------------------------------------------------ helpers
    def _text(self, surf, font, s, color, pos, center=False, right=False):
        img = font.render(s, True, color)
        x, y = pos
        if center:
            x -= img.get_width() // 2
        elif right:
            x -= img.get_width()
        surf.blit(img, (x, y))
        return img.get_width()

    def _cell_xy(self, x, y):
        return MAP_X + x * TILE, MAP_Y + y * TILE

    def _bar(self, surf, x, y, w, h, frac, color, back=(30, 22, 20)):
        pg = self._pg
        pg.draw.rect(surf, back, (x, y, w, h), border_radius=3)
        fw = int(w * float(np.clip(frac, 0, 1)))
        if fw > 0:
            pg.draw.rect(surf, color, (x, y, max(3, fw), h), border_radius=3)
        pg.draw.rect(surf, (20, 14, 12), (x, y, w, h), 1, border_radius=3)

    def _star(self, surf, cx, cy, r, color=GOLD):
        pts = []
        for i in range(10):
            ang = -math.pi / 2 + i * math.pi / 5
            rad = r if i % 2 == 0 else r * 0.45
            pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
        self._pg.draw.polygon(surf, color, pts)
        self._pg.draw.polygon(surf, (176, 126, 20), pts, 1)

    def _bolt(self, surf, cx, cy, s, color):
        pts = [(cx + 2 * s, cy - 6 * s), (cx - 3 * s, cy + 1 * s), (cx - 0.5 * s, cy + 1 * s),
               (cx - 2 * s, cy + 6 * s), (cx + 3 * s, cy - 1 * s), (cx + 0.5 * s, cy - 1 * s)]
        self._pg.draw.polygon(surf, color, pts)
        self._pg.draw.polygon(surf, (120, 90, 10), pts, 1)

    # ------------------------------------------------------------------ main
    def render(self, mode: str = "human"):
        pg = self._pg
        env = self.env
        if self.screen is None:
            self.screen = pg.Surface((WIDTH, HEIGHT)) if mode == "rgb_array" else pg.display.set_mode((WIDTH, HEIGHT))
            if mode != "rgb_array":
                pg.display.set_caption("ClassroomTutorEnv - Juba classroom")
        if not self._sprites_ready:
            self._load_sprites()
        if mode == "human":
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    self.close()
                    raise SystemExit

        self._t += 1
        # a new env step happened -> start walking its route, and remember any points to pop on arrival
        if env.step_count != self._seen_step:
            if env.step_count < self._seen_step:       # new episode
                self._popups.clear()
                self._stars.clear()
                self._shown_points = 0.0
                self._pos = [float(env.agent[0]), float(env.agent[1])]
                self._queue = []
                self._pending = None
            else:
                self._queue = list(env.last_path)
                if env.last_helped >= 0 and env.last_points > 0:
                    self._pending = (env.last_helped, env.last_points)
            self._seen_step = env.step_count
            if env.last_alert:
                self._flash = 30

        # walk along the route, one cell at a time
        if self._queue:
            tx, ty = self._queue[0]
            dx, dy = tx - self._pos[0], ty - self._pos[1]
            dist = math.hypot(dx, dy)
            if dist <= WALK_SPEED:
                self._pos = [float(tx), float(ty)]
                self._queue.pop(0)
            else:
                self._pos[0] += dx / dist * WALK_SPEED
                self._pos[1] += dy / dist * WALK_SPEED
        else:
            self._pos[0] += (env.agent[0] - self._pos[0]) * 0.5
            self._pos[1] += (env.agent[1] - self._pos[1]) * 0.5
        # arrived: the help happens, so the points pop up and fly to the counter
        if not self._queue and self._pending is not None:
            learner, pts = self._pending
            self._pending = None
            lx, ly = self._cell_xy(*env.LEARNER_CELLS[learner])
            self._popups.append({"text": f"+{pts:.1f}", "x": lx + TILE // 2, "y": ly - 6, "life": 26})
            for k in range(3):
                self._stars.append({"x0": lx + TILE // 2, "y0": ly + 10, "t": -k * 3, "dur": 16})
        self._shown_battery += (float(env.battery) - self._shown_battery) * 0.3
        self._shown_points += (env.points - self._shown_points) * 0.2

        surf = self.screen
        surf.fill((40, 30, 28))
        self._draw_wall(surf, env)
        self._draw_floor(surf, env)
        self._draw_charger(surf, env)
        self._draw_learners(surf, env)
        self._draw_tutor(surf, env)
        self._draw_effects(surf, env)
        self._draw_panel(surf, env)
        self._draw_hud(surf, env)

        if mode == "human":
            pg.display.flip()
            self.clock.tick(30)
            return None
        return np.transpose(pg.surfarray.array3d(surf), (1, 0, 2))

    # ------------------------------------------------------------------ scenery
    def _draw_wall(self, surf, env):
        pg = self._pg
        pg.draw.rect(surf, WALL, (0, 0, WIDTH, MAP_Y))
        pg.draw.rect(surf, WAINSCOT, (0, MAP_Y - 22, WIDTH, 22))
        pg.draw.line(surf, (110, 78, 54), (0, MAP_Y - 22), (WIDTH, MAP_Y - 22), 3)
        # blackboard with the term's task written on it
        bx, by, bw, bh = MAP_X + 150, 12, 440, 72
        pg.draw.rect(surf, (96, 64, 40), (bx - 8, by - 8, bw + 16, bh + 16), border_radius=4)
        pg.draw.rect(surf, (36, 70, 56), (bx, by, bw, bh))
        self._text(surf, self.f_chalk, "Maths - Term 1", CHALK, (bx + bw // 2, by + 8), center=True)
        self._text(surf, self.f_small, "walk to a learner and HELP to earn points", (250, 224, 130), (bx + bw // 2, by + 42), center=True)
        # decorations from the indoor pack
        surf.blit(self.plant, (24, 22))
        surf.blit(self.painting, (104, 24))
        surf.blit(self.poster, (640, 14))
        surf.blit(self.plant2, (WIDTH - 110, 22))
        # window
        wx = 730
        pg.draw.rect(surf, (96, 64, 40), (wx - 4, 14, 76, 72), border_radius=3)
        frac = env.tick / env.MAX_TICKS
        sky = _lerp((140, 200, 245), (250, 190, 130), max(0.0, (frac - 0.6) / 0.4))
        pg.draw.rect(surf, sky, (wx, 18, 68, 64))
        sx = wx + 12 + 44 * frac
        sy = 30 + 22 * (2 * frac - 1) ** 2
        pg.draw.circle(surf, (255, 228, 110), (int(sx), int(sy)), 8)
        pg.draw.ellipse(surf, (100, 168, 90), (wx - 10, 58, 90, 40))
        pg.draw.line(surf, (96, 64, 40), (wx + 34, 18), (wx + 34, 82), 3)

    def _draw_floor(self, surf, env):
        pg = self._pg
        for y in range(env.H):
            for x in range(env.W):
                px, py = self._cell_xy(x, y)
                pg.draw.rect(surf, FLOOR_A if (x + y) % 2 == 0 else FLOOR_B, (px, py, TILE, TILE))
                pg.draw.line(surf, FLOOR_LINE, (px, py + TILE - 1), (px + TILE, py + TILE - 1), 1)
                pg.draw.line(surf, FLOOR_LINE, (px + TILE - 1, py), (px + TILE - 1, py + TILE), 1)
        pg.draw.rect(surf, (110, 78, 54), (MAP_X - 4, MAP_Y - 4, env.W * TILE + 8, env.H * TILE + 8), 4)

    def _draw_charger(self, surf, env):
        pg = self._pg
        px, py = self._cell_xy(*env.CHARGER)
        on = env.power_ok
        col = GREEN if on else RED
        pg.draw.rect(surf, (74, 80, 92), (px + 4, py + 4, TILE - 8, TILE - 8), border_radius=6)
        pg.draw.rect(surf, (40, 44, 54), (px + 4, py + 4, TILE - 8, TILE - 8), 3, border_radius=6)
        pulse = 0.5 + 0.5 * math.sin(self._t / 4.0) if on else 0.0
        self._bolt(surf, px + TILE // 2, py + TILE // 2 - 3, 3.2,
                   _lerp((150, 150, 90), GOLD, 0.6 + 0.4 * pulse) if on else (120, 120, 120))
        pg.draw.circle(surf, col, (px + TILE - 14, py + 14), 6)
        pg.draw.circle(surf, (20, 20, 20), (px + TILE - 14, py + 14), 6, 1)
        self._text(surf, self.f_small, "CHARGER" if on else "NO POWER", col if on else (255, 160, 150),
                   (px + TILE // 2, py + TILE - 18), center=True)

    # ------------------------------------------------------------------ people
    def _draw_learners(self, surf, env):
        for i, (cx, cy) in enumerate(env.LEARNER_CELLS):
            px, py = self._cell_xy(cx, cy)
            surf.blit(self.chair, (px, py - 4))
            if env.present[i]:
                bob = 0 if env.gap[i] < 0.5 else int(2 * math.sin((self._t + i * 5) / 3.0))
                surf.blit(self.learner_sprites[i], (px, py - 24 + bob))
            surf.blit(self.desk, (px, py + 26))
            if not env.present[i]:
                self._text(surf, self.f_small, "left", (255, 190, 180), (px + TILE // 2, py + 4), center=True)
                continue
            gap, pat = float(env.gap[i]), float(env.patience[i])
            if i == env.last_helped and env.last_points > 0:
                self._bubble(surf, px + TILE - 10, py - 34, "*", GOLD)
            elif pat < 0.4:
                self._bubble(surf, px + TILE - 10, py - 34, "!", RED)
            elif gap > env.STRUGGLE_LEVEL:
                self._bubble(surf, px + TILE - 10, py - 34, "?", (240, 150, 40))
            # gap meter (how much they are struggling) sits on the desk edge
            self._bar(surf, px + 8, py + TILE - 8, TILE - 16, 6, gap, _lerp(GREEN, RED, gap))

    def _bubble(self, surf, x, y, ch, color):
        pg = self._pg
        pg.draw.ellipse(surf, (255, 255, 255), (x - 12, y - 12, 24, 22))
        pg.draw.ellipse(surf, color, (x - 12, y - 12, 24, 22), 2)
        pg.draw.polygon(surf, (255, 255, 255), [(x - 4, y + 7), (x + 2, y + 7), (x - 6, y + 14)])
        if ch == "*":
            self._star(surf, x, y - 1, 7)
        else:
            self._text(surf, self.f_mid, ch, color, (x, y - 11), center=True)

    def _draw_tutor(self, surf, env):
        pg = self._pg
        px = MAP_X + self._pos[0] * TILE
        py = MAP_Y + self._pos[1] * TILE
        moving = bool(self._queue)
        bob = int(3 * abs(math.sin(self._t / 2.2))) if moving else 0
        shadow = pg.Surface((TILE - 20, 12), pg.SRCALPHA)
        pg.draw.ellipse(shadow, (0, 0, 0, 70), (0, 0, TILE - 20, 12))
        surf.blit(shadow, (px + 10, py + TILE - 14))
        surf.blit(self.tutor_sprite, (px, py - 6 - bob))
        low = self._shown_battery < 0.25
        self._bar(surf, px + 8, py - 18 - bob, TILE - 16, 8, self._shown_battery, RED if low else GREEN)
        if env.last_action_desc.startswith("CHARGING"):
            self._bolt(surf, px + TILE - 8, py - 6, 2.2, GOLD)

    def _draw_effects(self, surf, env):
        # points flying from the learner to the counter in the side panel
        target = (PANEL_X + 40, PANEL_Y + 64)
        for s in list(self._stars):
            s["t"] += 1
            if s["t"] < 0:
                continue
            f = min(1.0, s["t"] / s["dur"])
            e = f * f * (3 - 2 * f)
            x = s["x0"] + (target[0] - s["x0"]) * e
            y = s["y0"] + (target[1] - s["y0"]) * e - 40 * math.sin(math.pi * e)
            self._star(surf, x, y, 8)
            if f >= 1.0:
                self._stars.remove(s)
        for p in list(self._popups):
            p["life"] -= 1
            p["y"] -= 1.6
            if p["life"] <= 0:
                self._popups.remove(p)
                continue
            img = self.f_mid.render(p["text"], True, GOLD)
            outline = self.f_mid.render(p["text"], True, (90, 60, 10))
            for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                surf.blit(outline, (p["x"] - img.get_width() // 2 + dx, p["y"] + dy))
            surf.blit(img, (p["x"] - img.get_width() // 2, p["y"]))

    # ------------------------------------------------------------------ panel + HUD
    def _draw_panel(self, surf, env):
        pg = self._pg
        x0, y0, w, h = PANEL_X, PANEL_Y, 290, 448
        pg.draw.rect(surf, PANEL, (x0, y0, w, h), border_radius=10)
        pg.draw.rect(surf, PANEL_LIGHT, (x0, y0, w, h), 3, border_radius=10)
        x = x0 + 16

        # points counter - the thing the agent is trying to collect
        self._star(surf, x + 22, y0 + 50, 20)
        self._text(surf, self.f_small, "LEARNING POINTS", (200, 180, 150), (x + 52, y0 + 14))
        self._text(surf, self.f_big, f"{self._shown_points:.1f}", GOLD, (x + 52, y0 + 30))

        # battery
        y = y0 + 96
        self._text(surf, self.f_small, "TABLET BATTERY", (200, 180, 150), (x, y))
        low = self._shown_battery < 0.25
        self._bar(surf, x, y + 18, w - 32, 18, self._shown_battery, RED if low else GREEN)
        self._text(surf, self.f_ui, f"{int(round(self._shown_battery * 100))}%", (255, 255, 255),
                   (x + (w - 32) // 2, y + 19), center=True)

        # power
        y += 52
        on = env.power_ok
        pg.draw.circle(surf, GREEN if on else RED, (x + 9, y + 10), 9)
        self._text(surf, self.f_ui, "POWER ON - charger works" if on else "POWER CUT - charger dead",
                   GREEN if on else (255, 150, 140), (x + 26, y + 3))

        # term progress
        y += 36
        self._text(surf, self.f_small, f"TERM  tick {env.tick} / {env.MAX_TICKS}", (200, 180, 150), (x, y))
        self._bar(surf, x, y + 18, w - 32, 10, env.tick / env.MAX_TICKS, BLUE)

        # learners in class
        y += 50
        n_left = int(env.present.sum())
        self._text(surf, self.f_small, f"LEARNERS IN CLASS  {n_left} / {env.N_LEARNERS}", (200, 180, 150), (x, y))
        for i in range(env.N_LEARNERS):
            lx = x + i * 44
            ly = y + 20
            pg.draw.rect(surf, (50, 36, 30), (lx, ly, 40, 52), border_radius=5)
            if env.present[i]:
                surf.blit(self.learner_small[i], (lx + 4, ly + 2))
                self._bar(surf, lx + 4, ly + 38, 32, 5, float(env.gap[i]), _lerp(GREEN, RED, float(env.gap[i])))
                self._bar(surf, lx + 4, ly + 45, 32, 4, float(env.patience[i]), BLUE)
            else:
                self._text(surf, self.f_mid, "X", RED, (lx + 20, ly + 14), center=True)
                self._text(surf, self.f_small, "left", (200, 150, 140), (lx + 20, ly + 36), center=True)
        self._text(surf, self.f_small, "top: struggling  low: patience", (170, 150, 125), (x, y + 78))

        # how to read it
        y += 108
        for line in ("The tutor walks to a learner", "and helps: the more they were", "struggling, the more points.",
                     "It must charge before it dies."):
            self._text(surf, self.f_small, line, (225, 210, 185), (x, y))
            y += 17

    def _draw_hud(self, surf, env):
        pg = self._pg
        pg.draw.rect(surf, (46, 34, 30), (0, HUD_Y, WIDTH, HEIGHT - HUD_Y))
        pg.draw.line(surf, (120, 86, 62), (0, HUD_Y), (WIDTH, HUD_Y), 2)
        self._text(surf, self.f_small, "LAST ACTION", (190, 170, 145), (24, HUD_Y + 8))
        desc = env.last_action_desc or "-"
        color = GOLD if desc.startswith("HELP") else (255, 160, 150) if "(" in desc and "blocked" not in desc else (240, 235, 225)
        self._text(surf, self.f_mid, desc, color, (24, HUD_Y + 28))
        if env.last_ticks:
            self._text(surf, self.f_small, f"took {env.last_ticks} ticks of school time", (170, 150, 125), (24, HUD_Y + 54))

        self._text(surf, self.f_small, "REWARD THIS STEP", (190, 170, 145), (400, HUD_Y + 8))
        rc = GREEN if env.last_reward >= 0 else RED
        self._text(surf, self.f_mid, f"{env.last_reward:+.2f}", rc, (400, HUD_Y + 28))
        terms = env.last_reward_terms
        if terms:
            bits = []
            if terms.get("points"):
                bits.append(f"points {terms['points']:+.2f}")
            bits.append(f"time {terms['time_cost']:+.2f}")
            if abs(terms.get("guidance", 0.0)) > 0.005:
                bits.append(f"battery {terms['guidance']:+.2f}")
            if terms.get("dropout_penalty"):
                bits.append(f"dropout {terms['dropout_penalty']:+.1f}")
            if terms.get("retention_bonus"):
                bits.append(f"kept in class {terms['retention_bonus']:+.1f}")
            if terms.get("stranded_penalty"):
                bits.append(f"stranded {terms['stranded_penalty']:+.1f}")
            self._text(surf, self.f_small, "  ".join(bits), (210, 195, 170), (490, HUD_Y + 34))
        self._text(surf, self.f_small, "TERM REWARD", (190, 170, 145), (800, HUD_Y + 8))
        self._text(surf, self.f_mid, f"{env.episode_reward:+.1f}", (245, 240, 230), (800, HUD_Y + 28))
        if env.model_name:
            self._text(surf, self.f_ui, f"agent: {env.model_name}", (140, 195, 250), (WIDTH - 20, HUD_Y + 54), right=True)
        # flashing alert banner across the map
        if self._flash > 0 and env.last_alert:
            self._flash -= 1
            if (self._flash // 5) % 2 == 0:
                banner = pg.Rect(MAP_X + 40, MAP_Y + 190, env.W * TILE - 80, 44)
                pg.draw.rect(surf, RED, banner, border_radius=8)
                pg.draw.rect(surf, (255, 255, 255), banner, 3, border_radius=8)
                self._text(surf, self.f_mid, env.last_alert, (255, 255, 255), (banner.centerx, banner.y + 11), center=True)

    def busy(self) -> bool:
        """True while the tutor is still walking its route (play.py keeps rendering until it is done)."""
        return bool(self._queue) or self._pending is not None

    def close(self):
        if self.screen is not None:
            self._pg.display.quit()
            self._pg.quit()
            self.screen = None
            self._sprites_ready = False
