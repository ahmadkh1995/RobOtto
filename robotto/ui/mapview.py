"""The Map tab: the map the robot builds for itself (SLAM) - floor plan, the objects its network recognised,
where it believes it is, and how far off that is."""
import math
import time
import tkinter as tk
from tkinter import font as tkfont

import numpy as np

from .raster import Picture
from .theme import BG, PANEL, LINE, TEXT, SOFT, DIM, ACCENT, GOOD, AMBER, BAD, FONTS, Panel, button, rgb, px

UNKNOWN, FREE, FRONTIER = (12, 15, 20), (29, 35, 45), (60, 72, 92)
SOLID, RIM = (62, 74, 95), (122, 138, 165)
FIXED, LOOSE = (122, 162, 247), (229, 178, 103)        # furniture and fixtures; small things
PILL = (15, 18, 24)
LIVE, LOOP, TRUE, ODOMETRY = (105, 230, 220), (62, 207, 142), (240, 243, 250), (241, 106, 106)
STATUS = dict(starting=('STARTING', AMBER), tracking=('TRACKING', GOOD), checking=('CHECKING', AMBER), lost=('LOST', BAD))
HFOV = math.radians(68)                               # what the head camera sees from side to side


def hexa(colour):
    return '#%02x%02x%02x' % tuple(colour)


def nice(name):
    return 'TV' + name[2:] if name.startswith('tv') else name.capitalize()


def spread(mask):
    """each cell together with its four neighbours"""
    out = mask.copy()
    out[1:] |= mask[:-1]; out[:-1] |= mask[1:]; out[:, 1:] |= mask[:, :-1]; out[:, :-1] |= mask[:, 1:]
    return out


def smooth(layer, col, row):
    """reads a layer of cells between their middles, so that outlines come out round instead of stepped"""
    h, w = layer.shape
    c0 = np.clip(np.floor(col).astype(int), 0, w - 2); r0 = np.clip(np.floor(row).astype(int), 0, h - 2)
    fc = np.clip(col - c0, 0, 1).astype(np.float32); fr = np.clip(row - r0, 0, 1).astype(np.float32)[:, None]
    top = layer[r0][:, c0] * (1 - fc) + layer[r0][:, c0 + 1] * fc
    low = layer[r0 + 1][:, c0] * (1 - fc) + layer[r0 + 1][:, c0 + 1] * fc
    return top * (1 - fr) + low * fr


def pieces(path):
    """a path cut where it jumps: after the robot was carried off there is no way walked to draw"""
    path = np.array(path, float).reshape(-1, 2)
    cuts = np.nonzero(np.linalg.norm(np.diff(path, axis=0), axis=1) > 0.5)[0] + 1
    return [p for p in np.split(path, cuts) if len(p) > 1]


class MapView(tk.Frame):
    def __init__(self, parent, on_reset, on_move):
        super().__init__(parent, bg=BG)
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, minsize=px(282))
        self.grid_rowconfigure(0, weight=1)
        left = Panel(self, 'SLAM map', 'built from LiDAR, gyroscope, legs and camera  ·  grid 1 m')
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 4))
        self.canvas = tk.Canvas(left.body, bg=hexa(UNKNOWN), highlightthickness=0, width=10, height=10)
        self.canvas.pack(fill='both', expand=True)
        self.canvas.bind('<Motion>', lambda e: self.point(self.nearest(e.x, e.y)))
        self.canvas.bind('<Leave>', lambda e: self.point(None))
        self.canvas.bind('<Configure>', lambda e: self.data and self.draw())

        right = Panel(self, 'Detected objects')
        right.grid(row=0, column=1, sticky='nsew', padx=(4, 0))
        right.pack_propagate(False)
        self.stats = {}
        for rows, pady in (((('objects', 'OBJECTS'), ('area', 'EXPLORED'), ('travel', 'TRAVELLED')), (10, 6)),
                           ((('position', 'OFF BY'), ('heading', 'HEADING OFF'), ('odometry', 'NO SLAM')), (6, 6)),
                           ((('keyframes', 'KEYFRAMES'), ('loops', 'LOOPS'), ('share', 'SCAN FIT')), (6, 8))):
            stats = tk.Frame(right.body, bg=PANEL)
            stats.pack(fill='x', padx=12, pady=pady)
            for n, (key, title) in enumerate(rows):
                stats.grid_columnconfigure(n, weight=1, uniform='s')
                self.stats[key] = tk.Label(stats, text='–', bg=PANEL, fg=TEXT, font=FONTS['big'])
                self.stats[key].grid(row=0, column=n, sticky='w')
                tk.Label(stats, text=title, bg=PANEL, fg=DIM, font=FONTS['tiny']).grid(row=1, column=n, sticky='w')
            tk.Frame(right.body, bg=LINE, height=1).pack(fill='x')
        button(right.body, 'Reset map', on_reset).pack(side='bottom', fill='x', padx=12, pady=(4, 10))
        button(right.body, 'Move the robot (test)', on_move).pack(side='bottom', fill='x', padx=12, pady=4)
        self.truth_button = button(right.body, 'Compare with the truth', self.toggle_truth)
        self.truth_button.pack(side='bottom', fill='x', padx=12, pady=(8, 4))
        self.show_truth = False
        self.list = tk.Text(right.body, bg=PANEL, fg=SOFT, relief='flat', highlightthickness=0, font=FONTS['small'], state='disabled',
                            width=10, height=4, padx=12, pady=4, cursor='arrow', wrap='none', tabs=(px(172), 'right', px(236), 'right'))
        self.list.pack(fill='both', expand=True)
        self.list.tag_configure('head', font=FONTS['caps'], foreground=DIM, spacing1=8, spacing3=4)
        self.list.tag_configure('name', foreground=TEXT, spacing1=3, spacing3=3)
        self.list.tag_configure('fixed', foreground=hexa(FIXED))
        self.list.tag_configure('loose', foreground=hexa(LOOSE))
        self.list.tag_configure('dim', foreground=DIM)
        self.list.tag_configure('lit', background='#232c3d')
        self.list.bind('<Motion>', lambda e: self.point(self.row_at(e.x, e.y)))
        self.list.bind('<Leave>', lambda e: self.point(None))
        self.data, self.image, self.listed, self.pointed = None, None, None, None
        self.floor_key, self.floor_pixels = None, None
        self.spots, self.rows, self.drawn, self.due = [], {}, 0.0, None
        self.fonts = {k: tkfont.Font(font=FONTS[k]) for k in ('caps', 'small', 'tiny')}

    def toggle_truth(self):
        """draws over the map where the robot really went, and where odometry alone would have put it"""
        self.show_truth = not self.show_truth
        self.truth_button.configure(text='Hide the truth' if self.show_truth else 'Compare with the truth')
        if self.data:
            self.draw()

    # ---------------------------------------------------------------- what the mouse points at
    def nearest(self, x, y):
        best = min(self.spots, key=lambda s: math.hypot(s[0] - x, s[1] - y), default=None)
        return best[2] if best and math.hypot(best[0] - x, best[1] - y) < 12 else None

    def row_at(self, x, y):
        line = int(self.list.index(f'@{x},{y}').split('.')[0])
        return self.rows.get(line)

    def point(self, key):
        if key != self.pointed:
            self.pointed = key
            self.light_row()
            if self.data:
                self.draw()

    def light_row(self):
        self.list.tag_remove('lit', '1.0', 'end')
        for line, key in self.rows.items():
            if key == self.pointed:
                self.list.tag_add('lit', f'{line}.0', f'{line + 1}.0')

    # ---------------------------------------------------------------- drawing
    def show(self, data):
        self.data = data
        wait = 0.45 - (time.time() - self.drawn)              # about twice a second is plenty, and leaves the PC free
        if wait <= 0:
            self.draw()
        elif self.due is None:
            self.due = self.after(int(wait * 1000) + 1, self.draw)

    def draw(self):
        if self.due is not None:
            self.after_cancel(self.due)
            self.due = None
        data, c = self.data, self.canvas
        self.draw_list(data)
        cw, ch = c.winfo_width(), c.winfo_height()
        if cw < 50 or ch < 50:
            return
        self.drawn = time.time()
        grid, cell, objects = data['grid'], data['cell'], data['objects']
        # the view holds everything known, so its scale changes as the map grows
        xs = [data['x0'], data['x0'] + grid.shape[1] * cell] + [o['x'] + s * o['w'] / 2 for o in objects for s in (-1, 1)]
        ys = [data['y0'], data['y0'] + grid.shape[0] * cell] + [o['y'] + s * o['h'] / 2 for o in objects for s in (-1, 1)]
        mx, my = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
        k = min(cw / max(max(xs) - min(xs) + 0.8, 4), ch / max(max(ys) - min(ys) + 0.9, 4))       # pixels per metre
        X = lambda x: cw / 2 + (x - mx) * k
        Y = lambda y: ch / 2 - (y - my) * k

        key = (grid.shape, grid.tobytes(), data['x0'], data['y0'], cw, ch, k, mx, my)
        if key != self.floor_key:                           # the floor plan changes less often than the robot moves
            self.floor_key, self.floor_pixels = key, self.floor(grid, cell, data['x0'], data['y0'], cw, ch, k, mx, my).pixels()
        pic = Picture(self.floor_pixels)
        live = data['live']
        if len(live):                                        # what the LiDAR sees at this moment
            lx_, ly_ = X(live[:, 0]).astype(int), Y(live[:, 1]).astype(int)
            ok = (lx_ >= 0) & (lx_ < cw - 1) & (ly_ >= 0) & (ly_ < ch - 1)
            for dx in (0, 1):
                for dy in (0, 1):
                    pic.p[ly_[ok] + dy, lx_[ok] + dx] = pic.p[ly_[ok] + dy, lx_[ok] + dx] * 0.25 + np.array(LIVE, np.float32) * 0.75
        for gx in range(math.floor(mx - cw / 2 / k), math.ceil(mx + cw / 2 / k)):
            pic.line([(round(X(gx)) + 0.5, 0), (round(X(gx)) + 0.5, ch)], (255, 255, 255), 1, 0.045)
        for gy in range(math.floor(my - ch / 2 / k), math.ceil(my + ch / 2 / k)):
            pic.line([(0, round(Y(gy)) + 0.5), (cw, round(Y(gy)) + 0.5)], (255, 255, 255), 1, 0.045)

        x, y, heading = data['robot']
        at = lambda a, r: (X(x) + math.cos(a) * r, Y(y) - math.sin(a) * r)
        steps = [heading - HFOV / 2 + HFOV * i / 10 for i in range(11)]
        for reach, strength in ((1.8, 0.05), (1.2, 0.05), (0.6, 0.06)):            # the camera's view, fading out
            pic.polygon([(X(x), Y(y))] + [at(a, reach * k) for a in steps], rgb(ACCENT), strength)

        for n, steps_taken in enumerate(pieces(data['trail'])):       # evened out: the body sways as it walks
            if len(steps_taken) > 8:
                padded = np.pad(steps_taken, ((3, 3), (0, 0)), mode='edge')
                steps_taken = np.stack([np.convolve(padded[:, a], np.ones(7) / 7, 'valid') for a in (0, 1)], 1)
            path = [(X(px), Y(py)) for px, py in steps_taken]
            pic.line(path, rgb(ACCENT), 1.8, 0.7)
            if n == 0:
                pic.circle(*path[0], 4, fill=UNKNOWN, edge=rgb(ACCENT))

        for kx, ky in data['keyframes']:                      # places SLAM remembers, and loops it has closed
            pic.circle(X(kx), Y(ky), 2, fill=rgb(ACCENT), alpha=0.55)
        for (ax, ay), (bx, by) in data['loops']:
            pic.line([(X(ax), Y(ay)), (X(bx), Y(by))], LOOP, 1.4, 0.8)
        if self.show_truth:
            for path, colour in ((data['reckoning'], ODOMETRY), (data.get('true_trail') or [], TRUE)):
                for part in pieces(path):
                    pic.line([(X(px_), Y(py_)) for px_, py_ in part], colour, 1.2, 0.75)
            if data.get('errors'):
                tx, ty, ta = data['errors']['true']
                pic.circle(X(tx), Y(ty), 15, edge=TRUE, width=1.5)
                pic.line([(X(tx) + math.cos(ta) * 15, Y(ty) - math.sin(ta) * 15), (X(tx) + math.cos(ta) * 23, Y(ty) - math.sin(ta) * 23)], TRUE, 1.5)

        fixed = [o for o in objects if not o['movable']]
        loose = [o for o in objects if o['movable']]
        for o in sorted(fixed, key=lambda o: -o['w'] * o['h']):
            pic.box(X(o['x'] - o['w'] / 2), Y(o['y'] + o['h'] / 2), X(o['x'] + o['w'] / 2), Y(o['y'] - o['h'] / 2), 6,
                    fill=FIXED, alpha=0.13, edge=FIXED, width=1.4, edge_alpha=0.85)
        self.spots, on = [], {}
        for o in loose:
            under = [f for f in fixed if abs(o['x'] - f['x']) < f['w'] / 2 + 0.08 and abs(o['y'] - f['y']) < f['h'] / 2 + 0.08]
            if under:
                on[id(under[0])] = on.get(id(under[0]), 0) + 1
            pic.circle(X(o['x']), Y(o['y']), 4, fill=LOOSE, edge=UNKNOWN, width=1.5)
            self.spots.append((X(o['x']), Y(o['y']), o['key']))
            o['alone'] = not under

        texts, taken = [], [(X(x) - 16, Y(y) - 16, X(x) + 16, Y(y) + 16)]

        def pill(parts, places, dot=None, edge=LINE, force=False):
            """a name tag, put at the first of the places where it covers nothing"""
            w = sum(self.fonts[f].measure(t) for t, f, _ in parts) + 16 + (10 if dot else 0)
            h = max(self.fonts[f].metrics('linespace') for _, f, _ in parts) + 4
            for px, py in places(w, h):
                px = min(max(px, 4), cw - w - 4); py = min(max(py, 4), ch - h - 4)
                box = (px, py, px + w, py + h)
                if force or not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in taken):
                    break
            else:
                return
            taken.append(box)
            pic.box(*box, 5, fill=PILL, alpha=0.93, edge=rgb(edge), width=1)
            tx = box[0] + 8
            if dot:
                pic.circle(tx + 2, box[1] + h / 2, 3, fill=dot)
                tx += 10
            for t, f, colour in parts:
                texts.append((tx, box[1] + h / 2, t, f, colour))
                tx += self.fonts[f].measure(t)

        for o in sorted(fixed, key=lambda o: -o['w'] * o['h']):
            top, low, middle = Y(o['y'] + o['h'] / 2), Y(o['y'] - o['h'] / 2), X(o['x'])
            parts = [(nice(o['name']).upper(), 'caps', TEXT)]
            if on.get(id(o)):
                parts.append((f"  {on[id(o)]} item{'s' if on[id(o)] > 1 else ''}", 'tiny', hexa(LOOSE)))
            pill(parts, lambda w, h, t=top, b=low, m=middle: [(m - w / 2, t - h / 2), (m - w / 2, b - h / 2), (m - w / 2, t - h - 4), (m - w / 2, b + 4)],
                 edge='#2c3850')
            self.spots.append((middle, (top + low) / 2, o['key']))
        for o in loose:
            if o['alone']:
                px, py = X(o['x']), Y(o['y'])
                pill([(nice(o['name']), 'tiny', SOFT)],
                     lambda w, h: [(px + 8, py - h / 2), (px - w - 8, py - h / 2), (px - w / 2, py - h - 7), (px - w / 2, py + 7)])

        pic.circle(X(x), Y(y), 12, fill=(16, 24, 44), edge=rgb(ACCENT), width=2)
        pic.polygon([at(heading, 8.5), at(heading + 2.45, 7), at(heading - 2.45, 7)], (235, 240, 250))

        length = 1 if k < 260 else 0.5                                            # scale bar
        pic.line([(16, ch - 18), (16 + length * k, ch - 18)], (200, 210, 225), 1.5)
        for end in (16, 16 + length * k):
            pic.line([(end, ch - 23), (end, ch - 13)], (200, 210, 225), 1.5)
        texts.append((22 + length * k, ch - 18, f'{length} m', 'tiny', SOFT))
        lx = cw - 14
        for title, colour in (('Unexplored', UNKNOWN), ('Free floor', FREE), ('Obstacle', SOLID), ('Live scan', LIVE), ('Item', LOOSE), ('Furniture', FIXED)):
            lx -= self.fonts['tiny'].measure(title)
            texts.append((lx, ch - 18, title, 'tiny', SOFT))
            pic.box(lx - 15, ch - 23, lx - 5, ch - 13, 2.5, fill=colour, edge=(90, 100, 118), width=1)
            lx -= 30

        word, ink = STATUS[data['status']]
        if data.get('problem'):
            word, ink = 'SLAM HAS STOPPED', BAD
        wide = self.fonts['caps'].measure(word) + 34
        pic.box(12, 12, 12 + wide, 36, 6, fill=PILL, alpha=0.95, edge=rgb(ink), width=1.2)
        pic.circle(24, 24, 3.5, fill=rgb(ink))
        texts.append((34, 24, word, 'caps', ink))
        if self.show_truth:
            ly_ = 50
            for title, colour in (('true path', TRUE), ('odometry without SLAM', ODOMETRY)):
                pic.line([(14, ly_), (34, ly_)], colour, 2)
                texts.append((40, ly_, title, 'tiny', SOFT))
                ly_ += 18

        tip = None
        for o in objects:
            if o['key'] == self.pointed:
                px, py = X(o['x']), Y(o['y'])
                pic.circle(px, py, 9, edge=(255, 255, 255), width=1.5)
                tip = (px, py, o)
        self.image = tk.PhotoImage(data=b'P6 %d %d 255 ' % (cw, ch) + pic.pixels().tobytes(), format='PPM')
        c.delete('all')
        c.create_image(0, 0, image=self.image, anchor='nw')
        for tx, ty, text, font, colour in texts:
            c.create_text(tx, ty, text=text, font=FONTS[font], fill=colour, anchor='w')
        if tip:                                                  # drawn last, so that it covers the other names
            self.tooltip(*tip, cw)

    def tooltip(self, px, py, o, cw):
        c = self.canvas
        name = c.create_text(0, 0, text=nice(o['name']), font=FONTS['strong'], fill=TEXT, anchor='nw')
        more = c.create_text(0, 0, text=f"x {o['x']:+.2f}   y {o['y']:+.2f}   ·   {o['distance']:.1f} m away", font=FONTS['tiny'], fill=SOFT, anchor='nw')
        h1 = c.bbox(name)[3] - c.bbox(name)[1]
        w = max(c.bbox(t)[2] - c.bbox(t)[0] for t in (name, more)) + 20
        h = h1 + c.bbox(more)[3] - c.bbox(more)[1] + 12
        x = min(max(px - w / 2, 4), cw - w - 4)
        y = py - h - 16 if py - h - 16 > 4 else py + 16
        back = c.create_rectangle(x, y, x + w, y + h, fill=PANEL, outline='#4a5a7c')
        c.coords(name, x + 10, y + 5)
        c.coords(more, x + 10, y + 6 + h1)
        c.tag_raise(name, back)
        c.tag_raise(more, back)

    def floor(self, grid, cell, x0, y0, cw, ch, k, mx, my):
        """unexplored, free floor and obstacles, with rounded outlines"""
        g = np.pad(grid, 2)
        seen = spread(g > 0)
        seen = ~spread(~seen)                                   # closes pin holes between the LiDAR rays
        col = ((np.arange(cw) + 0.5 - cw / 2) / k + mx - x0) / cell + 1.5
        row = ((ch / 2 - np.arange(ch) - 0.5) / k + my - y0) / cell + 1.5
        sharp = max(k * cell, 1.0)                              # pixels per cell: keeps edges one pixel soft
        free = smooth(seen.astype(np.float32), col, row)
        solid = smooth((g == 2).astype(np.float32), col, row)
        a_free = np.clip((free - 0.5) * sharp + 0.5, 0, 1)[..., None]
        a_solid = np.clip((solid - 0.38) * sharp + 0.5, 0, 1)[..., None]
        img = np.array(UNKNOWN, np.float32) + (np.array(FREE, np.float32) - UNKNOWN) * a_free
        img += (np.array(FRONTIER, np.float32) - img) * np.clip(1 - np.abs(free - 0.5) * sharp, 0, 1)[..., None]   # edge of the known
        img += (np.array(SOLID, np.float32) - img) * a_solid
        img += (np.array(RIM, np.float32) - img) * np.clip(1.2 - np.abs(solid - 0.38) * sharp, 0, 1)[..., None]
        return Picture(img)

    def draw_list(self, data):
        objects = data['objects']
        self.stats['objects'].configure(text=str(len(objects)))
        self.stats['area'].configure(text=f"{data['area']:.0f} m²")
        self.stats['travel'].configure(text=f"{data['travel']:.1f} m")
        errors = data.get('errors')
        if errors:
            off = errors['position']
            self.stats['position'].configure(text=f'{off * 100:.1f} cm' if off < 1 else f'{off:.1f} m', fg=GOOD if off < 0.05 else AMBER if off < 0.2 else BAD)
            self.stats['heading'].configure(text=f"{math.degrees(errors['heading']):.1f}°")
            alone = errors['odometry']
            self.stats['odometry'].configure(text=f'{alone * 100:.0f} cm' if alone < 1 else f'{alone:.1f} m')
        else:
            for key in ('position', 'heading', 'odometry'):
                self.stats[key].configure(text='–', fg=TEXT)
        self.stats['keyframes'].configure(text=str(len(data['keyframes'])))
        self.stats['loops'].configure(text=str(len(data['loops'])))
        self.stats['share'].configure(text=f"{data['share'] * 100:.0f}%")
        groups = [(title, tag, sorted([o for o in objects if o['movable'] == loose], key=lambda o: o['distance']))
                  for title, tag, loose in (('FURNITURE AND FIXTURES', 'fixed', False), ('ITEMS', 'loose', True))]
        listed = [(tag, o['key'], o['name'], f"{o['x']:+.1f}, {o['y']:+.1f}", f"{o['distance']:.1f} m") for _, tag, g in groups for o in g]
        if listed == self.listed:
            return
        self.listed = listed
        top = self.list.yview()[0]
        self.list.configure(state='normal')
        self.list.delete('1.0', 'end')
        self.rows, line = {}, 1
        for title, tag, group in groups:
            if not group:
                continue
            self.list.insert('end', f'{title}\n', 'head')
            line += 1
            for o in group:
                self.list.insert('end', '●  ', (tag, 'name'), nice(o['name']), 'name',
                                 f"\t{o['x']:+.1f}, {o['y']:+.1f}", ('dim', 'name'), f"\t{o['distance']:.1f} m\n", 'name')
                self.rows[line] = o['key']
                line += 1
        self.list.configure(state='disabled')
        self.list.yview_moveto(top)
        self.light_row()
