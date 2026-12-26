"""The control centre: a window of its own with everything the robot senses, does and says.

It runs in a separate process, so that drawing it never slows the simulation down. It gets pictures
and facts from the simulation through `inbox` and `events`, and sends commands back through `outbox`.
It uses Tkinter, which comes with Python.
"""
import queue
import time
import tkinter as tk

import numpy as np

from . import theme
from .theme import BG, PANEL, RAISED, LINE, TEXT, SOFT, DIM, ACCENT, GOOD, AMBER, BAD, FONTS, Panel, button, rgb, px
from .joypanel import JoystickRow
from .mapview import MapView
from .mic import Mic
from .raster import Picture as Raster

PICTURES = dict(camera=('Colour camera', 'RealSense D435i'), segment=('Recognition', 'neural network'),
                depth=('Depth', 'warm near  ·  cool far'), lidar=('3D LiDAR', 'front up  ·  rings 1 m'),
                range=('Range scan', '360°, front centred'))
COMMANDS = [('Walk to the table', 'walk to the table'), ('Pick up the banana', 'pick up the banana'), ('Take off', 'fly'), ('Land', 'land'),
            ('Look around', 'what do you see'), ('Check hands', 'what are you holding'),
            ('Gentle grip', 'grip weakly'), ('Firm grip', 'grip firmly'), ('Shove (balance test)', 'push'), ('Stand up', 'stand up')]


def scale(img, width, height):
    ys = np.arange(height) * img.shape[0] // height
    xs = np.arange(width) * img.shape[1] // width
    return img[ys[:, None], xs]


def photo(img):
    h, w = img.shape[:2]
    return tk.PhotoImage(data=b'P6 %d %d 255 ' % (w, h) + img.tobytes(), format='PPM')


class View(Panel):
    """a panel that shows one picture as large as it fits, keeping its shape"""
    def __init__(self, parent, title, note):
        super().__init__(parent, title, note)
        self.canvas = tk.Canvas(self.body, bg=PANEL, highlightthickness=0, width=10, height=10)
        self.canvas.pack(fill='both', expand=True, padx=8, pady=8)
        self.image = None

    def room(self, shape):
        """the size (width, height) an image of this shape gets"""
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        s = min(cw / shape[1], ch / shape[0])
        return max(int(shape[1] * s), 16), max(int(shape[0] * s), 16)

    def show(self, img, labels=(), caption=''):
        w, h = self.room(img.shape)
        k = w / img.shape[1]
        if (w, h) != (img.shape[1], img.shape[0]):
            img = scale(img, w, h)
        self.image = photo(img)                      # keep a reference, or Tk forgets the picture
        c = self.canvas
        c.delete('all')
        left, top = (c.winfo_width() - w) // 2, (c.winfo_height() - h) // 2
        c.create_image(left, top, image=self.image, anchor='nw')
        taken = []
        for text, x, y, colour in labels:            # names in real type, each with a mark in its colour
            t = c.create_text(0, 0, text=text, font=FONTS['tiny'], fill=TEXT, anchor='nw')
            bx0, by0, bx1, by1 = c.bbox(t)
            tw, th = bx1 - bx0 + 10, by1 - by0
            px = min(max(left + x * k, left + 1), left + w - tw - 1)
            for step in (0, 1, -1, 2, -2, 3, -3, 4):
                py = min(max(top + y * k - th + step * (th + 1), top + 1), top + h - th - 1)
                if not any(px < a + p and a < px + tw and py < b + q and b < py + th for a, b, p, q in taken):
                    break
            else:
                c.delete(t)
                continue
            taken.append((px, py, tw, th))
            back = c.create_rectangle(px, py, px + tw, py + th, fill='#0c0e12', outline='')
            c.create_rectangle(px, py, px + 3, py + th, fill='#%02x%02x%02x' % colour, outline='')
            c.coords(t, px + 7, py)
            c.tag_raise(t, back)
        if caption:
            t = c.create_text(left + 8, top + h - 6, text=caption, font=FONTS['tiny'], fill=SOFT, anchor='sw', width=w - 16)
            back = c.create_rectangle(left, c.bbox(t)[1] - 4, left + w, top + h, fill='#0c0e12', outline='')
            c.tag_raise(t, back)


class Touch(Panel):
    """force on the three fingertips of each hand"""
    def __init__(self, parent):
        super().__init__(parent, 'Fingertip force', 'newtons')
        self.canvas = tk.Canvas(self.body, bg=PANEL, highlightthickness=0, width=10, height=10)
        self.canvas.pack(fill='both', expand=True, padx=12, pady=6)

    def show(self, forces):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        c.delete('all')
        row = min(26, h / 9)
        y = max((h - row * 8.6) / 2, 0) + row / 2
        for side in ('left', 'right'):
            c.create_text(0, y, text=f'{side.upper()} HAND', fill=DIM, font=FONTS['caps'], anchor='w')
            y += row
            for i, f in enumerate(forces[side]):
                x0, x1 = px(62), w - px(36)
                c.create_text(0, y, text=f'Finger {i + 1}', fill=SOFT, font=FONTS['small'], anchor='w')
                c.create_line(x0, y, x1, y, fill=RAISED, width=6)
                if f > 0.02:
                    c.create_line(x0, y, x0 + (x1 - x0) * min(f / 4.0, 1.0), y, fill=GOOD, width=6)
                c.create_text(w, y, text=f'{f:.1f}', fill=TEXT if f > 0.02 else DIM, font=FONTS['small'], anchor='e')
                y += row
            y += row * 0.4


def logo():
    """a small mark: a ring with a head's two eyes"""
    pic = Raster(np.full((28, 28, 3), rgb(PANEL), np.uint8))
    pic.box(2, 2, 26, 26, 7, fill=rgb(ACCENT))
    pic.box(6, 9, 22, 19, 5, fill=(14, 22, 46))
    for x in (11, 17):
        pic.circle(x, 14, 1.8, fill=(235, 242, 255))
    return pic.pixels()


class Dashboard:
    def __init__(self, inbox, events, outbox):
        self.inbox, self.events, self.outbox = inbox, events, outbox
        self.root = root = tk.Tk()
        root.title('RobOtto - Control centre')
        root.configure(bg=BG)
        theme.load_fonts(root)
        width, height = min(1600, int(root.winfo_screenwidth() * 0.94)), min(960, int(root.winfo_screenheight() * 0.88))
        root.geometry(f'{width}x{height}')
        root.minsize(1060, 680)
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, minsize=px(372))
        root.grid_rowconfigure(2, weight=1)
        self.map_data, self.tab, self.started = None, None, time.time()
        self.header()
        self.tabs()
        self.side()
        self.open('sensors')
        dark_title_bar(root)
        root.after(30, self.poll)

    # ---------------------------------------------------------------- layout
    def header(self):
        bar = tk.Frame(self.root, bg=PANEL)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew')
        tk.Frame(self.root, bg=LINE, height=1).grid(row=1, column=0, columnspan=2, sticky='ew')
        self.logo = photo(logo())
        tk.Label(bar, image=self.logo, bg=PANEL, bd=0).pack(side='left', padx=(14, 10), pady=10)
        tk.Label(bar, text='RobOtto', bg=PANEL, fg=TEXT, font=FONTS['brand']).pack(side='left')
        tk.Frame(bar, bg=LINE, width=1, height=22).pack(side='left', padx=14)
        tk.Label(bar, text='CONTROL CENTRE', bg=PANEL, fg=DIM, font=FONTS['caps']).pack(side='left')

        self.chips = {}
        for key, title in (('mic', 'MICROPHONE'), ('grip', 'GRIP'), ('holding', 'HOLDING'), ('mode', 'MODE'), ('time', 'SESSION')):
            box = tk.Frame(bar, bg=PANEL)
            box.pack(side='right', padx=(0, 18))
            tk.Label(box, text=title, bg=PANEL, fg=DIM, font=FONTS['tiny'], bd=0).pack(anchor='w', padx=(14, 0))
            line = tk.Frame(box, bg=PANEL)
            line.pack(anchor='w')
            dot = tk.Label(line, text='●', bg=PANEL, fg=DIM, font=FONTS['tiny'], bd=0)
            dot.pack(side='left', padx=(0, 6))
            label = tk.Label(line, text='—', bg=PANEL, fg=TEXT, font=FONTS['strong'], bd=0)
            label.pack(side='left')
            self.chips[key] = (label, dot)

    def chip(self, key, text, colour):
        label, dot = self.chips[key]
        if label.cget('text') != text:
            label.configure(text=text)
        dot.configure(fg=colour)

    def tabs(self):
        holder = tk.Frame(self.root, bg=BG)
        holder.grid(row=2, column=0, sticky='nsew', padx=(12, 4), pady=(4, 12))
        holder.grid_columnconfigure(0, weight=1)
        holder.grid_rowconfigure(1, weight=1)
        strip = tk.Frame(holder, bg=BG)
        strip.grid(row=0, column=0, sticky='w', pady=(0, 8))
        self.tab_buttons = {}
        for key, title in (('sensors', 'Sensors'), ('map', 'Map')):
            tab = tk.Frame(strip, bg=BG, cursor='hand2')
            tab.pack(side='left', padx=(0, 22))
            name = tk.Label(tab, text=title, bg=BG, fg=DIM, font=FONTS['strong'], cursor='hand2')
            name.pack(pady=(4, 4))
            bar = tk.Frame(tab, bg=BG, height=2, width=56)
            bar.pack(fill='x')
            for widget in (tab, name):
                widget.bind('<Button-1>', lambda e, k=key: self.open(k))
            self.tab_buttons[key] = (name, bar)
        self.map = MapView(holder, lambda: self.outbox.put(('reset_map', True)), lambda: self.outbox.put(('move_robot', True)))
        self.pages = dict(sensors=self.sensors(holder), map=self.map)
        for page in self.pages.values():
            page.grid(row=1, column=0, sticky='nsew')

    def open(self, key):
        self.tab = key
        for name, page in self.pages.items():
            if name == key:
                page.grid()
            else:
                page.grid_remove()
            label, bar = self.tab_buttons[name]
            label.configure(fg=TEXT if name == key else DIM)
            bar.configure(bg=ACCENT if name == key else BG)
        if key == 'map' and self.map_data:
            self.root.after(60, lambda: self.map.show(self.map_data))

    def sensors(self, holder):
        """the two large pictures on top; depth, LiDAR and touch below"""
        area = tk.Frame(holder, bg=BG)
        area.grid_columnconfigure(0, weight=1)
        area.grid_rowconfigure(0, weight=10, uniform='r')
        area.grid_rowconfigure(1, weight=11, uniform='r')
        top, low = tk.Frame(area, bg=BG), tk.Frame(area, bg=BG)
        top.grid(row=0, column=0, sticky='nsew', pady=(0, 4))
        low.grid(row=1, column=0, sticky='nsew', pady=(4, 0))
        for frame, weights in ((top, (1, 1)), (low, (37, 33, 30))):
            frame.grid_rowconfigure(0, weight=1)
            for n, weight in enumerate(weights):
                frame.grid_columnconfigure(n, weight=weight, uniform='c')
        last = tk.Frame(low, bg=BG)
        last.grid(row=0, column=2, sticky='nsew', padx=(4, 0))
        last.grid_columnconfigure(0, weight=1)
        last.grid_rowconfigure(0, weight=2, uniform='t')
        last.grid_rowconfigure(1, weight=3, uniform='t')

        self.pictures = {}
        for key, parent, row, column, pad in (('camera', top, 0, 0, (0, 4)), ('segment', top, 0, 1, (4, 0)), ('depth', low, 0, 0, (0, 4)),
                                              ('lidar', low, 0, 1, (4, 4)), ('range', last, 0, 0, 0)):
            self.pictures[key] = view = View(parent, *PICTURES[key])
            view.grid(row=row, column=column, sticky='nsew', padx=pad)
        self.touch = Touch(last)
        self.touch.grid(row=1, column=0, sticky='nsew', pady=(8, 0))
        return area

    def side(self):
        side = tk.Frame(self.root, bg=BG, width=px(372))
        side.grid(row=2, column=1, sticky='nsew', padx=(4, 12), pady=(10, 12))
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1)
        side.grid_rowconfigure(1, weight=1)

        doing = Panel(side, 'Current task')
        doing.grid(row=0, column=0, sticky='ew', pady=(0, 8))
        self.task = tk.Label(doing.body, text='Starting', bg=PANEL, fg=TEXT, font=FONTS['title'], anchor='w', justify='left', wraplength=px(340))
        self.task.pack(fill='x', padx=12, pady=(8, 2))
        self.detail = tk.Label(doing.body, text='', bg=PANEL, fg=DIM, font=FONTS['small'], anchor='w', justify='left', wraplength=px(340))
        self.detail.pack(fill='x', padx=12, pady=(0, 10))

        talk = Panel(side, 'Conversation', 'speak or type')
        talk.grid(row=1, column=0, sticky='nsew')
        row = tk.Frame(talk.body, bg=PANEL)
        row.pack(side='bottom', fill='x', padx=10, pady=10)
        field = tk.Frame(row, bg=RAISED, highlightbackground=LINE, highlightcolor=LINE, highlightthickness=1)
        self.entry = tk.Entry(field, bg=RAISED, fg=TEXT, insertbackground=TEXT, relief='flat', font=FONTS['body'], highlightthickness=0, width=10)
        self.entry.pack(fill='x', padx=10, ipady=7)
        self.entry.bind('<Return>', lambda e: self.send_typed())
        self.entry.bind('<FocusIn>', lambda e: field.configure(highlightbackground=ACCENT, highlightcolor=ACCENT))
        self.entry.bind('<FocusOut>', lambda e: field.configure(highlightbackground=LINE, highlightcolor=LINE))
        self.mic = Mic(row, PANEL, lambda: self.outbox.put(('mute', None)))
        self.mic.pack(side='right', padx=(6, 0))
        button(row, 'Send', self.send_typed, ACCENT, '#0a1020', '#7aa3ff', ACCENT, 'strong', 6).pack(side='right', padx=(8, 0), fill='y')
        field.pack(side='left', fill='x', expand=True)
        self.chat = tk.Text(talk.body, bg=PANEL, fg=TEXT, relief='flat', wrap='word', font=FONTS['chat'], state='disabled',
                            highlightthickness=0, width=10, height=3, padx=12, pady=4, cursor='arrow')
        self.chat.pack(fill='both', expand=True)
        self.chat.bind('<Configure>', lambda e: self.chat.see('end'))
        self.chat.tag_configure('robot_name', foreground=ACCENT, font=FONTS['caps'], spacing1=12, spacing3=2)
        self.chat.tag_configure('robot', foreground=TEXT, rmargin=40)
        self.chat.tag_configure('you_name', foreground=DIM, font=FONTS['caps'], justify='right', spacing1=12, spacing3=2)
        self.chat.tag_configure('you', foreground='#b9ceff', justify='right', lmargin1=60, lmargin2=60)

        quick = Panel(side, 'Quick commands')
        quick.grid(row=2, column=0, sticky='ew', pady=(8, 0))
        grid = tk.Frame(quick.body, bg=PANEL)
        grid.pack(fill='x', padx=7, pady=7)
        for c in range(2):
            grid.grid_columnconfigure(c, weight=1, uniform='b')
        for n, (label, command) in enumerate(COMMANDS):
            button(grid, label, lambda c=command: self.send(c), font='small', pady=4).grid(row=n // 2, column=n % 2, sticky='ew', padx=3, pady=3)
        last = (len(COMMANDS) + 1) // 2
        button(grid, 'Help', lambda: self.send('help'), font='small', pady=4).grid(row=last, column=0, sticky='ew', padx=3, pady=3)
        button(grid, '■  STOP', lambda: self.send('stop'), '#3a161a', '#ffb4b4', '#5a2027', '#a8434a', 'strong', 3).grid(
            row=last, column=1, sticky='ew', padx=3, pady=3)
        self.joystick = JoystickRow(quick.body, lambda: self.outbox.put(('joystick', None)))
        self.joystick.pack(fill='x')
        self.entry.focus_set()

    # ---------------------------------------------------------------- talking to the simulation
    def send(self, command):
        self.outbox.put(('command', command))

    def send_typed(self):
        text = self.entry.get().strip()
        if text:
            self.send(text)
            self.entry.delete(0, 'end')

    def say(self, who, text):
        self.chat.configure(state='normal')
        name = 'RobOtto' if who == 'robot' else 'YOU'
        self.chat.insert('end', f"{name}  ·  {time.strftime('%H:%M')}\n", who + '_name')
        self.chat.insert('end', text + '\n', who)
        self.chat.configure(state='disabled')
        self.chat.see('end')

    def show(self, s):
        self.task.configure(text=s['task'])
        self.detail.configure(text=s['detail'])
        mic = s['mic'].capitalize()
        self.chip('mic', mic, GOOD if mic in ('Listening', 'I hear you ...') else BAD if mic == 'Muted' else AMBER)
        self.chip('grip', s['grip'].capitalize(), AMBER if s['grip'] == 'weak' else GOOD)
        self.chip('holding', s['holding'].capitalize(), ACCENT if s['holding'] != 'nothing' else DIM)
        self.chip('mode', s['mode'], dict(Flying=ACCENT, Fallen=BAD).get(s['mode'], GOOD))
        seconds = int(time.time() - self.started)
        self.chip('time', f'{seconds // 60:02d}:{seconds % 60:02d}', DIM)
        self.map_data = s['map']
        self.joystick.show(s['joystick'])
        if self.tab == 'map':
            self.map.show(self.map_data)
            return
        self.touch.show(s['touch'])
        for key, img in s['pictures'].items():
            if key == 'segment':
                self.pictures[key].show(*img)
            else:
                self.pictures[key].show(img)

    def poll(self):
        try:
            while True:
                who, text = self.events.get_nowait()
                if who == 'mic':
                    self.mic.show(*text)
                elif who == 'quit':
                    self.root.destroy()
                    return
                else:
                    self.say(who, text)
        except queue.Empty:
            pass
        latest = None
        try:
            while True:
                latest = self.inbox.get_nowait()
        except queue.Empty:
            pass
        if latest:
            self.show(latest)
        self.root.after(30, self.poll)


def dark_title_bar(root):
    try:                                                     # Windows 10 and 11
        import ctypes
        root.update_idletasks()
        window = ctypes.windll.user32.GetParent(root.winfo_id())
        on = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(window, 20, ctypes.byref(on), ctypes.sizeof(on))
    except Exception:
        pass


def run(inbox, events, outbox):
    try:                                                     # sharp text on high-resolution Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    Dashboard(inbox, events, outbox).root.mainloop()
