"""The control centre: a window of its own with everything the robot senses, does and says.

It runs in a separate process, so that drawing it never slows the simulation down. It gets pictures
and facts from the simulation through `inbox` and `events`, and sends commands back through `outbox`.
It uses Tkinter, which comes with Python.
"""
import queue
import tkinter as tk
from tkinter import font as tkfont

import numpy as np

from .mapview import MapView
from .mic import Mic

BG, CARD, EDGE = '#0e1217', '#171d25', '#27313d'
TEXT, DIM, ACCENT = '#e8eef5', '#8694a5', '#4cc2ff'
YOU, GOOD, WARN = '#ffcf66', '#5fd38d', '#ff6b6b'
FAMILY = 'Segoe UI'

PICTURES = [('camera', 'Colour camera', 'RealSense D435i'), ('depth', 'Depth', 'red near, blue far'),
            ('segment', 'Segmentation', 'every object named, with its distance'),
            ('lidar', '3D LiDAR', 'point cloud, front is up'), ('range', 'LiDAR range scan', 'all round, front in the middle')]
BUTTONS = [('Walk to the table', 'walk to the table'), ('Pick up the banana', 'pick up the banana'), ('Fly', 'fly'), ('Land', 'land'),
           ('What do you see?', 'what do you see'), ('What are you holding?', 'what are you holding'),
           ('Weak grip', 'grip weakly'), ('Firm grip', 'grip firmly'), ('Help', 'help')]


def scale(img, width, height):
    ys = np.arange(height) * img.shape[0] // height
    xs = np.arange(width) * img.shape[1] // width
    return img[ys[:, None], xs]


def photo(img):
    h, w = img.shape[:2]
    return tk.PhotoImage(data=b'P6 %d %d 255 ' % (w, h) + img.tobytes(), format='PPM')


class Card(tk.Frame):
    def __init__(self, parent, title, note=''):
        super().__init__(parent, bg=CARD, highlightbackground=EDGE, highlightthickness=1)
        head = tk.Frame(self, bg=CARD)
        head.pack(fill='x', padx=10, pady=(6, 2))
        tk.Label(head, text=title, bg=CARD, fg=TEXT, font=(FAMILY, 11, 'bold')).pack(side='left')
        tk.Label(head, text=note, bg=CARD, fg=DIM, font=(FAMILY, 8)).pack(side='right')


class Picture(Card):
    """a card that shows one image as large as it fits, keeping its shape"""
    def __init__(self, parent, title, note):
        super().__init__(parent, title, note)
        self.canvas = tk.Canvas(self, bg=CARD, highlightthickness=0, width=10, height=10)
        self.canvas.pack(fill='both', expand=True, padx=8, pady=(0, 8))
        self.image = None

    def room(self, shape):
        """the size (width, height) an image of this shape gets"""
        cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
        s = min(cw / shape[1], ch / shape[0])
        return max(int(shape[1] * s), 16), max(int(shape[0] * s), 16)

    def show(self, img):
        w, h = self.room(img.shape)
        if (w, h) != (img.shape[1], img.shape[0]):
            img = scale(img, w, h)
        self.image = photo(img)                      # keep a reference, or Tk forgets the picture
        self.canvas.delete('all')
        self.canvas.create_image(self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2, image=self.image)


class Touch(Card):
    """force on the three fingertips of each hand"""
    def __init__(self, parent):
        super().__init__(parent, 'Fingertip touch', 'force in newtons')
        self.canvas = tk.Canvas(self, bg=CARD, highlightthickness=0, width=10, height=10)
        self.canvas.pack(fill='both', expand=True, padx=8, pady=(0, 8))

    def show(self, forces):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        c.delete('all')
        for k, side in enumerate(('left', 'right')):
            x0 = k * w / 2
            c.create_text(x0 + w / 4, 10, text=f'{side.title()} hand', fill=TEXT, font=(FAMILY, 10))
            for i, f in enumerate(forces[side]):
                x = x0 + w / 4 + (i - 1) * min(46, w / 9)
                top, bottom = 28, h - 36
                c.create_rectangle(x - 12, top, x + 12, bottom, outline=EDGE, fill=BG)
                level = bottom - (bottom - top) * min(f / 4.0, 1.0)
                if f > 0.02:
                    c.create_rectangle(x - 11, level, x + 11, bottom, outline='', fill=GOOD)
                c.create_text(x, h - 24, text=f'{f:.1f}', fill=TEXT if f > 0.02 else DIM, font=(FAMILY, 9))
                c.create_text(x, h - 9, text=f'finger {i + 1}', fill=DIM, font=(FAMILY, 7))


class Dashboard:
    def __init__(self, inbox, events, outbox):
        self.inbox, self.events, self.outbox = inbox, events, outbox
        self.root = root = tk.Tk()
        root.title('robotto - Control centre')
        root.configure(bg=BG)
        if 'Segoe UI' not in tkfont.families():
            globals()['FAMILY'] = 'DejaVu Sans'
        width, height = min(1560, int(root.winfo_screenwidth() * 0.94)), min(940, int(root.winfo_screenheight() * 0.88))
        root.geometry(f'{width}x{height}')
        root.minsize(980, 640)
        root.grid_columnconfigure(0, weight=1)
        root.grid_columnconfigure(1, minsize=380)
        root.grid_rowconfigure(1, weight=1)
        self.header()
        self.tabs()
        self.side()
        self.sizes, self.map_data, self.tab = None, None, None
        self.open('sensors')
        root.after(30, self.poll)

    # ---------------------------------------------------------------- layout
    def header(self):
        bar = tk.Frame(self.root, bg=BG)
        bar.grid(row=0, column=0, columnspan=2, sticky='ew', padx=10, pady=(8, 4))
        tk.Label(bar, text='robotto', bg=BG, fg=ACCENT, font=(FAMILY, 17, 'bold')).pack(side='left')
        tk.Label(bar, text='  Control centre', bg=BG, fg=DIM, font=(FAMILY, 13)).pack(side='left')
        self.chips = {}
        for key, title in (('mic', 'MIC'), ('grip', 'GRIP'), ('holding', 'HOLDING'), ('mode', 'MODE')):
            chip = tk.Frame(bar, bg=CARD, highlightbackground=EDGE, highlightthickness=1)
            chip.pack(side='right', padx=(8, 0))
            tk.Label(chip, text=title, bg=CARD, fg=DIM, font=(FAMILY, 8, 'bold')).pack(side='left', padx=(8, 4), pady=4)
            self.chips[key] = tk.Label(chip, text='...', bg=CARD, fg=TEXT, font=(FAMILY, 10))
            self.chips[key].pack(side='left', padx=(0, 8))

    def tabs(self):
        holder = tk.Frame(self.root, bg=BG)
        holder.grid(row=1, column=0, sticky='nsew', padx=(10, 4), pady=(0, 10))
        holder.grid_columnconfigure(0, weight=1)
        holder.grid_rowconfigure(1, weight=1)
        strip = tk.Frame(holder, bg=BG)
        strip.grid(row=0, column=0, sticky='w', padx=3)
        self.pages, self.tab_buttons = {}, {}
        for key, title in (('sensors', 'Sensors'), ('map', 'Map')):
            button = tk.Button(strip, text=title, command=lambda k=key: self.open(k), relief='flat', bd=0, highlightthickness=0,
                               padx=22, pady=5, font=(FAMILY, 11, 'bold'), cursor='hand2', activebackground=EDGE, activeforeground=TEXT)
            button.pack(side='left', padx=(0, 4))
            self.tab_buttons[key] = button
        self.pages['sensors'] = self.sensors(holder)
        style = dict(BG=BG, CARD=CARD, EDGE=EDGE, TEXT=TEXT, DIM=DIM, FAMILY=FAMILY)
        self.pages['map'] = self.map = MapView(holder, style, lambda: self.outbox.put(('reset_map', True)))
        for page in self.pages.values():
            page.grid(row=1, column=0, sticky='nsew')

    def open(self, key):
        self.tab = key
        for name, page in self.pages.items():
            if name == key:
                page.grid()
            else:
                page.grid_remove()
            self.tab_buttons[name].configure(bg=ACCENT if name == key else CARD, fg=BG if name == key else DIM)
        if key == 'map' and self.map_data:
            self.root.after(60, lambda: self.map.show(self.map_data))

    def sensors(self, holder):
        area = tk.Frame(holder, bg=BG)
        for c in range(3):
            area.grid_columnconfigure(c, weight=1, uniform='col')
        for r in range(2):
            area.grid_rowconfigure(r, weight=1, uniform='row')
        self.pictures = {}
        for n, (key, title, note) in enumerate(PICTURES):
            self.pictures[key] = card = Picture(area, title, note)
            card.grid(row=n // 3, column=n % 3, sticky='nsew', padx=3, pady=3)
        self.touch = Touch(area)
        self.touch.grid(row=1, column=2, sticky='nsew', padx=3, pady=3)
        return area

    def side(self):
        side = tk.Frame(self.root, bg=BG, width=380)
        side.grid(row=1, column=1, sticky='nsew', padx=(4, 10), pady=(0, 10))
        side.grid_propagate(False)
        side.grid_columnconfigure(0, weight=1)
        side.grid_rowconfigure(1, weight=1)

        doing = Card(side, 'What I am doing')
        doing.grid(row=0, column=0, sticky='ew', pady=3)
        self.task = tk.Label(doing, text='Starting', bg=CARD, fg=ACCENT, font=(FAMILY, 14, 'bold'), anchor='w', justify='left', wraplength=350)
        self.task.pack(fill='x', padx=10)
        self.detail = tk.Label(doing, text='', bg=CARD, fg=DIM, font=(FAMILY, 9), anchor='w', justify='left', wraplength=350)
        self.detail.pack(fill='x', padx=10, pady=(0, 8))

        talk = Card(side, 'Conversation')
        talk.grid(row=1, column=0, sticky='nsew', pady=3)
        self.chat = tk.Text(talk, bg=CARD, fg=TEXT, relief='flat', wrap='word', font=(FAMILY, 11), state='disabled',
                            highlightthickness=0, width=10, height=4, padx=8, pady=4, cursor='arrow')
        self.chat.pack(fill='both', expand=True, padx=2, pady=(0, 6))
        self.chat.tag_configure('robot_name', foreground=ACCENT, font=(FAMILY, 8, 'bold'), spacing1=8)
        self.chat.tag_configure('robot', foreground=TEXT, lmargin1=0, rmargin=50)
        self.chat.tag_configure('you_name', foreground=YOU, font=(FAMILY, 8, 'bold'), justify='right', spacing1=8)
        self.chat.tag_configure('you', foreground=YOU, justify='right', lmargin1=50, lmargin2=50)

        bottom = tk.Frame(side, bg=BG)
        bottom.grid(row=2, column=0, sticky='ew')
        row = tk.Frame(bottom, bg=CARD, highlightbackground=ACCENT, highlightthickness=1)
        row.pack(fill='x', pady=(3, 6))
        self.entry = tk.Entry(row, bg=CARD, fg=TEXT, insertbackground=TEXT, relief='flat', font=(FAMILY, 11), highlightthickness=0)
        self.entry.pack(side='left', fill='x', expand=True, padx=8, ipady=6)
        self.entry.bind('<Return>', lambda e: self.send_typed())
        send = self.button(row, 'Send', self.send_typed, ACCENT, BG)
        send.pack(side='right', fill='y')
        self.mic = Mic(row, CARD)
        self.mic.pack(side='right', padx=4, before=self.entry)        # placed first, so a narrow window cannot push it out
        grid = tk.Frame(bottom, bg=BG)
        grid.pack(fill='x')
        for c in range(2):
            grid.grid_columnconfigure(c, weight=1, uniform='b')
        for n, (label, command) in enumerate(BUTTONS):
            self.button(grid, label, lambda c=command: self.send(c)).grid(row=n // 2, column=n % 2, sticky='ew', padx=2, pady=2)
        self.button(grid, 'STOP', lambda: self.send('stop'), WARN, BG).grid(row=len(BUTTONS) // 2, column=len(BUTTONS) % 2, sticky='ew', padx=2, pady=2)
        self.entry.focus_set()

    def button(self, parent, label, action, colour=CARD, ink=TEXT):
        return tk.Button(parent, text=label, command=action, bg=colour, fg=ink, activebackground=EDGE, activeforeground=TEXT,
                         relief='flat', bd=0, highlightthickness=0, padx=10, pady=4, font=(FAMILY, 10), cursor='hand2')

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
        self.chat.insert('end', ('ROBOT' if who == 'robot' else 'YOU') + '\n', who + '_name')
        self.chat.insert('end', text + '\n', who)
        self.chat.configure(state='disabled')
        self.chat.see('end')

    def show(self, s):
        self.task.configure(text=s['task'])
        self.detail.configure(text=s['detail'])
        for key, colour in (('mode', ACCENT if s['mode'] == 'Flying' else TEXT), ('holding', GOOD if s['holding'] != 'nothing' else DIM),
                            ('grip', WARN if s['grip'] == 'weak' else TEXT), ('mic', GOOD if 'LISTENING' in s['mic'] else TEXT)):
            self.chips[key].configure(text=s[key], fg=colour)
        self.map_data = s['map']
        if self.tab == 'map':
            self.map.show(self.map_data)
            return
        self.touch.show(s['touch'])
        for key, img in s['pictures'].items():
            self.pictures[key].show(img)
        room = self.pictures['segment'].room((362, 640))     # drawn by the simulation at exactly this size,
        if room != self.sizes and room[0] > 100:             # so that the names stay sharp
            self.sizes = room
            self.outbox.put(('size', room))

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


def run(inbox, events, outbox):
    try:                                                     # sharp text on high-resolution Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    Dashboard(inbox, events, outbox).root.mainloop()
