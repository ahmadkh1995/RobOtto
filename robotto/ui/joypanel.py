"""The joystick's switch under the quick commands: on or off, whether a controller is there, and, while it
is on, what its sticks and buttons do."""
import tkinter as tk

import numpy as np

from .raster import Picture
from .theme import PANEL, LINE, TEXT, SOFT, DIM, ACCENT, GOOD, AMBER, FONTS, rgb, px

W, H = 40, 22
GUIDE = (('Left stick', 'walk or fly'), ('Right stick', 'turn'), ('RT / LT', 'fly up / down'), ('Y', 'take off / land'),
         ('A', 'pick up in front'), ('X', 'put down'), ('B', 'stop'), ('LB (hold)', 'slowly'),
         ('D-pad', 'turn head'), ('D-pad down', 'what I see'), ('View', 'stand up'), ('Menu', 'joystick on / off'))


def switch(on):
    picture = Picture(np.full((H, W, 3), rgb(PANEL), np.uint8))
    picture.box(1, 1, W - 1, H - 1, H / 2, fill=rgb(ACCENT) if on else (44, 51, 64))
    picture.circle(W - H / 2 if on else H / 2, H / 2, H / 2 - 4, fill=(242, 245, 250) if on else (150, 160, 176))
    return picture.pixels()


class JoystickRow(tk.Frame):
    def __init__(self, parent, on_click):
        super().__init__(parent, bg=PANEL)
        tk.Frame(self, bg=LINE, height=1).pack(fill='x')
        row = tk.Frame(self, bg=PANEL, cursor='hand2')
        row.pack(fill='x', padx=12, pady=(7, 8))
        self.images = {on: tk.PhotoImage(data=b'P6 %d %d 255 ' % (W, H) + switch(on).tobytes(), format='PPM') for on in (False, True)}
        self.knob = tk.Label(row, image=self.images[False], bg=PANEL, bd=0, cursor='hand2')
        self.knob.pack(side='right')
        name = tk.Label(row, text='Joystick control', bg=PANEL, fg=TEXT, font=FONTS['strong'], bd=0, cursor='hand2')
        name.pack(side='left')
        self.note = tk.Label(row, text='', bg=PANEL, fg=DIM, font=FONTS['tiny'], bd=0, cursor='hand2')
        self.note.pack(side='left', padx=(8, 0))
        for widget in (row, self.knob, name, self.note):
            widget.bind('<Button-1>', lambda e: on_click())
        self.guide = tk.Frame(self, bg=PANEL)
        for c in (1, 3):
            self.guide.grid_columnconfigure(c, weight=1)
        for n, (control, does) in enumerate(GUIDE):
            row_, column = n % 6, 2 * (n // 6)
            tk.Label(self.guide, text=control, bg=PANEL, fg=SOFT, font=FONTS['tiny'], bd=0).grid(
                row=row_, column=column, sticky='w', padx=(0 if column == 0 else px(10), px(8)))
            tk.Label(self.guide, text=does, bg=PANEL, fg=DIM, font=FONTS['tiny'], bd=0).grid(row=row_, column=column + 1, sticky='w')
        self.state = None

    def show(self, status):
        state = (status['on'], status['connected'], status['problem'])
        if state == self.state:
            return
        self.state = state
        on, connected, problem = state
        self.knob.configure(image=self.images[on])
        if problem:
            self.note.configure(text='Windows only', fg=DIM)
        elif connected:
            self.note.configure(text='● controller connected', fg=GOOD)
        else:
            self.note.configure(text='● no controller found' if on else 'no controller', fg=AMBER if on else DIM)
        if on:
            self.guide.pack(fill='x', padx=12, pady=(0, 9))
        else:
            self.guide.pack_forget()
