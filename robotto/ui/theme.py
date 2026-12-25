"""One look for the whole control centre: colours, type and the few building blocks used everywhere."""
import tkinter as tk
from tkinter import font as tkfont

BG = '#0a0c10'                       # behind everything
PANEL = '#11141a'                    # a panel
RAISED = '#181d25'                   # buttons and fields
HOVER = '#222935'
LINE = '#222833'                     # hairlines
TEXT, SOFT, DIM = '#e6e9ef', '#a3adbd', '#646e7f'
ACCENT = '#5b8cff'
GOOD, AMBER, BAD = '#3ecf8e', '#e5b267', '#f16a6a'

FONTS = {}
SCALE = [1.0]                        # how much Windows enlarges text (1.25 = 125 %)


def px(length):
    """a length that grows with the text"""
    return round(length * SCALE[0])


def rgb(colour):
    return tuple(int(colour[i:i + 2], 16) for i in (1, 3, 5))


def load_fonts(root):
    SCALE[0] = max(float(root.tk.call('tk', 'scaling')) / (96 / 72), 1.0)
    have = set(tkfont.families(root))
    plain = 'Segoe UI' if 'Segoe UI' in have else 'DejaVu Sans'
    strong = 'Segoe UI Semibold' if 'Segoe UI Semibold' in have else plain
    weight = 'normal' if strong != plain else 'bold'
    FONTS.update(body=(plain, 10), small=(plain, 9), tiny=(plain, 8), chat=(plain, 11), strong=(strong, 10, weight),
                 caps=(strong, 8, weight), title=(strong, 14, weight), big=(strong, 15, weight), brand=(strong, 15, weight))


class Panel(tk.Frame):
    """a framed area with a small heading; put the content in .body"""
    def __init__(self, parent, title, note=''):
        super().__init__(parent, bg=PANEL, highlightbackground=LINE, highlightcolor=LINE, highlightthickness=1)
        head = tk.Frame(self, bg=PANEL)
        head.pack(fill='x', padx=12, pady=(8, 6))
        tk.Label(head, text=title.upper(), bg=PANEL, fg=SOFT, font=FONTS['caps'], bd=0).pack(side='left')
        self.note = tk.Label(head, text=note, bg=PANEL, fg=DIM, font=FONTS['tiny'], bd=0)
        self.note.pack(side='right')
        tk.Frame(self, bg=LINE, height=1).pack(fill='x')
        self.body = tk.Frame(self, bg=PANEL)
        self.body.pack(fill='both', expand=True)


def button(parent, label, action, back=RAISED, ink=TEXT, over=HOVER, border=LINE, font='body', pady=5):
    """a flat button that lights up under the mouse"""
    b = tk.Label(parent, text=label, bg=back, fg=ink, font=FONTS[font], padx=12, pady=pady, cursor='hand2',
                 highlightbackground=border, highlightcolor=border, highlightthickness=1)
    b.bind('<Enter>', lambda e: b.configure(bg=over))
    b.bind('<Leave>', lambda e: b.configure(bg=back))
    b.bind('<ButtonRelease-1>', lambda e: action() if 0 <= e.x < b.winfo_width() and 0 <= e.y < b.winfo_height() else None)
    return b
