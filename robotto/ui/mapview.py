"""The Map tab: the floor plan as far as it is known, with the objects found on it."""
import tkinter as tk

import numpy as np

UNKNOWN, FREE, SOLID = (14, 18, 23), (37, 49, 63), (150, 172, 200)


class MapView(tk.Frame):
    def __init__(self, parent, style, on_reset):
        super().__init__(parent, bg=style['BG'])
        self.style = style
        self.grid_columnconfigure(0, weight=1)
        self.grid_columnconfigure(1, minsize=250)
        self.grid_rowconfigure(0, weight=1)
        left = self.card('Map of the room', 'one square = 1 metre')
        left.grid(row=0, column=0, sticky='nsew', padx=3, pady=3)
        self.canvas = tk.Canvas(left, bg='#0e1217', highlightthickness=0, width=10, height=10)
        self.canvas.pack(fill='both', expand=True, padx=8, pady=(0, 8))
        right = self.card('Objects found', '')
        right.grid(row=0, column=1, sticky='nsew', padx=3, pady=3)
        right.pack_propagate(False)
        self.summary = tk.Label(right, bg=style['CARD'], fg=style['DIM'], font=(style['FAMILY'], 9), anchor='w', justify='left')
        self.summary.pack(fill='x', padx=10)
        tk.Button(right, text='Reset map', command=on_reset, bg=style['EDGE'], fg=style['TEXT'], relief='flat', bd=0,
                  highlightthickness=0, font=(style['FAMILY'], 10), cursor='hand2').pack(side='bottom', fill='x', padx=10, pady=10)
        self.list = tk.Text(right, bg=style['CARD'], fg=style['TEXT'], relief='flat', highlightthickness=0, font=(style['FAMILY'], 10),
                            state='disabled', width=10, height=4, padx=10, cursor='arrow', wrap='none')
        self.list.pack(fill='both', expand=True, pady=(4, 0))
        self.image, self.listed = None, None

    def card(self, title, note):
        s = self.style
        card = tk.Frame(self, bg=s['CARD'], highlightbackground=s['EDGE'], highlightthickness=1)
        head = tk.Frame(card, bg=s['CARD'])
        head.pack(fill='x', padx=10, pady=(6, 2))
        tk.Label(head, text=title, bg=s['CARD'], fg=s['TEXT'], font=(s['FAMILY'], 11, 'bold')).pack(side='left')
        tk.Label(head, text=note, bg=s['CARD'], fg=s['DIM'], font=(s['FAMILY'], 8)).pack(side='right')
        return card

    def show(self, data):
        self.draw_list(data)
        c = self.canvas
        cw, ch = c.winfo_width(), c.winfo_height()
        if cw < 50 or ch < 50:
            return
        grid, cell = data['grid'], data['cell']
        # the view holds everything known, so its scale changes as the map grows
        x0, y0 = data['x0'], data['y0']
        x1, y1 = x0 + grid.shape[1] * cell, y0 + grid.shape[0] * cell
        for o in data['objects']:                                  # the camera can see past the LiDAR's range
            x0, x1 = min(x0, o['x'] - o['w'] / 2), max(x1, o['x'] + o['w'] / 2)
            y0, y1 = min(y0, o['y'] - o['h'] / 2), max(y1, o['y'] + o['h'] / 2)
        half_w, half_h = max(x1 - x0 + 0.6, 4) / 2, max(y1 - y0 + 0.6, 4) / 2
        mx, my = (x0 + x1) / 2, (y0 + y1) / 2
        k = min(cw / (2 * half_w), ch / (2 * half_h))             # pixels per metre
        X = lambda x: cw / 2 + (x - mx) * k
        Y = lambda y: ch / 2 - (y - my) * k

        # the grid cells, as one picture
        cols = np.floor(((np.arange(cw) - cw / 2) / k + mx - data['x0']) / cell).astype(int)
        rows = np.floor(((ch / 2 - np.arange(ch)) / k + my - data['y0']) / cell).astype(int)
        colours = np.array([UNKNOWN, FREE, SOLID], np.uint8)
        padded = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), np.uint8)
        padded[:-1, :-1] = grid
        cols = np.where((cols < 0) | (cols >= grid.shape[1]), grid.shape[1], cols)
        rows = np.where((rows < 0) | (rows >= grid.shape[0]), grid.shape[0], rows)
        img = colours[padded[rows[:, None], cols]]
        self.image = tk.PhotoImage(data=b'P6 %d %d 255 ' % (cw, ch) + img.tobytes(), format='PPM')
        c.delete('all')
        c.create_image(0, 0, image=self.image, anchor='nw')

        family = self.style['FAMILY']
        for gx in range(int(np.floor(mx - cw / 2 / k)), int(mx + cw / 2 / k) + 1):
            c.create_line(X(gx), 0, X(gx), ch, fill='#2b3746', dash=(2, 4))
            c.create_text(X(gx) + 3, ch - 8, text=f'{gx} m', fill='#64748b', font=(family, 7), anchor='w')
        for gy in range(int(np.floor(my - ch / 2 / k)), int(my + ch / 2 / k) + 1):
            c.create_line(0, Y(gy), cw, Y(gy), fill='#2b3746', dash=(2, 4))
            c.create_text(4, Y(gy) - 7, text=f'{gy} m', fill='#64748b', font=(family, 7), anchor='w')

        if len(data['trail']) > 1:
            c.create_line(*[v for x, y in data['trail'] for v in (X(x), Y(y))], fill='#2f7fb0', width=2)

        used = []                                                 # boxes of the labels already placed

        def label(text, x, y, colour, size):
            for dy in (0, 13, -13, 26, -26, 39, -39, 52, -52):
                t = c.create_text(x, y + dy, text=text, fill=colour, font=(family, size, 'bold'))
                box = c.bbox(t)
                if not any(box[0] < b[2] and b[0] < box[2] and box[1] < b[3] and b[1] < box[3] for b in used):
                    break
                c.delete(t)
            else:
                return
            back = c.create_rectangle(box[0] - 2, box[1], box[2] + 2, box[3], fill='#0e1217', outline='')
            c.tag_raise(t, back)
            used.append(box)

        for o in sorted(data['objects'], key=lambda o: (o['movable'], -o['w'] * o['h'])):
            colour = '#%02x%02x%02x' % tuple(o['colour'])
            x, y = X(o['x']), Y(o['y'])
            if o['movable']:
                c.create_oval(x - 4, y - 4, x + 4, y + 4, fill=colour, outline='#0e1217')
                label(o['name'], x + 24, y, colour, 8)
            else:
                c.create_rectangle(X(o['x'] - o['w'] / 2), Y(o['y'] + o['h'] / 2), X(o['x'] + o['w'] / 2), Y(o['y'] - o['h'] / 2),
                                   outline=colour, width=2)
                label(o['name'].upper(), x, Y(o['y'] + o['h'] / 2) - 8, colour, 9)

        x, y, h = data['robot']
        tip = lambda a, r: (X(x) + np.cos(a) * r, Y(y) - np.sin(a) * r)
        c.create_polygon(*tip(h, 16), *tip(h + 2.5, 12), *tip(h - 2.5, 12), fill='#4cc2ff', outline='#ffffff', width=2)

    def draw_list(self, data):
        self.summary.configure(text=f"{len(data['objects'])} objects\n{data['area']:.0f} m\u00b2 explored")
        lines = [(o['name'], f"   x {o['x']:+.1f}   y {o['y']:+.1f}   {o['distance']:.1f} m away\n", '#%02x%02x%02x' % tuple(o['colour']))
                 for o in sorted(data['objects'], key=lambda o: o['name'])]
        if lines == self.listed:
            return
        self.listed = lines
        top = self.list.yview()[0]
        self.list.configure(state='normal')
        self.list.delete('1.0', 'end')
        for name, where, colour in lines:
            self.list.tag_configure(colour, foreground=colour, font=(self.style['FAMILY'], 10, 'bold'), spacing1=6)
            self.list.insert('end', name.title() + '\n', colour)
            self.list.insert('end', where)
        self.list.configure(state='disabled')
        self.list.yview_moveto(top)
