"""The panel with what the robot says and what it heard."""
import numpy as np

from .draw import write


def talk_panel(robot, voice, said, width):
    img = np.full((75, width // 2, 3), 16, np.uint8)
    write(img, 'ROBOT:', 3, 3, (120, 200, 255))
    words, rows = robot.message.split(), ['']
    for w in words:
        if rows[-1] and 6 * (len(rows[-1]) + len(w) + 1) > width // 2 - 8:
            rows.append('')
        rows[-1] = (rows[-1] + ' ' + w).strip()
    for i, row in enumerate(rows[:2]):
        write(img, row, 3, 13 + 10 * i, (255, 255, 255))
    if said:
        write(img, ('YOU: ' + said)[:(width // 2 - 8) // 6], 3, 37, (255, 220, 90))
    write(img, voice.status[:(width // 2 - 8) // 6], 3, 50, (120, 230, 130))
    for line in robot.touch_report()[:1]:
        write(img, line[:(width // 2 - 8) // 6], 3, 63, (255, 140, 120))
    img[[0, -1]] = 120
    img[:, [0, -1]] = 120
    return np.repeat(np.repeat(img, 2, axis=0), 2, axis=1)
