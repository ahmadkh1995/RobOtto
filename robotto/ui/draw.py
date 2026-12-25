"""A tiny built-in pixel font and image scaling, so no drawing library is needed."""
import numpy as np


FONT = dict(zip('ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .:,?-', (
    '0E11111F111111 1E11111E11111E 0E11101010110E 1E11111111111E 1F10101E10101F 1F10101E101010 0E11101713110F '
    '1111111F111111 0E04040404040E 0702020202120C 11121418141211 1010101010101F 111B1515111111 11111915131111 '
    '0E11111111110E 1E11111E101010 0E11111115120D 1E11111E141211 0F10100E01011E 1F040404040404 1111111111110E '
    '11111111110A04 1111111515150A 11110A040A1111 11110A04040404 1F01020408101F '
    '0E11131519110E 040C040404040E 0E11010204081F 1F02040201110E 02060A121F0202 1F101E0101110E 0608101E11110E '
    '1F010204080808 0E11110E11110E 0E11110F01020C 00000000000000 00000000000C0C 000C0C000C0C00 00000000000C08 0E110102040004 0000001F000000').split()))


FONT = {k: np.array([[(int(v[2 * r:2 * r + 2], 16) >> (4 - c)) & 1 for c in range(5)] for r in range(7)], bool) for k, v in FONT.items()}


def write(img, text, x, y, colour, back=None):
    w = 6 * len(text) + 1
    x = int(np.clip(x, 1, max(1, img.shape[1] - w - 1))); y = int(np.clip(y, 1, img.shape[0] - 10))
    if back is not None:
        img[y:y + 9, x:x + w] = back
    for i, ch in enumerate(text.upper()):
        img[y + 1:y + 8, x + 1 + 6 * i:x + 6 + 6 * i][FONT.get(ch, FONT[' '])] = colour
    return x, y, w


def shrink(img, width, height):
    return img[np.arange(height) * img.shape[0] // height][:, np.arange(width) * img.shape[1] // width]
