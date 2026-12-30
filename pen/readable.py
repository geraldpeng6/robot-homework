"""Readable version of play.py. Both return the same angles on every tick."""
# One row per joint, one column per pose. Angle in radians = value / 36 - 2.
# Column 1 (counting from 0) is also held still while the pen settles in the weak range.
TABLE = [
    [64, 101, 93, 121, 108, 82, 104, 80],
    [60, 67, 82, 83, 87, 107, 74, 71],
    [64, 51, 49, 66, 45, 64, 51, 34],
    [66, 49, 48, 48, 43, 52, 69, 62],
    [63, 53, 66, 77, 90, 77, 73, 42],
    [47, 60, 50, 55, 51, 49, 44, 48],
    [68, 87, 56, 48, 59, 79, 87, 69],
    [45, 42, 57, 87, 49, 43, 51, 66],
    [63, 57, 52, 48, 42, 57, 61, 54],
    [75, 83, 96, 122, 99, 102, 98, 84],
    [67, 61, 60, 84, 86, 72, 75, 81],
    [57, 43, 63, 67, 37, 47, 47, 62],
    [68, 47, 71, 41, 38, 56, 52, 52],
    [101, 100, 71, 93, 85, 69, 94, 103],
    [83, 93, 76, 72, 57, 72, 72, 78],
    [64, 53, 48, 63, 52, 19, 57, 52],
    [54, 63, 52, 58, 44, 47, 59, 58],
    [54, 14, 21, 42, 47, 40, 35, 40],
    [53, 53, 52, 47, 71, 68, 38, 51],
    [78, 103, 93, 98, 90, 78, 97, 80],
    [54, 37, 66, 66, 45, 80, 74, 67],
    [38, 4, 22, 26, 73, 77, 74, 79],
]

def play(eye):
    x, y, z, a, b, c = eye                      # encoded pen center, pen axis, both in the palm frame
    weak = -0.88 < b / a < 0                     # pen heading about 139 to 180 degrees; its two ends look the same
    if weak:
        start = 1                               # start the loop at pose 1
    else:
        yaw = (((b + 1j * a) ** 2) ** 0.1).imag  # heading, the same for both ends of the pen
        start = 19.7*x-23*z-4.4*y+10.8*yaw+10.35
    loop = [[row[int(i / 7 + start) % 8] / 36 - 2 for row in TABLE] for i in range(56)]
    intro = loop[:1] * 31 if weak else []       # hold for 31 ticks
    return intro, loop
