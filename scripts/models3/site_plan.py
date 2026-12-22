"""Plan outlines (model frame, metres) shared by ground.py and scripts/make_terrain.py. Pure data, no imports.

Everything here was traced from the video, except the last road point (see ROAD)."""

PAD = [
    (-113, 109),
    (-98.6, 49),
    (-80.5, 20),
    (-66.5, 4),
    (-53.5, -14),
    (-36.3, -43),
    (-24, -61),
    (-19, -56.2),
    (-12.5, -49),
    (-4, -46.6),
    (5.4, -47.2),
    (14.4, -52.2),
    (18, -58),
    (25.8, -50.5),
    (39, -35.8),
    (49, -20),
    (58.3, -12),
    (71.8, 6),
    (93, 44),
    (115, 76),
    (140, 88),
    (180, 98),
    (240, 110),
    (240, 196),
    (100, 178),
    (41, 167.5),
    (-24, 154),
    (-107, 108),
]
# pad edges (index of the first corner) that end in a retaining kerb; 6-11 is the drive-down ramp
KERBED = (1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18)
RAMP = (6, 7, 8, 9, 10, 11)

# The last point was (900, 340), about 200 m out to sea. It is never in frame, so it was not traced from the
# video. It now stops on the same line where the pavement opens on to the beach in NAIP 2024 (+-15 m).
ROAD = [
    (-420, -95),
    (-230, 58),
    (-130, 118),
    (-20, 170),
    (95, 196),
    (260, 224),
    (420, 250),
    (650, 293.125),
]
FENCE = [(1.6, -104), (13, -119), (25, -137), (37.5, -154), (47, -169), (60, -190)]
LOT = [
    (-48.9, 185.7),
    (-42, 168.5),
    (-22.5, 175),
    (-4, 186),
    (-8.5, 198.6),
    (-13.6, 213.2),
    (-21.4, 225.7),
    (-31.0, 236.3),
    (-62.6, 226.0),
    (-67.4, 218.2),
    (-65.8, 210.0),
]
