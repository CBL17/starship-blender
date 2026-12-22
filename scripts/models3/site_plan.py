"""Plan outlines (model frame, metres) shared by ground.py and scripts/make_terrain.py. Pure data, no imports.

Traced from the video, except the road and what borders on it (see ROAD)."""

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
    (-4, 157.9),
    (-20, 153),
    (-38, 146.5),
    (-107, 108),
]
# pad edges (index of the first corner) that end in a retaining kerb; 6-11 is the drive-down ramp
KERBED = (1, 2, 3, 4, 5, 12, 13, 14, 15, 16, 17, 18)
RAMP = (6, 7, 8, 9, 10, 11)

# Centre line; the painted wall hides the road in the video. Directions and bends: NOAA aerial of early 2026,
# fitted to the video on the Pad 2 farm (+-2 m). From x = 121 it runs parallel to the pump farm's tank row,
# just outside the pavement seen in aerial photos of 7 and 13 December 2026 (+-1.5 m). Beside the painted wall
# it keeps clear of the wall as traced, up to 2 m further north than measured. The first two points only shape
# the terrain; the last is where the pavement opens on to the beach in NAIP 2024 (+-15 m).
ROAD = [
    (-288.2, -108.7),
    (-191.4, 50.8),
    (-141.2, 96.7),
    (-122.4, 111.4),
    (-103.6, 121.8),
    (-84.7, 131.8),
    (-65.8, 139.7),
    (-46.2, 148.8),
    (-34, 154.1),
    (-21.6, 158.2),
    (-5.2, 163.2),
    (40, 173.4),
    (121.3, 195),
    (431.5, 260.4),
    (650, 306.4),
]
FENCE = [(1.6, -104), (13, -119), (25, -137), (37.5, -154), (47, -169), (60, -190)]
LOT = [
    (-48.9, 185.7),
    (-43.5, 155.4),  # driveway down to the road: aerial
    (-20, 164.1),
    (-4, 186),
    (-8.5, 198.6),
    (-13.6, 213.2),
    (-21.4, 225.7),
    (-31.0, 236.3),
    (-62.6, 226.0),
    (-67.4, 218.2),
    (-65.8, 210.0),
]
