import cv2
import numpy as np
from typing import Optional, Tuple
from court_reference import CourtReference

ANGLE_TOL_DEG = 15.0  # Increased from 12.0 for more tolerance
MIN_LINE_LEN = 40  # Reduced from 60 for shorter lines
MIN_H_GAP = 30  # Reduced from 40
MIN_V_GAP = 30  # Reduced from 40


def _segment_to_normal_form(x1: float, y1: float, x2: float, y2: float) -> Tuple[float, float, float]:
    """
    Convert a line segment endpoints to normalized ax + by + c = 0 form.
    """
    a = y1 - y2
    b = x2 - x1
    c = x1 * y2 - x2 * y1
    n = np.hypot(a, b)
    if n == 0:
        return 0.0, 0.0, 0.0
    return a / n, b / n, c / n


def _intersect(l1: Tuple[float, float, float], l2: Tuple[float, float, float]) -> Optional[Tuple[float, float]]:
    """
    Intersection of two lines in ax + by + c = 0 form.
    """
    a1, b1, c1 = l1
    a2, b2, c2 = l2
    det = a1 * b2 - a2 * b1
    if abs(det) < 1e-8:
        return None
    x = (b1 * c2 - b2 * c1) / det
    y = (c1 * a2 - c2 * a1) / det
    return (x, y)


def _classify_lines(segments):
    """
    Separate line segments into near-horizontal and near-vertical groups.
    """
    horizontals = []
    verticals = []
    for x1, y1, x2, y2 in segments:
        dx = x2 - x1
        dy = y2 - y1
        length = np.hypot(dx, dy)
        if length < MIN_LINE_LEN:
            continue
        angle_deg = np.degrees(np.arctan2(dy, dx))  # -180..180
        ang = abs(angle_deg)
        ang = ang if ang <= 90 else 180 - ang
        if ang <= ANGLE_TOL_DEG:
            horizontals.append((x1, y1, x2, y2, length))
        elif (90 - ang) <= ANGLE_TOL_DEG:
            verticals.append((x1, y1, x2, y2, length))
    return horizontals, verticals


def _pick_two_far_apart(lines, axis='y'):
    """
    Pick two lines far apart along given axis using their midpoints.
    """
    if len(lines) < 2:
        return None
    coords = []
    for x1, y1, x2, y2, length in lines:
        mx = 0.5 * (x1 + x2)
        my = 0.5 * (y1 + y2)
        coords.append(((x1, y1, x2, y2), mx, my, length))
    best_pair = None
    best_gap = -1
    for i in range(len(coords)):
        for j in range(i + 1, len(coords)):
            if axis == 'y':
                gap = abs(coords[i][2] - coords[j][2])
            else:
                gap = abs(coords[i][1] - coords[j][1])
            if gap > best_gap:
                best_gap = gap
                best_pair = (coords[i][0], coords[j][0], best_gap)
    return best_pair


def estimate_homography_from_lines(image: np.ndarray):
    """
    Estimate homography (reference -> image) using court line segments when keypoints are insufficient.
    Returns (H, used_lines) where H is 3x3 homography or None, and used_lines is a dict
    with keys 'top','bottom','left','right' mapping to line segments (x1,y1,x2,y2), or None.
    """
    if image is None or image.size == 0:
        return None, None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    # Try multiple Canny thresholds for robustness
    edges = cv2.Canny(gray, 60, 160)
    segments = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=80, minLineLength=MIN_LINE_LEN, maxLineGap=20)
    # If no segments found, try with more lenient parameters
    if segments is None or len(segments) == 0:
        edges = cv2.Canny(gray, 50, 150)
        segments = cv2.HoughLinesP(edges, rho=1, theta=np.pi / 180, threshold=60, minLineLength=MIN_LINE_LEN//2, maxLineGap=30)
    if segments is None or len(segments) == 0:
        return None, None
    segments = [tuple(map(float, s[0])) for s in segments]  # (x1,y1,x2,y2)
    horizontals, verticals = _classify_lines(segments)
    h_pair = _pick_two_far_apart(horizontals, axis='y')
    v_pair = _pick_two_far_apart(verticals, axis='x')
    if h_pair is None or v_pair is None:
        return None, None
    (hx1, hy1, hx2, hy2), (hx3, hy3, hx4, hy4), h_gap = h_pair
    (vx1, vy1, vx2, vy2), (vx3, vy3, vx4, vy4), v_gap = v_pair
    if h_gap < MIN_H_GAP or v_gap < MIN_V_GAP:
        return None, None
    # Determine which horizontal is top/bottom by y
    h1_y = 0.5 * (hy1 + hy2)
    h2_y = 0.5 * (hy3 + hy4)
    top_seg = (hx1, hy1, hx2, hy2) if h1_y < h2_y else (hx3, hy3, hx4, hy4)
    bottom_seg = (hx3, hy3, hx4, hy4) if h1_y < h2_y else (hx1, hy1, hx2, hy2)
    # Determine which vertical is left/right by x
    v1_x = 0.5 * (vx1 + vx2)
    v2_x = 0.5 * (vx3 + vx4)
    left_seg = (vx1, vy1, vx2, vy2) if v1_x < v2_x else (vx3, vy3, vx4, vy4)
    right_seg = (vx3, vy3, vx4, vy4) if v1_x < v2_x else (vx1, vy1, vx2, vy2)
    # Convert to line form
    top_line = _segment_to_normal_form(*top_seg)
    bottom_line = _segment_to_normal_form(*bottom_seg)
    left_line = _segment_to_normal_form(*left_seg)
    right_line = _segment_to_normal_form(*right_seg)
    # Intersections to form corners
    tl = _intersect(top_line, left_line)
    tr = _intersect(top_line, right_line)
    bl = _intersect(bottom_line, left_line)
    br = _intersect(bottom_line, right_line)
    if None in (tl, tr, bl, br):
        return None, None
    img_corners = np.float32([tl, tr, bl, br]).reshape(-1, 1, 2)
    # Reference corners: top-left, top-right, bottom-left, bottom-right
    cref = CourtReference()
    ref_corners = np.float32([
        cref.baseline_top[0],    # top-left
        cref.baseline_top[1],    # top-right
        cref.baseline_bottom[0], # bottom-left
        cref.baseline_bottom[1], # bottom-right
    ]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(ref_corners, img_corners, method=0)
    if H is None or H.shape != (3, 3):
        return None, None
    used = {
        'top': tuple(map(float, top_seg)),
        'bottom': tuple(map(float, bottom_seg)),
        'left': tuple(map(float, left_seg)),
        'right': tuple(map(float, right_seg)),
    }
    return H, used


