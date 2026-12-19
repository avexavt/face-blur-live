#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Live privacy blur (bodycam style): head, hair and face.

The default 'head' shape anchors the mask to detected faces: hair above the
face and a head-width strip down to just below the face box, intersected with
the person segmenter. Hands and arms outside that head area stay sharp; a hand
held directly over the face is blurred together with it. If YuNet finds no
face, the bundled BlazeFace short/full detectors are tried. When no face is
found at all, the top of the largest person silhouette is blurred as a safety
fallback.

The optional 'oval'/'box' shapes keep the older face-only path: YuNet finds the
faces, MediaPipe FaceLandmarker returns the tight face oval on a padded crop
(with an ellipse fallback), a small tracker smooths it and holds it through
brief detection misses. They leave hair visible; 'head' is the privacy default.

Everything runs locally on this machine. For a camera source the processed
image is published to the OBS Virtual Camera automatically, so other apps can
use it as their webcam. Use --no-virtual-camera to turn that off. Video files
can also be published with --virtual-camera.

Controls: Q/ESC quit, B cycles bodycam/gaussian/pixelate, O cycles
head/oval/box.
"""

import argparse
import math
import os
import sys
import threading
import time

os.environ.setdefault('GLOG_minloglevel', '2')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LIBS_DIR = os.path.join(BASE_DIR, 'pylibs')
if os.path.isdir(LIBS_DIR) and LIBS_DIR not in sys.path:
    sys.path.insert(0, LIBS_DIR)

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks.python import vision as mp_vision

try:
    cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_ERROR)
except Exception:
    pass

DEFAULT_MODEL = os.path.join(BASE_DIR, 'models', 'face_landmarker.task')
DEFAULT_DETECTOR = os.path.join(BASE_DIR, 'models', 'face_detection_yunet_2023mar.onnx')
DEFAULT_SEGMENTER = os.path.join(BASE_DIR, 'models', 'selfie_segmenter.tflite')
MODEL_URL = ('https://storage.googleapis.com/mediapipe-models/face_landmarker/'
             'face_landmarker/float16/latest/face_landmarker.task')
SEGMENTER_URL = ('https://storage.googleapis.com/mediapipe-models/image_segmenter/'
                 'selfie_segmenter/float16/latest/selfie_segmenter.tflite')
DEFAULT_FALLBACK_SHORT = os.path.join(BASE_DIR, 'models', 'blaze_face_short_range.tflite')
DEFAULT_FALLBACK_FULL = os.path.join(BASE_DIR, 'models', 'blaze_face_full_range.tflite')
FALLBACK_SHORT_URL = ('https://storage.googleapis.com/mediapipe-models/face_detector/'
                      'blaze_face_short_range/float16/latest/blaze_face_short_range.tflite')
FALLBACK_FULL_URL = ('https://storage.googleapis.com/mediapipe-models/face_detector/'
                     'blaze_face_full_range/float16/latest/blaze_face_full_range.tflite')

# MediaPipe FaceMesh indices that form the face contour (the oval).
FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379,
    378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127,
    162, 21, 54, 103, 67, 109,
]

BLUR_MODES = ('bodycam', 'gaussian', 'pixelate')
SHAPES = ('head', 'oval', 'box')
PRIVACY_FAILSAFE_SECONDS = 0.5


def poly_bbox(poly):
    return (float(poly[:, 0].min()), float(poly[:, 1].min()),
            float(poly[:, 0].max()), float(poly[:, 1].max()))


def bbox_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def xywh_iou(a, b):
    ax2, ay2 = a[0] + a[2], a[1] + a[3]
    bx2, by2 = b[0] + b[2], b[1] + b[3]
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    union = max(0.0, a[2]) * max(0.0, a[3]) + max(0.0, b[2]) * max(0.0, b[3]) - inter
    return inter / union if union > 0.0 else 0.0


def fallback_ellipse(x, y, w, h, grow_x=1.0, grow_y=1.0):
    '''Oval approximation used if the landmarker fails on a detected face.'''
    cx = x + w * 0.5
    cy = y + h * 0.567
    rx = w * 0.5 * grow_x
    ry = h * 0.43 * grow_y
    angles = np.linspace(0.0, 2.0 * math.pi, len(FACE_OVAL), endpoint=False)
    pts = np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=1)
    return pts.astype(np.float32)


def _ray_polygon_extent(poly, center, direction):
    '''Farthest intersection (t) of a ray with a closed polygon.'''
    best = 0.0
    n = len(poly)
    for i in range(n):
        p1 = poly[i]
        p2 = poly[(i + 1) % n]
        sx = float(p2[0] - p1[0])
        sy = float(p2[1] - p1[1])
        qx = float(p1[0] - center[0])
        qy = float(p1[1] - center[1])
        denom = direction[0] * sy - direction[1] * sx
        if abs(denom) < 1e-9:
            continue
        t = (qx * sy - qy * sx) / denom
        u = (qx * direction[1] - qy * direction[0]) / denom
        if t > best and -1e-6 <= u <= 1.0 + 1e-6:
            best = t
    return best


def union_polys(a, b, count=None):
    '''Privacy-first union of an oval and an ellipse, resampled to fixed size.

    The landmarker can return an oval that covers only the frontal part of a
    turned face. Adding the YuNet box ellipse closes that gap. A fixed number of
    points keeps the tracker's smoothing stable from frame to frame.
    '''
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if count is None:
        count = len(FACE_OVAL)
    hull = cv2.convexHull(np.vstack([a, b]).astype(np.float32))
    center = hull.reshape(-1, 2).mean(axis=0)
    angles = np.linspace(0.0, 2.0 * math.pi, count, endpoint=False)
    pts = []
    for angle in angles:
        direction = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32)
        extent = max(_ray_polygon_extent(a, center, direction),
                     _ray_polygon_extent(b, center, direction))
        pts.append(center + direction * extent)
    return np.asarray(pts, dtype=np.float32)


def detect_face_polys(frame, detector, landmarker, width, height):
    '''YuNet finds faces, then FaceLandmarker returns the tight oval for each one.

    The landmarker runs on a padded crop, which lets it see small/distant faces
    that it might miss in the whole frame. The landmark oval is united with the
    YuNet box ellipse: on a turned face the landmarker may cover only the
    frontal part and leave the cheek/ear side sharp. If it fails entirely, a
    slightly enlarged ellipse derived from the box is used. Either way a
    detected face is never left unblurred.
    '''
    if detector is None:
        return []
    detector.setInputSize((width, height))
    _, faces = detector.detect(frame)
    if faces is None or len(faces) == 0:
        return []

    polys = []
    for face in faces:
        x, y, w, h = (float(v) for v in face[:4])
        x = max(0.0, x)
        y = max(0.0, y)
        w = min(w, width - x)
        h = min(h, height - y)
        if w < 8.0 or h < 8.0:
            continue

        # Padded square crop around the detection for the landmarker.
        side = max(w, h) * 1.8
        cx, cy = x + w * 0.5, y + h * 0.5
        x1 = max(0, int(math.floor(cx - side * 0.5)))
        y1 = max(0, int(math.floor(cy - side * 0.5)))
        x2 = min(width, int(math.ceil(cx + side * 0.5)))
        y2 = min(height, int(math.ceil(cy + side * 0.5)))
        crop = frame[y1:y2, x1:x2]

        poly = None
        if crop.size:
            ch, cw = crop.shape[:2]
            rgb = np.ascontiguousarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = landmarker.detect(image)
            if result.face_landmarks:
                best = None
                best_dist = float('inf')
                for lms in result.face_landmarks:
                    if len(lms) <= max(FACE_OVAL):
                        continue
                    pts = np.array([[lms[i].x * cw, lms[i].y * ch] for i in FACE_OVAL],
                                   dtype=np.float32)
                    center = pts.mean(axis=0) + np.array([x1, y1], dtype=np.float32)
                    dist = float((center[0] - cx) ** 2 + (center[1] - cy) ** 2)
                    if dist < best_dist:
                        best_dist = dist
                        best = pts
                if best is not None and best_dist <= (max(w, h) * 0.9) ** 2:
                    land_poly = best + np.array([x1, y1], dtype=np.float32)
                    poly = union_polys(land_poly, fallback_ellipse(x, y, w, h))

        if poly is None:
            poly = fallback_ellipse(x, y, w, h, grow_x=1.2, grow_y=1.1)
        polys.append(poly)
    return polys


def detect_face_boxes(frame, detector, max_width=640):
    '''Fast YuNet pass on a downscaled frame; returns full-res face boxes.

    The head mask does not need landmarks: the face box is only used to cut
    the mask just below the chin. The detector therefore runs at <= 640 px wide.
    '''
    if detector is None:
        return []
    height, width = frame.shape[:2]
    if height <= 0 or width <= 0:
        return []
    scale = 1.0 if width <= max_width else max_width / float(width)
    if scale < 1.0:
        sw = max(1, int(round(width * scale)))
        sh = max(1, int(round(height * scale)))
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    else:
        small = frame
        sw, sh = width, height
    detector.setInputSize((sw, sh))
    _, faces = detector.detect(small)
    boxes = []
    if faces is None:
        return boxes
    inv = 1.0 / scale
    for face in faces:
        x, y, w, h = (float(v) * inv for v in face[:4])
        x = max(0.0, x)
        y = max(0.0, y)
        w = min(w, width - x)
        h = min(h, height - y)
        if w < 8.0 or h < 8.0:
            continue
        boxes.append((x, y, w, h))
    return boxes


def detect_blazeface_fallback(frame, detectors, threshold=0.4):
    '''Fallback face boxes from bundled BlazeFace short/full detectors.

    Only used when YuNet finds no face in the frame. Both models are tried and
    their boxes are merged with simple NMS; this keeps hands covering the face
    from hiding the real face from the privacy mask.
    '''
    if not detectors:
        return []
    height, width = frame.shape[:2]
    rgb = np.ascontiguousarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    candidates = []
    for det in detectors:
        try:
            result = det.detect(image)
        except Exception:
            continue
        for d in result.detections:
            score = float(d.categories[0].score) if d.categories else 0.0
            if score < threshold:
                continue
            b = d.bounding_box
            x = max(0.0, min(float(width - 1), float(b.origin_x)))
            y = max(0.0, min(float(height - 1), float(b.origin_y)))
            w = min(float(b.width), width - x)
            h = min(float(b.height), height - y)
            if w < 8.0 or h < 8.0:
                continue
            candidates.append((x, y, w, h, score))
    candidates.sort(key=lambda item: item[4], reverse=True)
    boxes = []
    for cand in candidates:
        if any(xywh_iou(cand[:4], kept[:4]) >= 0.35 for kept in boxes):
            continue
        boxes.append(cand)
        if len(boxes) >= 5:
            break
    return [tuple(cand[:4]) for cand in boxes]


def load_blaze_detectors(models, threshold):
    '''Loads optional fallback detectors; failures only disable the fallback.'''
    loaded = []
    for path, url in models:
        if not path:
            continue
        if not os.path.exists(path):
            print('BlazeFace fallback model not found: %s' % path)
            print('Download it: %s' % url)
            continue
        prepared, tmp = prepare_model_path(path, 'blazeface_', '.tflite')
        try:
            options = mp_vision.FaceDetectorOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=prepared),
                running_mode=mp_vision.RunningMode.IMAGE,
                min_detection_confidence=threshold,
            )
            detector = mp_vision.FaceDetector.create_from_options(options)
        except Exception as exc:
            remove_file(tmp)
            print('BlazeFace fallback not loaded: %s (%s)' % (path, exc))
            continue
        loaded.append((detector, tmp))
    return loaded


def close_blaze_detectors(loaded):
    for detector, tmp in loaded:
        if detector is not None:
            try:
                detector.close()
            except Exception:
                pass
        remove_file(tmp)


def segment_person_mask(segmenter, frame, max_side=320):
    '''Runs the selfie person segmenter on a small frame.

    The shipped selfie_segmenter.tflite labels the person as class 0 and the
    background as 255. The returned mask is uint8 0/255 at segmenter scale.
    '''
    height, width = frame.shape[:2]
    scale = min(1.0, float(max_side) / float(max(width, height)))
    sw = max(1, int(round(width * scale)))
    sh = max(1, int(round(height * scale)))
    if sw == width and sh == height:
        small = frame
    else:
        small = cv2.resize(frame, (sw, sh), interpolation=cv2.INTER_AREA)
    rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
    result = segmenter.segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    mask = result.category_mask.numpy_view().copy()
    if mask.ndim == 3:
        mask = mask[:, :, 0]
    return ((mask == 0).astype(np.uint8) * 255), (sw, sh)


def build_head_mask(person_small, face_boxes, width, height, fallback=0.65, grow=2,
                    face_width=0.9, face_below=0.10, fallback_min_ratio=0.25):
    '''Turns the person mask into a head/hair mask anchored to detected faces.

    For every face, keep the person pixels in a vertical strip centred on the
    face: from the topmost person pixel in that strip (hair) down to
    (face bottom + face_below * face height). Its half-width is face_width *
    face-box width. The strip is taken from the whole segmentation, not just
    the connected component under the face centre, so hair stays covered even
    when a mask, hand or noisy segmentation splits the hair from the face.
    Hands and arms outside the strips stay sharp; a hand held directly over the
    face is inside the strip and is blurred together with the face.

    Person components not touched by any face strip use the old top-`fallback`
    safety mask, but only when they are at least fallback_min_ratio of the
    largest component. This keeps an isolated hand/arm from being blurred as
    if it were a head. The mask is grown at low resolution so the soft edge
    falls outside the person, never inside the hair.
    '''
    if person_small is None or person_small.size == 0:
        return None
    sh, sw = person_small.shape[:2]
    if not np.any(person_small):
        return None
    kernel = np.ones((3, 3), dtype=np.uint8)
    person_small = cv2.morphologyEx(person_small, cv2.MORPH_CLOSE, kernel)
    if grow > 0:
        person_small = cv2.dilate(person_small, kernel, iterations=int(grow))
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(
        person_small, connectivity=8)
    if count <= 1:
        return None

    largest = 0
    for label in range(1, count):
        area = int(stats[label][4])
        if area >= 16:
            largest = max(largest, area)
    if largest <= 0:
        return None
    no_face_min = max(16, int(round(largest * float(fallback_min_ratio))))

    keep = np.zeros((sh, sw), dtype=np.uint8)
    face_labels = set()
    for x, y, w, h in face_boxes:
        cx_full = x + w * 0.5
        cy_full = y + h * 0.5
        cx = int(round(cx_full * sw / float(width)))
        cy = int(round(cy_full * sh / float(height)))
        if 0 <= cx < sw and 0 <= cy < sh:
            lab = int(labels[cy, cx])
            if lab > 0:
                face_labels.add(lab)
        fw = w * sw / float(width)
        center_x = cx_full * sw / float(width)
        bottom = (y + h * (1.0 + float(face_below))) * sh / float(height)
        x0 = max(0, int(math.floor(center_x - fw * float(face_width))))
        x1 = min(sw, int(math.ceil(center_x + fw * float(face_width))))
        y1 = max(0, min(sh, int(math.ceil(bottom))))
        if x1 <= x0 or y1 <= 0:
            continue
        strip = person_small[:y1, x0:x1]
        if not np.any(strip):
            continue
        keep[:y1, x0:x1] |= strip
        strip_labels = labels[:y1, x0:x1]
        for lab in np.unique(strip_labels[strip > 0]):
            if lab > 0:
                face_labels.add(int(lab))

    for label in range(1, count):
        if label in face_labels:
            continue
        x, y, w, h, area = (int(v) for v in stats[label])
        if area < 16 or area < no_face_min:
            continue
        cut = y + int(round(h * float(fallback)))
        component = labels[y:y + h, x:x + w] == label
        if cut < y + h:
            component[cut - y:, :] = False
        keep[y:y + h, x:x + w][component] = 255
    if not np.any(keep):
        return None
    return cv2.resize(keep, (width, height), interpolation=cv2.INTER_LINEAR)


class FaceTrack:
    __slots__ = ('poly', 'vx', 'vy', 'miss', 'hits')

    def __init__(self, poly):
        self.poly = np.array(poly, dtype=np.float32, copy=True)
        self.vx = 0.0
        self.vy = 0.0
        self.miss = 0
        self.hits = 1

    def shift(self, dx, dy):
        self.poly[:, 0] += dx
        self.poly[:, 1] += dy


class OvalTracker:
    '''Smoothes face-oval polygons and keeps them alive through missed frames.'''

    def __init__(self, max_miss=6, iou_thr=0.2, smooth=0.8, velocity_smooth=0.5):
        self.tracks = []
        self.max_miss = max_miss
        self.iou_thr = iou_thr
        self.smooth = smooth
        self.velocity_smooth = velocity_smooth

    def update(self, polys):
        # Predict motion of existing tracks.
        for tr in self.tracks:
            tr.shift(tr.vx, tr.vy)

        # Greedy matching by bounding-box IoU.
        pairs = []
        for i, tr in enumerate(self.tracks):
            tb = poly_bbox(tr.poly)
            for j, poly in enumerate(polys):
                score = bbox_iou(tb, poly_bbox(poly))
                if score >= self.iou_thr:
                    pairs.append((score, i, j))
        pairs.sort(key=lambda item: item[0], reverse=True)

        used_tracks = set()
        used_dets = set()
        k = self.velocity_smooth
        s = self.smooth
        for _, i, j in pairs:
            if i in used_tracks or j in used_dets:
                continue
            used_tracks.add(i)
            used_dets.add(j)
            tr = self.tracks[i]
            obs = polys[j]

            old_box = poly_bbox(tr.poly)
            new_box = poly_bbox(obs)
            old_cx, old_cy = (old_box[0] + old_box[2]) * 0.5, (old_box[1] + old_box[3]) * 0.5
            new_cx, new_cy = (new_box[0] + new_box[2]) * 0.5, (new_box[1] + new_box[3]) * 0.5
            tr.vx = (1.0 - k) * tr.vx + k * (new_cx - old_cx)
            tr.vy = (1.0 - k) * tr.vy + k * (new_cy - old_cy)

            if obs.shape == tr.poly.shape:
                tr.poly = tr.poly * (1.0 - s) + obs * s
            else:
                tr.poly = np.array(obs, dtype=np.float32, copy=True)
            tr.miss = 0
            tr.hits += 1

        # Age unmatched tracks, drop stale ones.
        alive = []
        for i, tr in enumerate(self.tracks):
            if i not in used_tracks:
                tr.miss += 1
                tr.vx *= 0.8
                tr.vy *= 0.8
            if tr.miss <= self.max_miss:
                alive.append(tr)
        self.tracks = alive

        # Start tracks for new faces.
        for j, poly in enumerate(polys):
            if j not in used_dets:
                self.tracks.append(FaceTrack(poly))

        return [(tr.poly.copy(), tr.miss) for tr in self.tracks]


def make_mask(poly, shape, margin, feather, width, height):
    '''Returns (roi box, uint8 mask) for one face.'''
    if shape == 'box':
        x1, y1, x2, y2 = poly_bbox(poly)
        cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
        hw = (x2 - x1) * 0.5 * (1.0 + margin)
        hh = (y2 - y1) * 0.5 * (1.0 + margin)
        pts = np.array([[cx - hw, cy - hh], [cx + hw, cy - hh],
                        [cx + hw, cy + hh], [cx - hw, cy + hh]], dtype=np.float32)
    else:
        center = poly.mean(axis=0)
        pts = center + (poly - center) * (1.0 + margin)

    pad = max(2, int(math.ceil(feather * 0.5)) + 1)
    bx1 = max(0, int(math.floor(float(pts[:, 0].min()))) - pad)
    by1 = max(0, int(math.floor(float(pts[:, 1].min()))) - pad)
    bx2 = min(width, int(math.ceil(float(pts[:, 0].max()))) + pad)
    by2 = min(height, int(math.ceil(float(pts[:, 1].max()))) + pad)
    if bx2 - bx1 < 2 or by2 - by1 < 2:
        return None

    mask = np.zeros((by2 - by1, bx2 - bx1), dtype=np.uint8)
    local = np.round(pts - np.array([bx1, by1], dtype=np.float32)).astype(np.int32)
    cv2.fillPoly(mask, [local], 255)
    if feather and feather > 1:
        f = int(feather) | 1
        if f > 1:
            mask = cv2.GaussianBlur(mask, (f, f), 0)
    return (bx1, by1, bx2, by2), mask


def pixelate_roi(roi, block):
    block = max(2, int(block))
    h, w = roi.shape[:2]
    bw = max(1, w // block)
    bh = max(1, h // block)
    small = cv2.resize(roi, (bw, bh), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST), w / bw, h / bh


def bodycam_mosaic(roi, block, frame_index):
    '''Animated square mosaic: the block grid jumps and bands tear sideways.'''
    tile, cell_w, cell_h = pixelate_roi(roi, block)
    # Real bodycam footage has soft macroblocks, not razor-sharp pixel edges.
    sigma = max(0.8, min(2.0, int(block) * 0.05))
    tile = cv2.GaussianBlur(tile, (0, 0), sigmaX=sigma, sigmaY=sigma)
    tick = int(frame_index) // 4
    if tick <= 0:
        return tile

    rng = np.random.default_rng(tick)
    dx = int(rng.integers(0, max(1, int(round(cell_w)))))
    dy = int(rng.integers(0, max(1, int(round(cell_h)))))
    out = np.roll(tile, (dy, dx), axis=(0, 1))

    if tick % 2 == 0:
        h, w = out.shape[:2]
        ch = max(2, int(round(cell_h)))
        cw = max(2, int(round(cell_w)))
        for _ in range(int(rng.integers(1, 3))):
            band_h = min(h, ch * int(rng.integers(1, 3)))
            y0 = int(rng.integers(0, max(1, h - band_h + 1)))
            shift = int(rng.integers(-cw, cw + 1))
            if shift:
                out[y0:y0 + band_h] = np.roll(out[y0:y0 + band_h], shift, axis=1)
    return out


def strong_blur(roi, mode, strength, frame_index=0):
    if mode == 'pixelate':
        return pixelate_roi(roi, strength)[0]
    if mode == 'bodycam':
        return bodycam_mosaic(roi, strength, frame_index)
    k = max(3, int(strength))
    sigma = max(2.0, k / 5.0)
    h, w = roi.shape[:2]
    # Very strong Gaussian blur is visually identical to blurring a reduced
    # copy, but full-resolution sigma=16 costs tens of milliseconds. Do the
    # expensive kernel on a small image and scale the result back up.
    if sigma >= 6.0 and min(h, w) >= 8:
        factor = max(2, int(round(sigma / 4.0)))
        sw = max(1, w // factor)
        sh = max(1, h // factor)
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), sigmaX=sigma / factor,
                                 sigmaY=sigma / factor)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(roi, (0, 0), sigmaX=sigma, sigmaY=sigma)


def blur_masked(frame, box, mask, mode, strength, frame_index=0):
    x1, y1, x2, y2 = box
    roi = frame[y1:y2, x1:x2]
    if roi.size == 0:
        return
    blurred = strong_blur(roi, mode, strength, frame_index)
    alpha = mask.astype(np.float32) / 255.0
    if hasattr(cv2, 'blendLinear'):
        # blendLinear applies weights to src1/src2, so original gets (1-a).
        out = cv2.blendLinear(roi, blurred, 1.0 - alpha, alpha)
    else:
        a = alpha[:, :, None]
        out = roi.astype(np.float32) * (1.0 - a) + blurred.astype(np.float32) * a
        out = np.clip(out, 0.0, 255.0).astype(np.uint8)
    frame[y1:y2, x1:x2] = out


def parse_args():
    p = argparse.ArgumentParser(description='Live head/hair/face blur (bodycam style)')
    p.add_argument('--source', default='0', help='camera index (0, 1...) or video file path')
    p.add_argument('--model', default=DEFAULT_MODEL, help='MediaPipe face_landmarker.task path')
    p.add_argument('--detector-model', default=DEFAULT_DETECTOR,
                   help='OpenCV YuNet face detector model path')
    p.add_argument('--fallback-short-model', default=DEFAULT_FALLBACK_SHORT,
                   help='BlazeFace short-range fallback model (head shape)')
    p.add_argument('--fallback-full-model', default=DEFAULT_FALLBACK_FULL,
                   help='BlazeFace full-range fallback model (head shape)')
    p.add_argument('--face-fallback', dest='face_fallback', action='store_true', default=True,
                   help='try BlazeFace when YuNet finds no face in head mode')
    p.add_argument('--no-face-fallback', dest='face_fallback', action='store_false',
                   help='disable the BlazeFace face-detection fallback')
    p.add_argument('--fallback-threshold', type=float, default=0.4,
                   help='minimum BlazeFace fallback score')
    p.add_argument('--segmenter-model', default=DEFAULT_SEGMENTER,
                   help='MediaPipe selfie_segmenter.tflite path (head shape)')
    p.add_argument('--shape', choices=list(SHAPES), default='head',
                   help='head = hair/face only (default); oval/box = face only')
    p.add_argument('--mode', choices=list(BLUR_MODES), default='bodycam',
                   help='bodycam = animated square mosaic, gaussian = smooth blur, pixelate = static mosaic')
    p.add_argument('--strength', type=int, default=None,
                   help='Gaussian strength (default 81; sigma = strength / 5)')
    p.add_argument('--pixel-size', type=int, default=None,
                   help='mosaic block size in pixels (default 28)')
    p.add_argument('--margin', type=float, default=0.08,
                   help='expand the oval by this fraction of its size (privacy margin)')
    p.add_argument('--feather', type=int, default=9, help='mask edge feather in pixels')
    p.add_argument('--threshold', type=float, default=0.6, help='face detection score threshold')
    p.add_argument('--landmark-threshold', type=float, default=0.5,
                   help='FaceLandmarker detection score threshold (on crops)')
    p.add_argument('--output', default='', help='optional path to save result video')
    p.add_argument('--no-display', action='store_true', help='process without showing a window')
    p.add_argument('--no-mirror', action='store_true', help='do not mirror camera image')
    p.add_argument('--virtual-camera', dest='virtual_camera', action='store_true', default=None,
                   help='publish to the virtual camera (default: on for camera sources)')
    p.add_argument('--no-virtual-camera', dest='virtual_camera', action='store_false', default=None,
                   help='do not publish to the virtual camera')
    p.add_argument('--frames', type=int, default=0, help='stop after N frames (0 = unlimited)')
    p.add_argument('--detect-every', type=int, default=1,
                   help='oval/box: run the landmarker once per N frames; tracker fills gaps')
    p.add_argument('--width', type=int, default=1280, help='camera capture width')
    p.add_argument('--height', type=int, default=720, help='camera capture height')
    p.add_argument('--fps', type=float, default=60.0,
                   help='requested camera FPS (0 = leave the camera default)')
    p.add_argument('--fourcc', default='MJPG',
                   help='camera codec FOURCC (MJPG for 720p60; empty = leave default)')
    p.add_argument('--segment-size', type=int, default=256,
                   help='longer side of the frame used by the head segmenter')
    p.add_argument('--face-detect-width', type=int, default=640,
                   help='YuNet input width in head mode (smaller = faster)')
    p.add_argument('--head-fallback', type=float, default=0.65,
                   help='top part of a person WITHOUT a detected face to mask (0..1)')
    p.add_argument('--head-width', type=float, default=0.9,
                   help='head strip half-width, as a multiple of the face box width')
    p.add_argument('--head-chin', type=float, default=0.10,
                   help='fraction of face-box height masked below the face box')
    p.add_argument('--head-grow', type=int, default=2,
                   help='dilate the person mask at low resolution before blurring')
    return p.parse_args()


def fourcc_text(value):
    try:
        value = int(value)
    except (TypeError, ValueError):
        return '----'
    if value <= 0:
        return '----'
    out = []
    for shift in (0, 8, 16, 24):
        ch = chr((value >> shift) & 0xFF)
        out.append(ch if 32 <= ord(ch) < 127 else '?')
    return ''.join(out)


def camera_info(cap):
    try:
        width = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH))))
        height = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
    except (TypeError, ValueError):
        width, height, fps = 0, 0, 0.0
    if fps != fps or fps <= 0.0:
        fps = 0.0
    return {'width': width, 'height': height, 'fps': fps,
            'fourcc': fourcc_text(cap.get(cv2.CAP_PROP_FOURCC))}


def open_camera(index):
    if sys.platform.startswith('win'):
        cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def apply_camera_format(cap, width, height, fps, fourcc):
    # Size and FPS first, FOURCC last. With DirectShow, changing the resolution
    # re-selects the default media type, so setting MJPG too early is undone
    # and the C922 silently falls back to uncompressed YUY2 at ~10 fps.
    if width > 0:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height > 0:
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if fps > 0:
        cap.set(cv2.CAP_PROP_FPS, float(fps))
    if fourcc:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))


def open_source(src, args):
    is_camera = src.isdigit()
    if is_camera:
        index = int(src)
        target_fps = float(args.fps) if args.fps and args.fps > 0 else 0.0
        candidates = []

        def add_candidate(w, h):
            w, h = int(w), int(h)
            if w > 0 and h > 0 and (w, h) not in candidates:
                candidates.append((w, h))

        add_candidate(args.width, args.height)
        if target_fps >= 50.0:
            # Ask for 60 fps at the requested size first; if the webcam cannot
            # do it there, try the usual 60 fps modes rather than silently
            # falling back to 30 fps. The final format is printed at startup.
            for w, h in ((1280, 720), (640, 480), (640, 360)):
                add_candidate(w, h)
        if not candidates:
            candidates.append((0, 0))

        best = None
        for w, h in candidates:
            cap = open_camera(index)
            if not cap.isOpened():
                cap.release()
                continue
            apply_camera_format(cap, w, h, target_fps, args.fourcc)
            info = camera_info(cap)
            codec_ok = (not args.fourcc or info['fourcc'] == args.fourcc)
            good = (codec_ok and
                    (target_fps <= 0.0 or info['fps'] <= 0.0 or
                     info['fps'] >= target_fps * 0.9))
            score = (codec_ok, info['fps'], info['width'] * info['height'])
            if best is None or score > best[0]:
                if best is not None:
                    best[1].release()
                best = (score, cap, info)
            else:
                cap.release()
            if good:
                break
        if best is None:
            sys.exit(
                'Cannot open camera %d. Close other apps or other Face Blur windows '
                'that may be using the camera, then try again.' % index)
        cap, info = best[1], best[2]
        if target_fps > 0 and info['fps'] > 0 and info['fps'] < target_fps * 0.9:
            print('Warning: camera reports %.1f fps (wanted %.1f). The capture mode may not support it.' % (
                info['fps'], target_fps))
        return cap, True, info

    if not os.path.exists(src):
        sys.exit('Source not found: %s' % src)
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        sys.exit('Cannot open source: %s' % src)
    return cap, False, None


def prepare_model_path(path, prefix='model_', suffix=''):
    '''MediaPipe/OpenCV C++ loaders choke on non-ASCII absolute paths on Windows.'''
    if not path.isascii():
        rel = os.path.relpath(path, os.getcwd())
        if rel.isascii() and os.path.exists(rel):
            return rel, None
        import shutil
        import tempfile

        fd, tmp = tempfile.mkstemp(prefix=prefix, suffix=suffix)
        os.close(fd)
        shutil.copyfile(path, tmp)
        return tmp, tmp
    return path, None


def remove_file(path):
    if not path:
        return
    try:
        os.remove(path)
    except OSError:
        pass


class CameraGrabber(threading.Thread):
    '''Continuously reads the camera and keeps only the latest frame.

    Processing runs in the main thread, so a slow frame does not make the
    camera queue grow: the next iteration always takes the newest available
    frame. This removes the capture wait from the processing budget and keeps
    the virtual camera close to the camera's own frame rate.
    '''

    def __init__(self, cap):
        super().__init__(daemon=True)
        self.cap = cap
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stopped = False
        self._done = False
        self.error = None

    def run(self):
        while True:
            with self._cond:
                if self._stopped:
                    return
            ok, frame = self.cap.read()
            if not ok or frame is None:
                with self._cond:
                    self.error = 'capture failed'
                    self._done = True
                    self._cond.notify_all()
                return
            with self._cond:
                self._frame = frame
                self._seq += 1
                self._cond.notify_all()

    def stop(self):
        with self._cond:
            self._stopped = True
            self._cond.notify_all()

    def latest(self, last_seq, timeout=1.0):
        deadline = time.monotonic() + timeout
        with self._cond:
            while (self._seq == last_seq and not self._done and
                   not self._stopped):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(remaining)
            if self._seq == last_seq:
                return None, last_seq
            return self._frame, self._seq


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        try:
            sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        except Exception:
            pass
    args = parse_args()

    gauss_strength = args.strength if args.strength is not None else 81
    if args.pixel_size is not None:
        pixel_size = args.pixel_size
    elif args.strength is not None and args.mode in ('pixelate', 'bodycam'):
        pixel_size = args.strength
    else:
        pixel_size = 28
    if gauss_strength < 3:
        sys.exit('--strength must be >= 3')
    if pixel_size < 2:
        sys.exit('--pixel-size must be >= 2')
    if args.margin < 0.0:
        sys.exit('--margin must be >= 0')
    if args.fps < 0.0:
        sys.exit('--fps must be >= 0')
    if args.fourcc and len(args.fourcc) != 4:
        sys.exit('--fourcc must be exactly 4 characters, e.g. MJPG')
    if args.fourcc:
        args.fourcc = args.fourcc.upper()
    if not (0.0 < args.head_fallback <= 1.0):
        sys.exit('--head-fallback must be in (0, 1]')
    if not (0.25 <= args.head_width <= 3.0):
        sys.exit('--head-width must be in [0.25, 3.0]')
    if not (0.0 <= args.head_chin <= 1.0):
        sys.exit('--head-chin must be in [0, 1]')
    if not (0.0 <= args.fallback_threshold <= 1.0):
        sys.exit('--fallback-threshold must be in [0, 1]')
    if args.head_grow < 0:
        sys.exit('--head-grow must be >= 0')
    if args.segment_size < 64:
        sys.exit('--segment-size must be >= 64')
    if args.face_detect_width < 96:
        sys.exit('--face-detect-width must be >= 96')

    if not os.path.exists(args.model):
        sys.exit('Face landmarker model not found: %s\nDownload it: %s' % (args.model, MODEL_URL))
    if not os.path.exists(args.detector_model):
        sys.exit('YuNet detector model not found: %s' % args.detector_model)
    if not os.path.exists(args.segmenter_model):
        sys.exit('Selfie segmenter model not found: %s\nDownload it: %s' % (
            args.segmenter_model, SEGMENTER_URL))

    cap, is_camera, cam_info = open_source(args.source, args)
    ok, frame = cap.read()
    if not ok or frame is None:
        cap.release()
        sys.exit('Cannot read a frame from source: %s' % args.source)

    height, width = frame.shape[:2]
    model_path, tmp_model = prepare_model_path(args.model, 'face_landmarker_', '.task')
    detector_path, tmp_detector = prepare_model_path(args.detector_model, 'yunet_', '.onnx')
    segmenter_path, tmp_segmenter = prepare_model_path(
        args.segmenter_model, 'selfie_segmenter_', '.tflite')
    detector = None
    landmarker = None
    segmenter = None
    try:
        detector = cv2.FaceDetectorYN.create(
            detector_path, '', (width, height),
            score_threshold=args.threshold, nms_threshold=0.3, top_k=5000)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=model_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_faces=3,
            min_face_detection_confidence=args.landmark_threshold,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        segmenter_options = mp_vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=segmenter_path),
            running_mode=mp_vision.RunningMode.IMAGE,
            output_category_mask=True,
            output_confidence_masks=False,
        )
        segmenter = mp_vision.ImageSegmenter.create_from_options(segmenter_options)
    except Exception as exc:
        cap.release()
        if landmarker is not None:
            landmarker.close()
        if segmenter is not None:
            segmenter.close()
        remove_file(tmp_model)
        remove_file(tmp_detector)
        remove_file(tmp_segmenter)
        sys.exit('Cannot load models: %s' % exc)

    fallback_loaded = []
    if args.face_fallback:
        fallback_loaded = load_blaze_detectors([
            (args.fallback_short_model, FALLBACK_SHORT_URL),
            (args.fallback_full_model, FALLBACK_FULL_URL),
        ], args.fallback_threshold)
    fallback_detectors = [item[0] for item in fallback_loaded]

    tracker = OvalTracker()

    writer = None
    if args.output:
        out_fps = cap.get(cv2.CAP_PROP_FPS)
        if not out_fps or out_fps != out_fps or out_fps <= 0 or out_fps > 240:
            out_fps = 30.0
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(args.output, fourcc, out_fps, (width, height))
        if not writer.isOpened():
            close_blaze_detectors(fallback_loaded)
            landmarker.close()
            segmenter.close()
            cap.release()
            remove_file(tmp_model)
            remove_file(tmp_detector)
            remove_file(tmp_segmenter)
            sys.exit('Cannot open output writer: %s' % args.output)
        print('Recording to %s (%.1f fps)' % (args.output, out_fps))

    mirror = is_camera and not args.no_mirror
    mode = args.mode
    shape = args.shape
    window = 'Privacy Blur - virtual camera (Q quit, B blur, O head/oval/box)'
    if not args.no_display:
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window, min(width, 1280), min(height, 720))

    print('Source: %s' % args.source)
    if is_camera and cam_info is not None:
        print('Camera: %dx%d @ %.1f fps (%s), requested %dx%d @ %.1f fps (%s)' % (
            cam_info['width'], cam_info['height'], cam_info['fps'], cam_info['fourcc'],
            args.width, args.height, args.fps, args.fourcc or 'default'))
    print('Controls: Q/ESC quit, B cycles bodycam/gaussian/pixelate, O cycles head/oval/box')
    print('Shape: %s | mode: %s | gaussian strength %d | pixel size %d | face margin %.2f' % (
        shape, mode, gauss_strength, pixel_size, args.margin))
    fallback_text = 'off'
    if args.face_fallback:
        fallback_text = '%d model(s), score >= %.2f' % (
            len(fallback_detectors), args.fallback_threshold)
    print('Head: segmenter %d px | YuNet %d px | BlazeFace fallback %s | face width x%.2f | chin +%.2f | no-face top %.2f | grow %d' % (
        args.segment_size, args.face_detect_width, fallback_text,
        args.head_width, args.head_chin, args.head_fallback, args.head_grow))

    if args.shape != 'head':
        print('Note: oval/box mask only the face; hair and the rest of the head stay visible.')

    virtual_camera_on = args.virtual_camera if args.virtual_camera is not None else is_camera
    vcam = None
    vcam_width = width
    vcam_height = height
    vcam_fps = 0.0
    if virtual_camera_on:
        if is_camera and cam_info is not None and cam_info.get('fps', 0.0) > 0:
            vcam_fps = float(cam_info['fps'])
        else:
            try:
                vcam_fps = float(cap.get(cv2.CAP_PROP_FPS))
            except (TypeError, ValueError):
                vcam_fps = 0.0
        if not vcam_fps or vcam_fps != vcam_fps or vcam_fps <= 0:
            vcam_fps = float(args.fps) if args.fps > 0 else 30.0
        vcam_fps = min(max(vcam_fps, 1.0), 120.0)
        try:
            import pyvirtualcam
            vcam = pyvirtualcam.Camera(
                width=width, height=height, fps=vcam_fps,
                fmt=pyvirtualcam.PixelFormat.BGR, print_fps=False)
        except Exception as exc:
            print('Virtual camera: unavailable (%s)' % exc)
        else:
            vcam_width, vcam_height = width, height
            print('Virtual camera: %s | %.1f fps | %dx%d' % (
                vcam.device, vcam_fps, width, height))
            print('Select "%s" in the app that needs the camera.' % vcam.device)

    started = time.perf_counter()
    processed = 0
    frames_with_faces = 0
    detect_every = max(1, args.detect_every)
    detect_counter = 0
    person_seen = 0.0
    grabber = None
    last_seq = 0
    if is_camera:
        grabber = CameraGrabber(cap)
        grabber.start()
        fresh, last_seq = grabber.latest(0, timeout=2.0)
        if fresh is not None:
            frame = fresh
        else:
            last_seq = 0
    try:
        while True:
            if frame is None:
                break
            if args.frames and processed >= args.frames:
                break
            processed += 1
            if mirror:
                frame = cv2.flip(frame, 1)
            height, width = frame.shape[:2]
            value = gauss_strength if mode == 'gaussian' else pixel_size

            if shape == 'head':
                # Head/hair mask anchored to faces. YuNet is tried first;
                # BlazeFace short/full stand in when YuNet misses an occluded
                # face. A frame without any face uses the top-of-person
                # fallback below as a privacy safety net.
                face_boxes = detect_face_boxes(frame, detector, args.face_detect_width)
                if not face_boxes and fallback_detectors:
                    face_boxes = detect_blazeface_fallback(
                        frame, fallback_detectors, args.fallback_threshold)
                n_faces = len(face_boxes)
                if n_faces:
                    frames_with_faces += 1
                person_small, _segment_shape = segment_person_mask(
                    segmenter, frame, args.segment_size)
                segment_time = time.perf_counter()
                if np.any(person_small):
                    person_seen = segment_time
                    head_mask = build_head_mask(
                        person_small, face_boxes, width, height,
                        args.head_fallback, args.head_grow,
                        args.head_width, args.head_chin)
                else:
                    head_mask = None
                    # A momentary empty segmentation must not expose the face
                    # or hair. Blur the whole frame briefly if a face is still
                    # detected or a person was present just before.
                    if face_boxes or (person_seen and
                                      segment_time - person_seen <= PRIVACY_FAILSAFE_SECONDS):
                        head_mask = np.full((height, width), 255, dtype=np.uint8)
                if head_mask is not None:
                    bx, by, bw, bh = cv2.boundingRect(head_mask)
                    if bw > 1 and bh > 1:
                        x1, y1 = max(0, bx), max(0, by)
                        x2, y2 = min(width, bx + bw), min(height, by + bh)
                        if x2 > x1 and y2 > y1:
                            blur_masked(frame, (x1, y1, x2, y2),
                                        head_mask[y1:y2, x1:x2],
                                        mode, value, processed)
            else:
                polys = []
                if detect_counter % detect_every == 0:
                    polys = detect_face_polys(frame, detector, landmarker, width, height)
                detect_counter += 1

                tracked = tracker.update(polys)
                n_faces = len(tracked)
                if n_faces:
                    frames_with_faces += 1
                for poly, miss in tracked:
                    margin = args.margin + min(miss, 5) * 0.015
                    made = make_mask(poly, shape, margin, args.feather, width, height)
                    if made is None:
                        continue
                    box, mask = made
                    blur_masked(frame, box, mask, mode, value, processed)

            if vcam is not None:
                try:
                    if frame.shape[0] != vcam_height or frame.shape[1] != vcam_width:
                        vcam.send(cv2.resize(
                            frame, (vcam_width, vcam_height),
                            interpolation=cv2.INTER_AREA))
                    else:
                        vcam.send(frame)
                except Exception as exc:
                    print('Virtual camera stopped: %s' % exc)
                    try:
                        vcam.close()
                    except Exception:
                        pass
                    vcam = None
            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow(window, frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (27, ord('q'), ord('Q')):
                    break
                if key in (ord('b'), ord('B')):
                    mode = BLUR_MODES[(BLUR_MODES.index(mode) + 1) % len(BLUR_MODES)]
                    print('Blur mode:', mode)
                if key in (ord('o'), ord('O')):
                    previous_shape = shape
                    shape = SHAPES[(SHAPES.index(shape) + 1) % len(SHAPES)]
                    if previous_shape == 'head' and shape != 'head':
                        tracker.tracks = []
                    detect_counter = 0
                    print('Mask shape:', shape)
                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        break
                except cv2.error:
                    break

            if args.frames and processed >= args.frames:
                break
            if grabber is not None:
                frame, last_seq = grabber.latest(last_seq, timeout=1.0)
                if frame is None:
                    break
            else:
                ok, frame = cap.read()
                if not ok:
                    break
    except KeyboardInterrupt:
        pass
    finally:
        if vcam is not None:
            vcam.close()
        if grabber is not None:
            grabber.stop()
            grabber.join(timeout=1.0)
        cap.release()
        close_blaze_detectors(fallback_loaded)
        if writer is not None:
            writer.release()
        if landmarker is not None:
            landmarker.close()
        if segmenter is not None:
            segmenter.close()
        if not args.no_display:
            cv2.destroyAllWindows()
        remove_file(tmp_model)
        remove_file(tmp_detector)
        remove_file(tmp_segmenter)
        elapsed = max(1e-6, time.perf_counter() - started)
        print('Processed %d frames in %.1f s (%.1f fps), frames with faces: %d' % (
            processed, elapsed, processed / elapsed, frames_with_faces))
        print('Stopped.')


if __name__ == '__main__':
    main()
