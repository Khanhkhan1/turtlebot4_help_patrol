"""Body gestures from COCO-17 keypoints over time (no ROS).

    raise_hand  one wrist above the shoulders (upright) or above the rest of the body (on the
                floor), held for >= hold_s; as an answer the hand has to go up after the question
    wave        a raised forearm whose wrist swings left-right around the elbow, >= 3 direction
                changes of sufficient amplitude within window_s

Keypoints: array (17, 3) of (u, v, score) in pixels; v grows downwards.
"""
from collections import deque

import numpy as np

NOSE, L_SH, R_SH, L_EL, R_EL, L_WR, R_WR, L_HIP, R_HIP = 0, 5, 6, 7, 8, 9, 10, 11, 12
MIN_SCORE = 0.35


def _ok(k, i):
    return k[i, 2] >= MIN_SCORE


def body_scale(k, bbox=None):
    """A length in pixels to normalise thresholds: shoulder width or torso length, else box height."""
    if _ok(k, L_SH) and _ok(k, R_SH):
        sw = float(np.linalg.norm(k[L_SH, :2] - k[R_SH, :2]))
        if sw > 4:
            return sw
    for sh, hp in ((L_SH, L_HIP), (R_SH, R_HIP)):
        if _ok(k, sh) and _ok(k, hp):
            return 0.6 * float(np.linalg.norm(k[sh, :2] - k[hp, :2]))
    if bbox is not None:
        return 0.25 * float(bbox[3] - bbox[1])
    return 20.0


def raised_wrists(k, posture="normal", bbox=None):
    """Which wrists (left, right) are raised in this frame."""
    k = np.asarray(k, float).reshape(17, 3)
    s = body_scale(k, bbox)
    out = []
    for wr, el in ((L_WR, L_EL), (R_WR, R_EL)):
        if not _ok(k, wr):
            out.append(False)
            continue
        if posture == "normal":
            shoulders = [k[i, 1] for i in (L_SH, R_SH) if _ok(k, i)]
            if not shoulders:
                out.append(False)
                continue
            out.append(k[wr, 1] < min(shoulders) - 0.3 * s)
        else:
            # on the floor the body is low and wide: the wrist must stick up above every other
            # visible keypoint by a margin
            others = [k[i, 1] for i in range(17) if i not in (L_WR, R_WR, L_EL, R_EL) and _ok(k, i)]
            if not others:
                out.append(False)
                continue
            out.append(k[wr, 1] < min(others) - 0.5 * s)
    return out


class GestureTracker:
    """Per-person history of keypoints -> current gesture."""

    # min_swings / window_s / still_range were set from webcam trials of real people (TN5): a calling
    # wave is often slow (about one back-and-forth per second), and a hand that is still moving
    # sideways is not yet a "raised hand"
    # rise_min: after a question the wrist must really move up (in body-scale units); a still body whose
    # keypoints jitter around "wrist above the body" is not an answer (seen with a lying model in TN3)
    def __init__(self, hold_s=1.2, window_s=2.5, min_swings=2, swing_amp=0.25, still_range=0.4, rise_min=0.5):
        self.hold_s, self.window_s, self.min_swings, self.swing_amp = hold_s, window_s, min_swings, swing_amp
        self.still_range, self.rise_min = still_range, rise_min
        self.hist = deque()
        self.require_raise = False         # set when the robot asks (people_tracker)

    def update(self, t, keypoints, posture="normal", bbox=None):
        k = np.asarray(keypoints, float).reshape(17, 3)
        self.posture = posture
        self.hist.append((t, k, raised_wrists(k, posture, bbox), body_scale(k, bbox)))
        while self.hist and t - self.hist[0][0] > max(self.hold_s, self.window_s) + 0.5 and not self.require_raise:
            self.hist.popleft()
        return self.gesture(t)

    def gesture(self, t):
        if len(self.hist) < 3:
            return "none"
        # waving = left-right swings of an upright forearm; a person lying on the floor answers by
        # raising a hand (in the rotated body, "left-right" means nothing and keypoint jitter would count)
        if getattr(self, "posture", "normal") != "lying_floor" and self._waving(t):
            return "wave"
        recent = [h for h in self.hist if t - h[0] <= self.hold_s]
        if recent and self.hist[0][0] <= t - self.hold_s + 0.15:
            first = [h for h in self.hist if h[0] - self.hist[0][0] <= 0.5]
            for side in (0, 1):
                # a hand already up when the history started (e.g. right after the robot asked)
                # is a pose, not an answer: the hand has to go up
                if self.require_raise and first and np.mean([h[2][side] for h in first]) >= 0.5:
                    continue
                if np.mean([h[2][side] for h in recent]) >= 0.75 and self._still(recent, side) \
                        and (not self.require_raise or self._rose(first, recent, side)):
                    return "raise_hand"
        return "none"

    def _rose(self, first, recent, side):
        """The wrist went up between the start of the question and now, measured against the median of
        the other keypoints (v grows downwards): a keypoint that drops out of view or a small camera
        motion does not make a hand "go up"."""
        wr = L_WR if side == 0 else R_WR

        def rel(k, s):
            others = [k[i, 1] for i in range(17) if i not in (L_WR, R_WR, L_EL, R_EL) and _ok(k, i)]
            return (k[wr, 1] - float(np.median(others))) / max(s, 1e-6) if _ok(k, wr) and others else None
        v0 = [v for v in (rel(k, s) for _, k, _, s in first) if v is not None]
        v1 = [v for v in (rel(k, s) for _, k, _, s in recent) if v is not None]
        if not v1:
            return False
        if not v0:        # hand out of sight at first, then up: fine when upright, not on the floor
            return getattr(self, "posture", "normal") == "normal"
        return np.mean(v0) - np.mean(v1) >= self.rise_min

    def _still(self, recent, side):
        """The raised hand is held, not swinging sideways (a wave also has the hand up)."""
        if getattr(self, "posture", "normal") == "lying_floor":
            return True
        wr, el = (L_WR, L_EL) if side == 0 else (R_WR, R_EL)
        xs = [(k[wr, 0] - k[el, 0]) / max(s, 1e-6) for _, k, _, s in recent if _ok(k, wr) and _ok(k, el)]
        return len(xs) < 3 or (max(xs) - min(xs)) < self.still_range

    def _waving(self, t):
        recent = [h for h in self.hist if t - h[0] <= self.window_s]
        if len(recent) < 6:
            return False
        for wr, el in ((L_WR, L_EL), (R_WR, R_EL)):
            xs = []
            for _, k, _, s in recent:
                sh = [k[i, 1] for i in (L_SH, R_SH) if _ok(k, i)]
                # forearm up and the hand at least at shoulder height
                if _ok(k, wr) and _ok(k, el) and k[wr, 1] < k[el, 1] and sh and k[wr, 1] < min(sh) + 0.1 * s:
                    xs.append((k[wr, 0] - k[el, 0]) / max(s, 1e-6))
            if len(xs) < 6:
                continue
            xs = np.asarray(xs)
            swings, last_ext, direction = 0, xs[0], 0
            for x in xs[1:]:
                d = x - last_ext
                if direction >= 0 and d < -self.swing_amp:
                    swings += direction > 0
                    direction, last_ext = -1, x
                elif direction <= 0 and d > self.swing_amp:
                    swings += direction < 0
                    direction, last_ext = 1, x
                elif (direction > 0 and x > last_ext) or (direction < 0 and x < last_ext):
                    last_ext = x
            if swings >= self.min_swings:
                return True
        return False

    def reset(self):
        self.hist.clear()
