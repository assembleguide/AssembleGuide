"""Causal Hand v4 candidate gate.
Extracted from app_auto_calibration_v4_live.py.
Source: team integration commit e18fc22.
Original algorithm and thresholds preserved.
Requests are not assembly verdicts.
"""

from dataclasses import dataclass

import cv2
import numpy as np

class V4HandGate:
    """Causal port of B's v3 + FAST v4 candidate experiment.

    TOP-only timing signals; SIDE/union safety remains an integration veto.
    Independent HSV reference follows the original v3 candidate stream, not A/C
    approval. A/C's actual assembly reference is untouched.
    """
    def __init__(self, roi, max_gap_s=.15):
        from collections import deque
        self.roi = tuple(roi)
        self.max_gap_s = max_gap_s
        self.baseline = None
        self.recent = deque(maxlen=8)
        self.last_t = None
        self.last_fast = -10**9
        self.last_emit = None
        self.episode = 0
        self.last_emit_episode = None
        self._reset_activity()

    def _reset_activity(self):
        self.state = 'READY'
        self.last_hand = self.last_active = None
        self.stable = self.cooldown = self.motion_streak = self.quiet_run = 0
        self.armed = False
        self.pending_fast = None
        self.recent.clear()
        self.prev_raw = False

    def color_mask(self, image):
        x1,y1,x2,y2 = self.roi
        crop = image[y1:y2, x1:x2]
        if not crop.size:
            raise ValueError('Empty B v4 TOP ROI')
        hsv = cv2.cvtColor(cv2.GaussianBlur(crop, (5,5), 0), cv2.COLOR_BGR2HSV)
        h,s,v = cv2.split(hsv)
        red = ((h < 14) | (h > 169)) & (s > 65) & (v > 55)
        blue = (h > 92) & (h < 136) & (s > 65) & (v > 45)
        yellow = (h > 14) & (h < 42) & (s > 60) & (v > 70)
        return cv2.morphologyEx((red | blue | yellow).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5,5),np.uint8))

    def update(self, t_s, raw, moving, image, safe):
        # Result interface matches gate.GateResult; extra fields for audit CSV.
        t = round(t_s * 1000)
        if self.last_t is not None and t <= self.last_t:
            raise ValueError('B v4 timestamps must increase')
        if self.last_t is not None and t - self.last_t > self.max_gap_s * 1000:
            self._reset_activity()
        self.last_t = t
        mask = self.color_mask(image)
        if self.baseline is None:
            self.baseline = mask.copy()
        change = float(np.mean(mask != self.baseline))
        self.change_ratio = change
        raw, moving = bool(raw), bool(moving)
        # New hand episode only after prior event; prevents duplicate v3/FAST
        # while retaining a new physical action within the 1 s dedup window.
        if raw and not self.prev_raw and self.last_emit is not None:
            self.episode += 1
        self.prev_raw = raw
        if raw:
            self.last_hand = t
        held = self.last_hand is not None and t - self.last_hand <= 700
        active = held or moving
        self.motion_streak = self.motion_streak + 1 if moving else 0
        v3 = False
        if self.state == 'READY':
            if held or self.motion_streak >= 3:
                self.state, self.stable = 'WORK_ACTIVE', 0
        elif self.state == 'WORK_ACTIVE':
            if not active:
                self.state, self.stable = 'STABILIZING', 1
        elif self.state == 'STABILIZING':
            if active:
                self.state, self.stable = 'WORK_ACTIVE', 0
            else:
                self.stable += 1
                if self.stable >= 10:
                    v3 = change >= .010
                    self.state, self.cooldown, self.stable = 'COOLDOWN', 0, 0
        elif self.state == 'COOLDOWN':
            if held or self.motion_streak >= 3:
                self.state, self.last_active, self.stable = 'DEFERRED_WORK', t, 0
            else:
                self.cooldown = self.cooldown + 1 if not active else 0
                if self.cooldown >= 5:
                    self.state, self.motion_streak = 'READY', 0
        elif self.state == 'DEFERRED_WORK':
            if active:
                self.last_active, self.stable = t, 0
            elif self.last_active is not None and t - self.last_active >= 300:
                self.stable += 1
                if self.stable >= 10:
                    v3 = change >= .010
                    self.state, self.cooldown, self.stable = 'COOLDOWN', 0, 0
        if v3:
            self.baseline = mask.copy()
        self.recent.append(int(raw))
        self.quiet_run = 0 if moving else self.quiet_run + 1
        if sum(self.recent) >= 3:
            self.armed = True
        fast = False
        reason = 'wait'
        # Confirm all frames from proposal through first frame >=180 ms later.
        if self.pending_fast is not None:
            p = self.pending_fast
            p['motion'] += int(moving)
            p['tail'].append(int(moving))
            p['tail'] = p['tail'][-3:]
            if raw or p['motion'] > 1:
                self.pending_fast = None
                reason = 'FAST_REJECT_HAND_OR_MOTION'
            elif t - p['t'] >= 180:
                fast = not any(p['tail']) and change >= .010
                self.pending_fast = None
                reason = 'FAST_CONFIRMED' if fast else 'FAST_REJECT_TAIL_OR_CHANGE'
        if (self.pending_fast is None and self.armed and self.last_hand is not None
            and not raw and t - self.last_hand >= 230 and self.quiet_run >= 5
            and t - self.last_fast >= 700 and change >= .010
            and self.state in {'WORK_ACTIVE','STABILIZING','DEFERRED_WORK'}):
            self.pending_fast = {'t':t, 'motion':int(moving), 'tail':[int(moving)]}
            self.armed = False
            self.recent.clear()
            self.last_fast = t
            reason = 'FAST_PROPOSED'
        candidate = 'FAST+V3' if fast and v3 else 'FAST' if fast else 'V3' if v3 else ''
        if candidate:
            # Offline v4 matches future candidates too; online uses causal dedup.
            duplicate = (self.last_emit is not None and t-self.last_emit <= 1000
                         and self.last_emit_episode == self.episode)
            if duplicate:
                reason = 'DEDUP_' + candidate
            elif not safe:
                reason = 'SAFETY_VETO_' + candidate
            else:
                self.last_emit, self.last_emit_episode = t, self.episode
                self.reason = candidate
                return V4Result('JUDGE_REQUEST', True, reason=candidate)
        self.reason = reason
        ui = 'HAND_IN' if raw else 'IDLE' if self.state == 'READY' else 'SETTLING'
        return V4Result(ui, reason=reason)


@dataclass(frozen=True)
class V4Result:
    state: str
    request: bool = False
    quiet_s: float = 0.0
    reason: str = ''


def v4_self_test():
    blank = np.zeros((100,100,3), np.uint8)
    changed = blank.copy(); changed[20:60,20:60] = (0,0,255)
    def run(reappear=False, change=True, veto=False):
        g = V4HandGate((0,0,100,100))
        events, reasons = [], []
        for i in range(70):
            t = i/30
            raw = 1 <= i <= 6 or (reappear and 15 <= i <= 18)
            im = changed if change and i>=7 else blank
            r = g.update(t, raw, False, im, not raw and not veto)
            if r.request: events.append((i,r.reason))
            reasons.append(r.reason)
        return events,reasons
    e,r = run(); assert len(e)==1 and e[0][1]=='FAST', (e,r)
    assert any(x.startswith('DEDUP_V3') for x in r), r
    e,r = run(reappear=True); assert 'FAST_REJECT_HAND_OR_MOTION' in r and all(i>18 for i,_ in e)
    assert run(change=False)[0] == []
    assert run(veto=True)[0] == []
    print('HAND V4 SELF TEST OK: FAST, V3 dedup, hand return, no change, safety veto')
