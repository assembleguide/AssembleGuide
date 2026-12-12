"""Runtime selection of settle and causal Hand v4 gates."""

from assembleguide.hand.gate import HandGate
from assembleguide.hand.gate_v4 import V4HandGate


class RuntimeHandGate:
    def __init__(self, version, settings, roi, native_wh):
        self.version = version
        self.settings = dict(settings)
        self.roi = tuple(roi)
        self.native_wh = tuple(native_wh)
        self.gate = None
        self.frame_shape = None

        if version == "settle":
            self.reset()
        elif version != "v4":
            raise ValueError("Unknown hand gate version")

    def reset(self, image=None):
        self.frame_shape = None

        if self.version == "settle":
            self.gate = HandGate(
                float(self.settings["quiet_s"]),
                int(self.settings["quiet_frames"]),
                float(self.settings["max_gap_s"]),
                int(self.settings.get("motion_arm_frames", 0)),
            )
        else:
            self.gate = None

            if image is not None:
                self._initialize_v4(image)

    def _initialize_v4(self, image):
        h, w = image.shape[:2]
        nw, nh = self.native_wh
        x1, y1, x2, y2 = self.roi

        roi = (
            max(0, round(x1 * w / nw)),
            max(0, round(y1 * h / nh)),
            min(w, round(x2 * w / nw)),
            min(h, round(y2 * h / nh)),
        )

        if roi[0] >= roi[2] or roi[1] >= roi[3]:
            raise ValueError("Empty Hand v4 ROI")

        self.gate = V4HandGate(
            roi,
            float(self.settings["max_gap_s"]),
        )

        self.gate.baseline = self.gate.color_mask(image)
        self.frame_shape = (h, w)

    def update(
        self, t, hand, motion, *,
        top_hand, top_motion, image
    ):
        if self.version == "settle":
            return self.gate.update(t, hand, motion)

        if self.gate is None:
            self._initialize_v4(image)

        if image.shape[:2] != self.frame_shape:
            raise ValueError("Hand v4 frame resolution changed")

        top_moving = (
            top_motion is not None
            and top_motion >= 0.006
        )

        return self.gate.update(
            t,
            bool(top_hand),
            top_moving,
            image,
            safe=not (hand or motion),
        )
