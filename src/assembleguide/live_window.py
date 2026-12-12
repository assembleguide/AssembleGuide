from assembleguide.app import StableWindow


class LiveStableWindow(StableWindow):
    """Allow dropped frame indices, but reject unsafe or stale samples."""

    def __init__(
        self, start, index, count=5,
        spacing=0.06, duration=1.2, gap=0.35
    ):
        super().__init__(
            start, index, count, spacing, duration, gap
        )

    def feed(self, pair, safe, new_request=False):
        t = pair.time_s
        i = pair.top.index

        if not safe:
            return "hand_or_motion"

        if (
            i <= self.last_index
            or t < self.last_t
            or t - self.last_t > self.gap
            or (new_request and self.samples)
        ):
            return "gap_or_new_request"

        if t - self.start > self.duration + 1e-9:
            return "window_end"

        self.last_index = i
        self.last_t = t

        if (
            not self.samples
            or t - self.samples[-1].time_s
            >= self.spacing - 1e-9
        ):
            self.samples.append(pair)

        if len(self.samples) == self.count:
            return "sample_limit"

        return None
