"""The tracker: follows drones through the CFAR points of many maps (Marwa).

Each map gives a few points; some are the drone, some are false. One Track = one thing we follow.
"""
import numpy as np

from range_doppler_kalman import RangeDopplerKalman, to_measurement

GATE = 13.8          # a point farther than this from our guess is not ours (99.9 % of true points are closer)
HITS_TO_CONFIRM = 4  # we believe a new track only after this many points
MAX_MISSES = 10      # close a confirmed track after 10 maps (2 s) without a point


class Track:
    """One followed object: its Kalman filter, and how often we saw it."""

    def __init__(self, number, point):
        self.number = number                 # 1, 2, 3, ... so we can tell tracks apart
        self.kf = RangeDopplerKalman()
        self.kf.start(*point)                # point = (range in m, Doppler in Hz)
        self.hits = 1                        # maps where we found a point for this track
        self.misses = 0                      # maps in a row without a point

    @property
    def confirmed(self):
        return self.hits >= HITS_TO_CONFIRM

    def distance(self, point):
        """How far a point is from our guess, measured in doubts (not metres)."""
        error = to_measurement(*point) - self.kf.state
        S = self.kf.P + self.kf.R            # same S as in correct()
        # 1 m away is far if we are sure of our guess, and near if we are not
        return error @ np.linalg.inv(S) @ error

    def finished(self):
        # A new track dies at its 2nd miss in a row: false points do not come back in the same place
        return self.misses > (MAX_MISSES if self.confirmed else 1)


class Tracker:
    def __init__(self):
        self.tracks = []
        self.next_number = 1

    def update(self, points, dt):
        """Call once per map with its CFAR points. Returns the confirmed tracks."""
        points = list(points)                # our own copy, because we remove used points
        # Confirmed tracks choose first, so a false new track cannot steal the drone's point
        for track in sorted(self.tracks, key=lambda t: -t.hits):
            # 1. where should it be now?
            track.kf.predict(dt)
            # 2. the nearest point, if it is inside the gate
            nearest = min(points, key=track.distance, default=None)
            if nearest is not None and track.distance(nearest) < GATE:
                track.kf.correct(*nearest)
                track.hits += 1
                track.misses = 0
                points.remove(nearest)       # one point belongs to one track only
            else:
                track.misses += 1            # no point: keep the predicted position
        # 3. close the tracks we lost
        self.tracks = [t for t in self.tracks if not t.finished()]
        # 4. every point nobody took may be a new drone
        for point in points:
            self.tracks.append(Track(self.next_number, point))
            self.next_number += 1
        return [t for t in self.tracks if t.confirmed]
