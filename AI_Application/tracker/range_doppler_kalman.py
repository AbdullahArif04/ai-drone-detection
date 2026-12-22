"""Kalman filter for one drone in range and Doppler (Marwa)."""
import numpy as np

# Numbers of the drone radar (the radar that recorded the RDRD data, 8.75 GHz).
# Source: MDPI Electronics 2025, 14(24), 4831, Table 2.
WAVELENGTH = 299_792_458.0 / 8.75e9    # m, speed of light / radio frequency, about 3.4 cm
RANGE_CELL_M = 0.878                   # one range cell of the map
SPEED_CELL_MPS = 0.34 / 3.6            # one Doppler cell as speed: 0.34 km/h -> 0.094 m/s
# The same Doppler cell in Hz. The 2 is there because the wave goes to the drone AND comes back.
DOPPLER_CELL_HZ = 2.0 * SPEED_CELL_MPS / WAVELENGTH      # about 5.5 Hz

# How wrong a detection can be. The radar only says "the drone is in this cell",
# so the error is: cell width / sqrt(12).
RANGE_SIGMA_M = RANGE_CELL_M / np.sqrt(12)               # about 0.25 m
DOPPLER_SIGMA_HZ = DOPPLER_CELL_HZ / np.sqrt(12)         # about 1.6 Hz

# How much the drone may change speed between two maps (m^2/s^3).
# Small = we trust steady flight, big = we trust the radar more.
# 0.05 was the best balance of 6 values (0.005 to 0.5) on 30 simulated sequences at 10, 12 and 15 dB.
ACCEL_NOISE = 0.05


def to_measurement(range_m, doppler_hz):
    """Radar detection -> [range (m), range rate (m/s)]."""
    # Minus sign: positive Doppler = drone approaching = range gets smaller.
    # Divide by 2: the wave travels the distance twice (there and back).
    # Example: +58 Hz -> about -1 m/s
    return np.array([range_m, -WAVELENGTH / 2.0 * doppler_hz])


class RangeDopplerKalman:
    """State: [range (m), range rate (m/s)]. The radar measures both."""

    def __init__(self, range_sigma_m=RANGE_SIGMA_M, doppler_sigma_hz=DOPPLER_SIGMA_HZ,
                 accel_noise=ACCEL_NOISE):
        # R = how much we doubt a measurement (sigma squared), one number for range, one for speed
        self.R = np.diag([range_sigma_m ** 2, (WAVELENGTH / 2.0 * doppler_sigma_hz) ** 2])
        # saved here because predict() uses it to build Q
        self.accel_noise = accel_noise
        # state = our best guess now: [range, range rate]. None = no target yet
        self.state = None
        # P = how much we doubt our own guess (2x2). Big number = not sure
        self.P = None

    def start(self, range_m, doppler_hz):
        """First detection: it already gives both range and range rate."""
        # We know nothing else yet, so our guess is the measurement itself...
        self.state = to_measurement(range_m, doppler_hz)
        # ...and our doubt is the doubt of that measurement.
        # copy(): so changing P later does not change R
        self.P = self.R.copy()

    def predict(self, dt):
        """Move the state dt seconds forward, to the time of the next radar map."""
        # F = the motion rule:
        #   new range = old range + speed * dt
        #   new speed = old speed (constant velocity)
        F = np.array([[1.0, dt],
                      [0.0, 1.0]])
        # Q = extra doubt, because a real drone can turn. Longer dt = more doubt
        Q = self.accel_noise * np.array([[dt ** 3 / 3, dt ** 2 / 2],
                                         [dt ** 2 / 2, dt]])
        # Move our guess. Example: 5 m at -1 m/s, after 0.2 s -> 4.8 m
        self.state = F @ self.state
        # Move our doubt the same way, then add the extra doubt
        self.P = F @ self.P @ F.T + Q

    def correct(self, range_m, doppler_hz):
        """Pull our guess toward a new detection."""
        # error = what the radar says - what we expected: [range error, speed error]
        error = to_measurement(range_m, doppler_hz) - self.state
        # S = total doubt of that error = doubt of our guess + doubt of the radar
        S = self.P + self.R
        # K = Kalman gain, how much we believe the radar (inv = matrix version of dividing)
        # near 1 = believe the radar, near 0 = believe our own guess
        K = self.P @ np.linalg.inv(S)
        # Move our guess part of the way toward the detection
        self.state = self.state + K @ error
        # We learned something new, so our doubt gets smaller
        self.P = self.P - K @ self.P
