"""
DVS (Dynamic Vision Sensor) simulation module.

Implements the ICNS and ESIM models for event camera simulation.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np
from numba import njit
from tqdm import tqdm

from .event_buffer import EventBuffer


@njit(cache=True)
def _generate_events_numba(
    img_d, cur_v, last_v, cur_th_pos, cur_th_neg, cur_ref, time_px, tau_p,
    sensor_time, dt, m_th_pos, m_th_neg, m_th_noise, m_latency, m_jitter,
    ref_period, max_ref,
):
    """Generate signal events using a Numba-compiled per-pixel loop.

    ~7-10x faster than the vectorized NumPy while-loop approach for typical
    parameters. Produces identical event counts and sensor state when threshold
    noise and jitter are zero (the default in the fixation controller). With
    non-zero noise/jitter, event counts will match statistically but individual
    event timestamps may differ due to random number draw ordering.

    Modifies cur_v, last_v, cur_th_pos, cur_th_neg, cur_ref, time_px in-place.

    Returns:
        (ts, y, x, p) — numpy arrays of event data.
    """
    H, W = img_d.shape
    max_events = H * W * 2
    out_ts = np.empty(max_events, dtype=np.uint64)
    out_y = np.empty(max_events, dtype=np.uint16)
    out_x = np.empty(max_events, dtype=np.uint16)
    out_p = np.empty(max_events, dtype=np.uint8)
    n_events = 0
    time_end = sensor_time + dt

    for yi in range(H):
        for xi in range(W):
            if img_d[yi, xi] == 0.0:
                continue

            img_l = img_d[yi, xi]
            tp = tau_p[yi, xi]

            # Handle refractory from previous frame
            if cur_ref[yi, xi] < time_end:
                t_ref = float(cur_ref[yi, xi] - sensor_time)
                last_v[yi, xi] = cur_v[yi, xi] + (img_l - cur_v[yi, xi]) * (1.0 - np.exp(-t_ref / tp))
                time_px[yi, xi] = cur_ref[yi, xi]
                cur_ref[yi, xi] = max_ref
                cur_v[yi, xi] = last_v[yi, xi]

            # Compute target voltage and difference
            t_avail = float(time_end - time_px[yi, xi])
            target = cur_v[yi, xi] + (img_l - cur_v[yi, xi]) * (1.0 - np.exp(-t_avail / tp))
            dif = target - last_v[yi, xi]

            # Positive threshold crossings
            while dif > cur_th_pos[yi, xi] and cur_ref[yi, xi] == max_ref:
                amp = (last_v[yi, xi] + cur_th_pos[yi, xi] - cur_v[yi, xi]) / (img_l - cur_v[yi, xi])
                jit_val = np.sqrt(m_jitter**2 + (m_th_noise * tp / (img_l - cur_v[yi, xi]))**2)
                lat = np.random.normal(m_latency - tp * np.log(1.0 - amp), jit_val)
                lat = max(0.0, min(lat, 10000.0))
                t_event = np.uint64(lat)

                if n_events < max_events:
                    out_ts[n_events] = time_px[yi, xi] + t_event
                    out_y[n_events] = yi
                    out_x[n_events] = xi
                    out_p[n_events] = 1
                    n_events += 1

                new_th = np.random.normal(m_th_pos, m_th_noise)
                cur_th_pos[yi, xi] = max(0.0, min(new_th, 1000.0))
                cur_ref[yi, xi] = time_px[yi, xi] + t_event + ref_period

                if cur_ref[yi, xi] < time_end:
                    t_ref_rel = float(cur_ref[yi, xi] - time_px[yi, xi])
                    last_v[yi, xi] = cur_v[yi, xi] + (img_l - cur_v[yi, xi]) * (1.0 - np.exp(-t_ref_rel / tp))
                    time_px[yi, xi] = cur_ref[yi, xi]
                    cur_ref[yi, xi] = max_ref
                    cur_v[yi, xi] = last_v[yi, xi]
                    t_avail = float(time_end - time_px[yi, xi])
                    target = cur_v[yi, xi] + (img_l - cur_v[yi, xi]) * (1.0 - np.exp(-t_avail / tp))
                    dif = target - last_v[yi, xi]
                else:
                    break

            # Negative threshold crossings
            while dif < cur_th_neg[yi, xi] and cur_ref[yi, xi] == max_ref:
                amp = (last_v[yi, xi] + cur_th_neg[yi, xi] - cur_v[yi, xi]) / (img_l - cur_v[yi, xi])
                jit_val = np.sqrt(m_jitter**2 + (m_th_noise * tp / (img_l - cur_v[yi, xi]))**2)
                lat = np.random.normal(m_latency - tp * np.log(1.0 - amp), jit_val)
                lat = max(0.0, min(lat, 10000.0))
                t_event = np.uint64(lat)

                if n_events < max_events:
                    out_ts[n_events] = time_px[yi, xi] + t_event
                    out_y[n_events] = yi
                    out_x[n_events] = xi
                    out_p[n_events] = 0
                    n_events += 1

                new_th = np.random.normal(m_th_neg, m_th_noise)
                cur_th_neg[yi, xi] = max(-1000.0, min(new_th, 0.0))
                cur_ref[yi, xi] = time_px[yi, xi] + t_event + ref_period

                if cur_ref[yi, xi] < time_end:
                    t_ref_rel = float(cur_ref[yi, xi] - time_px[yi, xi])
                    last_v[yi, xi] = cur_v[yi, xi] + (img_l - cur_v[yi, xi]) * (1.0 - np.exp(-t_ref_rel / tp))
                    time_px[yi, xi] = cur_ref[yi, xi]
                    cur_ref[yi, xi] = max_ref
                    cur_v[yi, xi] = last_v[yi, xi]
                    t_avail = float(time_end - time_px[yi, xi])
                    target = cur_v[yi, xi] + (img_l - cur_v[yi, xi]) * (1.0 - np.exp(-t_avail / tp))
                    dif = target - last_v[yi, xi]
                else:
                    break

            # Final voltage update
            t_avail = float(time_end - time_px[yi, xi])
            cur_v[yi, xi] = cur_v[yi, xi] + (img_l - cur_v[yi, xi]) * (1.0 - np.exp(-t_avail / tp))

    return out_ts[:n_events], out_y[:n_events], out_x[:n_events], out_p[:n_events]

if TYPE_CHECKING:
    from cv2.typing import MatLike
    from numpy.typing import NDArray

# Noise generation methods
NOISE_FREQ = 1  # Pixels have the same +/- noise frequency but with different phases
NOISE_MEASURE = 2  # Pixels have a noise distribution measured in one lighting condition


def _build_freq_bins() -> NDArray[np.float64]:
    """Build logarithmic frequency bins for noise distribution."""
    bins = []
    for dec in range(-3, 5, 1):
        bins.append(np.arange(10**dec, 10 ** (dec + 1), 10**dec))
    bins_arr = np.array(bins)
    return bins_arr.reshape(bins_arr.shape[0] * bins_arr.shape[1])


# Global frequency bins for noise distribution
FREQ = _build_freq_bins()


class DvsSensor:
    """DVS sensor simulation implementing the ICNS model.

    This class simulates a Dynamic Vision Sensor by modeling pixel-level
    voltage changes and threshold crossings to generate events.

    Attributes:
        name: Identifier for the sensor
        shape: Sensor dimensions as (height, width)
        m_th_pos: Mean positive threshold (log change)
        m_th_neg: Mean negative threshold (log change)
        m_th_noise: Threshold noise standard deviation
        m_latency: Mean latency in microseconds
        tau: Time constant of the logarithmic part in microseconds
        m_jitter: Mean jitter in microseconds
        ref: Refractory period in microseconds
        time: Internal counter time in microseconds
    """

    def __init__(self, name: str, use_numba: bool = True) -> None:
        """Initialize the DVS sensor.

        Args:
            name: String identifier for the sensor
            use_numba: Use Numba JIT for event generation (2-5x faster per frame).
                Falls back to NumPy vectorized path when False or when debug=True.
        """
        self.name = name
        self.use_numba = use_numba

        # Experimental: avg(old,new) brightness for tau_p eliminates directional
        # event count asymmetry (ratio 0.889 -> 1.0), but may not improve overall
        # drift — worth exploring in combination with other fixes
        self.use_symmetric_tau: bool = False 

        # Sensor parameters (defaults)
        self.shape: tuple[int, int] = (50, 50)  # (y, x)
        self.m_th_pos: float = 0.2  # Mean positive sensitivity (%)
        self.m_th_neg: float = -0.2  # Mean negative sensitivity (%)
        self.m_th_noise: float = 0.02  # Mean reset noise standard deviation (%)
        self.m_latency: float = 100.0  # Mean Latency (us)
        self.tau: float = 100.0  # Time constant (us)
        self.m_jitter: float = 30.0  # Mean jitter (us)
        self.m_bgn_pos: float = 0.1  # Mean positive background frequency (Hz)
        self.m_bgn_pos_per: int = int(1e6 / self.m_bgn_pos)  # Mean positive background period (us)
        self.m_bgn_neg: float = 0.01  # Mean negative background frequency (Hz)
        self.m_bgn_neg_per: int = int(1e6 / self.m_bgn_neg)  # Mean negative background period (us)
        self.ref: int = 50  # Refractory period (us)
        self.time: int = 0  # Internal counter time (us)
        self.noise_model: int = NOISE_FREQ

        # Per-pixel state arrays (initialized to proper size in set_dvs_sensor)
        self.last_v: NDArray[np.float64] = np.zeros(self.shape, dtype=np.double)
        self.cur_v: NDArray[np.float64] = np.zeros(self.shape, dtype=np.double)
        self.cur_th_pos: NDArray[np.float64] = np.zeros(self.shape, dtype=np.double)
        self.cur_th_neg: NDArray[np.float64] = np.zeros(self.shape, dtype=np.double)
        self.cur_ref: NDArray[np.uint64] = np.zeros(self.shape, dtype=np.uint64)
        self.bgn_pos_next: NDArray[np.uint64] = np.zeros(self.shape, dtype=np.uint64)
        self.bgn_neg_next: NDArray[np.uint64] = np.zeros(self.shape, dtype=np.uint64)
        self.bgn_hist_pos: NDArray[np.float64] = np.zeros((1, 1, 45), dtype=float)
        self.bgn_hist_neg: NDArray[np.float64] = np.zeros((1, 1, 45), dtype=float)
        self.time_px: NDArray[np.uint64] = np.zeros(self.shape, dtype=np.uint64)
        self.tau_p: NDArray[np.float64] = np.zeros(self.shape, dtype=np.double)

        # Debug arrays
        self.list_ts: list[NDArray[np.uint64]] = []
        self.list_v: list[NDArray[np.float64]] = []
        self.list_v_rst: list[NDArray[np.float64]] = []

    def set_shape(self, x: int, y: int) -> None:
        """Set the shape of the sensor.

        Args:
            x: Width in pixels
            y: Height in pixels
        """
        self.shape = (x, y)

    def set_dvs_sensor(
        self,
        th_pos: float,
        th_neg: float,
        th_n: float,
        lat: float,
        tau: float,
        jit: float,
        bgn: float,
    ) -> None:
        """Set the properties of the DVS sensor.

        In this version the sensor positive and negative event properties are symmetrical.

        Args:
            th_pos: Mean positive threshold (log change)
            th_neg: Mean negative threshold (log change)
            th_n: Threshold noise (log change)
            lat: Asymptotic (infinite contrast) latency in microseconds
            tau: Time constant of the log conversion in microseconds
            jit: Asymptotic jitter in microseconds
            bgn: Mean frequency of the background noise in Hz
        """
        self.m_th_pos = th_pos
        self.m_th_neg = -th_neg
        self.m_th_noise = th_n
        self.m_latency = lat
        self.tau = tau
        self.m_jitter = jit
        self.m_bgn_pos = bgn
        self.m_bgn_pos_per = int(1e6 / bgn)
        self.m_bgn_neg_per = int(1e6 / bgn)
        self.m_bgn_neg = bgn

        # Swap shape dimensions
        self.shape = (self.shape[1], self.shape[0])

        # Reinitialize arrays with new shape
        self.last_v = np.zeros(self.shape, dtype=np.double)
        self.cur_v = np.zeros(self.shape, dtype=np.double)
        self.cur_ref = np.zeros(self.shape, dtype=np.uint64)
        self.time_px = np.zeros(self.shape, dtype=np.uint64)
        self.tau_p = np.zeros(self.shape, dtype=np.double)
        self.cur_ref[:] = np.uint64(-1 & 0xFFFFFFFFFFFFFFFF)

        self.init_bgn()
        self.init_tension()
        self.time = 0

    def init_bgn(self) -> None:
        """Initialize the phases of the background noise.

        This noise model does not include noise differences between pixels:
        every pixel will fire noise events at the same frequency but with
        a random phase.
        """
        self.noise_model = NOISE_FREQ
        self.bgn_pos_next = np.array(
            np.random.randint(0, self.m_bgn_pos_per, self.shape), dtype=np.uint64
        )
        self.bgn_neg_next = np.array(
            np.random.randint(0, self.m_bgn_neg_per, self.shape), dtype=np.uint64
        )

    def init_bgn_hist(self, filename_noise_pos: str, filename_noise_neg: str) -> None:
        """Load noise distributions from files.

        Pick randomly one noise distribution for each pixel and initialize
        the phases of the background noise randomly.

        Args:
            filename_noise_pos: Path to the positive noise distribution file (.npy)
            filename_noise_neg: Path to the negative noise distribution file (.npy)
        """
        self.noise_model = NOISE_MEASURE
        noise_pos = np.load(filename_noise_pos)
        noise_pos = np.reshape(noise_pos, (noise_pos.shape[0] * noise_pos.shape[1], noise_pos.shape[2]))
        if len(noise_pos) == 0:
            print(filename_noise_pos, " is not correct")
            return

        noise_neg = np.load(filename_noise_neg)
        noise_neg = np.reshape(noise_neg, (noise_neg.shape[0] * noise_neg.shape[1], noise_neg.shape[2]))
        if len(noise_neg) == 0:
            print(filename_noise_neg, " is not correct")
            return

        # Load histogram and update next noise event
        self.bgn_hist_pos = np.zeros((self.shape[0] * self.shape[1], 72), dtype=float)
        self.bgn_hist_neg = np.zeros((self.shape[0] * self.shape[1], 72), dtype=float)
        self.bgn_pos_next = np.zeros((self.shape[0], self.shape[1]), dtype=np.uint64)
        self.bgn_neg_next = np.zeros((self.shape[0], self.shape[1]), dtype=np.uint64)

        # Pick two spectrums for each pixel
        id_n = np.random.uniform(0, noise_neg.shape[0], size=(self.shape[0] * self.shape[1])).astype(int)
        id_p = np.random.uniform(0, noise_pos.shape[0], size=(self.shape[0] * self.shape[1])).astype(int)
        self.bgn_hist_pos = noise_pos[id_p, :]
        self.bgn_hist_neg = noise_neg[id_n, :]

        # Normalize spectrums
        s_p = np.sum(self.bgn_hist_pos, axis=1)
        s_n = np.sum(self.bgn_hist_neg, axis=1)
        id_p_zero = np.where(s_p == 0)
        self.bgn_hist_pos[id_p_zero, 0] = 1
        id_n_zero = np.where(s_n == 0)
        self.bgn_hist_neg[id_n_zero, 0] = 1
        id_p_nonzero = np.where(s_p > 0)
        self.bgn_hist_pos[id_p_nonzero, :] = self.bgn_hist_pos[id_p_nonzero, :] / np.repeat(
            self.bgn_hist_pos[id_p_nonzero, -2].reshape((1, id_p_nonzero[0].shape[0], 1)),
            self.bgn_hist_pos.shape[1],
            axis=2,
        )
        id_n_nonzero = np.where(s_n > 0)
        self.bgn_hist_neg[id_n_nonzero, :] = self.bgn_hist_neg[id_n_nonzero, :] / np.repeat(
            self.bgn_hist_neg[id_n_nonzero, -2].reshape((1, id_n_nonzero[0].shape[0], 1)),
            self.bgn_hist_neg.shape[1],
            axis=2,
        )

        for x in tqdm(range(0, self.shape[1], 1), desc="Noise Init"):
            for y in range(0, self.shape[0], 1):
                self.bgn_pos_next[y, x] = np.uint64(self.get_next_noise(x, y, 1) * np.random.uniform(0, 1))
                self.bgn_neg_next[y, x] = np.uint64(self.get_next_noise(x, y, 0) * np.random.uniform(0, 1))

    def init_tension(self) -> None:
        """Initialize the thresholds of the comparators.

        The positive and negative thresholds share the same noise.
        """
        self.cur_th_pos = np.clip(
            np.array(np.random.normal(self.m_th_pos, self.m_th_noise, self.shape), dtype=np.double),
            0,
            1000,
        )
        self.cur_th_neg = np.clip(
            np.array(np.random.normal(self.m_th_neg, self.m_th_noise, self.shape), dtype=np.double),
            -1000,
            0,
        )

    def init_image(self, img: MatLike | NDArray[np.uint8]) -> None:
        """Initialize the sensor with the first image.

        Args:
            img: Image whose grayscale corresponds to a radiometric value
        """
        if img.shape[1] != self.shape[1] or img.shape[0] != self.shape[0]:
            print("Error: the size of the image doesn't match with the sensor")
            return
        if len(img.shape) == 3 and img.shape[2] == 3:
            print("Convert RGB image to Grey CV_RGB2LAB")
            img = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[:, :, 0]

        ind = np.where(img > 0)
        if len(ind[0]) == 0:
            print("ERROR: init_image: flux image with zeros data")
            return

        self.last_v[ind] = np.log(img[ind])
        self.cur_v[ind] = np.log(img[ind])
        self.tau_p[ind] = self.tau * 255 / img[ind]
        self.time_px[:, :] = 0
        self.time = 0

    def init_image_ESIM(
        self,
        img: MatLike | NDArray[np.uint8],
        time: int,
        log_eps: float = -1,
    ) -> None:
        """Initialize the sensor using ESIM algorithm.

        Follows: https://github.com/uzh-rpg/rpg_esim/blob/master/event_camera_simulator/esim/src/event_simulator.cpp

        Args:
            img: Image of the light in the focal plane
            time: Starting time in microseconds
            log_eps: Constant to avoid log(0), use -1 to skip log transform
        """
        if img.shape[1] != self.shape[1] or img.shape[0] != self.shape[0]:
            print("Error: the size of the image doesn't match with the sensor")
            return
        if len(img.shape) == 3 and img.shape[2] == 3:
            print("Convert RGB image to Grey CV_RGB2LAB")
            img = cv2.cvtColor(img, cv2.COLOR_RGB2Lab)[:, :, 0]

        if log_eps > 0:
            self.last_v = np.log(img + log_eps)
            self.cur_v = np.log(img + log_eps)
        else:
            self.last_v = img.astype(np.double)
            self.cur_v = img.astype(np.double)
        self.time = time
        self.cur_ref[:] = 0

    def check_noise(self, dt: int, img_d: NDArray[np.float64]) -> EventBuffer:
        """Generate noise events.

        Check if any pixel crossed a noise event threshold during the update.
        In this method, every pixel has the same noise frequency.

        Args:
            dt: Delay between images in microseconds
            img_d: Log value of the input image

        Returns:
            EventBuffer containing noise events
        """
        ind_pos_noise = np.where(self.time + dt > self.bgn_pos_next)
        ind_neg_noise = np.where(self.time + dt > self.bgn_neg_next)
        pk_noise = EventBuffer(len(ind_pos_noise[0]) + len(ind_neg_noise[0]))

        if len(ind_pos_noise[0]) > 0:
            pk_noise.add_array(self.bgn_pos_next[ind_pos_noise], ind_pos_noise[0], ind_pos_noise[1], 1)
            self.time_px[ind_pos_noise] = self.bgn_pos_next[ind_pos_noise]
            self.bgn_pos_next[ind_pos_noise] += self.m_bgn_pos_per
            self.cur_v[ind_pos_noise] = img_d[ind_pos_noise]
            self.last_v[ind_pos_noise] = img_d[ind_pos_noise]

        if len(ind_neg_noise[0]) > 0:
            pk_noise.add_array(self.bgn_neg_next[ind_neg_noise], ind_neg_noise[0], ind_neg_noise[1], 0)
            self.time_px[ind_neg_noise] = self.bgn_neg_next[ind_neg_noise]
            self.bgn_neg_next[ind_neg_noise] += self.m_bgn_neg_per
            self.cur_v[ind_neg_noise] = img_d[ind_neg_noise]
            self.last_v[ind_neg_noise] = img_d[ind_neg_noise]

        pk_noise.sort()
        return pk_noise

    def check_noise_hist(self, dt: int, img_d: NDArray[np.float64]) -> EventBuffer:
        """Generate noise events using histogram-based noise model.

        Check if any pixel crossed a noise event threshold during the update.
        This version uses per-pixel noise distributions from histograms.

        Args:
            dt: Delay between images in microseconds
            img_d: Logarithmic value of the input image

        Returns:
            EventBuffer containing noise events
        """
        ind_pos_noise = np.where(self.time + dt > self.bgn_pos_next)
        ind_neg_noise = np.where(self.time + dt > self.bgn_neg_next)
        pk_noise = EventBuffer(len(ind_pos_noise[0]) + len(ind_neg_noise[0]))

        if len(ind_pos_noise[0]) > 0:
            pk_noise.add_array(self.bgn_pos_next[ind_pos_noise], ind_pos_noise[0], ind_pos_noise[1], 1)
            self.time_px[ind_pos_noise] = self.bgn_pos_next[ind_pos_noise]
            self.cur_v[ind_pos_noise] = img_d[ind_pos_noise]
            self.last_v[ind_pos_noise] = img_d[ind_pos_noise]
            for i in range(0, len(ind_pos_noise[0]), 1):
                self.bgn_pos_next[ind_pos_noise[0][i], ind_pos_noise[1][i]] += self.get_next_noise(
                    ind_pos_noise[1][i], ind_pos_noise[0][i], 1
                )

        if len(ind_neg_noise[0]) > 0:
            pk_noise.add_array(self.bgn_neg_next[ind_neg_noise], ind_neg_noise[0], ind_neg_noise[1], 0)
            self.time_px[ind_neg_noise] = self.bgn_neg_next[ind_neg_noise]
            self.cur_v[ind_neg_noise] = img_d[ind_neg_noise]
            self.last_v[ind_neg_noise] = img_d[ind_neg_noise]
            for i in range(0, len(ind_neg_noise[0]), 1):
                self.bgn_neg_next[ind_neg_noise[0][i], ind_neg_noise[1][i]] += self.get_next_noise(
                    ind_neg_noise[1][i], ind_neg_noise[0][i], 0
                )

        pk_noise.sort()
        return pk_noise

    def get_next_noise(self, x: int, y: int, pol: int) -> int:
        """Get the delay until the next noise event.

        Args:
            x: X coordinate of the pixel
            y: Y coordinate of the pixel
            pol: Polarity (1 for positive, 0 for negative)

        Returns:
            Delay until next noise event in microseconds
        """
        val = np.random.uniform(0, 1)
        pos = y * self.shape[0] + x
        if pol == 1:
            ind = np.where(self.bgn_hist_pos[pos, :] >= val)
            next_freq = FREQ[ind[0][0]]
        else:
            ind = np.where(self.bgn_hist_neg[pos, :] >= val)
            next_freq = FREQ[ind[0][0]]
        return int(1e6 / next_freq)

    def get_latency_tau(
        self,
        cur_th_pos: NDArray[np.float64],
        cur_v: NDArray[np.float64],
        img_d: NDArray[np.float64],
        tau_p: NDArray[np.float64],
    ) -> NDArray[np.uint64]:
        """Calculate pixel latencies using first-order low-pass filter.

        Uses first-order low-pass filter interpolation to find when voltage
        crosses the threshold, then adds comparator stage latency.

        Args:
            cur_th_pos: Voltage to reach to cross the threshold
            cur_v: Current voltage at time_px
            img_d: Log of input image
            tau_p: Time constants of the pixels

        Returns:
            Array of latencies in microseconds
        """
        amp = np.divide(cur_th_pos - cur_v, img_d - cur_v)
        jit = np.sqrt(self.m_jitter**2 + np.power(self.m_th_noise * tau_p / (img_d - cur_v), 2))
        t_ev = np.uint64(np.clip(np.random.normal(self.m_latency - tau_p * np.log(1 - amp), jit), 0, 10000))
        return t_ev

    def update(self, img: MatLike | NDArray[np.uint8], dt: int, debug: bool = False) -> EventBuffer:
        """Update the sensor with a new image frame.

        Follows the ICNS model for event generation.

        Args:
            img: Radiometric value in the focal plane
            dt: Delay between frames in microseconds
            debug: If True, store intermediate voltage values

        Returns:
            EventBuffer containing the generated events
        """
        if debug:
            self.list_ts.append(np.array(self.time_px))
            self.list_v.append(np.array(self.cur_v))
            self.list_v_rst.append(np.array(self.last_v))

        if img.shape[1] != self.shape[1] or img.shape[0] != self.shape[0]:
            print("Error: the size of the image doesn't match with the sensor")
            return EventBuffer(0)

        if len(img.shape) == 3 and img.shape[2] == 3:
            print("Convert RGB image to Lab and use L")
            img = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
            img = img[:, :, 0]

        # Convert to log domain
        img_d = np.array(img, dtype=np.double)
        ind = np.where(img > 0)
        if len(ind[0]) == 0:
            print("ERROR: update: flux image with only zeros data")
            return EventBuffer(0)

        img_d[ind] = np.log(img[ind])
        ind = np.where(img_d != 0)

        # Update time constants. When use_symmetric_tau is True, uses
        # average of old and new brightness to avoid directional asymmetry.
        if self.use_symmetric_tau:
            _avg_v = (self.cur_v[ind] + img_d[ind]) / 2
            _avg_v[_avg_v == 0] = img_d[ind][_avg_v == 0]
            self.tau_p[ind] = self.tau * np.log(255) / _avg_v
        else:
            self.tau_p[ind] = self.tau * np.log(255) / img_d[ind]

        # Update refractory and reset pixels
        ind_ref = np.where(self.cur_ref < self.time + dt)
        if len(ind_ref[0]) > 0:
            self.last_v[ind_ref] = self.cur_v[ind_ref] + (img_d[ind_ref] - self.cur_v[ind_ref]) * (
                1 - np.exp(-(np.array(self.cur_ref[ind_ref] - self.time, dtype=float)) / self.tau_p[ind_ref])
            )
            self.time_px[ind_ref] = self.cur_ref[ind_ref]
            self.cur_ref[ind_ref] = np.uint64(-1 & 0xFFFFFFFFFFFFFFFF)
            self.cur_v[ind_ref] = self.last_v[ind_ref]
            if debug:
                self.list_ts.append(np.array(self.time_px))
                self.list_v.append(np.array(self.cur_v))
                self.list_v_rst.append(np.array(self.last_v))

        # Check Noise
        if self.noise_model == NOISE_FREQ:
            pk_noise = self.check_noise(dt, img_d)
        else:
            pk_noise = self.check_noise_hist(dt, img_d)

        # Generate signal events
        max_ref = np.uint64(-1 & 0xFFFFFFFFFFFFFFFF)

        if self.use_numba and not debug:
            # Numba path: ~7-10x faster, handles refractory/threshold/voltage
            # updates inside the compiled loop. Modifies state arrays in-place.
            ts, ys, xs, ps = _generate_events_numba(
                img_d, self.cur_v, self.last_v,
                self.cur_th_pos, self.cur_th_neg,
                self.cur_ref, self.time_px, self.tau_p,
                np.uint64(self.time), np.uint64(dt),
                self.m_th_pos, self.m_th_neg, self.m_th_noise,
                self.m_latency, self.m_jitter, np.uint64(self.ref), max_ref,
            )
            pk = EventBuffer(len(ts))
            if len(ts) > 0:
                pk.add_array(ts, ys, xs, ps)
                pk.sort()
        else:
            # Original NumPy vectorized path (used when debug=True or numba disabled)
            target = np.zeros(img_d.shape)
            target[ind] = self.cur_v[ind] + (img_d[ind] - self.cur_v[ind]) * (
                1 - np.exp(-np.array(self.time + dt - self.time_px[ind], dtype=float) / self.tau_p[ind])
            )
            dif = target - self.last_v
            ind_pos = np.where((dif > self.cur_th_pos) & (self.cur_ref == max_ref))
            ind_neg = np.where((dif < self.cur_th_neg) & (self.cur_ref == max_ref))

            pk = EventBuffer(0)
            while len(ind_pos[0]) + len(ind_neg[0]) > 0:
                pk.increase(len(ind_pos[0]) + len(ind_neg[0]))

                if len(ind_pos[0]) > 0:
                    t_event = self.get_latency_tau(
                        self.last_v[ind_pos] + self.cur_th_pos[ind_pos],
                        self.cur_v[ind_pos], img_d[ind_pos], self.tau_p[ind_pos],
                    )
                    pk.add_array(self.time_px[ind_pos] + t_event, ind_pos[0], ind_pos[1], 1)
                    self.cur_th_pos[ind_pos] = np.clip(
                        np.random.normal(self.m_th_pos, self.m_th_noise, len(ind_pos[0])), 0, 1000
                    )
                    self.cur_ref[ind_pos] = self.time_px[ind_pos] + t_event + self.ref

                if len(ind_neg[0]) > 0:
                    t_event = self.get_latency_tau(
                        self.last_v[ind_neg] + self.cur_th_neg[ind_neg],
                        self.cur_v[ind_neg], img_d[ind_neg], self.tau_p[ind_neg],
                    )
                    pk.add_array(self.time_px[ind_neg] + t_event, ind_neg[0], ind_neg[1], 0)
                    self.cur_th_neg[ind_neg] = np.clip(
                        np.random.normal(self.m_th_neg, self.m_th_noise, len(ind_neg[0])), -1000, 0
                    )
                    self.cur_ref[ind_neg] = self.time_px[ind_neg] + t_event + self.ref

                pk.sort()

                ind_ref = np.where(self.cur_ref < self.time + dt)
                if len(ind_ref[0]) > 0:
                    self.last_v[ind_ref] = self.cur_v[ind_ref] + (img_d[ind_ref] - self.cur_v[ind_ref]) * (
                        1 - np.exp(-(np.array(self.cur_ref[ind_ref] - self.time_px[ind_ref], dtype=float)) / self.tau_p[ind_ref])
                    )
                    self.time_px[ind_ref] = self.cur_ref[ind_ref]
                    self.cur_ref[ind_ref] = max_ref
                    self.cur_v[ind_ref] = self.last_v[ind_ref]
                    if debug:
                        self.list_ts.append(np.array(self.time_px))
                        self.list_v.append(np.array(self.cur_v))
                        self.list_v_rst.append(np.array(self.last_v))

                dif = np.zeros((self.shape[0], self.shape[1]))
                target[ind_ref] = self.cur_v[ind_ref] + (img_d[ind_ref] - self.cur_v[ind_ref]) * (
                    1 - np.exp(-np.array(self.time + dt - self.time_px[ind_ref], dtype=float) / self.tau_p[ind_ref])
                )
                dif[ind_ref] = target[ind_ref] - self.last_v[ind_ref]
                ind_pos = np.where(dif > self.cur_th_pos)
                ind_neg = np.where(dif < self.cur_th_neg)

            self.cur_v[ind] = self.cur_v[ind] + (img_d[ind] - self.cur_v[ind]) * (
                1 - np.exp(-np.array(self.time + dt - self.time_px[ind], dtype=float) / self.tau_p[ind])
            )

        # Update Time
        self.time += dt
        self.time_px[:] = self.time

        if debug:
            self.list_ts.append(np.array(self.time_px))
            self.list_v.append(np.array(self.cur_v))
            self.list_v_rst.append(np.array(self.last_v))

        pk_end = EventBuffer(0)
        pk_end.merge(pk, pk_noise)

        if debug:
            print("{} Noise event, {} signal events".format(pk_noise.i, pk.i))

        return pk_end

    def update_esim(
        self,
        im: MatLike | NDArray[np.uint8],
        time: int,
        log_eps: float = -1,
    ) -> EventBuffer | None:
        """Update the sensor using the ESIM model.

        Follows: https://github.com/uzh-rpg/rpg_esim/blob/master/event_camera_simulator/esim/src/event_simulator.cpp

        In this algorithm, self.cur_ref is used to store the last event timestamp.

        Args:
            im: Radiometric value in the focal plane
            time: Current time in microseconds
            log_eps: Constant to avoid log(0), use -1 to skip log transform

        Returns:
            EventBuffer containing the generated events, or None if initializing
        """
        tolerance = 1e-6
        preprocessed_img = np.array(im, dtype=np.double)
        if log_eps != -1:
            preprocessed_img = np.log(log_eps + im)

        if np.sum(self.last_v) == 0:
            self.init_image_ESIM(preprocessed_img.astype(np.uint8), time)
            return None

        ev = EventBuffer(0)
        delta_t = time - self.time

        for x in range(0, self.shape[1], 1):
            for y in range(0, self.shape[0], 1):
                itdt = preprocessed_img[y, x]
                it = self.cur_v[y, x]
                prev_cross = self.last_v[y, x]

                if abs(it - itdt) > tolerance:
                    pol = 1.0 if itdt >= it else -1.0
                    C = self.m_th_pos if pol > 0 else self.m_th_neg
                    sigma_C = self.m_th_noise

                    if sigma_C > 0:
                        C += np.random.normal(0, sigma_C, 1)[0]
                        C = max(0.01, C)

                    curr_cross = prev_cross
                    while True:
                        curr_cross += pol * C
                        if (pol > 0 and curr_cross > it and curr_cross <= itdt) or (
                            pol < 0 and curr_cross < it and curr_cross >= itdt
                        ):
                            edt = (curr_cross - it) * delta_t / (itdt - it)
                            t = self.time + edt
                            last_stamp_at_xy = self.cur_ref[y, x]
                            dt_since_last = t - last_stamp_at_xy

                            if last_stamp_at_xy == 0 or dt_since_last >= self.ref:
                                ev.add(int(t), y, x, int(pol))
                                self.cur_ref[y, x] = int(t)
                            else:
                                print(
                                    "Dropping event because time since last event ",
                                    str(dt_since_last),
                                    " ns) < refractory period (",
                                    str(self.ref),
                                    " us).",
                                )
                            self.last_v[y, x] = curr_cross
                        else:
                            break

        self.time = time
        self.last_v = preprocessed_img
        ev.sort()
        return ev


