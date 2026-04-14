"""
Event visualization utilities using OpenCV.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from .event_buffer import EventBuffer


class EventDisplay:
    """Display for visualizing DVS events using OpenCV.

    Supports multiple rendering modes:
    - Binary: Shows events as white/black pixels
    - Time surface: Shows events with exponential decay
    - Histogram: Shows event density

    Attributes:
        name: Window name
        time: Internal counter in microseconds
        frametime: Time between display updates in microseconds
        render: Rendering mode (0=binary, 1=time surface, 2=histogram)
        display_time: Whether to show timestamp overlay
    """

    def __init__(
        self,
        name: str,
        dx: int,
        dy: int,
        frametime: int,
        render: int = 0,
    ) -> None:
        """Initialize the event display.

        Args:
            name: Window name
            dx: Display width in pixels
            dy: Display height in pixels
            frametime: Time between display updates in microseconds
            render: Rendering method (0=binary, 1=time surface, 2=histogram)
        """
        self.name = name
        self.time: int = 0
        self.last_frame: int = 0
        self.frametime = frametime
        self.render = render
        self.render_tau: int = 3 * frametime
        self.display_time: bool = True

        # Display buffers
        self.time_surface: NDArray[np.uint64] = np.zeros((int(dy), int(dx)), dtype=np.uint64)
        self.pol_surface: NDArray[np.uint8] = np.zeros((int(dy), int(dx)), dtype=np.uint8)
        self.im: NDArray[np.uint8] = np.zeros((int(dy), int(dx), 3), dtype=np.uint8)

    def reset(self) -> None:
        """Reset timers and buffers to zero."""
        self.time = 0
        self.last_frame = 0
        self.time_surface[:] = 0
        self.pol_surface[:] = 0

    def update(self, pk: EventBuffer, dt: int) -> None:
        """Update the display with new events.

        Args:
            pk: EventBuffer containing new events
            dt: Time since last update in microseconds
        """
        self.time_surface[pk.y[: pk.i], pk.x[: pk.i]] = pk.ts[: pk.i]
        self.pol_surface[pk.y[: pk.i], pk.x[: pk.i]] = pk.p[: pk.i]
        self.time += dt
        self.last_frame += dt

        if self.last_frame > self.frametime:
            self.last_frame = 0
            self.im[:] = 125

            if self.render == 0:
                # Binary rendering
                ind = np.where((self.time_surface > self.time - self.frametime) & (self.time_surface <= self.time))
                self.im[:, :, 0][ind] = self.pol_surface[ind] * 255
                self.im[:, :, 1][ind] = self.pol_surface[ind] * 255
                self.im[:, :, 2][ind] = self.pol_surface[ind] * 255

            elif self.render == 1:
                # Time surface rendering with exponential decay
                self.im[:, :, 0] = (
                    (self.pol_surface * 2 - 1)
                    * 125
                    * np.exp(-(self.time - self.time_surface.astype(np.double)) / self.render_tau)
                )

            elif self.render == 2:
                # Histogram rendering
                ind = np.where((self.time_surface > self.time - self.frametime) & (self.time_surface <= self.time))
                H = np.histogram2d(
                    ind[0],
                    ind[1],
                    bins=(self.im.shape[0], self.im.shape[1]),
                    range=((0, self.im.shape[0]), (0, self.im.shape[1])),
                )
                max_val = np.max(H[0])
                if max_val > 0:
                    normalized = H[0] * 255 / max_val
                    self.im[:, :, 0] = normalized
                    self.im[:, :, 1] = normalized
                    self.im[:, :, 2] = normalized

            if self.display_time:
                self.im = cv2.putText(
                    self.im,
                    "{} s".format(self.time / 1e6),
                    (0, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 0, 255),
                )

            cv2.imshow(self.name, self.im)
            cv2.waitKey(10)
