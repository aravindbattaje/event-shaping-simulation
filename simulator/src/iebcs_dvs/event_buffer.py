"""
Event buffer for storing and manipulating DVS events.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from numpy.typing import NDArray


class EventBuffer:
    """Structure to handle a buffer of DVS events.

    Attributes:
        x: Array of x coordinates
        y: Array of y coordinates
        ts: Array of timestamps in microseconds
        p: Array of polarities (0 = negative, 1 = positive)
        i: Position of the next event (current count)
    """

    def __init__(self, size: int) -> None:
        """Initialize the event buffer.

        Args:
            size: Size for the buffer (minimum 1).
        """
        if size == 0:
            size = 1
        self.x: NDArray[np.uint16] = np.zeros(size, dtype=np.uint16)
        self.y: NDArray[np.uint16] = np.zeros(size, dtype=np.uint16)
        self.p: NDArray[np.uint8] = np.zeros(size, dtype=np.uint8)
        self.ts: NDArray[np.uint64] = np.zeros(size, dtype=np.uint64)
        self.i: int = 0

    def get_x(self) -> NDArray[np.uint16]:
        """Get the x coordinates of valid events."""
        return self.x[: self.i]

    def get_y(self) -> NDArray[np.uint16]:
        """Get the y coordinates of valid events."""
        return self.y[: self.i]

    def get_p(self) -> NDArray[np.uint8]:
        """Get the polarities of valid events."""
        return self.p[: self.i]

    def get_ts(self) -> NDArray[np.uint64]:
        """Get the timestamps of valid events."""
        return self.ts[: self.i]

    def get_total_time_range(self) -> int:
        """Get the total time range of events in the buffer."""
        if self.i == 0:
            return 0
        return int(self.ts[self.i - 1] - self.ts[0])

    def increase(self, nsize: int) -> None:
        """Increase the buffer size by nsize elements.

        Args:
            nsize: Number of free spaces to add
        """
        prev_shape = self.x.shape[0]
        x = np.zeros(prev_shape + nsize, dtype=np.uint16)
        y = np.zeros(prev_shape + nsize, dtype=np.uint16)
        p = np.zeros(prev_shape + nsize, dtype=np.uint8)
        ts = np.zeros(prev_shape + nsize, dtype=np.uint64)
        x[:prev_shape] = self.x
        y[:prev_shape] = self.y
        p[:prev_shape] = self.p
        ts[:prev_shape] = self.ts
        self.x = x
        self.y = y
        self.p = p
        self.ts = ts

    def remove_time(self, t_min: float, t_max: float) -> None:
        """Remove events outside the specified time range.

        Args:
            t_min: Minimum timestamp to keep
            t_max: Maximum timestamp to keep
        """
        ind = np.where((self.ts < t_min) | (self.ts > t_max))
        self.x = np.delete(self.x, ind)
        self.y = np.delete(self.y, ind)
        self.ts = np.delete(self.ts, ind)
        self.p = np.delete(self.p, ind)
        self.i = self.ts.shape[0]

    def remove_elt(self, nsize: int) -> None:
        """Remove the first nsize elements from the buffer.

        Args:
            nsize: Number of elements to remove from the front
        """
        if self.i - nsize < 0:
            nsize = self.i
        ind = np.arange(0, nsize, 1)
        self.i = self.i - nsize
        self.x = np.delete(self.x, ind)
        self.y = np.delete(self.y, ind)
        self.ts = np.delete(self.ts, ind)
        self.p = np.delete(self.p, ind)

    def remove_ev(self, pos: int) -> None:
        """Remove the event at the specified position.

        Args:
            pos: Position of the event to remove
        """
        if self.i <= pos:
            return
        self.x = np.delete(self.x, pos)
        self.y = np.delete(self.y, pos)
        self.ts = np.delete(self.ts, pos)
        self.p = np.delete(self.p, pos)

    def remove_row(self, r: int, t: int) -> None:
        """Remove events in a specific row.

        Args:
            r: Row index to remove events from
            t: If -1, remove all events in the row; otherwise remove events
               with timestamp < t
        """
        if t == -1:
            ind = np.where((self.y == r) & (self.ts > 0))
        else:
            ind = np.where((self.y == r) & (self.ts < t) & (self.ts > 0))
        self.i -= ind[0].shape[0]
        self.x = np.delete(self.x, ind)
        self.y = np.delete(self.y, ind)
        self.ts = np.delete(self.ts, ind)
        self.p = np.delete(self.p, ind)

    def trim_ev(
        self,
        relative_time_range: int,
        simulation_abs_time: int,
        use_abs_time: bool = False,
    ) -> None:
        """Remove events older than specified time range.

        Note: Events will be sorted by timestamp!

        Args:
            relative_time_range: Time window to keep (in microseconds)
            simulation_abs_time: Current absolute simulation time
            use_abs_time: If True, use simulation_abs_time as reference;
                          otherwise use the latest event timestamp
        """
        if self.i == 0:
            return
        self.sort()
        t_min = self.ts[0]
        if use_abs_time:
            t_max = simulation_abs_time
        else:
            t_max = self.ts[self.i - 1]
        cur_time_range = t_max - t_min
        if cur_time_range < relative_time_range:
            return

        if use_abs_time:
            self.remove_time(t_max - relative_time_range, t_max)
        else:
            self.remove_time(t_max - relative_time_range, np.inf)

    def increase_ev(self, ev: EventBuffer | None) -> None:
        """Append another EventBuffer to this one.

        If ev can be inserted into self, insert it; if not, increase
        the buffer size first.

        Args:
            ev: The EventBuffer to append
        """
        if ev is not None:
            if len(self.x) == 0 or self.i + ev.x.shape[0] > self.x.shape[0] - 1:
                prev_shape = self.x.shape[0]
                x = np.zeros(prev_shape + ev.ts.shape[0], dtype=np.uint16)
                y = np.zeros(prev_shape + ev.ts.shape[0], dtype=np.uint16)
                p = np.zeros(prev_shape + ev.ts.shape[0], dtype=np.uint8)
                ts = np.zeros(prev_shape + ev.ts.shape[0], dtype=np.uint64)
                x[: self.i] = self.x[: self.i]
                y[: self.i] = self.y[: self.i]
                p[: self.i] = self.p[: self.i]
                ts[: self.i] = self.ts[: self.i]
                x[self.i : (self.i + ev.x.shape[0])] = ev.x
                y[self.i : (self.i + ev.x.shape[0])] = ev.y
                p[self.i : (self.i + ev.x.shape[0])] = ev.p
                ts[self.i : (self.i + ev.x.shape[0])] = ev.ts
                self.x = x
                self.y = y
                self.p = p
                self.ts = ts
            else:
                self.x[self.i : self.i + ev.i] = ev.x[: ev.i]
                self.y[self.i : self.i + ev.i] = ev.y[: ev.i]
                self.p[self.i : self.i + ev.i] = ev.p[: ev.i]
                self.ts[self.i : self.i + ev.i] = ev.ts[: ev.i]
            self.i += ev.i

    def copy(self, i1: int, ep: EventBuffer, i2: int) -> None:
        """Copy a single event from another buffer to this one.

        Args:
            i1: Destination position in this buffer
            ep: Source EventBuffer
            i2: Source position in ep
        """
        if i1 < len(self.x):
            self.x[i1] = ep.x[i2]
            self.y[i1] = ep.y[i2]
            self.ts[i1] = ep.ts[i2]
            self.p[i1] = ep.p[i2]
            self.i = i1 + 1

    def merge(self, ep1: EventBuffer, ep2: EventBuffer) -> None:
        """Merge two EventBuffers into this one, sorted by timestamp.

        Args:
            ep1: First EventBuffer
            ep2: Second EventBuffer
        """
        self.__init__(len(ep1.x) + len(ep2.x))
        i1 = 0
        i2 = 0
        for j in range(0, ep1.i + ep2.i, 1):
            if i1 == ep1.i:
                self.copy(j, ep2, i2)
                i2 += 1
            elif i2 == ep2.i:
                self.copy(j, ep1, i1)
                i1 += 1
            else:
                if ep1.ts[i1] < ep2.ts[i2]:
                    self.copy(j, ep1, i1)
                    i1 += 1
                else:
                    self.copy(j, ep2, i2)
                    i2 += 1
        self.i = ep1.i + ep2.i

    def sort(self) -> None:
        """Sort the events by timestamp."""
        ind = np.argsort(self.ts[: self.i])
        self.ts[: self.i] = self.ts[: self.i][ind]
        self.x[: self.i] = self.x[: self.i][ind]
        self.y[: self.i] = self.y[: self.i][ind]
        self.p[: self.i] = self.p[: self.i][ind]

    def add(self, ts: int, y: int, x: int, p: int) -> None:
        """Add a single event to the buffer.

        Args:
            ts: Timestamp in microseconds
            y: Y coordinate
            x: X coordinate
            p: Polarity (0 or 1)
        """
        if self.x.shape[0] == self.i:
            self.increase(1000)
            self.add(ts, y, x, p)
        else:
            self.ts[self.i] = ts
            self.x[self.i] = x
            self.y[self.i] = y
            self.p[self.i] = p
            self.i += 1

    def add_array(
        self,
        ts: NDArray[np.uint64],
        y: NDArray[np.uint16],
        x: NDArray[np.uint16],
        p: int | NDArray[np.uint8],
        inc: int = 1000,
    ) -> None:
        """Add multiple events to the buffer.

        Args:
            ts: Array of timestamps
            y: Array of y coordinates
            x: Array of x coordinates
            p: Polarity value or array of polarities
            inc: Increment size when buffer needs to grow
        """
        s = len(ts)
        if s > len(self.ts) - self.i:
            self.increase(inc)
            self.add_array(ts, y, x, p)
        else:
            self.ts[self.i : self.i + s] = ts
            self.x[self.i : self.i + s] = x
            self.y[self.i : self.i + s] = y
            self.p[self.i : self.i + s] = p
            self.i += s

