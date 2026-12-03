"""
TecQuipment VDAS-F / AFA5 differential pressure cell, read directly over USB HID with hidapi (Windows, macOS,
Linux). No VDAS software needed: this module keeps the VDAS-F streaming itself.

Protocol (from Alex's afa5_reader.py, COMP0219 2026/27):
  - The VDAS-F sends 64-byte HID reports, about 4 per second per device. Each report is one message:
        [0] message counter / part number
        [1] bits 0-2 interface input, bits 3-5 device instance, bit 7 adds 256 to the device id
        [2] device id (1 = AFA5 differential pressure cell, 20 = interface settings)
        [3] payload length
        [4..] payload
    AFA5: device 1 with a 2-byte payload; instance 1 = "DP Cell 1" (the tunnel's airspeed reference), 2 = "DP Cell 2".
    The payload is the pressure in Pa, 16-bit big-endian sign-magnitude (bit 15 set = negative, so 0x8001 is -1 Pa);
    0x7FFF means over range, 0xFFFF under range.
  - Keep-alive: the VDAS-F only streams while it gets a 2-byte output report (report id 0, then 0x01) about every
    600 ms; 0x00 tells it to stop. That is all the VDAS software did for us.
"""
import sys
import threading
import time

import hid

VENDOR_ID, PRODUCT_ID = 0x1781, 0x07EA
AFA5_DEVICE_ID = 1
HEARTBEAT = [0x00, 0x01]    # HID report id 0 + one data byte, as the VDAS software sends it
STOP = [0x00, 0x00]         # what the VDAS software sends when it shuts down
HEARTBEAT_S = 0.6
OVER_RANGE, UNDER_RANGE = 0x7FFF, 0xFFFF
ACTIVE_S = 3.0              # a cell counts as reporting if it sent a pressure message this recently
CHOOSE_WAIT_S = 1.5         # after the first pressure message, wait this long to see which cells report
IN_USE = "tunnel's VDAS box is in use by another program"


def _shared_open_on_macos():
    """macOS: hidapi opens a HID device exclusively by default, and that fails while any other program has the VDAS
    box open, even one that only watches USB devices (Logitech Options+ did, at the tunnel on 3 December 2026). Ask
    for shared access instead. The binding has no Python call for it, so use the C function in its own library."""
    if sys.platform != "darwin":
        return
    setter = getattr(hid, "hid_darwin_set_open_exclusive", None)
    if setter is not None:
        setter(0)
        return
    try:
        import ctypes
        lib = ctypes.CDLL(hid.__file__)
        lib.hid_darwin_set_open_exclusive.argtypes = [ctypes.c_int]
        lib.hid_darwin_set_open_exclusive.restype = None
        lib.hid_darwin_set_open_exclusive(0)
    except (OSError, AttributeError):
        pass                            # an older hidapi: keep its default


def decode(report):
    """(cell, pressure_pa) for an AFA5 message, (cell, 'over'/'under') if out of range, else None."""
    if len(report) >= 65:        # some backends put the report-id byte first; this device has none
        report = report[1:]
    if len(report) < 6:
        return None
    b1 = report[1]
    device_id = report[2] + (256 if b1 & 0x80 else 0)
    cell = (b1 >> 3) & 7         # device instance
    if device_id != AFA5_DEVICE_ID or report[3] != 2:
        return None
    raw = (report[4] << 8) | report[5]
    if raw == OVER_RANGE:
        return cell, "over"
    if raw == UNDER_RANGE:
        return cell, "under"
    mag = raw & 0x7FFF
    return cell, (-mag if raw & 0x8000 else mag)


class GroundTruthReader:
    """Opens the VDAS-F, keeps it streaming with the keep-alive, and passes the readings of one AFA5 cell as
    {"t", "pa", "valid", "cell"} to listener callbacks (called on the reader thread). "valid" is False, and "pa"
    None, while the cell reports over or under range.

    The cell is `cell` if it reports, else the only other AFA5 cell that does (the module's instance switch may have
    been moved). If several other cells report and `cell` doesn't, none is chosen: see cells_active(). If the cell in
    use goes quiet while exactly one other reports, that one is used."""

    def __init__(self, cell=1):
        self.preferred = int(cell)
        self.cell = None                # the AFA5 cell in use, once chosen
        self.last_report = 0.0          # time of the last USB report of any kind (for diagnostics)
        self._seen = [0.0] * 8          # time of the last pressure message from each cell (instance 0-7)
        self._first = 0.0               # time of the first pressure message from any cell
        _shared_open_on_macos()
        self._dev = hid.device()
        try:
            self._dev.open(VENDOR_ID, PRODUCT_ID)
        except (OSError, IOError) as e:
            try:
                detail = self._dev.error() or ""
            except Exception:
                detail = ""
            if "exclusive access" in detail or "already open" in detail:
                raise RuntimeError(f"{IN_USE} - close any other Wind Tunnel Logger window or VDAS tool") from None
            raise RuntimeError(f"tunnel's VDAS box not found ({e})") from None
        self._listeners = []
        self._stop = threading.Event()
        self._alive = True
        self._thread = threading.Thread(target=self._run, name="vdas-hid", daemon=True)
        self._thread.start()

    def _run(self):
        last_tx = 0.0
        try:
            while not self._stop.is_set():
                if time.time() - last_tx >= HEARTBEAT_S:
                    if self._dev.write(HEARTBEAT) < 0:
                        raise OSError("write failed")
                    last_tx = time.time()
                report = self._dev.read(64, 200)         # waits up to 0.2 s
                if not report:
                    continue
                reading = self.handle(report, time.time())
                if reading is None:
                    continue
                for cb in list(self._listeners):
                    try:
                        cb(reading)
                    except Exception as e:
                        print(f"listener error: {e}")
        except (OSError, IOError, ValueError):
            self._alive = False             # unplugged or powered off: the GUI reopens it

    def handle(self, report, now):
        """One USB report: the reading to pass on, or None (another device, or a cell not in use)."""
        self.last_report = now
        msg = decode(report)
        if msg is None:
            return None
        cell, value = msg
        self._first = self._first or now
        self._seen[cell] = now
        self.cell = self._choose(now)
        if cell != self.cell:
            return None
        valid = not isinstance(value, str)
        return {"t": now, "pa": value if valid else None, "valid": valid, "cell": cell}

    def cells_active(self, now=None):
        """AFA5 cells that sent a pressure message in the last few seconds."""
        now = now or time.time()
        return [c for c, t in enumerate(self._seen) if now - t < ACTIVE_S]

    def _choose(self, now):
        active = self.cells_active(now)
        if self.cell is not None:
            others = [c for c in active if c != self.cell]
            return others[0] if self.cell not in active and len(others) == 1 else self.cell
        if self.preferred in active:
            return self.preferred
        if now - self._first < CHOOSE_WAIT_S:      # the preferred cell may just not have spoken yet
            return None
        return active[0] if len(active) == 1 else None

    def add_listener(self, cb):
        self._listeners.append(cb)

    def remove_listener(self, cb):
        if cb in self._listeners:
            self._listeners.remove(cb)

    def is_plugged(self):
        return self._alive and self._thread.is_alive()

    def close(self):
        self._stop.set()
        self._thread.join(1.0)
        try:
            self._dev.write(STOP)           # tell the box we're done, as the VDAS software does
        except (OSError, IOError, ValueError):
            pass
        try:
            self._dev.close()
        except (OSError, IOError, ValueError):
            pass
