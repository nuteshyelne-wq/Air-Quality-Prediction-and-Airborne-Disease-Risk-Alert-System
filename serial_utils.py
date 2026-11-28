# serial_utils.py
"""
Cross-platform serial port discovery for the ESP32 node.

Priority order
--------------
1. The configured port (config.yaml ``serial.port``), if it names a port that
   is valid for the current OS.
2. Every port reported by the OS, with USB-serial adapters (CP210x, CH340,
   FTDI, Silabs, Prolific, WCH …) ranked first.
3. Platform-appropriate fallbacks: ``COM3``–``COM20`` on Windows,
   ``/dev/ttyUSB*`` and ``/dev/ttyACM*`` on Linux/macOS.

``open_serial()`` tries them all and returns the first that opens
*and* produces at least one valid ``temp,hum,gas`` line within the
timeout.  If nothing works it returns ``(None, None)`` — callers
fall back to mock data.

``describe_ports()`` is a diagnostic helper that lists what the OS
currently reports, plus a Windows-only USB device scan for context.
``open_serial_with_retry()`` wraps ``open_serial()`` with N attempts
and a configurable delay between them.
"""

from __future__ import annotations

import logging
import sys
import time
from typing import Optional, Tuple

import serial
from serial.tools import list_ports

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Substrings that identify a USB-serial bridge in a port description / hwid.
# 'com' catches Windows entries whose description is simply "COMx".
_USB_HINTS: Tuple[str, ...] = (
    'usb', 'uart', 'serial',
    'cp210', 'ch340', 'ch341',
    'ftdi', 'silabs', 'wch',
    'prolific', 'acm', 'com',
    'esp', 'arduino',
)

# Platform-specific last-resort port names tried when OS enumeration finds
# nothing.  Kept minimal so we don't burn time on clearly wrong platforms.
if sys.platform.startswith('win'):
    # COM3-COM20 covers virtually every real-world ESP32 assignment on Windows.
    _FALLBACKS: Tuple[str, ...] = tuple(f'COM{n}' for n in range(3, 21))
else:
    _FALLBACKS = ('/dev/ttyUSB0', '/dev/ttyACM0',
                  '/dev/ttyUSB1', '/dev/ttyACM1')

# Baud rates to try if the default fails (ESP32 default is 115200).
_BAUD_CANDIDATES = (115200, 9600, 57600, 38400)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _is_platform_port(port: str) -> bool:
    """Return True when the port name makes sense for the current OS."""
    if sys.platform.startswith('win'):
        return not port.startswith('/dev/')
    return not port.upper().startswith('COM')


def _rank(port_info) -> int:
    """0 = likely USB-serial, 1 = everything else."""
    text = (
        f"{port_info.device} {port_info.description} {port_info.hwid}"
    ).lower()
    return 0 if any(h in text for h in _USB_HINTS) else 1


def _has_valid_data(ser: serial.Serial, lines: int = 3) -> bool:
    """
    Read up to *lines* lines and return True if at least one looks like a
    valid ``temp,hum,gas`` triplet with at least one non-zero value.
    """
    for _ in range(lines):
        try:
            raw = ser.readline()
            line = raw.decode('utf-8', 'ignore').strip()
            parts = line.split(',')
            if len(parts) == 3:
                vals = [float(p) for p in parts]
                if any(v > 0 for v in vals):
                    return True
        except Exception:
            pass
    return False


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def candidate_ports(configured_port: Optional[str] = None) -> list:
    """Return an ordered list of ports to try (no duplicates)."""
    seen: set = set()
    result: list = []

    def _add(p: str) -> None:
        if p and p not in seen and _is_platform_port(p):
            seen.add(p)
            result.append(p)

    # 1. Configured port takes absolute priority.
    if configured_port:
        _add(configured_port)

    # 2. Ports reported by the OS, USB-serial ones first.
    try:
        detected = sorted(list_ports.comports(), key=_rank)
    except Exception:
        detected = []

    for pi in detected:
        _add(pi.device)

    # 3. Platform fallbacks (skipped if already added above).
    for fb in _FALLBACKS:
        _add(fb)

    return result


def open_serial(
    configured_port: Optional[str] = None,
    baud: int = 115200,
    timeout: float = 1.0,
    validate_data: bool = False,
) -> Tuple[Optional[serial.Serial], Optional[str]]:
    """
    Open the first working serial port.

    Parameters
    ----------
    configured_port:
        Preferred port (e.g. ``'COM5'``).  ``None`` → auto-detect.
    baud:
        Baud rate.  115200 is the ESP32 default.
    timeout:
        Read timeout passed to ``serial.Serial``.
    validate_data:
        If True, also check that the port sends at least one valid
        ``temp,hum,gas`` line.  Slower but avoids connecting to unrelated
        serial devices.

    Returns
    -------
    ``(serial.Serial, port_name)`` on success, ``(None, None)`` on failure.
    """
    errors: dict = {}
    for port in candidate_ports(configured_port):
        try:
            ser = serial.Serial(port, baud, timeout=timeout)
            if validate_data:
                if not _has_valid_data(ser):
                    ser.close()
                    errors[port] = 'no valid data received'
                    continue
            return ser, port
        except serial.SerialException as exc:
            errors[port] = str(exc)
        except Exception as exc:
            errors[port] = f"{type(exc).__name__}: {exc}"

    if errors:
        log.debug("open_serial: no port opened. Attempts: %s", errors)
    return None, None


def open_serial_with_retry(
    configured_port: Optional[str] = None,
    baud: int = 115200,
    timeout: float = 1.5,
    attempts: int = 3,
    delay: float = 2.0,
    validate_data: bool = True,
    on_attempt=None,
) -> Tuple[Optional[serial.Serial], Optional[str]]:
    """
    Call ``open_serial()`` up to *attempts* times, waiting *delay* seconds
    between tries.

    Parameters
    ----------
    on_attempt:
        Optional callable ``(attempt, total, error_msg)`` called after each
        failed attempt — useful for showing progress in a UI.

    Returns
    -------
    ``(serial.Serial, port_name)`` or ``(None, None)``.
    """
    for i in range(1, attempts + 1):
        ser, port = open_serial(
            configured_port, baud, timeout=timeout, validate_data=validate_data
        )
        if ser is not None:
            log.info("Serial port opened: %s (attempt %d/%d)", port, i, attempts)
            return ser, port

        msg = f"Attempt {i}/{attempts}: no serial port found."
        log.debug(msg)
        if on_attempt:
            try:
                on_attempt(i, attempts, msg)
            except Exception:
                pass

        if i < attempts:
            time.sleep(delay)

    return None, None


def describe_ports() -> list:
    """
    Human-readable list of ports currently visible to the OS.

    On Windows, also queries the registry for any USB device whose friendly
    name suggests a serial adapter, so the caller gets context even when no
    COM port driver is installed.
    """
    lines: list = []

    try:
        detected = list(list_ports.comports())
        for p in detected:
            lines.append(f"{p.device} — {p.description} [{p.hwid}]")
    except Exception as exc:
        lines.append(f"(port enumeration error: {exc})")

    if not lines:
        lines.append("(no serial ports detected by OS)")

    # Windows: scan registry for USB devices that might be an undriven ESP32.
    if sys.platform.startswith('win'):
        try:
            import winreg
            root = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"SYSTEM\CurrentControlSet\Enum\USB",
            )
            i = 0
            usb_hits: list = []
            while True:
                try:
                    vid_key_name = winreg.EnumKey(root, i)
                    vid_key = winreg.OpenKey(root, vid_key_name)
                    j = 0
                    while True:
                        try:
                            inst_key_name = winreg.EnumKey(vid_key, j)
                            inst_key = winreg.OpenKey(vid_key, inst_key_name)
                            try:
                                name, _ = winreg.QueryValueEx(inst_key, 'FriendlyName')
                                if any(h in name.lower() for h in
                                       ('ch34', 'cp21', 'ftdi', 'prolific',
                                        'serial', 'uart', 'esp', 'arduino')):
                                    usb_hits.append(f"  USB device: {name}")
                            except FileNotFoundError:
                                pass
                            winreg.CloseKey(inst_key)
                            j += 1
                        except OSError:
                            break
                    winreg.CloseKey(vid_key)
                    i += 1
                except OSError:
                    break
            winreg.CloseKey(root)
            if usb_hits:
                lines.append("")
                lines.append("USB serial devices in registry (may need driver):")
                lines.extend(usb_hits)
        except Exception:
            pass

    return lines
