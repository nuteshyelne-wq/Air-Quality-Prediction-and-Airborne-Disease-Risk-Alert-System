#!/usr/bin/env python3
"""
AeroGuard AI - Sensor Bridge
==============================
Tries to open the real ESP32 serial port first (with retries and data
validation).  If the hardware cannot be found after all attempts, it
falls back to a realistic mock data stream automatically.

Stdout format (one line per reading, 2 s default interval):
    <temp>,<hum>,<gas>
    e.g.  24.53,55.12,712

Stderr carries human-readable status messages (prefixed [bridge]).

Usage
-----
    # Auto-detect hardware, mock on failure (default):
    python bridge_real_sensor.py

    # Force mock (useful for CI or demos without hardware):
    python bridge_real_sensor.py --mock

    # Pin a specific port:
    python bridge_real_sensor.py --port COM5

    # Tune retry behaviour:
    python bridge_real_sensor.py --attempts 5 --delay 3

    # Tune mock output speed:
    python bridge_real_sensor.py --interval 1.0
"""

import argparse
import logging
import random
import sys
import time

# Configure logging so [bridge] messages go to stderr clearly.
logging.basicConfig(
    stream=sys.stderr,
    level=logging.WARNING,
    format='[bridge] %(message)s',
)
log = logging.getLogger('bridge')
log.setLevel(logging.DEBUG)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _out(line: str) -> None:
    """Write a sensor reading line to stdout, flushed immediately."""
    print(line, flush=True)


def _info(msg: str) -> None:
    log.info(msg)


def _warn(msg: str) -> None:
    log.warning(msg)


# ---------------------------------------------------------------------------
# Real-hardware probe
# ---------------------------------------------------------------------------

def _probe_hardware(port, attempts, delay, baud):
    """
    Attempt to open the serial port *attempts* times.

    Returns an open serial.Serial on success, None on failure.
    Logs each attempt result to stderr.
    """
    from serial_utils import open_serial_with_retry, describe_ports

    _info(f"Probing for ESP32 (up to {attempts} attempt(s), {delay}s between)…")

    def _on_attempt(i, total, msg):
        _info(msg)

    ser, found = open_serial_with_retry(
        configured_port=port,
        baud=baud,
        timeout=2.0,
        attempts=attempts,
        delay=delay,
        validate_data=True,
        on_attempt=_on_attempt,
    )

    if ser is not None:
        _info(f"✓ Physical ESP32 found on {found}")
        return ser

    # --- Hardware not found: show diagnostics ---
    _warn("No ESP32 detected. Diagnostic info:")
    for line in describe_ports():
        _warn(f"  {line}")
    _warn("")
    _warn("Common fixes:")
    _warn("  • Plug in the ESP32 USB cable and re-run.")
    _warn("  • Install the CH340/CP2102 driver if the port doesn't appear:")
    _warn("    CH340: https://www.wch-ic.com/downloads/CH341SER_EXE.html")
    _warn("    CP2102: https://www.silabs.com/developers/usb-to-uart-bridge-vcp-drivers")
    _warn("  • Check Device Manager → Ports (COM & LPT) for the port number.")
    _warn("  • If the port shows as 'Access denied', close the Streamlit dashboard first.")
    _warn("")
    _warn("→ Falling back to MOCK data stream.")
    return None


# ---------------------------------------------------------------------------
# Mock data generator
# ---------------------------------------------------------------------------

class _MockStream:
    """Realistic mock ESP32 telemetry."""

    _SCENARIOS = ['healthy', 'healthy', 'healthy', 'rising', 'spike', 'falling']

    def __init__(self):
        self._t = 24.5
        self._h = 55.0
        self._g = 700.0
        self._tick = 0
        self._scenario = 'healthy'

    def next(self):
        self._tick += 1
        if self._tick % 30 == 0:
            self._scenario = random.choice(self._SCENARIOS)

        s = self._scenario
        if s == 'healthy':
            self._t = self._t * 0.95 + 24.5 * 0.05
            self._h = self._h * 0.95 + 55.0 * 0.05
            self._g = self._g * 0.95 + 700.0 * 0.05
            t = self._t + random.uniform(-0.3,  0.3)
            h = self._h + random.uniform(-1.0,  1.0)
            g = self._g + random.uniform(-8.0,  8.0)
        elif s == 'rising':
            self._g += random.uniform(0, 15)
            self._t += random.uniform(0, 0.2)
            t = self._t + random.uniform(-0.2,  0.2)
            h = self._h + random.uniform(-0.5,  0.5)
            g = self._g + random.uniform(-4.0,  4.0)
        elif s == 'spike':
            if self._g < 1600:
                self._g += random.uniform(50, 90)
            t = self._t + random.uniform(-0.2, 0.2)
            h = self._h + random.uniform(-0.5, 0.5)
            g = self._g + random.uniform(-6.0, 6.0)
        else:  # falling
            if self._g > 500:
                self._g -= random.uniform(15, 30)
            self._t = self._t * 0.98 + 24.5 * 0.02
            t = self._t + random.uniform(-0.2, 0.2)
            h = self._h + random.uniform(-0.5, 0.5)
            g = self._g + random.uniform(-6.0, 6.0)

        t = max(15.0, min(45.0, t))
        h = max(20.0, min(90.0, h))
        g = max(300.0, min(2200.0, g))
        return t, h, g


# ---------------------------------------------------------------------------
# Run loops
# ---------------------------------------------------------------------------

def _run_real(ser, interval: float) -> None:
    """Forward lines from a real serial port to stdout."""
    _info("Forwarding live ESP32 data to stdout…")
    try:
        while True:
            try:
                raw = ser.readline()
                line = raw.decode('utf-8', 'ignore').strip()
                if line:
                    _out(line)
            except Exception as exc:
                _warn(f"Serial read error: {exc} — switching to mock.")
                break
    finally:
        try:
            ser.close()
        except Exception:
            pass


def _run_mock(interval: float) -> None:
    """Emit mock sensor readings to stdout at *interval* seconds."""
    _info(f"Mock stream running (interval={interval}s). Ctrl-C to stop.")
    mock = _MockStream()
    while True:
        t, h, g = mock.next()
        _out(f"{t:.2f},{h:.2f},{g:.0f}")
        time.sleep(interval)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="AeroGuard sensor bridge: real ESP32 → mock fallback."
    )
    parser.add_argument(
        '--mock', action='store_true',
        help='Skip hardware probe and go straight to mock mode.',
    )
    parser.add_argument(
        '--port', default=None, metavar='PORT',
        help='Force a specific serial port (e.g. COM5 or /dev/ttyUSB0).',
    )
    parser.add_argument(
        '--baud', type=int, default=115200, metavar='BAUD',
        help='Baud rate (default: 115200).',
    )
    parser.add_argument(
        '--attempts', type=int, default=3, metavar='N',
        help='Number of connection attempts before giving up (default: 3).',
    )
    parser.add_argument(
        '--delay', type=float, default=2.0, metavar='SECS',
        help='Seconds between connection attempts (default: 2).',
    )
    parser.add_argument(
        '--interval', type=float, default=2.0, metavar='SECS',
        help='Output interval in mock mode (default: 2 s).',
    )
    args = parser.parse_args()

    if args.mock:
        _info("Mock mode forced by --mock flag.")
        try:
            _run_mock(args.interval)
        except KeyboardInterrupt:
            _info("Stopped.")
        return

    # --- Try real hardware first ---
    ser = _probe_hardware(
        port=args.port,
        attempts=args.attempts,
        delay=args.delay,
        baud=args.baud,
    )

    try:
        if ser is not None:
            _run_real(ser, args.interval)
            # If _run_real returns (serial error), fall through to mock
            _info("Serial connection lost — continuing with mock data.")
        _run_mock(args.interval)
    except KeyboardInterrupt:
        _info("Stopped.")


if __name__ == '__main__':
    main()
