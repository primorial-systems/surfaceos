"""
Serial-protocol loopback unit tests for `UMASerialHardwareDriver` and ESP32 UMA firmware.

Verifies:
1. JSON `PING`, `STATUS`, `CAL`, `CAL_SAVE`, `CAL_LOAD`, `STREAM`, and `DTN` protocol
   round-trips between `surfaceos.hal.UMASerialHardwareDriver` and a virtual ESP32
   loopback device.
2. Interleaved compact >=20 FPS telemetry frames (`{"m":"D5","g":3,...}`) ahead of a
   `DTN` or `STATUS` reply are cleanly skipped by `UMASerialHardwareDriver`.
3. `DtNSchurLayer2D` reconstructs `Lambda_sigma` and computes `kron_effective_resistance`
   end-to-end over the `DTN` serial loopback matching `UMADigitalTwin` exactly.
4. Firmware `.ino` sources and WebSerial console HTML implement the matching handlers.
"""

from __future__ import annotations

from collections import deque
import json
from pathlib import Path
import unittest

import surfaceos as sos
from surfaceos.hal import ExecutionContext, UMADigitalTwin, UMASerialHardwareDriver


class VirtualESP32LoopbackSerial:
    """In-memory pyserial-compatible loopback simulating ESP32 UMA firmware v1.1."""

    def __init__(self, n_grid: int = 5, p_ports: int = 12) -> None:
        self.n_grid = n_grid
        self.p_ports = p_ports
        self.twin = UMADigitalTwin(n_grid=n_grid, p_ports=p_ports)
        self.rx_queue: deque[bytes] = deque()
        self.tx_log: list[str] = []
        self.calibrated = False
        self.nvs_cal: dict[str, object] | None = None
        self.stream_enabled = True
        self.fast_stream = False
        self.compact_stream = False
        self.stream_hz = 10
        self.inject_interleaved_telemetry = False

    def _queue_json(self, obj: dict[str, object]) -> None:
        self.rx_queue.append((json.dumps(obj) + "\n").encode("utf-8"))

    def reboot(self) -> None:
        """Simulate power-cycle reboot: volatile calibration clears, NVS remains."""
        self.calibrated = False
        self.rx_queue.clear()

    def write(self, data: bytes) -> int:
        text = data.decode("utf-8").strip()
        self.tx_log.append(text)

        if self.inject_interleaved_telemetry:
            # Simulate 2 compact >=20 FPS frames already buffered on USB before reply
            for _ in range(2):
                self._queue_json(
                    {
                        "m": "D5",
                        "g": 3,
                        "p": [1.65] * 9,
                        "b": [0.02] * 9,
                        "c": [1.05] * 9,
                    }
                )

        if text.startswith("{"):
            pkt = json.loads(text)
            cmd = pkt.get("cmd", "")
            if cmd == "PING":
                self._queue_json(
                    {"cmd": "PING", "ok": True, "pong": True, "fw": "1.1.0", "mode": "DAY1_5X5"}
                )
            elif cmd == "STATUS":
                self._queue_json(
                    {
                        "cmd": "STATUS",
                        "ok": True,
                        "fw": "1.1.0",
                        "mode": "DAY1_5X5",
                        "n_grid": self.n_grid,
                        "p_ports": self.p_ports,
                        "calibrated": self.calibrated,
                        "nvs_saved": self.nvs_cal is not None,
                        "stream_enabled": self.stream_enabled,
                        "fast_stream": self.fast_stream,
                        "compact_stream": self.compact_stream,
                        "stream_hz": self.stream_hz,
                    }
                )
            elif cmd == "CAL":
                self.calibrated = True
                self.nvs_cal = {"n_grid": self.n_grid, "baseline": [1.65] * 9}
                self._queue_json(
                    {"cmd": "CAL", "event": "CALIBRATED_BASELINE", "ok": True, "nvs_saved": True}
                )
            elif cmd == "CAL_SAVE":
                if self.calibrated:
                    self.nvs_cal = {"n_grid": self.n_grid, "baseline": [1.65] * 9}
                self._queue_json(
                    {
                        "cmd": "CAL_SAVE",
                        "event": "CAL_SAVED",
                        "ok": self.nvs_cal is not None,
                        "calibrated": self.calibrated,
                    }
                )
            elif cmd == "CAL_LOAD":
                loaded = self.nvs_cal is not None
                if loaded:
                    self.calibrated = True
                self._queue_json(
                    {
                        "cmd": "CAL_LOAD",
                        "event": "CAL_LOADED",
                        "ok": loaded,
                        "calibrated": self.calibrated,
                    }
                )
            elif cmd == "STREAM":
                self.stream_enabled = bool(pkt.get("enabled", self.stream_enabled))
                self.fast_stream = bool(pkt.get("fast", self.fast_stream))
                self.compact_stream = bool(pkt.get("compact", self.compact_stream))
                self.stream_hz = int(pkt.get("hz", self.stream_hz))
                self._queue_json(
                    {
                        "cmd": "STREAM",
                        "ok": True,
                        "stream_enabled": self.stream_enabled,
                        "fast_stream": self.fast_stream,
                        "compact_stream": self.compact_stream,
                        "stream_hz": self.stream_hz,
                    }
                )
            elif cmd == "DTN":
                v_mat = pkt["V"]
                i_ports, phi_grid = self.twin.measure_port_currents(v_mat)
                self._queue_json(
                    {
                        "cmd": "DTN",
                        "ok": True,
                        "mode": "DAY1_5X5",
                        "n_grid": self.n_grid,
                        "p_ports": self.p_ports,
                        "I_ports": i_ports,
                        "phi_grid": phi_grid,
                    }
                )
        else:
            if text == "CAL":
                self.calibrated = True
                self.nvs_cal = {"n_grid": self.n_grid, "baseline": [1.65] * 9}
                self._queue_json({"event": "CALIBRATED_BASELINE", "nvs_saved": True})
            elif text == "PING":
                self._queue_json({"cmd": "PING", "ok": True, "pong": True, "fw": "1.1.0"})
        return len(data)

    def readline(self) -> bytes:
        if not self.rx_queue:
            return b""
        return self.rx_queue.popleft()


class TestSerialProtocolLoopback(unittest.TestCase):
    def _make_attached_driver(
        self, n_grid: int = 5, p_ports: int = 12
    ) -> tuple[UMASerialHardwareDriver, VirtualESP32LoopbackSerial]:
        drv = UMASerialHardwareDriver(n_grid=n_grid, p_ports=p_ports, fallback_to_twin=True)
        loop = VirtualESP32LoopbackSerial(n_grid=n_grid, p_ports=p_ports)
        drv._serial_conn = loop
        drv.connected_port = "loopback://esp32"
        return drv, loop

    def test_ping_status_stream_and_nvs_roundtrip(self) -> None:
        drv, loop = self._make_attached_driver()
        self.assertTrue(drv.is_physical_hardware_attached)

        pong = drv.ping()
        self.assertTrue(pong["ok"])
        self.assertTrue(pong["pong"])

        st0 = drv.status()
        self.assertFalse(st0["calibrated"])
        self.assertFalse(st0["nvs_saved"])

        cal = drv.send_command({"cmd": "CAL"})
        self.assertTrue(cal["ok"])
        self.assertTrue(cal["nvs_saved"])

        stream = drv.set_stream_mode(enabled=True, fast=True, compact=True, hz=25)
        self.assertTrue(stream["fast_stream"])
        self.assertTrue(stream["compact_stream"])
        self.assertGreaterEqual(stream["stream_hz"], 20)

        # Simulate power-cycle reboot and verify NVS calibration restore
        loop.reboot()
        st_reboot = drv.status()
        self.assertFalse(st_reboot["calibrated"])
        self.assertTrue(st_reboot["nvs_saved"])

        loaded = drv.load_calibration()
        self.assertTrue(loaded["ok"])
        self.assertTrue(loaded["calibrated"])

    def test_dtn_protocol_and_interleaved_compact_stream_skip(self) -> None:
        drv, loop = self._make_attached_driver(n_grid=5, p_ports=12)
        loop.inject_interleaved_telemetry = True

        ctx = ExecutionContext(backend="hardware:usb", fallback_to_twin=True)
        ctx._hw_drivers[(5, 12)] = drv

        dtn_hw = sos.DtNSchurLayer2D(n_grid=5, p_ports=12, context=ctx)
        dtn_sw = sos.DtNSchurLayer2D(
            n_grid=5, p_ports=12, context=ExecutionContext(backend="python")
        )

        lam_hw = dtn_hw.reconstruct_dtn_matrix()
        lam_sw = dtn_sw.reconstruct_dtn_matrix()
        max_diff = max(
            abs(lam_hw[r][c] - lam_sw[r][c]) for r in range(12) for c in range(12)
        )
        self.assertLess(max_diff, 1e-12)
        self.assertTrue(any('"cmd": "DTN"' in msg for msg in loop.tx_log))

        r_hw = dtn_hw.kron_effective_resistance(0, 6)
        r_sw = dtn_sw.kron_effective_resistance(0, 6)
        self.assertAlmostEqual(r_hw, r_sw, places=10)

    def test_firmware_and_console_contain_required_handlers(self) -> None:
        ps_root = Path(__file__).resolve().parents[3]
        fw_main = ps_root / "07_Prototype_Rev0_UMA64_ESP32" / "firmware_esp32" / "uma_esp32_surface_firmware.ino"
        fw_starter = ps_root / "12_GitHub_Organization_Repos" / "uma-hardware-starter" / "firmware_esp32" / "uma_day1_5x5_starter.ino"
        console_html = ps_root / "12_GitHub_Organization_Repos" / "uma-hardware-starter" / "webserial_console" / "SurfaceOS_ESP32_Hardware_Console.html"

        for fw_path in (fw_main, fw_starter):
            if not fw_path.exists():
                self.skipTest(f"Firmware path not present in standalone repo checkout: {fw_path}")
            txt = fw_path.read_text(encoding="utf-8")
            for token in ("Preferences.h", '"DTN"', '"PING"', '"STATUS"', '"CAL_SAVE"', '"CAL_LOAD"', '"STREAM"', '"I_ports"', '"phi_grid"'):
                self.assertIn(token, txt, msg=f"Missing {token} in {fw_path.name}")

        if console_html.exists():
            html_txt = console_html.read_text(encoding="utf-8")
            for token in ("Fast 25 FPS", "normalizePacket", "CAL_LOAD", "STATUS"):
                self.assertIn(token, html_txt)


if __name__ == "__main__":
    unittest.main()
