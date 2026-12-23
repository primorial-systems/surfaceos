"""
SurfaceOS Hardware & Representational Abstraction Layer (HAL)
=============================================================

Implements the Write-Once execution model across:
1. Representational Software Backends (`"python"`, `"numpy"`, `"torch"`)
2. Physical Metasurface Hardware (`"hardware:usb"`, `"hardware:uma64"`, `"hardware:uma169"`)
3.Calibrated Hardware Digital Twin (`"hardware:twin"`)
4. Automatic Theorem-II Substrate Selection (`"auto"`)
"""

from __future__ import annotations

from dataclasses import dataclass
import glob
import json
import math
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import numpy as _np  # type: ignore
    HAS_NUMPY = True
except ImportError:
    _np = None
    HAS_NUMPY = False

try:
    import torch as _torch  # type: ignore
    HAS_TORCH = True
except ImportError:
    _torch = None
    HAS_TORCH = False

try:
    import serial as _pyserial  # type: ignore
    HAS_PYSERIAL = True
except ImportError:
    _pyserial = None
    HAS_PYSERIAL = False


@dataclass(frozen=True)
class SubstrateDecision:
    """Result of the Substrate Cost & Representational Compression crossover law."""

    recommended_backend: str
    regime: str
    compression_ratio_gamma: float
    emulation_factor_kappa: float
    net_representational_gain: float
    crossover_dofs: int
    rationale: str


class SubstrateAdvisor:
    """
    Automatic decision engine implementing the Substrate Cost & Representational
    Compression Principle:
      - Whenever Gamma_comp(N) > kappa_emul(N) on a Digital-In -> Digital-Out task
        below the on-die converter crossover M_cross, representational software
        simulation on commodity digital silicon wins ($0 custom BOM).
      - When transducing live physical fields (`modality="physical"`) or operating
        above M_cross with attached co-processor hardware, physical execution wins.
    """

    @staticmethod
    def decide(
        modality: str = "digital",
        dofs: int = 1024,
        compression_gamma: float = 29.7,
        emulation_kappa: float = 1.8,
        has_usb_hardware: bool = False,
        on_die_chiplet_gsas: float = 0.0,
        prefer_accelerator: bool = True,
    ) -> SubstrateDecision:
        net_gain = compression_gamma / max(1e-9, emulation_kappa)
        m_cross = 3000 if on_die_chiplet_gsas >= 32.0 else 10_000_000

        if modality.lower() in ("physical", "rf", "acoustic", "ndt", "thermal", "hardware"):
            backend = "hardware:usb" if has_usb_hardware else "hardware:twin"
            return SubstrateDecision(
                recommended_backend=backend,
                regime="REGIME_C_PHYSICAL_TRANSDUCTION",
                compression_ratio_gamma=compression_gamma,
                emulation_factor_kappa=emulation_kappa,
                net_representational_gain=net_gain,
                crossover_dofs=m_cross,
                rationale=(
                    "Workload interacts directly with physical waves/fields (zero ADC/DAC "
                    "serialization penalty); dispatching to physical UMA surface driver."
                ),
            )

        if on_die_chiplet_gsas >= 32.0 and dofs >= m_cross and has_usb_hardware:
            return SubstrateDecision(
                recommended_backend="hardware:usb",
                regime="REGIME_B_CHIPLET_COPROCESSOR",
                compression_ratio_gamma=compression_gamma,
                emulation_factor_kappa=emulation_kappa,
                net_representational_gain=net_gain,
                crossover_dofs=m_cross,
                rationale=(
                    f"DoF count ({dofs}) exceeds on-die {on_die_chiplet_gsas:.0f} GSa/s "
                    f"crossover M_cross={m_cross}; dispatching to co-processor hardware."
                ),
            )

        if prefer_accelerator and HAS_TORCH:
            rep_backend = "torch"
        elif prefer_accelerator and HAS_NUMPY:
            rep_backend = "numpy"
        else:
            rep_backend = "python"

        return SubstrateDecision(
            recommended_backend=rep_backend,
            regime="REGIME_A_REPRESENTATIONAL_SILICON",
            compression_ratio_gamma=compression_gamma,
            emulation_factor_kappa=emulation_kappa,
            net_representational_gain=net_gain,
            crossover_dofs=m_cross,
            rationale=(
                f"Digital-In -> Digital-Out with Gamma_comp={compression_gamma:.2f}x > "
                f"kappa_emul={emulation_kappa:.2f}x (net {net_gain:.2f}x silicon gain) "
                f"and DoFs ({dofs}) < M_cross ({m_cross}); running representational "
                f"'{rep_backend}' backend ($0 custom hardware BOM)."
            ),
        )


def _cholesky_spd(mat: Sequence[Sequence[float]]) -> List[List[float]]:
    n = len(mat)
    low = [[0.0] * n for _ in range(n)]
    for i in range(n):
        li = low[i]
        ai = mat[i]
        for j in range(i):
            lj = low[j]
            s = ai[j]
            for k in range(j):
                s -= li[k] * lj[k]
            li[j] = s / lj[j]
        s = ai[i]
        for k in range(i):
            s -= li[k] * li[k]
        li[i] = math.sqrt(max(1e-18, s))
    return low


def _cholesky_solve_multi(
    low: Sequence[Sequence[float]], rhs_cols: Sequence[Sequence[float]]
) -> List[List[float]]:
    n = len(low)
    sols: List[List[float]] = []
    for rhs in rhs_cols:
        y = [0.0] * n
        for i in range(n):
            s = float(rhs[i])
            li = low[i]
            for k in range(i):
                s -= li[k] * y[k]
            y[i] = s / li[i]
        x = [0.0] * n
        for i in range(n - 1, -1, -1):
            s = y[i]
            for k in range(i + 1, n):
                s -= low[k][i] * x[k]
            x[i] = s / low[i][i]
        sols.append(x)
    return sols


def build_perimeter_port_incidence(
    n_grid: int = 15, p_ports: int = 24
) -> Tuple[List[Tuple[int, int]], List[int]]:
    """Map the `4 * (n_grid - 1)` perimeter nodes evenly onto `p_ports` Kelvin ports."""
    if n_grid < 3:
        raise ValueError("n_grid must be >= 3")
    perim = (
        [(0, c) for c in range(n_grid - 1)]
        + [(r, n_grid - 1) for r in range(n_grid - 1)]
        + [(n_grid - 1, c) for c in range(n_grid - 1, 0, -1)]
        + [(r, 0) for r in range(n_grid - 1, 0, -1)]
    )
    n_perim = len(perim)
    if p_ports <= 0 or p_ports > n_perim:
        raise ValueError(f"p_ports must lie in [1, {n_perim}]")
    port_of_k = [0] * n_perim
    for p in range(p_ports):
        k0 = (n_perim * p) // p_ports
        k1 = (n_perim * (p + 1)) // p_ports - 1
        for k in range(k0, max(k0, k1) + 1):
            if k < n_perim:
                port_of_k[k] = p
    return perim, port_of_k


class UMADigitalTwin:
    """
    Calibrated physics digital twin for Primorial UMA computational surfaces:
      - Day-1 5x5 lattice (12 ports, 9 interior nodes)
      - UMA-64 Rev-0 8x8 lattice (16 ports, 36 interior nodes)
      - UMA-169 Device 9 15x15 lattice (24 ports, 169 interior nodes)
    """

    def __init__(self, n_grid: int = 15, p_ports: int = 24, gamma_leak: float = 0.0) -> None:
        self.n_grid = n_grid
        self.p_ports = p_ports
        self.gamma_leak = gamma_leak
        self.sigma_grid: List[List[float]] = [
            [1.0 for _ in range(n_grid)] for _ in range(n_grid)
        ]

    def set_conductance_grid(self, sigma_grid: Sequence[Sequence[float]]) -> None:
        if len(sigma_grid) != self.n_grid or any(len(r) != self.n_grid for r in sigma_grid):
            raise ValueError(f"Expected {self.n_grid}x{self.n_grid} conductance grid.")
        self.sigma_grid = [[max(1e-6, float(v)) for v in row] for row in sigma_grid]

    def measure_port_currents(
        self, port_voltages_kxP: Sequence[Sequence[float]]
    ) -> Tuple[List[List[float]], List[List[List[float]]]]:
        """Clamp `K` voltage patterns across `P` perimeter ports; return `(I_ports, phi_grid)`."""
        n = self.n_grid
        p_cnt = self.p_ports
        perim, port_of_k = build_perimeter_port_incidence(n, p_cnt)
        n_perim = len(perim)
        perim_idx = {rc: k for k, rc in enumerate(perim)}
        int_nodes = [(r, c) for r in range(1, n - 1) for c in range(1, n - 1)]
        n_int = len(int_nodes)
        int_idx = {rc: m for m, rc in enumerate(int_nodes)}

        def gid(r: int, c: int) -> int:
            if (r, c) in perim_idx:
                return perim_idx[(r, c)]
            return n_perim + int_idx[(r, c)]

        total = n * n
        lap = [[0.0] * total for _ in range(total)]
        for r in range(n):
            for c in range(n):
                u = gid(r, c)
                su = self.sigma_grid[r][c]
                if r + 1 < n:
                    v = gid(r + 1, c)
                    g = 0.5 * (su + self.sigma_grid[r + 1][c])
                    lap[u][u] += g
                    lap[v][v] += g
                    lap[u][v] -= g
                    lap[v][u] -= g
                if c + 1 < n:
                    v = gid(r, c + 1)
                    g = 0.5 * (su + self.sigma_grid[r][c + 1])
                    lap[u][u] += g
                    lap[v][v] += g
                    lap[u][v] -= g
                    lap[v][u] -= g
                if u >= n_perim and self.gamma_leak > 0.0:
                    lap[u][u] += self.gamma_leak

        l_ii = [row[n_perim:] for row in lap[n_perim:]]
        chol = _cholesky_spd(l_ii)

        k_batch = len(port_voltages_kxP)
        phi_b_cols = [
            [float(port_voltages_kxP[k][port_of_k[b]]) for b in range(n_perim)]
            for k in range(k_batch)
        ]
        rhs_cols: List[List[float]] = []
        for k in range(k_batch):
            pb = phi_b_cols[k]
            rhs = [0.0] * n_int
            for m in range(n_int):
                row_ib = lap[n_perim + m]
                s = 0.0
                for b in range(n_perim):
                    if row_ib[b] != 0.0:
                        s -= row_ib[b] * pb[b]
                rhs[m] = s
            rhs_cols.append(rhs)

        phi_i_cols = _cholesky_solve_multi(chol, rhs_cols)
        i_ports = [[0.0] * p_cnt for _ in range(k_batch)]
        phi_grid = [[[0.0] * n for _ in range(n)] for _ in range(k_batch)]

        for k in range(k_batch):
            pb = phi_b_cols[k]
            pi = phi_i_cols[k]
            for b in range(n_perim):
                row_b = lap[b]
                ib = sum(row_b[b2] * pb[b2] for b2 in range(n_perim)) + sum(
                    row_b[n_perim + m] * pi[m] for m in range(n_int)
                )
                i_ports[k][port_of_k[b]] += ib
            for (r, c), b in perim_idx.items():
                phi_grid[k][r][c] = pb[b]
            for (r, c), m in int_idx.items():
                phi_grid[k][r][c] = pi[m]

        return i_ports, phi_grid


class UMASerialHardwareDriver:
    """
    USB-Serial / WebSerial bridge for ESP32 (`Day-1 5x5` & `UMA-64 Rev-0`) and
    Teensy 4.1 (`UMA-169 Device 9`) physical computational surfaces.
    Automatically falls back to `UMADigitalTwin` when `fallback_to_twin=True`
    and no physical USB board is attached.
    """

    def __init__(
        self,
        serial_port: Optional[str] = None,
        baudrate: int = 115200,
        n_grid: int = 15,
        p_ports: int = 24,
        fallback_to_twin: bool = True,
    ) -> None:
        self.baudrate = baudrate
        self.n_grid = n_grid
        self.p_ports = p_ports
        self.fallback_to_twin = fallback_to_twin
        self.twin = UMADigitalTwin(n_grid=n_grid, p_ports=p_ports)
        self._serial_conn: Any = None
        self.connected_port: Optional[str] = None

        port = serial_port or self.discover_usb_port()
        if port and HAS_PYSERIAL:
            try:
                self._serial_conn = _pyserial.Serial(port, baudrate=baudrate, timeout=1.0)
                self.connected_port = port
            except Exception:
                if not fallback_to_twin:
                    raise
        elif serial_port and not fallback_to_twin:
            raise RuntimeError(
                f"Cannot open hardware serial port '{serial_port}' (pyserial installed: {HAS_PYSERIAL})."
            )

    @staticmethod
    def discover_usb_port() -> Optional[str]:
        patterns = (
            "/dev/cu.usbserial*",
            "/dev/cu.usbmodem*",
            "/dev/cu.SLAB_USBtoUART*",
            "/dev/ttyACM*",
            "/dev/ttyUSB*",
        )
        for pat in patterns:
            matches = sorted(glob.glob(pat))
            if matches:
                return matches[0]
        return None

    @property
    def is_physical_hardware_attached(self) -> bool:
        return self._serial_conn is not None

    @staticmethod
    def _is_unsolicited_telemetry(pkt: Dict[str, Any]) -> bool:
        """Return True for periodic streaming frames that are not command replies."""
        if "cmd" in pkt or "event" in pkt or "status" in pkt or "I_ports" in pkt:
            return False
        return ("mode" in pkt or "m" in pkt) and ("grid" in pkt or "g" in pkt)

    def _read_json_reply(self, max_lines: int = 24) -> Optional[Dict[str, Any]]:
        """Read lines from serial, skipping unsolicited telemetry frames."""
        if self._serial_conn is None:
            return None
        for _ in range(max_lines):
            raw = self._serial_conn.readline()
            if not raw:
                break
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("{"):
                continue
            try:
                pkt = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(pkt, dict) and not self._is_unsolicited_telemetry(pkt):
                return pkt
        return None

    def send_command(self, cmd: str | Dict[str, Any]) -> Dict[str, Any]:
        """Send a single-line text or JSON command (`CAL`, `PING`, `STATUS`, `STREAM`, etc.) to the UMA MCU."""
        payload = json.dumps(cmd) if isinstance(cmd, dict) else cmd.strip()
        if self._serial_conn is not None:
            self._serial_conn.write((payload + "\n").encode("utf-8"))
            reply = self._read_json_reply(max_lines=24)
            if reply is not None:
                return reply
            return {"ok": True, "raw": "", "hardware": True}
        return {
            "ok": True,
            "cmd": payload,
            "hardware": False,
            "simulated_by": f"UMADigitalTwin({self.n_grid}x{self.n_grid}, {self.p_ports}P)",
        }

    def ping(self) -> Dict[str, Any]:
        """Check hardware MCU liveness via JSON `PING`."""
        return self.send_command({"cmd": "PING"})

    def status(self) -> Dict[str, Any]:
        """Query firmware mode, calibration, NVS persistence, and streaming rate."""
        return self.send_command({"cmd": "STATUS"})

    def set_stream_mode(
        self,
        enabled: bool = True,
        fast: bool = True,
        compact: bool = True,
        hz: int = 25,
    ) -> Dict[str, Any]:
        """Configure MCU telemetry streaming rate and compact >=20 FPS JSON framing."""
        return self.send_command(
            {
                "cmd": "STREAM",
                "enabled": bool(enabled),
                "fast": bool(fast),
                "compact": bool(compact),
                "hz": int(max(1, min(60, hz))),
            }
        )

    def save_calibration(self) -> Dict[str, Any]:
        """Persist active baseline calibration to ESP32 NVS flash."""
        return self.send_command({"cmd": "CAL_SAVE"})

    def load_calibration(self) -> Dict[str, Any]:
        """Restore baseline calibration from ESP32 NVS flash."""
        return self.send_command({"cmd": "CAL_LOAD"})

    def measure_port_currents(
        self, port_voltages_kxP: Sequence[Sequence[float]]
    ) -> Tuple[List[List[float]], List[List[List[float]]]]:
        if self._serial_conn is not None:
            payload = json.dumps({"cmd": "DTN", "V": [list(row) for row in port_voltages_kxP]})
            self._serial_conn.write((payload + "\n").encode("utf-8"))
            for _ in range(24):
                raw = self._serial_conn.readline()
                if not raw:
                    break
                line = raw.decode("utf-8", errors="replace").strip()
                if not line.startswith("{"):
                    continue
                try:
                    resp = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(resp, dict) and "I_ports" in resp and "phi_grid" in resp:
                    return resp["I_ports"], resp["phi_grid"]
        return self.twin.measure_port_currents(port_voltages_kxP)


_HARDWARE_BACKEND_FACTORIES: Dict[str, Any] = {}


def register_hardware_backend(backend_name: str, driver_factory: Any) -> None:
    """Register an external or enterprise hardware driver factory for `ExecutionContext`."""
    if not backend_name.startswith("hardware:"):
        raise ValueError("Registered hardware backend names must start with 'hardware:'")
    _HARDWARE_BACKEND_FACTORIES[backend_name] = driver_factory


def unregister_hardware_backend(backend_name: str) -> None:
    """Remove a previously registered hardware backend factory."""
    _HARDWARE_BACKEND_FACTORIES.pop(backend_name, None)


def list_registered_hardware_backends() -> Tuple[str, ...]:
    """Return registered dynamic hardware backend names."""
    return tuple(sorted(_HARDWARE_BACKEND_FACTORIES.keys()))


class ExecutionContext:
    """
    Unified Write-Once Execution Context shared across all SurfaceOS operators.

    Parameters
    ----------
    backend : str
        One of `"auto"`, `"python"`, `"numpy"`, `"torch"`, `"hardware:usb"`,
        `"hardware:twin"`, `"hardware:uma64"`, or `"hardware:uma169"`.
    """

    VALID_BACKENDS = (
        "auto",
        "python",
        "numpy",
        "torch",
        "hardware:usb",
        "hardware:twin",
        "hardware:uma64",
        "hardware:uma169",
    )

    def __init__(
        self,
        backend: str = "auto",
        modality: str = "digital",
        dofs: int = 1024,
        serial_port: Optional[str] = None,
        fallback_to_twin: bool = True,
        precision: str = "int4",
    ) -> None:
        if backend not in self.VALID_BACKENDS:
            if backend.startswith("hardware:"):
                from .enterprise import load_enterprise
                load_enterprise()
            if backend not in _HARDWARE_BACKEND_FACTORIES:
                raise ValueError(
                    f"Unknown backend '{backend}'. Choose from {self.VALID_BACKENDS + list_registered_hardware_backends()}."
                )
        self.requested_backend = backend
        self.modality = modality
        self.dofs = dofs
        self.precision = precision
        self.serial_port = serial_port
        self.fallback_to_twin = fallback_to_twin

        usb_port = serial_port or UMASerialHardwareDriver.discover_usb_port()
        self.decision: Optional[SubstrateDecision] = None

        if backend == "auto":
            self.decision = SubstrateAdvisor.decide(
                modality=modality,
                dofs=dofs,
                has_usb_hardware=(usb_port is not None and HAS_PYSERIAL),
            )
            self.active_backend = self.decision.recommended_backend
        elif backend == "numpy" and not HAS_NUMPY:
            self.active_backend = "python"
        elif backend == "torch" and not HAS_TORCH:
            self.active_backend = "numpy" if HAS_NUMPY else "python"
        else:
            self.active_backend = backend

        self._hw_drivers: Dict[Any, Any] = {}

    @property
    def is_hardware_mode(self) -> bool:
        return self.active_backend.startswith("hardware:")

    def get_hardware_driver(self, n_grid: int = 15, p_ports: int = 24) -> Any:
        if self.active_backend in _HARDWARE_BACKEND_FACTORIES:
            reg_key = (self.active_backend, n_grid, p_ports)
            if reg_key not in self._hw_drivers:
                factory = _HARDWARE_BACKEND_FACTORIES[self.active_backend]
                self._hw_drivers[reg_key] = factory(
                    port=self.serial_port,
                    fallback_to_twin=self.fallback_to_twin,
                )
            return self._hw_drivers[reg_key]
        if self.active_backend == "hardware:uma64":
            n_grid, p_ports = 8, 16
        elif self.active_backend == "hardware:uma169":
            n_grid, p_ports = 15, 24
        key = (n_grid, p_ports)
        if key not in self._hw_drivers:
            port = None if self.active_backend == "hardware:twin" else self.serial_port
            strict = (self.active_backend == "hardware:usb") and (not self.fallback_to_twin)
            self._hw_drivers[key] = UMASerialHardwareDriver(
                serial_port=port,
                n_grid=n_grid,
                p_ports=p_ports,
                fallback_to_twin=(not strict),
            )
        return self._hw_drivers[key]

    def summary(self) -> Dict[str, Any]:
        return {
            "requested_backend": self.requested_backend,
            "active_backend": self.active_backend,
            "modality": self.modality,
            "precision": self.precision,
            "python_version": sys.version.split()[0],
            "has_numpy": HAS_NUMPY,
            "has_torch": HAS_TORCH,
            "has_pyserial": HAS_PYSERIAL,
            "detected_usb_port": UMASerialHardwareDriver.discover_usb_port(),
            "decision_regime": self.decision.regime if self.decision else "EXPLICIT_OVERRIDE",
        }
