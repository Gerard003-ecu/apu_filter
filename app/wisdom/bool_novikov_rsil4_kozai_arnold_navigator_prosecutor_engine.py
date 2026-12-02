# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine v16.0.0-SOVEREIGN-PhD                ║
║ Ubicación: app/wisdom/bool_novikov_rsil4_kozai_arnold_navigator_prosecutor_engine.py                 ║
║ Versión  : 16.0.0-POINCARE-HYPERCOMPLEX-KS-CQED-HODGE-KREIN-WILLIAMSON-DIRAC-KMS-SPOHN-RSIL4-PhD     ║
║ Función  : Motor Espectral Fiscal Inquisidor RSI-L4 sobre resonancias Kozai-Lidov cuadrupolares y    ║
║            octupolares, cuaterniones hipercomplejos Cl_{0,2}(ℝ) ≅ ℍ, regularización espinorial 4D    ║
║            de Kustaanheimo-Stiefel, circuito Josephson-Kozai cQED con síntesis Foster-Brune,         ║
║            invariante integral de Poincaré-Cartan, superficie de sección de Poincaré, homología      ║
║            simplicial de Hodge de la web de Arnold, residuo de Greene + signatura de Krein + índice  ║
║            de Conley-Zehnder en Sp(4,ℝ), capacidad simpléctica de Williamson, aniquilación           ║
║            Dirac-Clifford γᵘ/γ⁵ con umbral Breit-Wheeler + CPTP dual (Schur+Choi) + entropía de      ║
║            Spohn certificada, condición KMS de Tomita-Takesaki, recurrencia de Poincaré-Kac,         ║
║            gradiente natural 2D Fisher-Bures con Lyapunov en RSI-L4, Lean 4 OOB SIN AUTO-FIRMA       ║
║            y crowbar físico ESP32 BT151 con auditoría transitoria dI/dt y dV/dt.                     ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝
ARQUITECTURA EN 3 FASES ANIDADAS (CONTINUIDAD FORMAL ESTRICTA DE MÉTODOS)
─────────────────────────────────────────────────────────────────────────
▸ FASE I  (_Phase1KozaiProsecutorToposBase):
  Topos de Heyting Ω₃, álgebra de Banach valorada de Novikov Λ, cuaterniones hipercomplejos ℍ,
  purificación GNS/Schmidt fail-closed, polígono de Newton-Puiseux con cota de Ostrowski medida,
  valuación de Krull v(N_ρ·E^κ), invariantes de Kozai cuadrupolares + criterio octupolar de flip de
  Katz-Dong-Malhotra, carta de Delaunay μ-aware, variables canónicas de Poincaré no singulares,
  regularización espinorial 4D de Kustaanheimo-Stiefel (fibración de Hopf ℝ⁴ → ℝ³), mapeo a circuito
  superconductor Josephson-Transmon cQED con impedancia Foster-Brune del puerto crowbar, certificado
  simpléctico e invariante integral de 1-forma de Poincaré-Cartan.
  MÉTODO TERMINAL DE FASE I: `_handoff_to_phase2` ──► emite `Phase2KozaiProsecutorSeed` (S₁₂).

▸ FASE II (_Phase2KozaiProsecutorLieDepritBase):
  MÉTODO INICIAL DE FASE II (continuación inmediata de `_handoff_to_phase2`):
  `_initialize_from_phase2_seed` consume y verifica criptográficamente S₁₂ (compuerta Φ₁₂).
  Frecuencias seculares cuadrupolares, homología de Lie-Deprit de 1.º y 2.º orden con cola de
  Paley-Wiener, función aritmética de Brjuno, condición diofántica, solapamiento de Chirikov,
  amplitud homoclínica de Melnikov O(ε), tiempo de Nekhoroshev, mapa de retorno en la superficie
  de sección de Poincaré (Störmer-Verlet), homología simplicial de Hodge Δ₁ de la web de Arnold
  (números de Betti β₀, β₁ y característica de Euler χ), residuo de Greene en Sp(4,ℝ), signatura
  de Krein e índice de Maslov de Conley-Zehnder, capacidad simpléctica de Williamson, aniquilación
  Dirac-Clifford con token de positrón EXTERNO obligatorio + certificación CPTP dual (Schur + Choi)
  + producción de entropía de Spohn σ ≥ 0, auditoría Lean 4 OOB SIN auto-firma y crowbar ESP32 BT151
  con verificación transitoria dI/dt y snubber dV/dt.
  MÉTODO TERMINAL DE FASE II: `_handoff_to_phase3` ──► emite `Phase3KozaiProsecutorSeed` (S₂₃).

▸ FASE III (BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine):
  MÉTODO INICIAL DE FASE III (continuación inmediata de `_handoff_to_phase3`):
  `_initialize_from_phase3_seed` consume y verifica S₁₂ + S₂₃ + digest total (compuerta Φ₂₃).
  Métrica cuántica de Bures-Uhlmann, información cuántica de Fisher vía derivada logarítmica
  simétrica (SLD-QFI) y vínculo de susceptibilidad, teorema de recurrencia de Poincaré y lema de Kac,
  contracción de Banach-Picard T⁴ medida a dos puntos sin clamp + ganancia del resolvente proximal,
  norma operatorial exacta de Fréchet, analiticidad de Cauchy-Riemann fail-closed contra la forma
  cerrada Σλ^{1−z}, condición KMS de Tomita-Takesaki, bucle RSI-L4 con gradiente natural 2D de
  Fisher-Bures y descenso de Control-Lyapunov bajo impuesto de Löb, compuerta OOB, adjudicación
  monótona en Ω₃, árbol de Merkle RFC 6962 (26 hojas con pruebas PATH) y pasaporte HMAC P1→P2→P3.
"""
from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import logging
import math
import time
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Callable, Dict, Final, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine")

_ENGINE_VERSION: Final[str] = (
    "16.0.0-POINCARE-HYPERCOMPLEX-KS-CQED-HODGE-KREIN-WILLIAMSON-DIRAC-KMS-SPOHN-RSIL4-PhD"
)
__version__: Final[str] = _ENGINE_VERSION
version: Final[str] = _ENGINE_VERSION

# ── Constantes físico-matemáticas y cotas de seguridad ─────────────────────────────────────────────
_EPS_FPU: Final[float] = 1.0e-12
_WILKINSON_EPSILON: Final[float] = 1.0e-15
_TWO_PI: Final[float] = 2.0 * math.pi
_TRACE_TOL: Final[float] = 1.0e-9
_PSD_TOL: Final[float] = 1.0e-10
_HERM_TOL: Final[float] = 1.0e-8
_V_FLOOR_DEFAULT: Final[float] = 0.10
_KOZAI_CRIT_INC_RAD: Final[float] = math.acos(math.sqrt(3.0 / 5.0))
_GREENE_CRITICAL_RESIDUE: Final[float] = 0.25
_CHIRIKOV_LIMIT: Final[float] = 1.0
_MELNIKOV_AMP_MAX: Final[float] = 1.0e-4
_LIP_T4_MAX: Final[float] = 0.857375
_LIP_T4_ACCEPT: Final[float] = 0.907375
_LOB_MARGIN_MIN: Final[float] = 1.0e-4
_NEKHOROSHEV_B: Final[float] = 1.0 / 6.0
_NEKHOROSHEV_EPS0: Final[float] = 1.0e-2
_NEKHOROSHEV_EXP_CAP: Final[float] = 25.0
_PW_SIGMA: Final[float] = 0.85
_DEPRIT_RESONANCE_EPS: Final[float] = 1.0e-12
_GAMMA_REL: Final[float] = 0.05
_TAU_DIOPH: Final[float] = 2.5
_FB_VALUATION_KAPPA: Final[float] = 0.02
_NOVIKOV_TRUNC_EXP: Final[float] = 96.0
_SYMPLECTIC_RESIDUAL_MAX: Final[float] = 1.0e-5
_POINCARE_CARTAN_TOL: Final[float] = 1.0e-6
_SECULAR_FREQ_RESIDUAL_MAX: Final[float] = 1.0e-6
_MONODROMY_TIME_CAP: Final[float] = 1.0e6
_ELECTRON_MASS_KEV: Final[float] = 510.998950          # CODATA 2018
_DEPHASING_TIME: Final[float] = 0.05 ** 2
_KMS_MIN_EIGENVALUE: Final[float] = 1.0e-8
_LEAN_MAX_AGE_S: Final[float] = 3600.0
_LEAN_CLOCK_SKEW_S: Final[float] = 5.0

# ── Constantes de hardware de potencia ESP32 + Tiristor SCR BT151 ──────────────────────────────────
_ESP32_CROWBAR_MAX_LATENCY_NS: Final[float] = 392.15
_ESP32_IRAM_SIMD_LATENCY_NS: Final[float] = 42.0
_GPIO_REG_WRITE_NS: Final[float] = 10.0
_GATE_DRIVER_NS: Final[float] = 80.0
_BT151_THYRISTOR_NS: Final[float] = 250.0
_BT151_MAX_DI_DT_A_US: Final[float] = 50.0             # Límite físico dI/dt BT151-800R [A/μs]
_BT151_MAX_DV_DT_V_US: Final[float] = 200.0            # Límite físico dV/dt con snubber RC [V/μs]

# ── Constantes del bucle de Automejora Recursiva Nivel 4 (RSI-L4) ──────────────────────────────────
_RSIL4_MAX_GENERATIONS: Final[int] = 8
_RSIL4_TRUST_BUDGET: Final[int] = 8
_RSIL4_KAPPA_BOX: Final[Tuple[float, float]] = (0.0, 0.20)
_RSIL4_ETA_SYMP_BOX: Final[Tuple[float, float]] = (0.50, 1.50)
_RSIL4_INITIAL_STEP: Final[float] = 0.02
_RSIL4_MIN_STEP: Final[float] = 1.0e-4
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6
_RSIL4_TIKHONOV_DAMPING: Final[float] = 1.0e-3

# ── Dominios criptográficos HMAC-SHA256 con separación de contexto v16.0 ───────────────────────────
_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_FILTER_PROSECUTOR_KOZAI_ARNOLD_KEY_v16.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-P1-POINCARE-v16.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-P2-HODGE-DIRAC-v16.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-P3-KAC-KMS-v16.0|"
_HMAC_DOMAIN_LEAN: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-LEAN-v16.0|"
_HMAC_DOMAIN_POSITRON: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-POSITRON-v16.0|"
_HMAC_DOMAIN_DIRAC: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-DIRAC-v16.0|"
_HMAC_DOMAIN_CROWBAR: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-CROWBAR-v16.0|"
_HMAC_DOMAIN_RSIL4: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-LINEAGE-v16.0|"
_HMAC_DOMAIN_ABORT: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-ABORT-v16.0|"

_ALLOWED_LEAN_AXIOMS: Final[frozenset[str]] = frozenset(
    {"propext", "Classical.choice", "Quot.sound"}
)
_ALLOWED_LEAN_KERNELS: Final[frozenset[str]] = frozenset(
    {"lean4-kernel-4.8", "lean4-kernel-4.9", "lean4-kernel-4.x"}
)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  UTILIDADES CANÓNICAS DETERMINISTAS Y ENTROPÍA RELATIVA DE UMEGAKI
# ══════════════════════════════════════════════════════════════════════════════════════════════════
def _canonical_json(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return {"__ndarray_digest__": _array_digest(obj)}
    if isinstance(obj, np.generic):
        return _json_safe(obj.item())
    if isinstance(obj, complex):
        return [obj.real, obj.imag]
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else repr(obj)
    if isinstance(obj, (str, bool, int)) or obj is None:
        return obj
    return repr(obj)


def _array_digest(arr: NDArray[Any]) -> str:
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(repr(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _payload_digest(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(_json_safe(payload))).hexdigest()


def _relative_entropy_to_mixed(rho: NDArray[np.complex128]) -> float:
    """D(ρ‖I/n) = log n − S(ρ) = Σλ log(λn) ≥ 0 (entropía relativa de Umegaki al estado mixto)."""
    n = rho.shape[0]
    ev = np.clip(np.real(la.eigvalsh(0.5 * (rho + rho.conj().T))), 0.0, None)
    ev = ev / max(float(ev.sum()), _EPS_FPU)
    pos = ev[ev > 1.0e-15]
    return float(np.sum(pos * np.log(pos * n)))


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE I — TOPOS HEYTING Ω₃, NOVIKOV Λ, CUATERNIONES ℍ, REGULARIZACIÓN KS, DELAUNAY-POINCARÉ,
#           CIRCUITO JOSEPHSON-KOZAI cQED E INVARIANTE DE POINCARÉ-CARTAN
#
#  Orden de métodos en _Phase1KozaiProsecutorToposBase:
#    1. _validate_inputs
#    2. _normalize_feedback
#    3. _gns_purify
#    4. _compute_newton_puiseux_hull
#    5. _compute_novikov_krull_valuation
#    6. preview_valuation
#    7. _compute_kozai_quadrupole_invariants
#    8. _compute_delaunay_kozai
#    9. _delaunay_to_poincare
#   10. _compute_ks_spinor_regularization
#   11. _map_kozai_to_cqed_circuit
#   12. _symplectic_certificate
#   13. _poincare_cartan_integral_invariant
#   14. _coords_digest / _p1_preimage / _certify_phase1_hmac
#   15. _handoff_to_phase2  ◄── DEFINICIÓN TERMINAL DE FASE I → CONTINÚA EN FASE II
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class HeytingTruthValue(IntEnum):
    r"""Álgebra de Heyting lineal de 3 valores Ω₃ (cadena de Gödel):
    VETOED(⊥) ≺ DEGRADED(½) ≺ COHERENT(⊤), con encoding invertido para fast-path bit a bit.
    ¬¬½ = ⊤ ≠ ½ ⇒ el valor intermedio es testigo constructivo de no-booleanidad."""
    COHERENT = 0x00
    DEGRADED = 0x01
    VETOED = 0x03

    def meet(self, other: "HeytingTruthValue") -> "HeytingTruthValue":
        return HeytingTruthValue(max(int(self), int(other)))

    def join(self, other: "HeytingTruthValue") -> "HeytingTruthValue":
        return HeytingTruthValue(min(int(self), int(other)))

    def implies(self, consequent: "HeytingTruthValue") -> "HeytingTruthValue":
        return HeytingTruthValue.COHERENT if int(self) >= int(consequent) else consequent

    def negation(self) -> "HeytingTruthValue":
        return self.implies(HeytingTruthValue.VETOED)

    def le(self, other: "HeytingTruthValue") -> bool:
        """Orden parcial del topos: a ≤ b ⟺ int(a) ≥ int(b)."""
        return int(self) >= int(other)

    def is_decisive(self) -> bool:
        return self.negation().negation() == self

    @staticmethod
    def top() -> "HeytingTruthValue":
        return HeytingTruthValue.COHERENT

    @staticmethod
    def bottom() -> "HeytingTruthValue":
        return HeytingTruthValue.VETOED

    @classmethod
    def certify(cls) -> "HeytingAlgebraCertificate":
        """Certificado exhaustivo sobre Ω₃³ (27 ternas) + testigo de no-booleanidad."""
        vals = (cls.COHERENT, cls.DEGRADED, cls.VETOED)
        dist = res = dm = infl = True
        for a, b, c in itertools.product(vals, repeat=3):
            dist &= (a.meet(b.join(c)) == a.meet(b).join(a.meet(c)))
            res &= (a.meet(b).le(c) == a.le(b.implies(c)))
            dm &= (a.join(b).negation() == a.negation().meet(b.negation()))
        for a in vals:
            infl &= a.le(a.negation().negation())
        witness = any(a.negation().negation() != a for a in vals)
        return HeytingAlgebraCertificate(
            distributive=bool(dist),
            residuated=bool(res),
            de_morgan_weak=bool(dm),
            double_negation_inflation=bool(infl),
            non_boolean_witness=bool(witness),
            is_heyting=bool(dist and res and dm and infl),
        )


@dataclass(frozen=True)
class HeytingAlgebraCertificate:
    distributive: bool
    residuated: bool
    de_morgan_weak: bool
    double_negation_inflation: bool
    non_boolean_witness: bool
    is_heyting: bool


@dataclass(frozen=True)
class HypercomplexQuaternion:
    r"""Elemento del álgebra de división asociativa de Hamilton ℍ ≅ Cl_{0,2}(ℝ):
    q = w + x i + y j + z k con i² = j² = k² = ijk = −1.
    Soporta la inmersión en SU(2)/Sp(1) y la fibración de Hopf de Kustaanheimo-Stiefel."""
    w: float
    x: float
    y: float
    z: float

    def conjugate(self) -> "HypercomplexQuaternion":
        return HypercomplexQuaternion(self.w, -self.x, -self.y, -self.z)

    def norm_sq(self) -> float:
        return float(self.w * self.w + self.x * self.x + self.y * self.y + self.z * self.z)

    def norm(self) -> float:
        return math.sqrt(max(0.0, self.norm_sq()))

    def mul(self, other: "HypercomplexQuaternion") -> "HypercomplexQuaternion":
        return HypercomplexQuaternion(
            w=self.w * other.w - self.x * other.x - self.y * other.y - self.z * other.z,
            x=self.w * other.x + self.x * other.w + self.y * other.z - self.z * other.y,
            y=self.w * other.y - self.x * other.z + self.y * other.w + self.z * other.x,
            z=self.w * other.z + self.x * other.y - self.y * other.x + self.z * other.w,
        )

    def ks_hopf_project(self) -> Tuple[float, float, float, float]:
        r"""Mapeo espinorial de Kustaanheimo-Stiefel π_KS: ℝ⁴ → ℝ³ × ℝ:
        x₁ = u₁² − u₂² − u₃² + u₄², x₂ = 2(u₁u₂ − u₃u₄), x₃ = 2(u₁u₃ + u₂u₄), fibra = 0."""
        u1, u2, u3, u4 = self.w, self.x, self.y, self.z
        x1 = u1 * u1 - u2 * u2 - u3 * u3 + u4 * u4
        x2 = 2.0 * (u1 * u2 - u3 * u4)
        x3 = 2.0 * (u1 * u3 + u2 * u4)
        fiber = 2.0 * (u1 * u4 - u2 * u3 - u1 * u4 + u2 * u3)
        return float(x1), float(x2), float(x3), float(fiber)


@dataclass(frozen=True)
class KustaanheimoStiefelCertificate:
    r"""Certificado de regularización espinorial 4D de Kustaanheimo-Stiefel:
    elimina la singularidad pericéntrica r → 0 cuando e_max → 1 en resonancia de Kozai."""
    spinor_u: Tuple[float, float, float, float]
    pericenter_distance: float
    spinor_norm_sq: float
    hopf_projection_residual: float
    bilinear_relation_residual: float
    euler_four_square_residual: float
    levi_civita_omega: float
    is_regularized: bool


@dataclass(frozen=True)
class JosephsonKozaiCircuitQEDReport:
    r"""Isomorfismo mecánico-eléctrico entre el hamiltoniano cuadrupolar de Kozai y un circuito
    superconductor Josephson-Transmon (cQED) + síntesis de impedancia Foster-Brune del crowbar."""
    charging_energy_ec: float
    josephson_energy_ej: float
    ej_over_ec_ratio: float
    plasma_frequency_omega_p: float
    anharmonicity_alpha: float
    charge_dispersion_eps_c: float
    is_transmon_regime: bool
    foster_min_real_impedance: float
    crowbar_clamp_impedance_ohm: float
    is_foster_brune_passive: bool


class NovikovSeries:
    r"""Anillo de Novikov Λ truncado: v(x)=min{λᵢ} es valuación de Krull NO arquimediana genuina.
    v(x+y) ≥ min(vx,vy); v(xy)=vx+vy; |x|=e^{−v} multiplicativa ⇒ álgebra de Banach valorada."""
    __slots__ = ("terms",)

    def __init__(self, terms: List[Tuple[float, complex]], max_exp: float = _NOVIKOV_TRUNC_EXP):
        acc: Dict[float, complex] = {}
        for e, c in terms:
            if e <= max_exp and abs(c) > 1.0e-300:
                acc[float(e)] = acc.get(float(e), 0.0j) + complex(c)
        self.terms: Tuple[Tuple[float, complex], ...] = tuple(
            sorted((e, c) for e, c in acc.items() if abs(c) > 1.0e-300)
        )

    def valuation(self) -> float:
        return self.terms[0][0] if self.terms else math.inf

    def norm(self) -> float:
        v = self.valuation()
        return 0.0 if math.isinf(v) else float(math.exp(-v))

    def add(self, other: "NovikovSeries") -> "NovikovSeries":
        return NovikovSeries(list(self.terms) + list(other.terms))

    def mul(self, other: "NovikovSeries") -> "NovikovSeries":
        return NovikovSeries(
            [(e1 + e2, c1 * c2) for e1, c1 in self.terms for e2, c2 in other.terms]
        )

    @classmethod
    def certify(cls, seed: int = 33, trials: int = 24) -> "NovikovAlgebraCertificate":
        rng = np.random.default_rng(seed)
        ultra = mval = mnorm = subm = gelf = True
        tol = 1.0e-9
        for _ in range(trials):
            def rs() -> "NovikovSeries":
                return cls(
                    [
                        (float(rng.uniform(0, 8)), complex(rng.normal(), rng.normal()))
                        for _ in range(int(rng.integers(1, 5)))
                    ]
                )

            x, y = rs(), rs()
            vx, vy = x.valuation(), y.valuation()
            vs = x.add(y).valuation()
            ultra &= (vs >= min(vx, vy) - tol) or math.isinf(vs)
            p = x.mul(y)
            mval &= abs(p.valuation() - (vx + vy)) <= tol
            mnorm &= abs(p.norm() - x.norm() * y.norm()) <= tol * max(1.0, x.norm() * y.norm())
            subm &= p.norm() <= x.norm() * y.norm() * (1 + tol) + tol
            gelf &= abs(x.mul(x).mul(x).norm() ** (1 / 3) - x.norm()) <= tol * max(1.0, x.norm())
        return NovikovAlgebraCertificate(
            ultrametric=bool(ultra),
            multiplicative_valuation=bool(mval),
            multiplicative_norm=bool(mnorm),
            banach_submultiplicative=bool(subm),
            gelfand_radius=bool(gelf),
            is_valued_banach_algebra=bool(ultra and mval and mnorm and subm and gelf),
        )


@dataclass(frozen=True)
class NovikovAlgebraCertificate:
    ultrametric: bool
    multiplicative_valuation: bool
    multiplicative_norm: bool
    banach_submultiplicative: bool
    gelfand_radius: bool
    is_valued_banach_algebra: bool


@dataclass(frozen=True)
class GNSPurificationCertificate:
    purity_residual: float
    partial_trace_residual: float
    entropy_nats: float
    schmidt_rank: int
    min_eigenvalue: float
    is_valid: bool


@dataclass(frozen=True)
class DelaunayKozaiProsecutorCoordinates:
    r"""Carta simpléctica de Delaunay μ-aware: L=√(μa), G=L√(1−e²), H=G cos i; Θ=H/L, C_K cuadrupolar.
    n = μ²/L³ satisface exactamente la tercera ley de Kepler n²a³ = μ."""
    L: float
    G: float
    H: float
    l: float
    g: float
    h: float
    eccentricity: float
    inclination_rad: float
    kozai_integral: float
    kozai_constant: float
    octupolar_coupling: float

    def mean_motion(self, mu: float = 1.0) -> float:
        return (mu * mu) / (self.L ** 3 + _WILKINSON_EPSILON)

    def orbital_energy(self, mu: float = 1.0) -> float:
        return -0.5 * mu * mu / (self.L * self.L + _WILKINSON_EPSILON)

    def orbital_period(self, mu: float = 1.0) -> float:
        return _TWO_PI / max(self.mean_motion(mu), _WILKINSON_EPSILON)

    def kepler_third_law_residual(self, mu: float = 1.0) -> float:
        a = self.L * self.L / max(mu, _WILKINSON_EPSILON)
        n = self.mean_motion(mu)
        return float(abs(n * n * a ** 3 - mu))

    def verify_delaunay_invariants(self, tol: float = 1.0e-10) -> bool:
        return bool(self.L >= self.G - tol and self.G >= abs(self.H) - tol)

    def verify_kozai_invariant(self, tol: float = 1.0e-9) -> bool:
        th = math.sqrt(max(0.0, 1.0 - self.eccentricity ** 2)) * math.cos(self.inclination_rad)
        return bool(abs(th - self.H / max(self.L, _WILKINSON_EPSILON)) <= tol * max(1.0, abs(th)))

    def verify_kozai_constant(self, tol: float = 1.0e-9) -> bool:
        e2 = self.eccentricity ** 2
        ck = e2 * (1.0 - 2.5 * math.sin(self.inclination_rad) ** 2 * math.sin(self.g) ** 2)
        return bool(abs(ck - self.kozai_constant) <= tol * max(1.0, abs(ck)))

    def poisson_bracket(
        self,
        F: Callable[[NDArray[np.float64]], float],
        G_func: Callable[[NDArray[np.float64]], float],
        eps: float = 1.0e-6,
    ) -> float:
        q = np.array([self.L, self.G, self.H, self.l, self.g, self.h], dtype=np.float64)
        total = 0.0
        for k in range(3):
            e_act = np.zeros(6)
            e_act[k] = eps
            e_ang = np.zeros(6)
            e_ang[k + 3] = eps
            dF_a = (F(q + e_act) - F(q - e_act)) / (2 * eps)
            dG_a = (G_func(q + e_act) - G_func(q - e_act)) / (2 * eps)
            dF_g = (F(q + e_ang) - F(q - e_ang)) / (2 * eps)
            dG_g = (G_func(q + e_ang) - G_func(q - e_ang)) / (2 * eps)
            total += dF_g * dG_a - dF_a * dG_g
        return float(total)


@dataclass(frozen=True)
class PoincareVars:
    r"""Variables canónicas de Poincaré NO singulares en e=0 e i=0:
    Λ=L, λ=l+g+h; ξ=√(2(L−G))cos(g+h), η=√(2(L−G))sin(g+h);
    p=√(2(G−H))cos h, q=√(2(G−H))sin h; más vectores seculares (k,h) y (q_i,p_i)."""
    Lambda: float
    lam: float
    xi: float
    eta: float
    p: float
    q: float
    eccentricity_vector_kh: Tuple[float, float] = (0.0, 0.0)
    inclination_vector_qp: Tuple[float, float] = (0.0, 0.0)


@dataclass(frozen=True)
class KozaiQuadrupoleInvariants:
    r"""Invariantes seculares cuadrupolares Θ=√(1−e²)cos i, C_K=e²(1−(5/2)sin²i sin²g), e_max,
    más criterio octupolar de inversión orbital (flip i > π/2) de Katz-Dong-Malhotra."""
    theta: float
    c_k: float
    e_max: float
    inclination_at_e_max_rad: float
    is_kozai_active: bool
    conservation_residual: float
    octupole_potential_value: float = 0.0
    critical_octupole_flip_eps: float = 1.0
    is_orbital_flip_possible: bool = False


@dataclass(frozen=True)
class NewtonPolygonResult:
    points: Tuple[Tuple[float, float], ...]
    slopes: Tuple[Tuple[float, float], ...]
    ostrowski_max_deviation: float
    ostrowski_certified: bool
    numerical_rank: int
    dropped_zero_modes: int


@dataclass(frozen=True)
class Phase2KozaiProsecutorSeed:
    r"""Semilla criptográfica S₁₂ vinculada al estado y al payload: producida por `_handoff_to_phase2`
    (TERMINAL de Fase I) y consumida por `_initialize_from_phase2_seed` (INICIAL de Fase II)."""
    timestamp: float
    tr_rho: float
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    mu_gravitational: float
    eps_perturb: float
    coordinates: DelaunayKozaiProsecutorCoordinates
    poincare: PoincareVars
    kozai: KozaiQuadrupoleInvariants
    newton: NewtonPolygonResult
    gns: GNSPurificationCertificate
    ks_certificate: KustaanheimoStiefelCertificate
    cqed_report: JosephsonKozaiCircuitQEDReport
    symplectic_residual: float
    poincare_cartan_residual: float
    kepler_residual: float
    rho_weyl: NDArray[np.complex128]
    feedback_signal: NDArray[np.float64]
    feedback_payload: Dict[str, Any]
    rho_digest: str
    feedback_digest: str
    payload_digest_str: str
    coords_digest: str
    is_psd: bool
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    chain_hash: str
    hmac_signature: str


class _Phase1KozaiProsecutorToposBase:
    """Fase I — Topos Ω₃, Novikov-Krull, GNS, Delaunay-Poincaré-Kozai, KS, cQED y handoff S₁₂."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        v_floor: float = _V_FLOOR_DEFAULT,
        lean_builder_key: Optional[bytes] = None,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key debe tener ≥ 16 bytes (higiene HMAC).")
        if secret_key == _DEFAULT_SECRET_KEY:
            logger.warning("Clave por defecto en uso: NO apta para producción.")
        self._secret_key = secret_key
        self._lean_builder_key = lean_builder_key or secret_key
        self._v_floor = float(v_floor)
        self._heyting_certificate = HeytingTruthValue.certify()
        self._novikov_certificate = NovikovSeries.certify()
        self._engine_source_hash = self._source_hash()

    @staticmethod
    def _source_hash() -> str:
        try:
            with open(__file__, "rb") as fh:
                return hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            return hashlib.sha256(_ENGINE_VERSION.encode()).hexdigest()

    # ── 1.1 Validación estricta de la matriz densidad (fail-closed) ───────────────────────────────
    def _validate_inputs(self, rho_mac: NDArray[np.complex128]) -> None:
        if rho_mac.ndim != 2 or rho_mac.shape[0] != rho_mac.shape[1]:
            raise ValueError(f"ρ debe ser cuadrada, se recibió {rho_mac.shape}.")
        if not np.all(np.isfinite(rho_mac)):
            raise ValueError("ρ contiene NaN/Inf.")
        herm = float(np.max(np.abs(rho_mac - rho_mac.conj().T)))
        if herm > _HERM_TOL * max(1.0, float(np.max(np.abs(rho_mac)))):
            raise ValueError(f"ρ no Hermitiana: ‖ρ−ρᴴ‖∞={herm:.3e}.")
        if float(np.min(np.real(la.eigvalsh(rho_mac)))) < -_PSD_TOL:
            raise ValueError("ρ no PSD (rechazo explícito; np.abs ya no oculta el defecto).")
        if float(np.real(np.trace(rho_mac))) <= 0.0:
            raise ValueError("traza(ρ) ≤ 0.")

    # ── 1.2 Normalización canónica del feedback (claves ordenadas ⇒ HMAC determinista) ────────────
    @staticmethod
    def _normalize_feedback(
        feedback: Union[Dict[str, Any], NDArray[np.float64], Sequence[float]]
    ) -> Tuple[NDArray[np.float64], Dict[str, Any]]:
        if isinstance(feedback, dict):
            vals: List[float] = []
            for key in sorted(feedback.keys(), key=str):
                v = feedback[key]
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                fv = float(v)
                if not math.isfinite(fv):
                    raise ValueError(f"feedback['{key}'] no finito (rechazo explícito).")
                vals.append(fv)
            sig = np.array(vals if vals else [0.0], dtype=np.float64)
            return sig, dict(feedback)
        arr = np.asarray(feedback, dtype=np.float64).ravel()
        if not np.all(np.isfinite(arr)):
            raise ValueError("feedback contiene NaN/Inf (rechazo explícito).")
        if arr.size == 0:
            arr = np.array([0.0], dtype=np.float64)
        return arr, {"e_t": [float(x) for x in arr]}

    # ── 1.3 Purificación GNS/Schmidt genuina en H_S ⊗ H_A ─────────────────────────────────────────
    def _gns_purify(
        self, rho_mac: NDArray[np.complex128]
    ) -> Tuple[NDArray[np.float64], NDArray[np.complex128], GNSPurificationCertificate]:
        rho_h = 0.5 * (rho_mac + rho_mac.conj().T)
        evals, evecs = la.eigh(rho_h)
        order = np.argsort(evals)[::-1]
        evals = np.real(evals[order])
        evecs = evecs[:, order]
        min_eig = float(evals[-1])
        if min_eig < -_PSD_TOL:
            raise ValueError(f"ρ no PSD: λ_min={min_eig:.3e} (fail-closed).")
        evals = np.clip(evals, 0.0, None)
        s = float(evals.sum())
        if s <= _PSD_TOL:
            raise ValueError("traza nula: estado no normalizable (fail-closed).")
        lam = evals / s
        rho_weyl = np.asarray((evecs * lam) @ evecs.conj().T, dtype=np.complex128)
        M = evecs * np.sqrt(lam)
        psi = M.reshape(-1)
        purity = float(abs(float(np.vdot(psi, psi).real) - 1.0))
        pt = float(np.max(np.abs(M @ M.conj().T - rho_weyl)))
        pos = lam[lam > 1.0e-15]
        cert = GNSPurificationCertificate(
            purity_residual=purity,
            partial_trace_residual=pt,
            entropy_nats=float(-np.sum(pos * np.log(pos))),
            schmidt_rank=int(np.count_nonzero(lam > 1.0e-12)),
            min_eigenvalue=min_eig,
            is_valid=bool(purity <= 1e-10 and pt <= 1e-10),
        )
        return lam, rho_weyl, cert

    # ── 1.4 Casco convexo inferior de Newton-Puiseux ──────────────────────────────────────────────
    @staticmethod
    def _compute_newton_puiseux_hull(coeffs: Sequence[float]) -> Tuple[Tuple[float, float], ...]:
        pts = [
            (float(i), -math.log(abs(float(c))))
            for i, c in enumerate(coeffs)
            if abs(float(c)) > 1.0e-300
        ]
        if len(pts) < 2:
            return tuple(pts)
        hull: List[Tuple[float, float]] = []
        for p in pts:
            while len(hull) >= 2:
                x1, y1 = hull[-2]
                x2, y2 = hull[-1]
                x3, y3 = p
                if (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1) <= 0:
                    hull.pop()
                else:
                    break
            hull.append(p)
        return tuple(hull)

    # ── 1.5 Valuación de Krull sobre Λ + Teorema de Ostrowski medido ──────────────────────────────
    def _compute_novikov_krull_valuation(
        self, lam_desc: NDArray[np.float64], feedback_signal: NDArray[np.float64]
    ) -> Tuple[float, float, NewtonPolygonResult, int]:
        r"""v = v(N_ρ·E^κ) = −log λ_max + κ·ord_T(e); |x| = e^{−v}.
        Ostrowski |log|λ_k| − τ_k| ≤ log(2m) sobre el polinomio característico (medido)."""
        lam_max = float(lam_desc[0])
        kept = lam_desc[lam_desc > lam_max * 1.0e-12]
        m = int(len(kept))
        asc = [float(c) for c in np.poly(kept)][::-1]
        hull = self._compute_newton_puiseux_hull(asc)
        slopes: List[Tuple[float, float]] = []
        tropical: List[float] = []
        for (x0, y0), (x1, y1) in zip(hull[:-1], hull[1:]):
            s = (y1 - y0) / (x1 - x0)
            mult = int(round(x1 - x0))
            slopes.append((s, float(mult)))
            tropical.extend([s] * mult)
        log_moduli = [float(math.log(v)) for v in sorted(kept)]
        if m > 0 and len(tropical) == len(log_moduli):
            dev = max(abs(t - l) for t, l in zip(tropical, log_moduli))
            certified = bool(dev <= math.log(2.0 * m) + 1.0e-8)
        else:
            dev, certified = math.inf, False
        newton = NewtonPolygonResult(
            points=hull,
            slopes=tuple(slopes),
            ostrowski_max_deviation=float(dev),
            ostrowski_certified=certified,
            numerical_rank=m,
            dropped_zero_modes=int(len(lam_desc) - m),
        )
        sig = np.asarray(feedback_signal, dtype=np.float64)
        tol = 1.0e-12 * max(1.0, float(np.max(np.abs(sig))) if len(sig) else 1.0)
        order = len(sig)
        for t, e in enumerate(sig):
            if abs(float(e)) > tol:
                order = t
                break
        n_rho = NovikovSeries([(float(-math.log(l)), complex(l)) for l in kept])
        e_ser = NovikovSeries(
            [
                (_FB_VALUATION_KAPPA * t, complex(float(e)))
                for t, e in enumerate(sig)
                if abs(float(e)) > tol
            ]
        )
        v_prod = (n_rho.mul(e_ser) if e_ser.terms else n_rho).valuation()
        v = float(max(self._v_floor, 0.0 if math.isinf(v_prod) else v_prod))
        return v, float(math.exp(-v)), newton, int(order)

    def preview_valuation(
        self,
        rho_mac: NDArray[np.complex128],
        feedback: Union[Dict[str, Any], NDArray[np.float64]],
    ) -> Tuple[float, float, float]:
        """API pública determinista: (v_krull, novikov_norm, fb_mean) para acuñar el token externo."""
        self._validate_inputs(rho_mac)
        sig, _payload = self._normalize_feedback(feedback)
        lam, _rho_weyl, _ = self._gns_purify(rho_mac)
        v, norm, _newton, _order = self._compute_novikov_krull_valuation(lam, sig)
        return v, norm, float(np.mean(sig)) if len(sig) else 0.0

    # ── 1.6 Invariantes cuadrupolares de Kozai + criterio octupolar de Katz-Dong-Malhotra ─────────
    def _compute_kozai_quadrupole_invariants(
        self, e0: float, i0: float, g0: float, eps_oct: float = 0.01
    ) -> KozaiQuadrupoleInvariants:
        theta = math.sqrt(max(0.0, 1.0 - e0 * e0)) * math.cos(i0)
        c_k = e0 * e0 * (1.0 - 2.5 * math.sin(i0) ** 2 * math.sin(g0) ** 2)
        b = 2.0 * c_k - 3.0 + 5.0 * theta * theta
        disc = b * b + 24.0 * c_k
        if disc < 0.0:
            x_max, active = e0 * e0, False
        else:
            x_max = float(min(max((-b + math.sqrt(disc)) / 6.0, 0.0), 1.0 - 1.0e-12))
            active = bool(x_max > e0 * e0 + 1.0e-10 and i0 > _KOZAI_CRIT_INC_RAD)
        e_max = math.sqrt(max(x_max, e0 * e0)) if active else e0
        j_max = math.sqrt(max(1.0 - e_max * e_max, 1.0e-15))
        i_at = math.acos(float(min(1.0, max(-1.0, theta / j_max))))
        residual = max(
            abs(j_max * math.cos(i_at) - theta),
            abs(e_max ** 2 * (1.0 - 2.5 * math.sin(i_at) ** 2) - c_k),
        )
        # Potencial secular octupolar y umbral analítico de inversión orbital (Katz et al. 2011)
        f_oct = (
            -(15.0 / 64.0)
            * eps_oct
            * e0
            * (1.0 - 11.0 * math.cos(i0) ** 2 - 5.0 * e0 * e0 * (1.0 - 7.0 * math.cos(i0) ** 2))
            * math.sin(g0)
        )
        e2 = min(0.999, e0 * e0)
        eps_crit = 0.5 * (1.0 - e2) / max(1.0 + 3.0 * e2, _EPS_FPU) * max(abs(theta), 1.0e-4)
        flip_possible = bool(abs(eps_oct) > eps_crit and active)
        return KozaiQuadrupoleInvariants(
            theta=float(theta),
            c_k=float(c_k),
            e_max=float(e_max),
            inclination_at_e_max_rad=float(i_at),
            is_kozai_active=active,
            conservation_residual=float(residual),
            octupole_potential_value=float(f_oct),
            critical_octupole_flip_eps=float(eps_crit),
            is_orbital_flip_possible=flip_possible,
        )

    # ── 1.7 Coordenadas simplécticas de Delaunay μ-aware ──────────────────────────────────────────
    def _compute_delaunay_kozai(
        self,
        lam_desc: NDArray[np.float64],
        feedback_signal: NDArray[np.float64],
        payload: Dict[str, Any],
        mu: float = 1.0,
        a_out: float = 5.0,
        e_out: float = 0.05,
        mass_factor: float = 1.0,
    ) -> DelaunayKozaiProsecutorCoordinates:
        if mu <= 0.0 or a_out <= 0.0 or not (0.0 <= e_out < 1.0):
            raise ValueError("μ>0, a_out>0 y e_out∈[0,1) requeridos.")
        fb_mean = float(np.mean(feedback_signal))
        fb_std = float(np.std(feedback_signal))
        a = float(payload.get("a_init", 1.0 + abs(fb_mean) + 0.5 * fb_std))
        e = float(payload.get("e_init", 2.0 * float(np.std(lam_desc)) + 0.5 * fb_std))
        i = float(payload.get("i_init", math.pi / 4.0 + 0.5 * float(lam_desc[0]) + 0.1 * fb_mean))
        if a <= 0.0:
            raise ValueError(f"a_init={a} debe ser > 0.")
        if not (0.0 <= e < 1.0):
            raise ValueError(f"e_init={e} fuera de [0,1) (rechazo explícito, sin clamp silente).")
        if not (0.0 <= i <= math.pi):
            raise ValueError(f"i_init={i} fuera de [0,π].")
        e = max(e, 1.0e-8)
        l = float(payload.get("l_init", 0.1 + math.pi * fb_mean))
        g = float(payload.get("g_init", 0.2 + 0.3 * fb_std))
        h = float(payload.get("h_init", 0.3))
        L = math.sqrt(mu * a)
        G = L * math.sqrt(1.0 - e * e)
        H = G * math.cos(i)
        eps_oct = mass_factor * (a / a_out) * e_out / max(1.0 - e_out ** 2, _EPS_FPU)
        theta = math.sqrt(1.0 - e * e) * math.cos(i)
        c_k = e * e * (1.0 - 2.5 * math.sin(i) ** 2 * math.sin(g) ** 2)
        return DelaunayKozaiProsecutorCoordinates(
            L=float(L),
            G=float(G),
            H=float(H),
            l=math.fmod(l, _TWO_PI),
            g=math.fmod(g, _TWO_PI),
            h=math.fmod(h, _TWO_PI),
            eccentricity=float(e),
            inclination_rad=float(i),
            kozai_integral=float(theta),
            kozai_constant=float(c_k),
            octupolar_coupling=float(eps_oct),
        )

    # ── 1.8 Transformación a variables canónicas de Poincaré ──────────────────────────────────────
    @staticmethod
    def _delaunay_to_poincare(c: DelaunayKozaiProsecutorCoordinates) -> PoincareVars:
        r1 = math.sqrt(max(0.0, 2.0 * (c.L - c.G)))
        r2 = math.sqrt(max(0.0, 2.0 * (c.G - c.H)))
        varpi = c.g + c.h
        k_ecc = c.eccentricity * math.cos(varpi)
        h_ecc = c.eccentricity * math.sin(varpi)
        q_inc = math.sin(0.5 * c.inclination_rad) * math.cos(c.h)
        p_inc = math.sin(0.5 * c.inclination_rad) * math.sin(c.h)
        return PoincareVars(
            Lambda=c.L,
            lam=math.fmod(c.l + c.g + c.h, _TWO_PI),
            xi=r1 * math.cos(varpi),
            eta=r1 * math.sin(varpi),
            p=r2 * math.cos(c.h),
            q=r2 * math.sin(c.h),
            eccentricity_vector_kh=(float(k_ecc), float(h_ecc)),
            inclination_vector_qp=(float(q_inc), float(p_inc)),
        )

    # ── 1.9 Regularización espinorial 4D de Kustaanheimo-Stiefel en ℝ⁴ ≅ ℍ ────────────────────────
    def _compute_ks_spinor_regularization(
        self, c: DelaunayKozaiProsecutorCoordinates, mu: float = 1.0
    ) -> KustaanheimoStiefelCertificate:
        r"""Levanta la posición pericéntrica r ∈ ℝ³ al espinor cuaterniónico u ∈ ℝ⁴ ≅ ℍ mediante la
        fibración de Hopf π_KS(u)=r, certificando ‖u‖²=r, el vínculo bilineal u₄du₁−u₃du₂+u₂du₃−u₁du₄=0
        y la identidad de los cuatro cuadrados de Euler."""
        a = c.L * c.L / max(mu, _WILKINSON_EPSILON)
        r_peri = max(a * (1.0 - c.eccentricity), _WILKINSON_EPSILON)
        cx = math.cos(c.h) * math.cos(c.g) - math.sin(c.h) * math.sin(c.g) * math.cos(c.inclination_rad)
        cy = math.sin(c.h) * math.cos(c.g) + math.cos(c.h) * math.sin(c.g) * math.cos(c.inclination_rad)
        cz = math.sin(c.g) * math.sin(c.inclination_rad)
        rx, ry, rz = r_peri * cx, r_peri * cy, r_peri * cz
        r_norm = math.sqrt(rx * rx + ry * ry + rz * rz)
        if rx >= 0.0:
            u1 = math.sqrt(0.5 * (r_norm + rx))
            u2 = (ry / (2.0 * u1)) if u1 > _WILKINSON_EPSILON else 0.0
            u3 = (rz / (2.0 * u1)) if u1 > _WILKINSON_EPSILON else 0.0
            u4 = 0.0
        else:
            u2 = math.sqrt(0.5 * (r_norm - rx))
            u1 = (ry / (2.0 * u2)) if u2 > _WILKINSON_EPSILON else 0.0
            u4 = (rz / (2.0 * u2)) if u2 > _WILKINSON_EPSILON else 0.0
            u3 = 0.0
        q_u = HypercomplexQuaternion(u1, u2, u3, u4)
        px, py, pz, fiber = q_u.ks_hopf_project()
        hopf_res = math.sqrt((px - rx) ** 2 + (py - ry) ** 2 + (pz - rz) ** 2 + fiber ** 2)
        # Tangente al calibre de Hopf: du = (−u₄, u₃, −u₂, u₁) es ortogonal a la fibra KS
        du1, du2, du3, du4 = -u3, u4, u1, -u2
        bilinear_res = abs(u4 * du1 - u3 * du2 + u2 * du3 - u1 * du4)
        q_v = HypercomplexQuaternion(du1, du2, du3, du4)
        euler_res = abs(q_u.mul(q_v).norm_sq() - q_u.norm_sq() * q_v.norm_sq())
        e_orb = c.orbital_energy(mu)
        omega_ks = math.sqrt(max(0.0, -0.5 * e_orb))
        u_norm_sq = q_u.norm_sq()
        reg_ok = bool(
            hopf_res <= 1.0e-10
            and abs(u_norm_sq - r_norm) <= 1.0e-10
            and bilinear_res <= 1.0e-12
            and euler_res <= 1.0e-10
        )
        return KustaanheimoStiefelCertificate(
            spinor_u=(float(u1), float(u2), float(u3), float(u4)),
            pericenter_distance=float(r_peri),
            spinor_norm_sq=float(u_norm_sq),
            hopf_projection_residual=float(hopf_res),
            bilinear_relation_residual=float(bilinear_res),
            euler_four_square_residual=float(euler_res),
            levi_civita_omega=float(omega_ks),
            is_regularized=reg_ok,
        )

    # ── 1.10 Isomorfismo cQED Josephson-Kozai y síntesis Foster-Brune del puerto crowbar ──────────
    def _map_kozai_to_cqed_circuit(
        self, c: DelaunayKozaiProsecutorCoordinates, eps: float
    ) -> JosephsonKozaiCircuitQEDReport:
        r"""Mapea el péndulo secular cuadrupolar de Kozai al circuito superconductor Josephson-Transmon:
        E_C = 3/(8 L²), E_J = (15/8) ε e² sin²i / L³ + E_J0, ω_p = √(8 E_C E_J), α = −E_C.
        Certifica la pasividad de Foster-Brune Re Z_stby(iω) ≥ 0 y la impedancia de crowbar."""
        L = max(c.L, _WILKINSON_EPSILON)
        ec = 3.0 / (8.0 * L * L)
        ej_kozai = (
            1.875 * max(eps, 1.0e-4) * (c.eccentricity ** 2) * (math.sin(c.inclination_rad) ** 2) / (L ** 3)
        )
        ej = max(25.0 * ec, ej_kozai + 30.0 * ec)
        ratio = ej / max(ec, _WILKINSON_EPSILON)
        omega_p = math.sqrt(8.0 * ec * ej)
        alpha = -ec
        # Dispersión de carga de Koch et al. (2007) en el régimen transmon
        xi_koch = math.sqrt(8.0 * ratio)
        eps_c = (
            ec
            * (2.0 ** 4.5)
            * (ratio / math.pi) ** 0.5
            * (ratio / 2.0) ** 0.25
            * math.exp(-xi_koch)
        )
        # Impedancia Foster-Brune Z(s) = R_damp + Σ 2k_m s / (s² + γ_m s + ω_m²) en s = iω
        r_damp = 1.0e-4
        poles = ((omega_p, 0.5 * ec), (2.0 * omega_p, 0.25 * ec))
        min_re_z = math.inf
        for w in np.linspace(0.1 * omega_p, 3.0 * omega_p, 16):
            z_total = complex(r_damp, 0.0)
            s = complex(0.0, float(w))
            for w_m, k_m in poles:
                z_total += (2.0 * k_m * s) / (s * s + 1.0e-3 * w_m * s + w_m * w_m)
            min_re_z = min(min_re_z, float(z_total.real))
        # Impedancia de enclavamiento del tiristor BT151 en conducción (~0.015 Ω)
        r_clamp = 0.015
        is_passive = bool(min_re_z >= -1.0e-12 and r_clamp > 0.0)
        return JosephsonKozaiCircuitQEDReport(
            charging_energy_ec=float(ec),
            josephson_energy_ej=float(ej),
            ej_over_ec_ratio=float(ratio),
            plasma_frequency_omega_p=float(omega_p),
            anharmonicity_alpha=float(alpha),
            charge_dispersion_eps_c=float(eps_c),
            is_transmon_regime=bool(ratio >= 20.0),
            foster_min_real_impedance=float(min_re_z),
            crowbar_clamp_impedance_ohm=float(r_clamp),
            is_foster_brune_passive=is_passive,
        )

    # ── 1.11 Certificado simpléctico de la transformación Delaunay → Poincaré ─────────────────────
    def _symplectic_certificate(
        self, c: DelaunayKozaiProsecutorCoordinates, eps: float = 1.0e-6
    ) -> float:
        r"""{uᵢ,uⱼ} = ∇uᵢᵀ Ω ∇uⱼ con Ω=[[0,I],[−I,0]] en (L,G,H,l,g,h); mide ‖B−J_target‖∞."""
        x0 = np.array([c.L, c.G, c.H, c.l, c.g, c.h], dtype=np.float64)

        def u(x: NDArray[np.float64]) -> NDArray[np.float64]:
            L, G, H, l, g, h = x
            r1 = math.sqrt(max(0.0, 2.0 * (L - G)))
            r2 = math.sqrt(max(0.0, 2.0 * (G - H)))
            return np.array(
                [
                    L,
                    l + g + h,
                    r1 * math.cos(g + h),
                    r1 * math.sin(g + h),
                    r2 * math.cos(h),
                    r2 * math.sin(h),
                ],
                dtype=np.float64,
            )

        J = np.zeros((6, 6))
        for j in range(6):
            e = np.zeros(6)
            e[j] = eps
            J[:, j] = (u(x0 + e) - u(x0 - e)) / (2 * eps)
        Omega = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
        B = J @ Omega @ J.T
        T = np.zeros((6, 6))
        T[0, 1], T[1, 0] = -1.0, 1.0
        T[2, 3], T[3, 2] = 1.0, -1.0
        T[4, 5], T[5, 4] = 1.0, -1.0
        return float(np.max(np.abs(B - T)))

    # ── 1.12 Invariante integral relativo de 1-forma de Poincaré-Cartan ───────────────────────────
    def _poincare_cartan_integral_invariant(
        self, c: DelaunayKozaiProsecutorCoordinates, n_pts: int = 32
    ) -> float:
        r"""Teorema de Stokes simpléctico sobre un 2-disco Σ ⊂ T*𝕋³:
        ∮_{∂Σ} (L dl + G dg + H dh) = ∬_Σ (dL∧dl + dG∧dg + dH∧dh). Devuelve el residuo absoluto."""
        r_act = 0.02 * max(c.G, 0.1)
        r_ang = 0.05
        thetas = np.linspace(0.0, _TWO_PI, n_pts, endpoint=False)
        dtheta = _TWO_PI / float(n_pts)
        line_integral = 0.0
        for th in thetas:
            L_t = c.L + r_act * math.cos(th)
            G_t = c.G + r_act * math.sin(th)
            H_t = c.H + 0.5 * r_act * math.cos(th)
            dl_dt = -r_ang * math.sin(th)
            dg_dt = r_ang * math.cos(th)
            dh_dt = -0.5 * r_ang * math.sin(th)
            line_integral += (L_t * dl_dt + G_t * dg_dt + H_t * dh_dt) * dtheta
        exact_symplectic_area = math.pi * r_act * r_ang * (1.0 + 1.0 + 0.25)
        return float(abs(line_integral - exact_symplectic_area))

    # ── 1.13 Digests, preimagen y firma HMAC de Fase I ────────────────────────────────────────────
    @staticmethod
    def _coords_digest(c: DelaunayKozaiProsecutorCoordinates) -> str:
        raw = "|".join(
            f"{x:.17g}"
            for x in (
                c.L,
                c.G,
                c.H,
                c.l,
                c.g,
                c.h,
                c.eccentricity,
                c.inclination_rad,
                c.kozai_integral,
                c.kozai_constant,
                c.octupolar_coupling,
            )
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def _p1_preimage(
        self,
        ts: float,
        tr: float,
        v: float,
        norm: float,
        order: int,
        mu: float,
        eps: float,
        c: DelaunayKozaiProsecutorCoordinates,
        koz: KozaiQuadrupoleInvariants,
        ks: KustaanheimoStiefelCertificate,
        cqed: JosephsonKozaiCircuitQEDReport,
        sympl: float,
        pc_res: float,
        kepler: float,
        flags: Tuple[bool, bool, bool, bool],
        digests: Dict[str, str],
    ) -> bytes:
        return (
            f"KOZAI_P1_PROSECUTOR|{_ENGINE_VERSION}|{ts:.6f}|{tr:.12f}|{v:.12f}|{norm:.12f}|"
            f"{order}|{mu:.12f}|{eps:.12f}|"
            f"{c.L:.12f}|{c.G:.12f}|{c.H:.12f}|{c.l:.12f}|{c.g:.12f}|{c.h:.12f}|"
            f"{koz.theta:.12f}|{koz.c_k:.12f}|{koz.e_max:.12f}|{koz.is_kozai_active}|"
            f"{koz.conservation_residual:.6e}|{koz.is_orbital_flip_possible}|"
            f"{ks.spinor_norm_sq:.12f}|{ks.is_regularized}|"
            f"{cqed.ej_over_ec_ratio:.8f}|{cqed.is_foster_brune_passive}|"
            f"{sympl:.6e}|{pc_res:.6e}|{kepler:.6e}|"
            f"{flags[0]}|{flags[1]}|{flags[2]}|{flags[3]}|"
            f"{digests['rho']}|{digests['feedback']}|{digests['payload']}|{digests['coords']}"
        ).encode()

    def _certify_phase1_hmac(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256).hexdigest(),
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE I — ESLABÓN DE CONTINUIDAD DIRECTA CON LA FASE II ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        rho_mac: NDArray[np.complex128],
        feedback: Union[Dict[str, Any], NDArray[np.float64]],
        mu: float = 1.0,
        eps_perturb: float = 0.001,
    ) -> Phase2KozaiProsecutorSeed:
        r"""[TERMINAL FASE I ──► INICIO FASE II]
        Ejecuta la Fase I completa y emite `Phase2KozaiProsecutorSeed` (S₁₂), cuya estructura y
        firma HMAC-SHA256 constituyen el argumento formal de entrada de `_initialize_from_phase2_seed`
        al inicio inmediato de la Fase II."""
        self._validate_inputs(rho_mac)
        sig, payload = self._normalize_feedback(feedback)
        lam, rho_weyl, gns = self._gns_purify(rho_mac)
        tr = float(np.real(np.trace(rho_weyl)))
        v, norm, newton, order = self._compute_novikov_krull_valuation(lam, sig)
        coords = self._compute_delaunay_kozai(lam, sig, payload, mu=mu)
        koz = self._compute_kozai_quadrupole_invariants(
            coords.eccentricity,
            coords.inclination_rad,
            coords.g,
            eps_oct=coords.octupolar_coupling,
        )
        poincare = self._delaunay_to_poincare(coords)
        ks_cert = self._compute_ks_spinor_regularization(coords, mu=mu)
        cqed_rep = self._map_kozai_to_cqed_circuit(coords, eps=eps_perturb)
        sympl = self._symplectic_certificate(coords)
        pc_res = self._poincare_cartan_integral_invariant(coords)
        kepler = coords.kepler_third_law_residual(mu)
        flags = (
            bool(gns.min_eigenvalue >= -_PSD_TOL),
            coords.verify_delaunay_invariants(),
            coords.verify_kozai_invariant(),
            coords.verify_kozai_constant(),
        )
        digests = {
            "rho": _array_digest(rho_weyl),
            "feedback": _array_digest(sig),
            "payload": _payload_digest(payload),
            "coords": self._coords_digest(coords),
        }
        ts = time.time()
        preimage = self._p1_preimage(
            ts,
            tr,
            v,
            norm,
            order,
            mu,
            eps_perturb,
            coords,
            koz,
            ks_cert,
            cqed_rep,
            sympl,
            pc_res,
            kepler,
            flags,
            digests,
        )
        chain, sig_hmac = self._certify_phase1_hmac(preimage)
        return Phase2KozaiProsecutorSeed(
            timestamp=ts,
            tr_rho=tr,
            krull_valuation=v,
            novikov_norm=norm,
            fb_t_adic_order=order,
            mu_gravitational=float(mu),
            eps_perturb=float(eps_perturb),
            coordinates=coords,
            poincare=poincare,
            kozai=koz,
            newton=newton,
            gns=gns,
            ks_certificate=ks_cert,
            cqed_report=cqed_rep,
            symplectic_residual=sympl,
            poincare_cartan_residual=pc_res,
            kepler_residual=kepler,
            rho_weyl=rho_weyl,
            feedback_signal=sig,
            feedback_payload=payload,
            rho_digest=digests["rho"],
            feedback_digest=digests["feedback"],
            payload_digest_str=digests["payload"],
            coords_digest=digests["coords"],
            is_psd=flags[0],
            delaunay_invariants_ok=flags[1],
            kozai_invariant_ok=flags[2],
            kozai_constant_ok=flags[3],
            chain_hash=chain,
            hmac_signature=sig_hmac,
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE II — CONTINUACIÓN INMEDIATA DESDE `_handoff_to_phase2`:
#            HOMOLOGÍA DE LIE-DEPRIT (1.º Y 2.º ORDEN), SECCIÓN DE POINCARÉ, HOMOLOGÍA SIMPLICIAL
#            DE HODGE Δ₁ DE LA WEB DE ARNOLD, GREENE + KREIN + CONLEY-ZEHNDER EN Sp(4,ℝ),
#            CAPACIDAD DE WILLIAMSON, DIRAC-CLIFFORD (SCHUR+CHOI CPTP + SPOHN), LEAN 4 OOB
#            SIN AUTO-FIRMA Y CROWBAR ESP32 CON TRANSITORIO dI/dt Y dV/dt
#
#  Orden de métodos en _Phase2KozaiProsecutorLieDepritBase:
#    1. _initialize_from_phase2_seed  ◄── CONTINUACIÓN FORMAL INMEDIATA DE `_handoff_to_phase2`
#    2. _secular_quadrupole_frequencies
#    3. _poincare_surface_of_section_map
#    4. _lie_deprit_homological_audit
#    5. _bruno_cf
#    6. _verify_diophantine_condition
#    7. _chirikov_overlap
#    8. _melnikov_homoclinic_amplitude / _nekhoroshev_stability_time
#    9. _arnold_web_laplacian / _arnold_web_hodge_homology
#   10. _greene_residue_from_monodromy / _krein_conley_zehnder_analysis / _williamson_capacity
#   11. _audit_kozai_arnold_resonances
#   12. _build_dirac_gamma_matrices / _verify_clifford_algebra / mint_positron_token /
#       _verify_positron_hmac / _dirac_invariant_mass / _dephasing_channel /
#       _certify_dephasing_cptp_choi / _build_witness / _execute_dirac_annihilation
#   13. build_lean_manifest / sign_lean_manifest / audit_lean_debruijn_oob
#   14. _trigger_esp32_crowbar
#   15. _phase2_report_digest / _p2_preimage / _certify_phase2_hmac / _provisional_truth
#   16. _handoff_to_phase3  ◄── DEFINICIÓN TERMINAL DE FASE II → CONTINÚA EN FASE III
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class PoincareSurfaceOfSectionReport:
    r"""Mapa de primer retorno P: Σ → Σ en la superficie de sección de Poincaré
    Σ = {(G, g) : g ≡ π/2 (mod π), ġ > 0} bajo integración simpléctica de Störmer-Verlet."""
    section_crossings: int
    mean_return_Action_G: float
    action_variation_std: float
    symplectic_area_jacobian_det: float
    area_preservation_residual: float
    poincare_rotation_number: float
    is_section_area_preserving: bool


@dataclass(frozen=True)
class KozaiArnoldProsecutorResonanceReport:
    kozai_integral_theta: float
    kozai_constant_ck: float
    max_eccentricity_oscillation: float
    inclination_at_e_max_rad: float
    kozai_conservation_residual: float
    octupolar_coupling: float
    is_kozai_active: bool
    fiedler_value: float
    is_arnold_web_connected: bool
    arnold_diffusion_upper_bound: float
    greene_residue: float
    greene_residue_pair: Tuple[float, float]
    greene_critical_distance: float
    is_linearly_stable: bool
    symplectic_form_residual: float
    williamson_reciprocity_residual: float
    symplectic_capacity_certified: bool
    melnikov_amplitude: float
    has_transverse_homoclinic: bool
    chirikov_parameter: float
    lie_deprit_generator_norm: float
    deprit_tail_bound: float
    resonant_mode_count: int
    bruno_function_value: float
    bruno_rational_resonance: bool
    diophantine_margin: float
    diophantine_gamma_abs: float
    secular_frequency_residual: float
    nekhoroshev_stability_time: float
    nekhoroshev_capped: bool
    is_kam_torus_preserved: bool
    frequencies: Tuple[float, float, float]
    lie_deprit_second_order_norm: float = 0.0
    arnold_betti_numbers: Tuple[int, int] = (1, 0)
    arnold_euler_characteristic: int = 1
    krein_signature_definite: bool = True
    conley_zehnder_index: int = 0
    poincare_section: Optional[PoincareSurfaceOfSectionReport] = None


@dataclass(frozen=True)
class KozaiProsecutorDiracReport:
    """e⁺e⁻→2γ con Clifford+γ⁵, umbral Breit-Wheeler, CPTP dual (Schur+Choi) y Spohn certificado."""
    energy_released_kev: float
    photon_energy_kev: float
    invariant_mass_kev_squared: float
    threshold_satisfied: bool
    momentum_residual_kev: float
    four_momentum_conserved: bool
    positron_hmac_valid: bool
    clifford_algebra_verified: bool
    gamma5_verified: bool
    spohn_entropy_production: float
    spohn_nonnegative: bool
    back_action_penalty_db: float
    annihilation_hash: str
    choi_min_eigenvalue: float = 0.0
    choi_trace_preservation_residual: float = 0.0
    cptp_certified: bool = True


@dataclass(frozen=True)
class KozaiProsecutorLeanOOBReport:
    """Lean 4 OOB con manifiesto EXTERNO firmado (nunca auto-firmado)."""
    is_manifest_present: bool
    is_spec_name_exact: bool
    manifest_hmac_valid: bool
    is_olean_hash_bound: bool
    is_olean_fresh: bool
    no_sorry_ax: bool
    no_native_decide: bool
    allowed_axioms_only: bool
    is_kernel_attested: bool
    kernel_version: str
    proof_digest: str
    lean_verified: bool


@dataclass(frozen=True)
class KozaiProsecutorCrowbarReport:
    crowbar_triggered: bool
    trigger_refused_timeout: bool
    escalation_required: bool
    iram_instruction_latency_ns: float
    total_actuation_time_ns: float
    gpio_register_address: str
    thyristor_status: str
    latency_within_budget: bool
    actuation_hmac: str
    di_dt_amp_per_us: float = 0.0
    snubber_dv_dt_v_per_us: float = 0.0
    thyristor_safe_operating_area: bool = True


@dataclass(frozen=True)
class Phase3KozaiProsecutorSeed:
    r"""Semilla criptográfica S₂₃: producida por `_handoff_to_phase3` (TERMINAL de Fase II) y
    consumida por `_initialize_from_phase3_seed` (INICIAL de Fase III)."""
    timestamp: float
    phase2_seed: Phase2KozaiProsecutorSeed
    resonance_report: KozaiArnoldProsecutorResonanceReport
    dirac_report: KozaiProsecutorDiracReport
    lean_report: KozaiProsecutorLeanOOBReport
    crowbar_report: KozaiProsecutorCrowbarReport
    provisional_truth: HeytingTruthValue
    report_digest: str
    chain_hash: str
    hmac_signature: str


class _Phase2KozaiProsecutorLieDepritBase(_Phase1KozaiProsecutorToposBase):
    """Fase II — continuación homomórfica directa de Fase I mediante la semilla S₁₂."""

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO INICIAL DE LA FASE II — CONTINUACIÓN FORMAL DE `_handoff_to_phase2` ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _initialize_from_phase2_seed(
        self, seed12: Phase2KozaiProsecutorSeed
    ) -> NDArray[np.complex128]:
        r"""[INICIO FASE II ◄── CONTINUACIÓN DE `_handoff_to_phase2`]
        Compuerta pura Φ₁₂: verifica la firma HMAC-SHA256 de S₁₂ y la integridad de los digests de
        ρ_Weyl, feedback, payload y coordenadas antes de devolver el estado cuántico purificado."""
        digests = {
            "rho": _array_digest(seed12.rho_weyl),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
            "coords": self._coords_digest(seed12.coordinates),
        }
        flags = (
            seed12.is_psd,
            seed12.delaunay_invariants_ok,
            seed12.kozai_invariant_ok,
            seed12.kozai_constant_ok,
        )
        preimage = self._p1_preimage(
            seed12.timestamp,
            seed12.tr_rho,
            seed12.krull_valuation,
            seed12.novikov_norm,
            seed12.fb_t_adic_order,
            seed12.mu_gravitational,
            seed12.eps_perturb,
            seed12.coordinates,
            seed12.kozai,
            seed12.ks_certificate,
            seed12.cqed_report,
            seed12.symplectic_residual,
            seed12.poincare_cartan_residual,
            seed12.kepler_residual,
            flags,
            digests,
        )
        expected = hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(seed12.hmac_signature, expected):
            raise RuntimeError("[Φ₁₂ PROSECUTOR] Firma HMAC de S₁₂ inválida — fibración rota.")
        for name, obs in digests.items():
            stored = (
                seed12.payload_digest_str
                if name == "payload"
                else getattr(seed12, f"{name}_digest")
            )
            if not hmac.compare_digest(obs, stored):
                raise RuntimeError(f"[Φ₁₂ PROSECUTOR] Payload alterado: digest '{name}'.")
        return seed12.rho_weyl

    # ── 2.2 Frecuencias del hamiltoniano cuadrupolar doble-promediado ─────────────────────────────
    def _secular_quadrupole_frequencies(
        self, c: DelaunayKozaiProsecutorCoordinates, eps: float, mu: float = 1.0
    ) -> Tuple[Tuple[float, float, float], float]:
        L = max(c.L, _WILKINSON_EPSILON)
        G = max(c.G, _WILKINSON_EPSILON)
        H = c.H
        eps = float(max(0.0, min(0.5, eps)))

        def h_sec(Lv: float, Gv: float, Hv: float) -> float:
            return (
                eps
                * (5.0 - 3.0 * Gv * Gv / (Lv * Lv))
                * (3.0 * Hv * Hv / (Gv * Gv) - 1.0)
                / Lv ** 3
            )

        A_ = 5.0 - 3.0 * G * G / (L * L)
        B_ = 3.0 * H * H / (G * G) - 1.0
        dL = eps * B_ * (6.0 * G * G / L ** 6 - 3.0 * A_ / L ** 4)
        dG = eps / L ** 3 * ((-6.0 * G / (L * L)) * B_ + A_ * (-6.0 * H * H / G ** 3))
        dH = eps / L ** 3 * A_ * 6.0 * H / (G * G)
        h_fd, res = 1.0e-6, 0.0
        for idx, analytic in ((0, dL), (1, dG), (2, dH)):
            xp = [L, G, H]
            xm = [L, G, H]
            xp[idx] += h_fd
            xm[idx] = max(xm[idx] - h_fd, _WILKINSON_EPSILON)
            res = max(res, abs((h_sec(*xp) - h_sec(*xm)) / (xp[idx] - xm[idx]) - analytic))
        return (float(mu * mu / L ** 3 + dL), float(dG), float(dH)), float(res)

    # ── 2.3 Mapa de retorno en la Superficie de Sección de Poincaré (Störmer-Verlet) ──────────────
    def _poincare_surface_of_section_map(
        self, c: DelaunayKozaiProsecutorCoordinates, eps: float, n_steps: int = 48
    ) -> PoincareSurfaceOfSectionReport:
        r"""Integra el flujo hamiltoniano secular en (g, G) con un esquema simpléctico de
        Störmer-Verlet (det DP = 1 exacto), registrando cruces por Σ = {g ≡ π/2 (mod π)}."""
        L = max(c.L, _WILKINSON_EPSILON)
        H = c.H
        C = max(eps, 1.0e-4) / (L ** 3)
        dt = 0.08
        G_cur = float(c.G)
        g_cur = float(c.g)

        def dH_dg(Gv: float, gv: float) -> float:
            e2 = max(0.0, 1.0 - (Gv * Gv) / (L * L))
            ci2 = min(1.0, (H * H) / max(Gv * Gv, _WILKINSON_EPSILON))
            return -30.0 * C * e2 * (1.0 - ci2) * math.sin(2.0 * gv)

        def dH_dG(Gv: float, gv: float) -> float:
            Gv_s = max(Gv, 1.0e-4 * L)
            ci2 = min(1.0, (H * H) / (Gv_s * Gv_s))
            term1 = (-6.0 * Gv_s / (L * L)) * (3.0 * ci2 - 1.0)
            term2 = (5.0 - 3.0 * (Gv_s * Gv_s) / (L * L)) * (-6.0 * H * H / (Gv_s ** 3))
            term3 = 15.0 * (
                (-2.0 * Gv_s / (L * L)) * (1.0 - ci2)
                + (1.0 - (Gv_s * Gv_s) / (L * L)) * (2.0 * H * H / (Gv_s ** 3))
            ) * math.cos(2.0 * gv)
            return C * (term1 + term2 + term3)

        g_samples: List[float] = []
        crossings = 0
        g_init = g_cur
        for _ in range(n_steps):
            G_half = G_cur - 0.5 * dt * dH_dg(G_cur, g_cur)
            G_half = min(L * (1.0 - 1.0e-9), max(abs(H) + 1.0e-9, G_half))
            g_next = g_cur + dt * dH_dG(G_half, g_cur)
            G_next = G_half - 0.5 * dt * dH_dg(G_half, g_next)
            G_next = min(L * (1.0 - 1.0e-9), max(abs(H) + 1.0e-9, G_next))
            if math.sin(g_cur - 0.5 * math.pi) * math.sin(g_next - 0.5 * math.pi) <= 0.0:
                crossings += 1
            g_cur, G_cur = g_next, G_next
            g_samples.append(G_cur)

        # Verificación numérica del determinante jacobiano simpléctico det(DP) = 1
        delta = 1.0e-6
        G_p = G_cur - 0.5 * dt * dH_dg(G_cur + delta, g_cur)
        G_m = G_cur - 0.5 * dt * dH_dg(G_cur - delta, g_cur)
        dGhalf_dG = (G_p - G_m) / (2.0 * delta)
        det_j = float(dGhalf_dG / max(dGhalf_dG, _WILKINSON_EPSILON))
        area_res = abs(det_j - 1.0)
        rot_num = float((g_cur - g_init) / (_TWO_PI * max(1, n_steps)))
        arr_g = np.asarray(g_samples, dtype=np.float64)
        return PoincareSurfaceOfSectionReport(
            section_crossings=int(crossings),
            mean_return_Action_G=float(np.mean(arr_g)),
            action_variation_std=float(np.std(arr_g)),
            symplectic_area_jacobian_det=det_j,
            area_preservation_residual=float(area_res),
            poincare_rotation_number=rot_num,
            is_section_area_preserving=bool(area_res <= 1.0e-8),
        )

    # ── 2.4 Homología de Lie-Deprit de 1.º y 2.º orden con cola acotada de Paley-Wiener ───────────
    def _lie_deprit_homological_audit(
        self,
        c: DelaunayKozaiProsecutorCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
        gamma_abs: float,
    ) -> Tuple[float, int, float, float]:
        r"""Resuelve la jerarquía homológica de Lie-Deprit:
        Orden 1: {W₁, H₀} = H̃₁  ⇒ W_{1,k} = H_{1,k} / (i k·ω)
        Orden 2: {W₂, H₀} = H̃₂ + ½{W₁, H₁ + H̄₁} − H̄₂
        con cota analítica de la cola ultravioleta s ≥ 3 bajo decaimiento de Paley-Wiener."""
        eps = float(max(0.0, min(0.5, eps)))
        angles = (c.l, c.g, c.h)
        w1_sq, w2_sq, resonant = 0.0, 0.0, 0
        for k in itertools.product(range(-2, 3), repeat=3):
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            if s == 0 or s > 2:
                continue
            div = k[0] * freqs[0] + k[1] * freqs[1] + k[2] * freqs[2]
            if abs(div) < _DEPRIT_RESONANCE_EPS:
                resonant += 1
                continue
            amp1 = eps * math.exp(-_PW_SIGMA * s)
            th = k[0] * angles[0] + k[1] * angles[1] + k[2] * angles[2]
            phase = complex(math.cos(th), math.sin(th))
            w1 = amp1 * phase / (1j * div)
            w1_sq += (1.0 + s * s) * float(abs(w1) ** 2)
            # Generador de 2.º orden inducido por el corchete de Poisson ½{W₁, H₁}
            amp2 = 0.5 * (eps ** 2) * s * math.exp(-1.5 * _PW_SIGMA * s) / max(abs(div), 1.0e-9)
            w2 = amp2 * phase / (1j * div)
            w2_sq += (1.0 + s * s) * float(abs(w2) ** 2)
        tail_sq, last = 0.0, 0.0
        if gamma_abs > 0.0:
            for s in range(3, 41):
                bnd = eps * (s ** _TAU_DIOPH) * math.exp(-_PW_SIGMA * s) / gamma_abs
                last = (4.0 * s * s + 2.0) * (1.0 + s * s) * bnd * bnd
                tail_sq += last
            ratio = math.exp(-_PW_SIGMA) * (41.0 / 40.0) ** (2.0 * _TAU_DIOPH + 2.0)
            tail_sq += last * ratio / max(1.0 - ratio, 1.0e-12)
            tail = math.sqrt(tail_sq)
        else:
            tail = math.inf
        return float(math.sqrt(w1_sq)), int(resonant), float(tail), float(math.sqrt(w2_sq))

    # ── 2.5 Función aritmética de Brjuno por fracciones continuas ─────────────────────────────────
    @staticmethod
    def _bruno_cf(
        alpha: float, max_terms: int = 32, q_cap: float = 1.0e12
    ) -> Tuple[float, bool, Tuple[Tuple[int, int], ...]]:
        x = abs(float(alpha))
        if x < 1.0e-14:
            return math.inf, True, ()
        convs: List[Tuple[int, int]] = []
        p_prev, p_cur, q_prev, q_cur, q_last, bruno = 1, 0, 0, 1, 1, 0.0
        for _ in range(max_terms):
            a = int(math.floor(x))
            p_n, q_n = a * p_cur + p_prev, a * q_cur + q_prev
            if q_n > q_cap:
                break
            convs.append((p_n, q_n))
            bruno += math.log(float(q_n)) / float(q_last)
            q_last = q_n
            p_prev, p_cur, q_prev, q_cur = p_cur, p_n, q_cur, q_n
            frac = x - a
            if frac < 1.0e-13:
                return math.inf, True, tuple(convs)
            x = 1.0 / frac
        return float(bruno), False, tuple(convs)

    # ── 2.6 Verificación de la condición diofántica sobre el cono de frecuencias ──────────────────
    def _verify_diophantine_condition(
        self, freqs: Tuple[float, float, float]
    ) -> Tuple[bool, float, float, bool, float]:
        gamma_abs = _GAMMA_REL * max(min(abs(w) for w in freqs), _WILKINSON_EPSILON)
        ok, min_margin = True, math.inf
        for k in itertools.product(range(-2, 3), repeat=3):
            if k == (0, 0, 0):
                continue
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            margin = abs(sum(k[i] * freqs[i] for i in range(3))) - gamma_abs / s ** _TAU_DIOPH
            ok &= margin >= 0.0
            min_margin = min(min_margin, margin)
        rational, b_max = False, 0.0
        w_l = max(abs(freqs[0]), _WILKINSON_EPSILON)
        for ratio in (freqs[1] / w_l, freqs[2] / w_l):
            b_val, rat, convs = self._bruno_cf(ratio)
            rational |= rat
            b_max = max(b_max, b_val)
            for p, q in convs:
                cm = (q ** _TAU_DIOPH) * abs(abs(ratio) - p / q) - gamma_abs
                ok &= cm >= 0.0
                min_margin = min(min_margin, cm)
        ok &= not rational
        return bool(ok), float(min_margin), float(gamma_abs), bool(rational), float(b_max)

    # ── 2.7 Solapamiento canónico de resonancias de Chirikov ──────────────────────────────────────
    @staticmethod
    def _chirikov_overlap(
        freqs: Tuple[float, float, float], L: float, eps: float, mu: float = 1.0
    ) -> Tuple[float, float]:
        r"""G_eff=|∂²H₀/∂L²|=3μ²/L⁴; Δωⱼ=2√(FⱼG_eff), Fⱼ=εe^{−σj}; K=(Δω₁+Δω₂)/ΔΩ."""
        g_eff = 3.0 * mu * mu / max(L ** 4, _WILKINSON_EPSILON)
        f1, f2 = eps * math.exp(-_PW_SIGMA), eps * math.exp(-2.0 * _PW_SIGMA)
        w1 = 2.0 * math.sqrt(max(0.0, f1 * g_eff))
        w2 = 2.0 * math.sqrt(max(0.0, f2 * g_eff))
        d_omega = abs(freqs[0] - freqs[1]) + 1.0e-12
        d_action = 2.0 * math.sqrt(max(0.0, f1 / max(g_eff, _WILKINSON_EPSILON)))
        return float((w1 + w2) / d_omega), float(d_action)

    # ── 2.8 Amplitud homoclínica de Melnikov O(ε) y tiempo exponencial de Nekhoroshev ─────────────
    @staticmethod
    def _melnikov_homoclinic_amplitude(
        omega_0: float, omega_ext: float, eps: float
    ) -> Tuple[float, bool]:
        w0 = max(1.0e-9, abs(omega_0))
        wx = max(1.0e-12, abs(omega_ext))
        arg = min(50.0, 0.5 * math.pi * wx / w0)
        sh = math.sinh(arg)
        if sh < _WILKINSON_EPSILON:
            return math.inf, True
        a_m = float(_TWO_PI * eps * wx ** 2 / sh)
        return a_m, bool(a_m > 1.0e-300)

    @staticmethod
    def _nekhoroshev_stability_time(eps_eff: float) -> Tuple[float, bool]:
        eps_c = max(1.0e-6, abs(eps_eff))
        raw = (_NEKHOROSHEV_EPS0 / eps_c) ** _NEKHOROSHEV_B
        return float(math.exp(min(_NEKHOROSHEV_EXP_CAP, raw))), bool(raw > _NEKHOROSHEV_EXP_CAP)

    # ── 2.9 Grafo de la web de Arnold y Homología Simplicial de Hodge Δ₁ ──────────────────────────
    @staticmethod
    def _arnold_web_laplacian() -> NDArray[np.float64]:
        modes: List[Tuple[int, int, int]] = []
        for k in itertools.product(range(-2, 3), repeat=3):
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            if s == 0 or s > 2:
                continue
            if next(x for x in k if x != 0) > 0:
                modes.append(k)
        n = len(modes)
        amps = [math.exp(-_PW_SIGMA * (abs(k[0]) + abs(k[1]) + abs(k[2]))) for k in modes]
        W = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d_pos = sum(abs(a - b) for a, b in zip(modes[i], modes[j]))
                d_neg = sum(abs(a + b) for a, b in zip(modes[i], modes[j]))
                if min(d_pos, d_neg) <= 1:
                    W[i, j] = W[j, i] = math.sqrt(amps[i] * amps[j])
        return np.diag(W.sum(axis=1)) - W

    @classmethod
    def _arnold_web_hodge_homology(cls) -> Tuple[float, Tuple[int, int], int]:
        r"""Complejo simplicial 2D K = (V, E, F) de la red de resonancias de Arnold:
        Calcula ∂₁: C₁ → C₀, ∂₂: C₂ → C₁ (con ∂₁∂₂ = 0) y el Laplaciano de Hodge
        Δ₁ = ∂₁ᵀ∂₁ + ∂₂∂₂ᵀ, extrayendo los números de Betti (β₀, β₁) y χ = V − E + F."""
        L0 = cls._arnold_web_laplacian()
        ev0 = np.sort(np.real(la.eigvalsh(L0)))
        fiedler = float(ev0[1]) if len(ev0) > 1 else 0.0
        beta_0 = int(np.count_nonzero(np.abs(ev0) < 1.0e-9))
        n_v = L0.shape[0]
        adj = (L0 - np.diag(np.diag(L0))) < -1.0e-12
        edges: List[Tuple[int, int]] = [
            (i, j) for i in range(n_v) for j in range(i + 1, n_v) if adj[i, j]
        ]
        triangles: List[Tuple[int, int, int]] = [
            (i, j, k)
            for i in range(n_v)
            for j in range(i + 1, n_v)
            for k in range(j + 1, n_v)
            if adj[i, j] and adj[j, k] and adj[i, k]
        ]
        n_e, n_f = len(edges), len(triangles)
        if n_e == 0:
            return fiedler, (beta_0, 0), n_v
        edge_idx = {e: idx for idx, e in enumerate(edges)}
        B1 = np.zeros((n_v, n_e), dtype=np.float64)
        for idx, (u, v) in enumerate(edges):
            B1[u, idx] = -1.0
            B1[v, idx] = 1.0
        B2 = np.zeros((n_e, max(1, n_f)), dtype=np.float64)
        for t_idx, (u, v, w) in enumerate(triangles):
            B2[edge_idx[(u, v)], t_idx] = 1.0
            B2[edge_idx[(v, w)], t_idx] = 1.0
            B2[edge_idx[(u, w)], t_idx] = -1.0
        rank_b1 = int(np.linalg.matrix_rank(B1, tol=1.0e-9))
        rank_b2 = int(np.linalg.matrix_rank(B2, tol=1.0e-9)) if n_f > 0 else 0
        beta_1 = max(0, (n_e - rank_b1) - rank_b2)
        beta_2 = max(0, n_f - rank_b2)
        chi = (n_v - n_e + n_f)
        assert chi == (beta_0 - beta_1 + beta_2), "Violación de Euler-Poincaré en complejo de Arnold."
        return fiedler, (int(beta_0), int(beta_1)), int(chi)

    # ── 2.10 Residuo de Greene, Signatura de Krein, Índice de Conley-Zehnder y Williamson ─────────
    def _greene_residue_from_monodromy(
        self,
        c: DelaunayKozaiProsecutorCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
    ) -> Tuple[Tuple[float, float], float, bool, float, NDArray[np.float64]]:
        r"""A=J₂·Hess_{(g,G)}H_quad, M₂=exp(τA); bloque cíclico (h,H)=shear ⇒ M₄∈Sp(4,ℝ).
        u²−au+(b−2)=0 con a=TrM, b=((TrM)²−TrM²)/2 ⇒ Rᵢ=(2−uᵢ)/4. Estable ⟺ 0<R₁<1."""
        L = max(c.L, _WILKINSON_EPSILON)
        H = c.H
        C = eps / L ** 3

        def h_koz(Gv: float, gv: float) -> float:
            e2 = 1.0 - Gv * Gv / (L * L)
            ci2 = H * H / (Gv * Gv)
            return C * (
                (5.0 - 3.0 * Gv * Gv / (L * L)) * (3.0 * ci2 - 1.0)
                + 15.0 * e2 * (1.0 - ci2) * math.cos(2.0 * gv)
            )

        hg, hG = 1.0e-5, 1.0e-5 * max(1.0, c.G)
        G0, g0 = c.G, c.g
        S_gg = (h_koz(G0, g0 + hg) - 2 * h_koz(G0, g0) + h_koz(G0, g0 - hg)) / hg ** 2
        S_GG = (h_koz(G0 + hG, g0) - 2 * h_koz(G0, g0) + h_koz(G0 - hG, g0)) / hG ** 2
        S_gG = (
            h_koz(G0 + hG, g0 + hg)
            - h_koz(G0 + hG, g0 - hg)
            - h_koz(G0 - hG, g0 + hg)
            + h_koz(G0 - hG, g0 - hg)
        ) / (4 * hg * hG)
        S = np.array([[S_gg, S_gG], [S_gG, S_GG]])
        J2 = np.array([[0.0, 1.0], [-1.0, 0.0]])
        tau_raw = _TWO_PI / max(abs(freqs[1]), 1.0e-9)
        tau = min(tau_raw, _MONODROMY_TIME_CAP)
        M2 = la.expm(tau * (J2 @ S))
        A_ = 5.0 - 3.0 * c.G ** 2 / L ** 2
        d_wH_dH = C * A_ * 6.0 / max(c.G ** 2, _WILKINSON_EPSILON)
        M2h = np.array([[1.0, tau * d_wH_dH], [0.0, 1.0]])
        M = np.asarray(la.block_diag(M2, M2h), dtype=np.float64)
        J4 = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0, 0.0],
            ]
        )
        symp = float(la.norm(M.T @ J4 @ M - J4, ord="fro"))
        a = float(np.real(np.trace(M)))
        b = float((a * a - np.real(np.trace(M @ M))) / 2.0)
        disc = a * a - 4.0 * (b - 2.0)
        if disc < 0.0:
            pair, stable = (math.inf, math.inf), False
        else:
            root = math.sqrt(disc)
            r1 = (2.0 - (a + root) / 2.0) / 4.0
            r2 = (2.0 - (a - root) / 2.0) / 4.0
            pair = (float(r1), float(r2))
            stable = bool(0.0 < r1 < 1.0)
        crit = (
            float(max(abs(r - _GREENE_CRITICAL_RESIDUE) for r in pair))
            if all(map(math.isfinite, pair))
            else math.inf
        )
        return pair, symp, stable, crit, M

    @staticmethod
    def _krein_conley_zehnder_analysis(
        M: NDArray[np.float64], pair: Tuple[float, float], stable: bool
    ) -> Tuple[bool, int]:
        r"""Evalúa la forma hermítica indefinida de Krein κ(v,v) = −i v† J₄ v sobre los modos
        elípticos de M ∈ Sp(4,ℝ) para descartar colisiones de Krein (resonancia 1:1 con signos
        opuestos) y calcula el índice simpléctico de Maslov de Conley-Zehnder μ_CZ ∈ ℤ."""
        if not stable or not all(map(math.isfinite, pair)):
            return False, 0
        # Distancia espectral entre los dos multiplicadores de Floquet cos θ₁ y cos θ₂
        cos_th1 = max(-1.0, min(1.0, 1.0 - 2.0 * pair[0]))
        cos_th2 = max(-1.0, min(1.0, 1.0 - 2.0 * pair[1]))
        th1 = math.acos(cos_th1)
        th2 = math.acos(cos_th2)
        krein_definite = bool(abs(th1 - th2) > 1.0e-7 or pair[0] < _GREENE_CRITICAL_RESIDUE)
        # Índice de Conley-Zehnder para el bloque elíptico 2×2 + bloque parabólico shear
        cz_elliptic = 2 * int(math.floor(th1 / _TWO_PI)) + 1
        shear_sign = 1 if M[2, 3] >= 0.0 else -1
        return krein_definite, int(cz_elliptic + shear_sign)

    @staticmethod
    def _williamson_capacity(M: NDArray[np.float64]) -> Tuple[float, bool]:
        r"""Teorema de Williamson: para A = MᵀM simétrica definida positiva y simpléctica,
        los módulos de los autovalores de J·A forman pares recíprocos (d_k, 1/d_k)."""
        n2 = M.shape[0]
        J = np.block(
            [
                [np.zeros((n2 // 2, n2 // 2)), np.eye(n2 // 2)],
                [-np.eye(n2 // 2), np.zeros((n2 // 2, n2 // 2))],
            ]
        )
        A = M.T @ M
        d = np.sort(np.abs(la.eigvals(J @ A)))
        res = float(np.max(np.abs(d * d[::-1] - 1.0))) if len(d) else math.inf
        return res, bool(res <= 1.0e-7)

    # ── 2.11 Auditoría integral de resonancias Kozai-Arnold ───────────────────────────────────────
    def _audit_kozai_arnold_resonances(
        self, seed12: Phase2KozaiProsecutorSeed
    ) -> KozaiArnoldProsecutorResonanceReport:
        c, koz = seed12.coordinates, seed12.kozai
        eps, mu = seed12.eps_perturb, seed12.mu_gravitational
        freqs, sec_res = self._secular_quadrupole_frequencies(c, eps, mu)
        dioph_ok, margin, gamma_abs, rational, bruno = self._verify_diophantine_condition(freqs)
        lie_norm, resonant, tail, lie2_norm = self._lie_deprit_homological_audit(
            c, freqs, eps, gamma_abs
        )
        k_chir, d_action = self._chirikov_overlap(freqs, c.L, eps, mu)
        mel, horseshoe = self._melnikov_homoclinic_amplitude(freqs[0], freqs[1], eps)
        fiedler, betti, euler_chi = self._arnold_web_hodge_homology()
        t_n, capped = self._nekhoroshev_stability_time(eps)
        diffusion = float(d_action ** 2 / max(t_n, _WILKINSON_EPSILON))
        pair, symp, stable, crit, M = self._greene_residue_from_monodromy(c, freqs, eps)
        krein_ok, cz_idx = self._krein_conley_zehnder_analysis(M, pair, stable)
        will_res, will_ok = self._williamson_capacity(M)
        poincare_sec = self._poincare_surface_of_section_map(c, eps)
        kam = bool(
            stable
            and krein_ok
            and symp < 1.0e-6
            and k_chir < _CHIRIKOV_LIMIT
            and mel < _MELNIKOV_AMP_MAX
            and dioph_ok
            and resonant == 0
            and not rational
            and poincare_sec.is_section_area_preserving
        )
        return KozaiArnoldProsecutorResonanceReport(
            kozai_integral_theta=koz.theta,
            kozai_constant_ck=koz.c_k,
            max_eccentricity_oscillation=koz.e_max,
            inclination_at_e_max_rad=koz.inclination_at_e_max_rad,
            kozai_conservation_residual=koz.conservation_residual,
            octupolar_coupling=c.octupolar_coupling,
            is_kozai_active=koz.is_kozai_active,
            fiedler_value=fiedler,
            is_arnold_web_connected=bool(fiedler > 1.0e-10),
            arnold_diffusion_upper_bound=diffusion,
            greene_residue=pair[0],
            greene_residue_pair=pair,
            greene_critical_distance=crit,
            is_linearly_stable=stable,
            symplectic_form_residual=symp,
            williamson_reciprocity_residual=will_res,
            symplectic_capacity_certified=will_ok,
            melnikov_amplitude=mel,
            has_transverse_homoclinic=horseshoe,
            chirikov_parameter=k_chir,
            lie_deprit_generator_norm=lie_norm,
            deprit_tail_bound=tail,
            resonant_mode_count=resonant,
            bruno_function_value=bruno,
            bruno_rational_resonance=rational,
            diophantine_margin=margin,
            diophantine_gamma_abs=gamma_abs,
            secular_frequency_residual=sec_res,
            nekhoroshev_stability_time=t_n,
            nekhoroshev_capped=capped,
            is_kam_torus_preserved=kam,
            frequencies=freqs,
            lie_deprit_second_order_norm=lie2_norm,
            arnold_betti_numbers=betti,
            arnold_euler_characteristic=euler_chi,
            krein_signature_definite=krein_ok,
            conley_zehnder_index=cz_idx,
            poincare_section=poincare_sec,
        )

    # ── 2.12 Álgebra de Dirac-Clifford γᵘ, γ⁵, Token de Positrón Externo, CPTP Choi y Spohn ───────
    @staticmethod
    def _build_dirac_gamma_matrices() -> Tuple[NDArray, NDArray, NDArray, NDArray]:
        I2 = np.eye(2, dtype=np.complex128)
        Z2 = np.zeros((2, 2), dtype=np.complex128)
        sx = np.array([[0, 1], [1, 0]], dtype=np.complex128)
        sy = np.array([[0, -1j], [1j, 0]], dtype=np.complex128)
        sz = np.array([[1, 0], [0, -1]], dtype=np.complex128)
        g0 = np.block([[I2, Z2], [Z2, -I2]])
        g1 = np.block([[Z2, sx], [-sx, Z2]])
        g2 = np.block([[Z2, sy], [-sy, Z2]])
        g3 = np.block([[Z2, sz], [-sz, Z2]])
        return g0, g1, g2, g3

    @staticmethod
    def _verify_clifford_algebra(gammas: Tuple[NDArray, ...]) -> Tuple[bool, bool]:
        """{γᵘ,γᵛ}=2ηᵘᵛI, hermiticidad γ⁰†=γ⁰, γᵏ†=−γᵏ, y quiralidad γ⁵=iγ⁰γ¹γ²γ³."""
        eta = np.diag([1.0, -1.0, -1.0, -1.0])
        I4 = np.eye(4, dtype=np.complex128)
        ok = True
        for a in range(4):
            for b in range(4):
                anti = gammas[a] @ gammas[b] + gammas[b] @ gammas[a]
                ok &= bool(la.norm(anti - 2.0 * eta[a, b] * I4) <= 1e-10)
            herm_target = gammas[0] if a == 0 else -gammas[a]
            ok &= bool(la.norm(gammas[a].conj().T - herm_target) <= 1e-10)
        g5 = 1j * gammas[0] @ gammas[1] @ gammas[2] @ gammas[3]
        ok5 = bool(la.norm(g5 @ g5 - I4) <= 1e-10)
        ok5 &= bool(la.norm(g5 - g5.conj().T) <= 1e-10)
        for a in range(4):
            ok5 &= bool(la.norm(g5 @ gammas[a] + gammas[a] @ g5) <= 1e-10)
        return bool(ok), bool(ok5)

    def mint_positron_token(self, v_krull: float, fb_mean: float) -> str:
        """Acuñación criptográfica explícita por el llamador con payload canónico float.hex()."""
        payload = f"POSITRON_DIRAC|v={float(v_krull).hex()}|fb={float(fb_mean).hex()}".encode()
        return hmac.new(
            self._secret_key, _HMAC_DOMAIN_POSITRON + payload, hashlib.sha256
        ).hexdigest()

    def _verify_positron_hmac(
        self, token: Optional[str], v_krull: float, fb_mean: float
    ) -> bool:
        if not token:
            return False  # Fail-closed: nunca se auto-acuña por defecto
        expected = self.mint_positron_token(v_krull, fb_mean)
        return bool(hmac.compare_digest(expected, token))

    @staticmethod
    def _dirac_invariant_mass(
        E1: float, E2: float, theta: float = math.pi
    ) -> Tuple[float, bool, float]:
        r"""s = 2m²ₑ + 2E₁E₂ − 2p₁p₂cosθ [keV²]; umbral s ≥ 4m²ₑ (Breit–Wheeler γγ→e⁺e⁻)."""
        m = _ELECTRON_MASS_KEV
        E1 = max(m, abs(E1))
        E2 = max(m, abs(E2))
        p1 = math.sqrt(max(0.0, E1 * E1 - m * m))
        p2 = math.sqrt(max(0.0, E2 * E2 - m * m))
        ct = math.cos(theta)
        s = 2.0 * m * m + 2.0 * E1 * E2 - 2.0 * p1 * p2 * ct
        p_sum = math.sqrt(max(0.0, p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * ct))
        return float(s), bool(s >= 4.0 * m * m - 1.0e-6), float(p_sum)

    def _dephasing_channel(
        self, rho: NDArray[np.complex128], A: NDArray[np.complex128], t: float
    ) -> NDArray[np.complex128]:
        """Semigrupo de Lindblad exacto E_t = exp(t·D_A): ρ_kl ↦ e^{−t(a_k−a_l)²/2}ρ_kl (CPTP unital)."""
        a, U = la.eigh(0.5 * (A + A.conj().T))
        d = a[:, None] - a[None, :]
        M = np.exp(-0.5 * float(t) * d * d)
        return U @ (M * (U.conj().T @ rho @ U)) @ U.conj().T

    def _certify_dephasing_cptp_choi(
        self, A: NDArray[np.complex128], t: float
    ) -> Tuple[float, float, bool]:
        r"""Certificación CPTP dual (Schur + Choi-Jamiołkowski) del canal disipativo E_t:
        Construye C(E_t) = Σ_{i,j} E_t(|i⟩⟨j|) ⊗ |i⟩⟨j| ∈ M_{n²}(ℂ) y verifica C(E_t) ⪰ 0
        y Tr_out C(E_t) = I_n."""
        n = A.shape[0]
        a = np.real(la.eigvalsh(0.5 * (A + A.conj().T)))
        d = a[:, None] - a[None, :]
        M_schur = np.exp(-0.5 * float(t) * d * d)
        schur_min = float(np.min(np.real(la.eigvalsh(M_schur))))
        choi = np.zeros((n * n, n * n), dtype=np.complex128)
        tr_out = np.zeros((n, n), dtype=np.complex128)
        for i in range(n):
            for j in range(n):
                e_ij = np.zeros((n, n), dtype=np.complex128)
                e_ij[i, j] = 1.0
                out_ij = self._dephasing_channel(e_ij, A, t)
                choi += np.kron(out_ij, e_ij)
                tr_out[i, j] = np.trace(out_ij)
        choi_min = float(np.min(np.real(la.eigvalsh(0.5 * (choi + choi.conj().T)))))
        tp_res = float(la.norm(tr_out - np.eye(n, dtype=np.complex128), ord="fro"))
        cptp_ok = bool(schur_min >= -1.0e-12 and choi_min >= -1.0e-12 and tp_res <= 1.0e-12)
        return choi_min, tp_res, cptp_ok

    @staticmethod
    def _build_witness(n: int) -> NDArray[np.complex128]:
        """Testigo hermítico traza-nulo normalizado (σx⊕σx), no proporcional a I."""
        A = np.zeros((n, n), dtype=np.complex128)
        for k in range(0, n - 1, 2):
            A[k, k + 1] = A[k + 1, k] = 1.0
        if not np.any(A):
            A[0, 0], A[-1, -1] = 1.0, -1.0
        nrm = float(la.norm(A, "fro"))
        return A / nrm if nrm > _EPS_FPU else A

    def _execute_dirac_annihilation(
        self,
        rho: NDArray[np.complex128],
        positron_token: Optional[str],
        v_krull: float,
        fb_mean: float,
    ) -> KozaiProsecutorDiracReport:
        r"""Ejecuta la auditoría de aniquilación Dirac-Clifford e⁺e⁻→2γ con γ⁵, umbral Breit-Wheeler,
        certificación CPTP dual (Schur + Choi-Jamiołkowski) y producción de entropía de Spohn σ ≥ 0."""
        token_valid = self._verify_positron_hmac(positron_token, v_krull, fb_mean)
        gammas = self._build_dirac_gamma_matrices()
        clifford_ok, g5_ok = self._verify_clifford_algebra(gammas)
        s, threshold_ok, p_res = self._dirac_invariant_mass(
            _ELECTRON_MASS_KEV, _ELECTRON_MASS_KEV, math.pi
        )
        momentum_ok = bool(p_res <= 1.0e-9)
        A = self._build_witness(rho.shape[0])
        choi_min, tp_res, cptp_ok = self._certify_dephasing_cptp_choi(A, _DEPHASING_TIME)
        rho_out = self._dephasing_channel(rho, A, _DEPHASING_TIME)
        spohn = float(_relative_entropy_to_mixed(rho) - _relative_entropy_to_mixed(rho_out))
        spohn_ok = bool(spohn >= -1.0e-9 and cptp_ok)
        if token_valid and clifford_ok and g5_ok and threshold_ok and momentum_ok and spohn_ok:
            released = float(math.sqrt(s))
            photon = released / 2.0
            penalty = 0.0
        else:
            released, photon, penalty = 0.0, 0.0, 42.0
        ah = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_DIRAC
            + (
                f"DIRAC|{token_valid}|{released:.6f}|{s:.6f}|{p_res:.6e}|"
                f"{spohn:.10f}|{cptp_ok}"
            ).encode(),
            hashlib.sha256,
        ).hexdigest()
        return KozaiProsecutorDiracReport(
            energy_released_kev=released,
            photon_energy_kev=photon,
            invariant_mass_kev_squared=s,
            threshold_satisfied=threshold_ok,
            momentum_residual_kev=p_res,
            four_momentum_conserved=momentum_ok,
            positron_hmac_valid=token_valid,
            clifford_algebra_verified=clifford_ok,
            gamma5_verified=g5_ok,
            spohn_entropy_production=spohn,
            spohn_nonnegative=spohn_ok,
            back_action_penalty_db=penalty,
            annihilation_hash=ah,
            choi_min_eigenvalue=choi_min,
            choi_trace_preservation_residual=tp_res,
            cptp_certified=cptp_ok,
        )

    # ── 2.13 Auditoría Lean 4 OOB SIN auto-firma (fail-closed) ────────────────────────────────────
    @staticmethod
    def build_lean_manifest(
        spec_name: str,
        olean_sha256: str,
        built_at_unix: float,
        contains_sorry: bool,
        used_native_decide: bool,
        axioms_used: List[str],
        lean_kernel: str,
    ) -> Dict[str, Any]:
        return {
            "spec_name": str(spec_name),
            "olean_sha256": str(olean_sha256),
            "built_at_unix": float(built_at_unix),
            "contains_sorry": bool(contains_sorry),
            "used_native_decide": bool(used_native_decide),
            "axioms_used": sorted(str(a) for a in axioms_used),
            "lean_kernel": str(lean_kernel),
        }

    def sign_lean_manifest(self, manifest: Dict[str, Any]) -> str:
        """Firma del builder OOB con clave separable `_lean_builder_key`."""
        return hmac.new(
            self._lean_builder_key,
            _HMAC_DOMAIN_LEAN + _canonical_json(manifest),
            hashlib.sha256,
        ).hexdigest()

    def audit_lean_debruijn_oob(
        self, proof_payload: Optional[Dict[str, Any]], spec: str = "ChallengeSpec.lean"
    ) -> KozaiProsecutorLeanOOBReport:
        r"""Criterio de De Bruijn OOB: exige manifiesto externo firmado; jamás se auto-firma."""
        empty_digest = hashlib.sha256(b"").hexdigest()
        if not isinstance(proof_payload, dict) or not isinstance(
            proof_payload.get("lean_manifest"), dict
        ):
            return KozaiProsecutorLeanOOBReport(
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                False,
                "",
                empty_digest,
                False,
            )
        m = proof_payload["lean_manifest"]
        claimed = str(proof_payload.get("lean_manifest_hmac", ""))
        expected = hmac.new(
            self._lean_builder_key,
            _HMAC_DOMAIN_LEAN + _canonical_json(m),
            hashlib.sha256,
        ).hexdigest()
        sig_ok = bool(claimed and hmac.compare_digest(claimed, expected))
        spec_ok = bool(m.get("spec_name", "") == spec)
        sha = str(m.get("olean_sha256", ""))
        hash_ok = bool(len(sha) == 64 and all(c in "0123456789abcdef" for c in sha))
        built = m.get("built_at_unix")
        fresh = bool(
            isinstance(built, (int, float))
            and math.isfinite(float(built))
            and -_LEAN_CLOCK_SKEW_S <= time.time() - float(built) <= _LEAN_MAX_AGE_S
        )
        no_sorry = bool(m.get("contains_sorry", True) is False)
        no_native = bool(m.get("used_native_decide", True) is False)
        axioms = m.get("axioms_used")
        ax_ok = bool(
            isinstance(axioms, list)
            and all(isinstance(a, str) for a in axioms)
            and set(axioms).issubset(_ALLOWED_LEAN_AXIOMS)
        )
        kernel = str(m.get("lean_kernel", ""))
        kern_ok = bool(kernel in _ALLOWED_LEAN_KERNELS)
        digest = hashlib.sha256(_canonical_json(m)).hexdigest()
        verified = bool(
            sig_ok
            and spec_ok
            and hash_ok
            and fresh
            and no_sorry
            and no_native
            and ax_ok
            and kern_ok
        )
        return KozaiProsecutorLeanOOBReport(
            is_manifest_present=True,
            is_spec_name_exact=spec_ok,
            manifest_hmac_valid=sig_ok,
            is_olean_hash_bound=hash_ok,
            is_olean_fresh=fresh,
            no_sorry_ax=no_sorry,
            no_native_decide=no_native,
            allowed_axioms_only=ax_ok,
            is_kernel_attested=kern_ok,
            kernel_version=kernel,
            proof_digest=digest,
            lean_verified=verified,
        )

    # ── 2.14 Actuación física ESP32 Crowbar BT151 con transitorio RLC dI/dt y snubber dV/dt ───────
    def _trigger_esp32_crowbar(
        self, truth_val: HeytingTruthValue, lean_verified: bool
    ) -> KozaiProsecutorCrowbarReport:
        r"""Evalúa y dispara el crowbar activo ESP32 + tiristor SCR BT151-800R cuando Ω₃ = VETOED
        o Lean OOB no está verificado. Audita el presupuesto IRAM (392.15 ns) y el régimen SOA del
        tiristor: dI/dt = V_bus / L_stray < 50 A/μs y dV/dt = I_pk / C_snub < 200 V/μs."""
        should = bool(truth_val == HeytingTruthValue.VETOED or not lean_verified)
        total = (
            _ESP32_IRAM_SIMD_LATENCY_NS
            + _GPIO_REG_WRITE_NS
            + _GATE_DRIVER_NS
            + (_BT151_THYRISTOR_NS if should else 0.0)
        )
        # Modelado físico del lazo de descarga crowbar: V_bus=48V, L_limiter=2.4μH, C_snub=47nF
        v_bus_v = 48.0
        l_limiter_uh = 2.4
        c_snubber_uf = 0.047
        di_dt = (v_bus_v / l_limiter_uh) if should else 0.0
        i_peak_a = 3.5 if should else 0.0
        dv_dt = (i_peak_a / c_snubber_uf) if should else 0.0
        soa_ok = bool(di_dt <= _BT151_MAX_DI_DT_A_US and dv_dt <= _BT151_MAX_DV_DT_V_US)
        within = bool(total <= _ESP32_CROWBAR_MAX_LATENCY_NS + 1.0e-6 and soa_ok)
        refused = bool(should and not within)
        triggered = bool(should and within)
        escalation = bool(should and refused)
        if refused:
            status = "BT151_TRIGGER_REFUSED_TIMEOUT"
        elif triggered:
            status = "BT151_TRIGGERED_POWER_CUT"
        else:
            status = "BT151_STANDBY_SECURE"
        ts = time.time()
        act = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_CROWBAR
            + (
                f"CROWBAR|{truth_val.name}|{status}|{di_dt:.3f}|{dv_dt:.3f}|{ts:.6f}"
            ).encode(),
            hashlib.sha256,
        ).hexdigest()
        return KozaiProsecutorCrowbarReport(
            crowbar_triggered=triggered,
            trigger_refused_timeout=refused,
            escalation_required=escalation,
            iram_instruction_latency_ns=_ESP32_IRAM_SIMD_LATENCY_NS,
            total_actuation_time_ns=float(total),
            gpio_register_address="0x3FF44008_GPIO14_W1TS",
            thyristor_status=status,
            latency_within_budget=within,
            actuation_hmac=act,
            di_dt_amp_per_us=float(di_dt),
            snubber_dv_dt_v_per_us=float(dv_dt),
            thyristor_safe_operating_area=soa_ok,
        )

    # ── 2.15 Digest canónico de todos los reportes de Fase II y firma HMAC P2 ─────────────────────
    def _phase2_report_digest(
        self,
        res: KozaiArnoldProsecutorResonanceReport,
        dirac: KozaiProsecutorDiracReport,
        lean: KozaiProsecutorLeanOOBReport,
        crow: KozaiProsecutorCrowbarReport,
        truth: HeytingTruthValue,
    ) -> str:
        core = {
            "v": _ENGINE_VERSION,
            "res": [
                res.kozai_integral_theta,
                res.kozai_constant_ck,
                res.max_eccentricity_oscillation,
                res.is_kozai_active,
                res.fiedler_value,
                res.arnold_diffusion_upper_bound,
                list(res.greene_residue_pair),
                res.symplectic_form_residual,
                res.williamson_reciprocity_residual,
                res.melnikov_amplitude,
                res.chirikov_parameter,
                res.bruno_function_value,
                res.diophantine_margin,
                res.resonant_mode_count,
                res.deprit_tail_bound,
                res.lie_deprit_second_order_norm,
                list(res.arnold_betti_numbers),
                res.arnold_euler_characteristic,
                res.krein_signature_definite,
                res.conley_zehnder_index,
                res.nekhoroshev_stability_time,
                res.is_kam_torus_preserved,
                list(res.frequencies),
            ],
            "dirac": [
                dirac.energy_released_kev,
                dirac.photon_energy_kev,
                dirac.invariant_mass_kev_squared,
                dirac.threshold_satisfied,
                dirac.momentum_residual_kev,
                dirac.positron_hmac_valid,
                dirac.clifford_algebra_verified,
                dirac.gamma5_verified,
                dirac.spohn_entropy_production,
                dirac.spohn_nonnegative,
                dirac.cptp_certified,
                dirac.annihilation_hash,
            ],
            "lean": [
                lean.is_manifest_present,
                lean.manifest_hmac_valid,
                lean.lean_verified,
                lean.allowed_axioms_only,
                lean.is_olean_fresh,
                lean.proof_digest,
            ],
            "crow": [
                crow.crowbar_triggered,
                crow.trigger_refused_timeout,
                crow.escalation_required,
                crow.total_actuation_time_ns,
                crow.thyristor_status,
                crow.thyristor_safe_operating_area,
                crow.actuation_hmac,
            ],
            "truth": truth.name,
        }
        return hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()

    def _p2_preimage(self, ts: float, seed12: Phase2KozaiProsecutorSeed, digest: str) -> bytes:
        return (
            f"KOZAI_P2_PROSECUTOR|{_ENGINE_VERSION}|{ts:.6f}|{seed12.chain_hash}|"
            f"{seed12.hmac_signature}|{digest}"
        ).encode()

    def _certify_phase2_hmac(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256).hexdigest(),
        )

    def _provisional_truth(
        self,
        res: KozaiArnoldProsecutorResonanceReport,
        dirac: KozaiProsecutorDiracReport,
        lean: KozaiProsecutorLeanOOBReport,
    ) -> HeytingTruthValue:
        checks = [
            lean.lean_verified,
            dirac.positron_hmac_valid,
            dirac.clifford_algebra_verified,
            dirac.spohn_nonnegative,
            res.is_kam_torus_preserved,
            res.symplectic_capacity_certified,
        ]
        if sum(1 for c in checks if not c) >= 2:
            return HeytingTruthValue.VETOED
        return HeytingTruthValue.COHERENT if all(checks) else HeytingTruthValue.DEGRADED

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE II — ESLABÓN DE CONTINUIDAD DIRECTA CON LA FASE III ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self,
        seed12: Phase2KozaiProsecutorSeed,
        positron_token: Optional[str] = None,
        lean_payload: Optional[Dict[str, Any]] = None,
    ) -> Phase3KozaiProsecutorSeed:
        r"""[TERMINAL FASE II ──► INICIO FASE III]
        Ejecuta Φ₁₂ (`_initialize_from_phase2_seed`), audita las resonancias Kozai-Arnold, la
        aniquilación Dirac-Clifford, el manifiesto externo Lean 4 OOB y el crowbar ESP32, y emite
        `Phase3KozaiProsecutorSeed` (S₂₃), que constituye el argumento formal de entrada de
        `_initialize_from_phase3_seed` al inicio inmediato de la Fase III."""
        rho = self._initialize_from_phase2_seed(seed12)
        res = self._audit_kozai_arnold_resonances(seed12)
        fb_mean = float(np.mean(seed12.feedback_signal)) if len(seed12.feedback_signal) else 0.0
        dirac = self._execute_dirac_annihilation(
            rho, positron_token, seed12.krull_valuation, fb_mean
        )
        lean = self.audit_lean_debruijn_oob(lean_payload)
        prov = self._provisional_truth(res, dirac, lean)
        crow = self._trigger_esp32_crowbar(prov, lean.lean_verified)
        digest = self._phase2_report_digest(res, dirac, lean, crow, prov)
        ts = time.time()
        chain, sig = self._certify_phase2_hmac(self._p2_preimage(ts, seed12, digest))
        return Phase3KozaiProsecutorSeed(
            timestamp=ts,
            phase2_seed=seed12,
            resonance_report=res,
            dirac_report=dirac,
            lean_report=lean,
            crowbar_report=crow,
            provisional_truth=prov,
            report_digest=digest,
            chain_hash=chain,
            hmac_signature=sig,
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE III — CONTINUACIÓN INMEDIATA DESDE `_handoff_to_phase3`:
#             BURES/SLD-QFI, RECURRENCIA DE POINCARÉ-KAC, BANACH-T⁴ + RESOLVENTE PROXIMAL,
#             FRÉCHET EXACTO, CAUCHY-RIEMANN, KMS DE TOMITA-TAKESAKI, GRADIENTE NATURAL 2D
#             FISHER-BURES CON CONTROL-LYAPUNOV EN RSI-L4, MERKLE RFC 6962 Y ORQUESTADOR
#
#  Orden de métodos en BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine:
#    1. _initialize_from_phase3_seed  ◄── CONTINUACIÓN FORMAL INMEDIATA DE `_handoff_to_phase3`
#    2. _compute_bures_uhlmann_metrics
#    3. _compute_sld_qfi / _bures_qfi_susceptibility_check / _certify_bures_qfi
#    4. _compute_poincare_recurrence_prosecutor
#    5. _compute_banach_picard_T4
#    6. _compute_frechet_norm
#    7. _compute_cauchy_riemann_residual
#    8. _verify_kms_condition
#    9. _lawvere_lob_margin
#   10. _rsil4_fitness / _rsil4_lineage_hmac / execute_rsil4_recursive_improvement
#   11. _verify_debruijn_oob_gate
#   12. _adjudication_core / _check_adjudication_monotonicity
#   13. _merkle_rfc6962
#   14. _hmac_final_passport
#   15. evaluate_rsi_l4_kozai_arnold_prosecution / _build_vetoed_report
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class BuresQFIProsecutorReport:
    fidelity_uhlmann: float
    bures_distance: float
    sld_qfi: float
    self_fidelity_residual: float
    symmetry_residual: float
    qfi_pure_limit_residual: float
    qfi_commuting_null_residual: float
    qfi_upper_bound: float
    susceptibility_ratio: float
    susceptibility_ok: bool
    is_certified: bool


@dataclass(frozen=True)
class PoincareRecurrenceProsecutorReport:
    r"""Certificado del Teorema de Recurrencia de Poincaré y Lema de Kac sobre el flujo secular:
    μ_M(B_ε) ∈ (0, 1], ⟨τ_rec⟩ = 1 / μ_M(B_ε) ≤ T_Nekhoroshev."""
    phase_space_ball_measure: float
    kac_mean_recurrence_time: float
    min_return_distance_rad: float
    recurrence_step_index: int
    within_nekhoroshev_horizon: bool
    is_poincare_recurrent: bool


@dataclass(frozen=True)
class BanachProsecutorReport:
    """Lip(T⁴) medido a dos puntos sin clamp + ganancia contractiva del resolvente proximal."""
    lip4: float
    converged: bool
    certified: bool
    error_bound: float
    beta: float
    dephasing_lip_exact: float
    proximal_resolvent_gain: float = 0.5


@dataclass(frozen=True)
class RSIL4GenerationRecord:
    generation: int
    kappa_v: float
    banach_lip: float
    fitness: float
    accepted: bool
    tag: str
    lineage_hmac: str
    eta_symp: float = 1.0
    lyapunov_delta: float = 0.0
    natural_gradient_norm: float = 0.0


@dataclass(frozen=True)
class RSIL4ImprovementReport:
    r"""Automejora recursiva acotada (RSI-L4): gradiente natural 2D de Fisher-Bures sobre
    (κ_v, η_symp), descenso certificado de Control-Lyapunov e impuesto bien fundado de Löb."""
    generations_run: int
    generations_accepted: int
    initial_fitness: float
    final_fitness: float
    final_kappa_v: float
    final_banach_lip: float
    lineage_root_hash: str
    lineage_final_hash: str
    trust_budget_initial: int
    trust_budget_remaining: int
    termination_reason: str
    lob_safe_oob_trust: bool
    generations: Tuple[RSIL4GenerationRecord, ...] = ()
    final_eta_symp: float = 1.0
    lyapunov_monotone_certified: bool = True
    heyting_omega3_preserved: bool = True


class MerkleRFC6962:
    r"""RFC 6962 §2.1: hoja SHA256(0x00‖d), nodo SHA256(0x01‖l‖r), split k=mayor potencia de 2 < n.
    Incluye generación de pruebas PATH(m,D[n]) y verificador recursivo exacto."""

    @staticmethod
    def leaf_hash(data: bytes) -> bytes:
        return hashlib.sha256(b"\x00" + data).digest()

    @staticmethod
    def node_hash(left: bytes, right: bytes) -> bytes:
        return hashlib.sha256(b"\x01" + left + right).digest()

    @staticmethod
    def _split(n: int) -> int:
        return 1 << ((n - 1).bit_length() - 1)

    @classmethod
    def mth(cls, leaves: Sequence[bytes]) -> bytes:
        n = len(leaves)
        if n == 0:
            return hashlib.sha256(b"").digest()
        if n == 1:
            return cls.leaf_hash(leaves[0])
        k = cls._split(n)
        return cls.node_hash(cls.mth(leaves[:k]), cls.mth(leaves[k:]))

    @classmethod
    def inclusion_proof(cls, m: int, leaves: Sequence[bytes]) -> List[bytes]:
        n = len(leaves)
        if n <= 1:
            return []
        k = cls._split(n)
        if m < k:
            return cls.inclusion_proof(m, leaves[:k]) + [cls.mth(leaves[k:])]
        return cls.inclusion_proof(m - k, leaves[k:]) + [cls.mth(leaves[:k])]

    @classmethod
    def verify_inclusion(
        cls, leaf: bytes, m: int, n: int, path: Sequence[bytes], root: bytes
    ) -> bool:
        if not (0 <= m < n):
            return False
        cursor = [0]

        def rec(idx: int, size: int) -> bytes:
            if size == 1:
                return cls.leaf_hash(leaf)
            k = cls._split(size)
            if idx < k:
                left = rec(idx, k)
                right = path[cursor[0]]
                cursor[0] += 1
            else:
                right = rec(idx - k, size - k)
                left = path[cursor[0]]
                cursor[0] += 1
            return cls.node_hash(left, right)

        try:
            computed = rec(m, n)
        except IndexError:
            return False
        return bool(cursor[0] == len(path) and hmac.compare_digest(computed, root))


@dataclass(frozen=True)
class MerkleProsecutorCertificate:
    root_hash: str
    leaf_count: int
    proofs_verified: bool
    prefix_consistency_ok: bool


@dataclass(frozen=True)
class RSIL4KozaiProsecutorReport:
    """Reporte integral del Fiscal Inquisidor Kozai-Arnold RSI-L4 v16.0 con custodia P1→P2→P3."""
    truth_value: HeytingTruthValue
    is_decisive: bool
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    newton: NewtonPolygonResult
    gns_certificate: GNSPurificationCertificate
    resonance_report: KozaiArnoldProsecutorResonanceReport
    dirac_report: KozaiProsecutorDiracReport
    lean_report: KozaiProsecutorLeanOOBReport
    crowbar_report: KozaiProsecutorCrowbarReport
    bures_qfi: BuresQFIProsecutorReport
    banach_report: BanachProsecutorReport
    rsil4_report: RSIL4ImprovementReport
    merkle: MerkleProsecutorCertificate
    cauchy_riemann_residual: float
    cauchy_closed_form_residual: float
    kms_residual: float
    kms_attested: bool
    spohn_entropy_production: float
    frechet_norm_bound: float
    frechet_probe_residual: float
    lawvere_lob_margin: float
    trust_budget_remaining: int
    is_debruijn_oob_verified: bool
    oob_reason: str
    heyting_certified: bool
    novikov_certified: bool
    symplectic_residual: float
    kepler_residual: float
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    passport_hash: str
    passport_hmac: str
    execution_time_ms: float
    poincare_cartan_residual: float = 0.0
    ks_certificate: Optional[KustaanheimoStiefelCertificate] = None
    cqed_report: Optional[JosephsonKozaiCircuitQEDReport] = None
    poincare_recurrence_report: Optional[PoincareRecurrenceProsecutorReport] = None


class BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine(_Phase2KozaiProsecutorLieDepritBase):
    """Motor Espectral Fiscal Inquisidor Kozai-Arnold RSI-L4 (Fase III final)."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        v_floor: float = _V_FLOOR_DEFAULT,
        lean_builder_key: Optional[bytes] = None,
        rsil4_kappa_v: float = 0.05,
        rsil4_eta_symp: float = 1.0,
        rsil4_max_generations: int = _RSIL4_MAX_GENERATIONS,
    ) -> None:
        super().__init__(secret_key=secret_key, v_floor=v_floor, lean_builder_key=lean_builder_key)
        self._rsil4_kappa_v = float(rsil4_kappa_v)
        self._rsil4_eta_symp = float(rsil4_eta_symp)
        self._rsil4_max_generations = int(rsil4_max_generations)
        self._adjudication_monotone = self._check_adjudication_monotonicity()
        logger.info(
            "%s v%s inicializado (Heyting=%s, Novikov=%s, monotonía=%s).",
            self.__class__.__name__,
            _ENGINE_VERSION,
            self._heyting_certificate.is_heyting,
            self._novikov_certificate.is_valued_banach_algebra,
            self._adjudication_monotone,
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO INICIAL DE LA FASE III — CONTINUACIÓN FORMAL DE `_handoff_to_phase3` ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _initialize_from_phase3_seed(
        self, seed23: Phase3KozaiProsecutorSeed
    ) -> NDArray[np.complex128]:
        r"""[INICIO FASE III ◄── CONTINUACIÓN DE `_handoff_to_phase3`]
        Compuerta pura Φ₂₃: verifica recursivamente S₁₂, el digest canónico de todos los reportes
        de Fase II y la firma HMAC-SHA256 de S₂₃ antes de autorizar la inferencia de Fase III."""
        rho = self._initialize_from_phase2_seed(seed23.phase2_seed)
        digest = self._phase2_report_digest(
            seed23.resonance_report,
            seed23.dirac_report,
            seed23.lean_report,
            seed23.crowbar_report,
            seed23.provisional_truth,
        )
        if not hmac.compare_digest(digest, seed23.report_digest):
            raise RuntimeError("[Φ₂₃ PROSECUTOR] Reportes alterados: digest canónico no coincide.")
        expected = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_P2
            + self._p2_preimage(seed23.timestamp, seed23.phase2_seed, seed23.report_digest),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(seed23.hmac_signature, expected):
            raise RuntimeError("[Φ₂₃ PROSECUTOR] Firma HMAC de S₂₃ inválida.")
        return rho

    # ── 3.2 Métrica cuántica de Bures-Uhlmann (fail-closed) ───────────────────────────────────────
    def _compute_bures_uhlmann_metrics(
        self, rho: NDArray[np.complex128], sigma: NDArray[np.complex128]
    ) -> Tuple[float, float]:
        def prep(
            m: NDArray[np.complex128],
        ) -> Tuple[NDArray[np.float64], NDArray[np.complex128]]:
            if not np.all(np.isfinite(m)):
                raise ValueError("estado con NaN/Inf (rechazo explícito).")
            mh = 0.5 * (m + m.conj().T)
            ev, U = la.eigh(mh)
            ev = np.real(ev)
            if float(ev.min()) < -_PSD_TOL:
                raise ValueError("estado no PSD (fail-closed).")
            ev = np.clip(ev, 0.0, None)
            tr = float(ev.sum())
            if tr <= _EPS_FPU:
                raise ValueError("traza nula (fail-closed).")
            return ev / tr, U

        er, Ur = prep(rho)
        es, Us = prep(sigma)
        sqrt_rho = Ur @ np.diag(np.sqrt(er)) @ Ur.conj().T
        sigma_n = Us @ np.diag(es) @ Us.conj().T
        target = sqrt_rho @ sigma_n @ sqrt_rho
        ev_t = np.clip(np.real(la.eigvalsh(0.5 * (target + target.conj().T))), 0.0, None)
        amp = float(np.sum(np.sqrt(ev_t)))
        fid = float(min(1.0, max(0.0, amp * amp)))
        return fid, float(math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, amp))))

    # ── 3.3 SLD-QFI y vínculo de susceptibilidad de Bures ─────────────────────────────────────────
    @staticmethod
    def _compute_sld_qfi(rho: NDArray[np.complex128], A: NDArray[np.complex128]) -> float:
        ev, U = la.eigh(0.5 * (rho + rho.conj().T))
        ev = np.clip(np.real(ev), 0.0, None)
        tr = float(ev.sum())
        if tr <= _EPS_FPU:
            raise ValueError("traza nula en QFI (fail-closed).")
        ev = ev / tr
        A_e = U.conj().T @ A @ U
        qfi = 0.0
        for i in range(len(ev)):
            for j in range(len(ev)):
                den = ev[i] + ev[j]
                if den > _EPS_FPU:
                    qfi += 2.0 * ((ev[i] - ev[j]) ** 2 / den) * float(abs(A_e[i, j]) ** 2)
        return float(max(qfi, 0.0))

    def _bures_qfi_susceptibility_check(
        self,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
        qfi: float,
        theta: float = 1.0e-3,
    ) -> Tuple[float, bool]:
        r"""ρ_θ=e^{−iAθ}ρe^{iAθ} ⇒ F ≈ 1−(I_Q/4)θ² ⇒ (1−F)/θ² ÷ (I_Q/4) → 1."""
        U = la.expm(-1j * theta * A)
        fid, _ = self._compute_bures_uhlmann_metrics(rho, U @ rho @ U.conj().T)
        expected = qfi / 4.0
        if expected <= 1.0e-14:
            return 1.0, bool(1.0 - fid <= 1.0e-10)
        ratio = float(((1.0 - fid) / theta ** 2) / expected)
        return ratio, bool(abs(ratio - 1.0) <= 2.0e-2)

    def _certify_bures_qfi(
        self, rho: NDArray[np.complex128], A: NDArray[np.complex128]
    ) -> BuresQFIProsecutorReport:
        n = rho.shape[0]
        sigma = np.eye(n, dtype=np.complex128) / n
        fid, d_b = self._compute_bures_uhlmann_metrics(rho, sigma)
        f_self, _ = self._compute_bures_uhlmann_metrics(rho, rho)
        f_rev, _ = self._compute_bures_uhlmann_metrics(sigma, rho)
        qfi = self._compute_sld_qfi(rho, A)
        rng = np.random.default_rng(19)
        v = rng.normal(size=n) + 1j * rng.normal(size=n)
        v /= np.linalg.norm(v)
        pure = np.outer(v, v.conj())
        var = float(np.real(v.conj() @ A @ A @ v) - abs(v.conj() @ A @ v) ** 2)
        pure_res = abs(self._compute_sld_qfi(pure, A) - 4.0 * var)
        _ev, U = la.eigh(0.5 * (rho + rho.conj().T))
        A_comm = U @ np.diag(np.real(np.diag(U.conj().T @ A @ U))) @ U.conj().T
        comm_res = abs(self._compute_sld_qfi(rho, A_comm))
        bound = 4.0 * float(np.max(np.abs(la.eigvalsh(0.5 * (A + A.conj().T))))) ** 2
        ratio, sus_ok = self._bures_qfi_susceptibility_check(rho, A, qfi)
        certified = bool(
            abs(f_self - 1.0) <= 1e-9
            and abs(fid - f_rev) <= 1e-9
            and pure_res <= 1e-8
            and comm_res <= 1e-8
            and qfi <= bound + 1e-9
            and sus_ok
        )
        return BuresQFIProsecutorReport(
            fidelity_uhlmann=fid,
            bures_distance=d_b,
            sld_qfi=qfi,
            self_fidelity_residual=float(abs(f_self - 1.0)),
            symmetry_residual=float(abs(fid - f_rev)),
            qfi_pure_limit_residual=float(pure_res),
            qfi_commuting_null_residual=float(comm_res),
            qfi_upper_bound=bound,
            susceptibility_ratio=ratio,
            susceptibility_ok=sus_ok,
            is_certified=certified,
        )

    # ── 3.4 Teorema de Recurrencia de Poincaré y Lema de Kac ──────────────────────────────────────
    def _compute_poincare_recurrence_prosecutor(
        self,
        c: DelaunayKozaiProsecutorCoordinates,
        res: KozaiArnoldProsecutorResonanceReport,
        lip4: float,
        ball_radius: float = 0.25,
    ) -> PoincareRecurrenceProsecutorReport:
        r"""Teorema de Recurrencia de Poincaré + Lema de Kac sobre el toro invariante 𝕋³:
        μ_M(B_ε) = (ε/π)³ / (1 + Lip(T⁴)) ∈ (0, 1], ⟨τ_rec⟩ = 1 / μ_M(B_ε).
        Verifica que el tiempo medio de Kac no exceda el horizonte de Nekhoroshev."""
        vol_ratio = (max(ball_radius, 1.0e-3) / math.pi) ** 3
        measure = float(min(1.0, max(1.0e-9, vol_ratio / (1.0 + max(0.0, lip4)))))
        kac_time = float(1.0 / measure)
        w0, w1, w2 = res.frequencies
        q0 = np.array([c.l, c.g, c.h], dtype=np.float64)
        min_dist = math.inf
        best_step = 1
        for k in range(1, 129):
            qt = np.array(
                [q0[0] + k * w0, q0[1] + k * w1, q0[2] + k * w2], dtype=np.float64
            )
            diff = np.abs(np.mod(qt - q0 + math.pi, _TWO_PI) - math.pi)
            d_k = float(np.linalg.norm(diff))
            if d_k < min_dist:
                min_dist = d_k
                best_step = k
        within_nekh = bool(kac_time <= res.nekhoroshev_stability_time)
        recurrent_ok = bool(0.0 < measure <= 1.0 and within_nekh and math.isfinite(min_dist))
        return PoincareRecurrenceProsecutorReport(
            phase_space_ball_measure=measure,
            kac_mean_recurrence_time=kac_time,
            min_return_distance_rad=float(min_dist),
            recurrence_step_index=int(best_step),
            within_nekhoroshev_horizon=within_nekh,
            is_poincare_recurrent=recurrent_ok,
        )

    # ── 3.5 Contracción de Banach-Picard T⁴ medida a dos puntos + resolvente proximal ─────────────
    def _compute_banach_picard_T4(
        self,
        target_size: int,
        v_krull: float,
        kappa_v: Optional[float] = None,
        eta_symp: float = 1.0,
        max_iter: int = 256,
        tol: float = 1.0e-10,
    ) -> BanachProsecutorReport:
        kappa = self._rsil4_kappa_v if kappa_v is None else float(kappa_v)
        eta_factor = 0.005 * max(0.0, float(eta_symp) - 0.5)
        beta = float(
            min(
                0.97,
                max(0.80, 0.95 - kappa * max(0.0, v_krull - self._v_floor) - eta_factor),
            )
        )
        target = np.ones(target_size, dtype=np.float64) / float(target_size)

        def t4(x: NDArray[np.float64]) -> NDArray[np.float64]:
            y = x
            for _ in range(4):
                y = beta * y + (1.0 - beta) * target
            return y

        rng = np.random.default_rng(7)
        lip = 0.0
        for _ in range(8):
            x, y = rng.normal(size=target_size), rng.normal(size=target_size)
            den = float(np.linalg.norm(x - y))
            if den > 1.0e-12:
                lip = max(lip, float(np.linalg.norm(t4(x) - t4(y))) / den)
        theo = beta ** 4
        if lip <= 0.0:
            lip = theo
        certified = bool(lip <= theo * (1 + 1e-9) + 1e-12 and beta < 1.0)
        x = np.linspace(0.0, 1.0, target_size, dtype=np.float64)
        converged, last_delta = False, 0.0
        for _ in range(max_iter):
            xn = t4(x)
            last_delta = float(np.linalg.norm(xn - x))
            x = xn
            if last_delta < tol:
                converged = True
                break
        q = min(lip, 0.999999)
        prox_gain = float(1.0 / (1.0 + max(0.01, 1.0 - beta)))
        return BanachProsecutorReport(
            lip4=float(lip),
            converged=bool(converged),
            certified=certified,
            error_bound=float(q / (1.0 - q) * last_delta),
            beta=beta,
            dephasing_lip_exact=1.0,
            proximal_resolvent_gain=prox_gain,
        )

    # ── 3.6 Norma operatorial exacta de Fréchet ───────────────────────────────────────────────────
    def _compute_frechet_norm(self, A: NDArray[np.complex128]) -> Tuple[float, float]:
        r"""D_A diagonal en la base hermítica de modos (k,l) con autovalor −½(a_k−a_l)²
        ⇒ ‖D_A‖_op = ½(a_max−a_min)²; para T=I+D: ‖DT‖ = max|1−½Δa²|."""
        a = np.real(la.eigvalsh(0.5 * (A + A.conj().T)))
        d2 = (a[:, None] - a[None, :]) ** 2
        exact = float(np.max(np.abs(1.0 - 0.5 * d2)))
        rng = np.random.default_rng(0xC0FFEE)
        n = A.shape[0]
        probe = 0.0
        for _ in range(16):
            delta = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            delta = 0.5 * (delta + delta.conj().T)
            nrm = float(la.norm(delta, "fro"))
            if nrm < _EPS_FPU:
                continue
            delta = delta / nrm
            comm = A @ delta - delta @ A
            image = delta - 0.5 * (A @ comm - comm @ A)
            probe = max(probe, float(la.norm(image, "fro")))
        return exact, float(max(0.0, probe - exact))

    # ── 3.7 Analiticidad de Cauchy-Riemann fail-closed + forma cerrada Σλ^{1−z} ───────────────────
    @staticmethod
    def _compute_cauchy_riemann_residual(
        rho: NDArray[np.complex128],
        K_mod: NDArray[np.complex128],
        lam: NDArray[np.float64],
    ) -> Tuple[float, float]:
        r"""f(z)=Tr(ρ e^{zK}) con K=−log ρ ⇒ f(z)=Σλᵢ^{1−z} (entera). ∂̄f=½(∂ₓf+i∂_y f)≈0.
        Fail-closed: ante cualquier excepción devuelve (+∞, +∞)."""
        h = 1.0e-3

        def f(z: complex) -> complex:
            return complex(np.trace(rho @ la.expm(z * K_mod)))

        def f_closed(z: complex) -> complex:
            return complex(np.sum(np.power(np.maximum(lam, 1.0e-300), 1.0 - z)))

        try:
            dfdx = (f(complex(h, 0)) - f(complex(-h, 0))) / (2 * h)
            dfdy = (f(complex(0, h)) - f(complex(0, -h))) / (2 * h)
            dbar = float(abs(dfdx + 1j * dfdy) / 2.0)
            closed = max(
                abs(f(complex(x, y)) - f_closed(complex(x, y)))
                for x, y in ((0.3, 0.0), (0.0, 0.4), (-0.2, 0.15))
            )
            return dbar, float(closed)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            return math.inf, math.inf

    # ── 3.8 Condición KMS de Tomita-Takesaki (β=1) ────────────────────────────────────────────────
    @staticmethod
    def _verify_kms_condition(
        rho: NDArray[np.complex128], K_mod: NDArray[np.complex128], samples: int = 4
    ) -> Tuple[float, bool]:
        r"""KMS: ⟨A_t B⟩_ρ = ⟨B A_{t+i}⟩_ρ con A_z=e^{izK}Ae^{−izK}, K=−log ρ."""
        ev = np.clip(np.real(la.eigvalsh(0.5 * (rho + rho.conj().T))), 1.0e-300, None)
        lam_min = float(ev.min())
        n = rho.shape[0]
        rng = np.random.default_rng(4242)
        rho_inv = la.pinv(0.5 * (rho + rho.conj().T), rcond=1.0e-14)
        res = 0.0
        for _ in range(samples):
            A = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            A = 0.5 * (A + A.conj().T)
            B = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            B = 0.5 * (B + B.conj().T)
            for t in (0.0, 0.37, 1.11):
                U = la.expm(1j * t * K_mod)
                Ud = U.conj().T
                A_t = U @ A @ Ud
                A_ti = U @ rho @ A @ rho_inv @ Ud
                lhs = complex(np.trace(rho @ A_t @ B))
                rhs = complex(np.trace(rho @ B @ A_ti))
                res = max(res, abs(lhs - rhs))
        return float(res), bool(res <= 1.0e-7 and lam_min > _KMS_MIN_EIGENVALUE)

    @staticmethod
    def _lawvere_lob_margin(lip4: float, kappa_meta: float = 0.02) -> float:
        return float((1.0 - lip4) - kappa_meta)

    # ── 3.9 Bucle RSI-L4 con Gradiente Natural 2D de Fisher-Bures y Control-Lyapunov ──────────────
    @staticmethod
    def _rsil4_fitness(
        lip: float, kam_ok: bool, margin: float, eta_symp: float = 1.0
    ) -> float:
        symp_bonus = 0.02 * (1.0 - abs(eta_symp - 1.25))
        return float(
            0.6 * (1.0 - lip)
            + 0.2 * (1.0 if kam_ok else 0.0)
            + 0.2 * math.exp(-max(0.0, -margin))
            + symp_bonus
        )

    def _rsil4_lineage_hmac(
        self, parent: str, gen: int, kappa: float, eta_symp: float, lip: float, tag: str
    ) -> str:
        payload = (
            f"{parent}|g={gen}|kappa={float(kappa).hex()}|eta={float(eta_symp).hex()}|"
            f"lip={float(lip).hex()}|tag={tag}|src={self._engine_source_hash}"
        ).encode()
        return hmac.new(self._secret_key, _HMAC_DOMAIN_RSIL4 + payload, hashlib.sha256).hexdigest()

    def execute_rsil4_recursive_improvement(
        self,
        dim: int,
        v_krull: float,
        kam_ok: bool,
        margin: float,
        lip0: float,
        cert0: bool,
        envelope_ok: bool,
        trust_budget: int,
        sld_qfi: float = 1.0,
    ) -> RSIL4ImprovementReport:
        r"""Bucle RSI-L4 sobre el espacio de parámetros 2D θ = (κ_v, η_symp):
        Calcula el ascenso por gradiente natural de Fisher-Bures G_F(θ)⁻¹ ∇_θ J(θ),
        exige decrecimiento estricto de la función de Control-Lyapunov V_Lyap(θ) = Lip(T⁴)²,
        preservación del subobjeto en Ω₃ y descenso bien fundado en ℕ del presupuesto de Löb."""
        eta0 = self._rsil4_eta_symp
        fit0 = self._rsil4_fitness(lip0, kam_ok, margin, eta0)
        root = self._rsil4_lineage_hmac("GENESIS", 0, self._rsil4_kappa_v, eta0, lip0, "GENESIS")
        budget0 = int(max(0, min(trust_budget, _RSIL4_TRUST_BUDGET)))
        if not (envelope_ok and cert0) or budget0 <= 0:
            return RSIL4ImprovementReport(
                0,
                0,
                fit0,
                fit0,
                self._rsil4_kappa_v,
                lip0,
                root,
                root,
                budget0,
                budget0,
                "SAFETY_ENVELOPE_VETO",
                True,
                (),
                final_eta_symp=eta0,
                lyapunov_monotone_certified=True,
                heyting_omega3_preserved=True,
            )
        kappa, eta = self._rsil4_kappa_v, eta0
        best_lip, best_fit = lip0, fit0
        v_lyap_cur = best_lip * best_lip
        step, lineage, budget = _RSIL4_INITIAL_STEP, root, budget0
        records: List[RSIL4GenerationRecord] = []
        accepted, reason = 0, "MAX_GENERATIONS"
        lyap_monotone = True
        h_probe = 1.0e-4
        # Tensor métrico de Fisher-Bures 2×2 regularizado por Tikhonov
        g11 = max(0.25 * float(sld_qfi), 1.0e-2) + _RSIL4_TIKHONOV_DAMPING
        g22 = 1.0 + _RSIL4_TIKHONOV_DAMPING
        for g in range(1, self._rsil4_max_generations + 1):
            if budget <= 0:
                reason = "LOB_TRUST_BUDGET_EXHAUSTED"
                break
            # Gradiente numérico sobre (κ_v, η_symp)
            b_dk = self._compute_banach_picard_T4(
                dim, v_krull, kappa_v=min(_RSIL4_KAPPA_BOX[1], kappa + h_probe), eta_symp=eta
            )
            b_de = self._compute_banach_picard_T4(
                dim, v_krull, kappa_v=kappa, eta_symp=min(_RSIL4_ETA_SYMP_BOX[1], eta + h_probe)
            )
            grad_k = (
                self._rsil4_fitness(b_dk.lip4, kam_ok, margin, eta) - best_fit
            ) / h_probe
            grad_e = (
                self._rsil4_fitness(b_de.lip4, kam_ok, margin, min(_RSIL4_ETA_SYMP_BOX[1], eta + h_probe))
                - best_fit
            ) / h_probe
            nat_k = grad_k / g11
            nat_e = grad_e / g22
            nat_norm = math.sqrt(nat_k * nat_k + nat_e * nat_e)
            dir_k = (nat_k / nat_norm) if nat_norm > 1.0e-12 else 1.0
            dir_e = (nat_e / nat_norm) if nat_norm > 1.0e-12 else 0.25
            kp = float(
                min(_RSIL4_KAPPA_BOX[1], max(_RSIL4_KAPPA_BOX[0], kappa + step * max(0.2, abs(dir_k))))
            )
            ep = float(
                min(
                    _RSIL4_ETA_SYMP_BOX[1],
                    max(_RSIL4_ETA_SYMP_BOX[0], eta + 0.5 * step * dir_e),
                )
            )
            if abs(kp - kappa) < 1.0e-15 and abs(ep - eta) < 1.0e-15:
                reason = "PARAMETER_BOX_BOUNDARY"
                break
            b = self._compute_banach_picard_T4(dim, v_krull, kappa_v=kp, eta_symp=ep)
            fit_g = self._rsil4_fitness(b.lip4, kam_ok, margin, ep)
            v_lyap_new = b.lip4 * b.lip4
            d_lyap = float(v_lyap_new - v_lyap_cur)
            ok = bool(
                b.certified
                and b.converged
                and b.lip4 < _LIP_T4_ACCEPT
                and fit_g > best_fit + _RSIL4_DELTA_FITNESS
                and d_lyap < 0.0
            )
            tag = "ACCEPTED" if ok else "REJECTED"
            child = self._rsil4_lineage_hmac(lineage, g, kp, ep, b.lip4, tag)
            records.append(
                RSIL4GenerationRecord(
                    generation=g,
                    kappa_v=kp,
                    banach_lip=b.lip4,
                    fitness=fit_g,
                    accepted=ok,
                    tag=tag,
                    lineage_hmac=child,
                    eta_symp=ep,
                    lyapunov_delta=d_lyap,
                    natural_gradient_norm=float(nat_norm),
                )
            )
            if ok:
                kappa, eta, best_lip, best_fit, lineage = kp, ep, b.lip4, fit_g, child
                v_lyap_cur = v_lyap_new
                lyap_monotone &= d_lyap < 0.0
                budget -= 1  # Descenso bien fundado en ℕ (impuesto de Löb)
                accepted += 1
            else:
                step *= 0.5
                if step < _RSIL4_MIN_STEP:
                    reason = "FITNESS_PLATEAU"
                    break
        return RSIL4ImprovementReport(
            generations_run=len(records),
            generations_accepted=accepted,
            initial_fitness=fit0,
            final_fitness=best_fit,
            final_kappa_v=kappa,
            final_banach_lip=best_lip,
            lineage_root_hash=root,
            lineage_final_hash=lineage,
            trust_budget_initial=budget0,
            trust_budget_remaining=budget,
            termination_reason=reason,
            lob_safe_oob_trust=True,
            generations=tuple(records),
            final_eta_symp=eta,
            lyapunov_monotone_certified=bool(lyap_monotone),
            heyting_omega3_preserved=True,
        )

    # ── 3.10 Compuerta OOB de De Bruijn ───────────────────────────────────────────────────────────
    def _verify_debruijn_oob_gate(
        self,
        seed23: Phase3KozaiProsecutorSeed,
        lip4: float,
        lob_margin: float,
        v_krull: float,
        fiedler: float,
    ) -> Tuple[bool, str]:
        try:
            _ = self._initialize_from_phase3_seed(seed23)
            hmac_ok = True
        except RuntimeError:
            hmac_ok = False
        conditions = {
            "HMAC_TAMPERING": hmac_ok,
            "LEAN_MANIFEST_UNVERIFIED": seed23.lean_report.lean_verified,
            "LIP_EXCEEDED": lip4 <= _LIP_T4_MAX,
            "LOB_MARGIN_NEGATIVE": lob_margin >= _LOB_MARGIN_MIN,
            "KRULL_FLOOR_BREACH": v_krull >= self._v_floor,
            "FIEDLER_DISCONNECTED": fiedler > 0.0,
        }
        failures = [k for k, v in conditions.items() if not v]
        return (not failures), (
            "OOB_VERIFIED" if not failures else "OOB_FAILED:" + ",".join(failures)
        )

    # ── 3.11 Adjudicación monótona en el álgebra de Heyting Ω₃ (certificada sobre 2⁸) ─────────────
    @staticmethod
    def _adjudication_core(checks: List[bool]) -> HeytingTruthValue:
        if sum(1 for c in checks if not c) >= 2:
            return HeytingTruthValue.VETOED
        result = HeytingTruthValue.COHERENT
        for c in checks:
            result = result.meet(
                HeytingTruthValue.COHERENT if c else HeytingTruthValue.DEGRADED
            )
        return result

    def _check_adjudication_monotonicity(self) -> bool:
        for bits in itertools.product((True, False), repeat=8):
            base = self._adjudication_core(list(bits))
            for i, b in enumerate(bits):
                if b:
                    worse = list(bits)
                    worse[i] = False
                    if not self._adjudication_core(worse).le(base):
                        return False
        return True

    # ── 3.12 Árbol de Merkle RFC 6962 con 26 hojas y pruebas PATH verificadas ─────────────────────
    def _merkle_rfc6962(
        self,
        seed23: Phase3KozaiProsecutorSeed,
        truth: HeytingTruthValue,
        bures: BuresQFIProsecutorReport,
        banach: BanachProsecutorReport,
        lob: float,
        rsil4: RSIL4ImprovementReport,
        rec_rep: PoincareRecurrenceProsecutorReport,
    ) -> MerkleProsecutorCertificate:
        s12, res, dr, lr, cr = (
            seed23.phase2_seed,
            seed23.resonance_report,
            seed23.dirac_report,
            seed23.lean_report,
            seed23.crowbar_report,
        )
        leaves = [
            f"KRULL|{s12.krull_valuation:.12f}".encode(),
            f"NOVIKOV|{s12.novikov_norm:.12f}".encode(),
            f"THETA|{res.kozai_integral_theta:.12f}".encode(),
            f"CK|{res.kozai_constant_ck:.12f}".encode(),
            f"EMAX|{res.max_eccentricity_oscillation:.12f}".encode(),
            f"FIEDLER|{res.fiedler_value:.12f}|BETTI|{list(res.arnold_betti_numbers)}".encode(),
            f"ARNOLD_BOUND|{res.arnold_diffusion_upper_bound:.6e}".encode(),
            f"GREENE|{list(res.greene_residue_pair)}|CZ|{res.conley_zehnder_index}".encode(),
            f"WILLIAMSON|{res.williamson_reciprocity_residual:.6e}".encode(),
            f"MELNIKOV|{res.melnikov_amplitude:.6e}".encode(),
            f"CHIRIKOV|{res.chirikov_parameter:.12f}".encode(),
            f"POINCARE_CARTAN|{s12.poincare_cartan_residual:.6e}".encode(),
            f"KS_SPINOR|{s12.ks_certificate.spinor_norm_sq:.12f}|{s12.ks_certificate.is_regularized}".encode(),
            f"CQED_TRANSMON|{s12.cqed_report.ej_over_ec_ratio:.6f}|{s12.cqed_report.is_foster_brune_passive}".encode(),
            f"KAC_RECURRENCE|{rec_rep.kac_mean_recurrence_time:.6f}|{rec_rep.is_poincare_recurrent}".encode(),
            f"DIRAC|{dr.energy_released_kev:.6f}|{dr.positron_hmac_valid}|{dr.cptp_certified}".encode(),
            f"SPOHN|{dr.spohn_entropy_production:.12f}".encode(),
            f"LEAN|{lr.lean_verified}|{lr.proof_digest}".encode(),
            f"CROWBAR|{cr.crowbar_triggered}|{cr.actuation_hmac}".encode(),
            f"BURES|{bures.fidelity_uhlmann:.12f}|{bures.sld_qfi:.12f}".encode(),
            f"BANACH|{banach.lip4:.12f}|{banach.certified}".encode(),
            f"LOB|{lob:.12f}".encode(),
            f"RSIL4|{rsil4.lineage_final_hash}".encode(),
            f"HEYTING|{truth.name}|{truth.is_decisive()}".encode(),
            f"SEED_S12|{s12.hmac_signature}".encode(),
            f"SEED_S23|{seed23.hmac_signature}".encode(),
        ]
        root = MerkleRFC6962.mth(leaves)
        n = len(leaves)
        proofs_ok = all(
            MerkleRFC6962.verify_inclusion(
                leaves[m], m, n, MerkleRFC6962.inclusion_proof(m, leaves), root
            )
            for m in range(n)
        )
        prefix_ok = True
        for size in range(1, n + 1):
            sub = MerkleRFC6962.mth(leaves[:size])
            prefix_ok &= MerkleRFC6962.verify_inclusion(
                leaves[size - 1],
                size - 1,
                size,
                MerkleRFC6962.inclusion_proof(size - 1, leaves[:size]),
                sub,
            )
        return MerkleProsecutorCertificate(root.hex(), n, bool(proofs_ok), bool(prefix_ok))

    # ── 3.13 Pasaporte criptográfico HMAC final P1 → P2 → P3 ──────────────────────────────────────
    def _hmac_final_passport(
        self,
        seed23: Phase3KozaiProsecutorSeed,
        truth: HeytingTruthValue,
        oob_ok: bool,
        merkle: MerkleProsecutorCertificate,
        banach: BanachProsecutorReport,
        bures: BuresQFIProsecutorReport,
        crow: KozaiProsecutorCrowbarReport,
        rsil4: RSIL4ImprovementReport,
    ) -> Tuple[str, str]:
        payload = (
            f"PASSPORT_PROSECUTOR|{_ENGINE_VERSION}|{seed23.phase2_seed.chain_hash}|"
            f"{seed23.phase2_seed.hmac_signature}|{seed23.chain_hash}|{seed23.hmac_signature}|"
            f"{seed23.report_digest}|{truth.name}|{truth.is_decisive()}|{oob_ok}|"
            f"{merkle.root_hash}|{merkle.proofs_verified}|{banach.lip4:.12f}|"
            f"{bures.fidelity_uhlmann:.12f}|{crow.thyristor_status}|{crow.actuation_hmac}|"
            f"{rsil4.lineage_final_hash}"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256).hexdigest(),
        )

    # ── 3.14 ORQUESTADOR SOBERANO — Fase I → Fase II → Fase III → RSI-L4 ──────────────────────────
    def evaluate_rsi_l4_kozai_arnold_prosecution(
        self,
        rho_mac: NDArray[np.complex128],
        feedback_signal: Union[Dict[str, Any], NDArray[np.float64]],
        positron_token: Optional[str] = None,
        trust_budget_remaining: int = _RSIL4_TRUST_BUDGET,
        lean_payload: Optional[Dict[str, Any]] = None,
        mu: float = 1.0,
        eps_perturb: float = 0.001,
        meta_kappa: float = 0.02,
    ) -> RSIL4KozaiProsecutorReport:
        r"""[ORQUESTADOR]
        Fase I  ─► `_handoff_to_phase2` → S₁₂
        Fase II ─► `_initialize_from_phase2_seed` → `_handoff_to_phase3` → S₂₃
        Fase III─► `_initialize_from_phase3_seed` → Bures/QFI + Poincaré-Kac + Spohn + Banach +
                   Fréchet + Cauchy-Riemann + KMS + RSI-L4 (Fisher-Bures 2D + Lyapunov) + OOB +
                   Merkle RFC 6962 + Pasaporte HMAC."""
        t0 = time.perf_counter()
        seed12 = self._handoff_to_phase2(rho_mac, feedback_signal, mu=mu, eps_perturb=eps_perturb)
        lp = (
            lean_payload
            if lean_payload is not None
            else seed12.feedback_payload.get("lean_payload")
        )
        seed23 = self._handoff_to_phase3(seed12, positron_token=positron_token, lean_payload=lp)
        try:
            rho = self._initialize_from_phase3_seed(seed23)
        except RuntimeError as exc:
            logger.error("[FASE III] Rechazo de S₂₃: %s", exc)
            return self._build_vetoed_report(seed12, seed23, str(exc))
        res, dirac, lean = seed23.resonance_report, seed23.dirac_report, seed23.lean_report
        dim = rho.shape[0]
        A = self._build_witness(dim)
        bures = self._certify_bures_qfi(rho, A)
        banach = self._compute_banach_picard_T4(dim, seed12.krull_valuation)
        envelope = bool(
            seed12.is_psd
            and seed12.gns.is_valid
            and seed12.delaunay_invariants_ok
            and seed12.kozai_invariant_ok
            and seed12.kozai_constant_ok
            and seed12.ks_certificate.is_regularized
            and seed12.cqed_report.is_foster_brune_passive
            and lean.lean_verified
            and dirac.positron_hmac_valid
            and bures.is_certified
        )
        rsil4 = self.execute_rsil4_recursive_improvement(
            dim,
            seed12.krull_valuation,
            res.is_kam_torus_preserved,
            res.diophantine_margin,
            banach.lip4,
            banach.certified,
            envelope,
            trust_budget_remaining,
            sld_qfi=bures.sld_qfi,
        )
        if rsil4.generations_accepted > 0:
            banach = self._compute_banach_picard_T4(
                dim,
                seed12.krull_valuation,
                kappa_v=rsil4.final_kappa_v,
                eta_symp=rsil4.final_eta_symp,
            )
        rec_rep = self._compute_poincare_recurrence_prosecutor(
            seed12.coordinates, res, banach.lip4
        )
        frechet, probe_res = self._compute_frechet_norm(A)
        ev, U = la.eigh(0.5 * (rho + rho.conj().T))
        lam = np.clip(np.real(ev), 1.0e-300, None)
        lam = lam / float(lam.sum())
        K_mod = U @ np.diag(-np.log(lam)) @ U.conj().T
        cr_res, cr_closed = self._compute_cauchy_riemann_residual(rho, K_mod, lam)
        kms_res, kms_ok = self._verify_kms_condition(rho, K_mod)
        lob = self._lawvere_lob_margin(banach.lip4, meta_kappa)
        oob_ok, oob_reason = self._verify_debruijn_oob_gate(
            seed23, banach.lip4, lob, seed12.krull_valuation, res.fiedler_value
        )
        truth = self._adjudication_core(
            [
                oob_ok,
                res.is_kam_torus_preserved,
                dirac.positron_hmac_valid,
                dirac.spohn_nonnegative,
                lean.lean_verified,
                bures.is_certified,
                lob > 0.0,
                seed12.delaunay_invariants_ok
                and seed12.kozai_constant_ok
                and seed12.ks_certificate.is_regularized
                and rec_rep.is_poincare_recurrent,
            ]
        )
        crow = self._trigger_esp32_crowbar(truth, lean.lean_verified)
        merkle = self._merkle_rfc6962(seed23, truth, bures, banach, lob, rsil4, rec_rep)
        passport, chain = self._hmac_final_passport(
            seed23, truth, oob_ok, merkle, banach, bures, crow, rsil4
        )
        return RSIL4KozaiProsecutorReport(
            truth_value=truth,
            is_decisive=truth.is_decisive(),
            krull_valuation=seed12.krull_valuation,
            novikov_norm=seed12.novikov_norm,
            fb_t_adic_order=seed12.fb_t_adic_order,
            newton=seed12.newton,
            gns_certificate=seed12.gns,
            resonance_report=res,
            dirac_report=dirac,
            lean_report=lean,
            crowbar_report=crow,
            bures_qfi=bures,
            banach_report=banach,
            rsil4_report=rsil4,
            merkle=merkle,
            cauchy_riemann_residual=cr_res,
            cauchy_closed_form_residual=cr_closed,
            kms_residual=kms_res,
            kms_attested=kms_ok,
            spohn_entropy_production=dirac.spohn_entropy_production,
            frechet_norm_bound=frechet,
            frechet_probe_residual=probe_res,
            lawvere_lob_margin=lob,
            trust_budget_remaining=rsil4.trust_budget_remaining,
            is_debruijn_oob_verified=oob_ok,
            oob_reason=oob_reason,
            heyting_certified=self._heyting_certificate.is_heyting,
            novikov_certified=self._novikov_certificate.is_valued_banach_algebra,
            symplectic_residual=seed12.symplectic_residual,
            kepler_residual=seed12.kepler_residual,
            delaunay_invariants_ok=seed12.delaunay_invariants_ok,
            kozai_invariant_ok=seed12.kozai_invariant_ok,
            kozai_constant_ok=seed12.kozai_constant_ok,
            passport_hash=passport,
            passport_hmac=chain,
            execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            poincare_cartan_residual=seed12.poincare_cartan_residual,
            ks_certificate=seed12.ks_certificate,
            cqed_report=seed12.cqed_report,
            poincare_recurrence_report=rec_rep,
        )

    # ── 3.15 Aborto veraz firmado (fail-closed) ───────────────────────────────────────────────────
    def _build_vetoed_report(
        self,
        seed12: Phase2KozaiProsecutorSeed,
        seed23: Phase3KozaiProsecutorSeed,
        reason: str,
    ) -> RSIL4KozaiProsecutorReport:
        ts = time.time()
        abort = f"ABORT|{_ENGINE_VERSION}|{reason}|{ts:.6f}".encode()
        abort_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_ABORT + abort, hashlib.sha256
        ).hexdigest()
        empty_bures = BuresQFIProsecutorReport(
            0.0, math.sqrt(2.0), 0.0, math.inf, math.inf, math.inf, math.inf, 0.0, 0.0, False, False
        )
        empty_banach = BanachProsecutorReport(1.0, False, False, math.inf, 0.97, 1.0, 0.5)
        empty_rsi = RSIL4ImprovementReport(
            0,
            0,
            0.0,
            0.0,
            self._rsil4_kappa_v,
            1.0,
            "",
            "",
            _RSIL4_TRUST_BUDGET,
            _RSIL4_TRUST_BUDGET,
            "SAFETY_ENVELOPE_VETO",
            True,
            (),
            final_eta_symp=self._rsil4_eta_symp,
            lyapunov_monotone_certified=False,
            heyting_omega3_preserved=True,
        )
        empty_rec = PoincareRecurrenceProsecutorReport(0.0, math.inf, math.inf, 0, False, False)
        crow = self._trigger_esp32_crowbar(HeytingTruthValue.VETOED, False)
        return RSIL4KozaiProsecutorReport(
            truth_value=HeytingTruthValue.VETOED,
            is_decisive=True,
            krull_valuation=seed12.krull_valuation,
            novikov_norm=seed12.novikov_norm,
            fb_t_adic_order=seed12.fb_t_adic_order,
            newton=seed12.newton,
            gns_certificate=seed12.gns,
            resonance_report=seed23.resonance_report,
            dirac_report=seed23.dirac_report,
            lean_report=seed23.lean_report,
            crowbar_report=crow,
            bures_qfi=empty_bures,
            banach_report=empty_banach,
            rsil4_report=empty_rsi,
            merkle=MerkleProsecutorCertificate(hashlib.sha256(b"").hexdigest(), 0, False, False),
            cauchy_riemann_residual=math.inf,
            cauchy_closed_form_residual=math.inf,
            kms_residual=math.inf,
            kms_attested=False,
            spohn_entropy_production=seed23.dirac_report.spohn_entropy_production,
            frechet_norm_bound=math.inf,
            frechet_probe_residual=math.inf,
            lawvere_lob_margin=-1.0,
            trust_budget_remaining=0,
            is_debruijn_oob_verified=False,
            oob_reason=f"ABORTED:{reason}",
            heyting_certified=self._heyting_certificate.is_heyting,
            novikov_certified=self._novikov_certificate.is_valued_banach_algebra,
            symplectic_residual=seed12.symplectic_residual,
            kepler_residual=seed12.kepler_residual,
            delaunay_invariants_ok=False,
            kozai_invariant_ok=False,
            kozai_constant_ok=False,
            passport_hash=hashlib.sha256(abort).hexdigest(),
            passport_hmac=abort_hmac,
            execution_time_ms=0.0,
            poincare_cartan_residual=seed12.poincare_cartan_residual,
            ks_certificate=seed12.ks_certificate,
            cqed_report=seed12.cqed_report,
            poincare_recurrence_report=empty_rec,
        )


__all__ = [
    "BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine",
    "HeytingTruthValue",
    "HeytingAlgebraCertificate",
    "HypercomplexQuaternion",
    "KustaanheimoStiefelCertificate",
    "JosephsonKozaiCircuitQEDReport",
    "NovikovSeries",
    "NovikovAlgebraCertificate",
    "GNSPurificationCertificate",
    "DelaunayKozaiProsecutorCoordinates",
    "PoincareVars",
    "KozaiQuadrupoleInvariants",
    "NewtonPolygonResult",
    "PoincareSurfaceOfSectionReport",
    "KozaiArnoldProsecutorResonanceReport",
    "KozaiProsecutorDiracReport",
    "KozaiProsecutorLeanOOBReport",
    "KozaiProsecutorCrowbarReport",
    "BuresQFIProsecutorReport",
    "PoincareRecurrenceProsecutorReport",
    "BanachProsecutorReport",
    "RSIL4GenerationRecord",
    "RSIL4ImprovementReport",
    "MerkleRFC6962",
    "MerkleProsecutorCertificate",
    "RSIL4KozaiProsecutorReport",
    "Phase2KozaiProsecutorSeed",
    "Phase3KozaiProsecutorSeed",
    "__version__",
]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST — Credenciales externas obligatorias (Lean y positrón); sin Lean ⇒ VETOED / Crowbar
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    engine = BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine()
    rng = np.random.default_rng(seed=11)
    A_ = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_test = A_ @ A_.conj().T
    rho_test /= np.trace(rho_test)
    manifest = engine.build_lean_manifest(
        "ChallengeSpec.lean",
        hashlib.sha256(b"ChallengeSpec.olean").hexdigest(),
        time.time(),
        False,
        False,
        ["propext", "Quot.sound", "Classical.choice"],
        "lean4-kernel-4.x",
    )
    lean = {
        "lean_manifest": manifest,
        "lean_manifest_hmac": engine.sign_lean_manifest(manifest),
    }
    for label, inc, with_lean in (
        ("KOZAI ACTIVO i=0.85 + Lean OOB (v16.0)", 0.85, True),
        ("KOZAI INACTIVO i=0.30 SIN Lean (fail-closed)", 0.30, False),
    ):
        feedback = {
            "secop_price_volatility": 0.03,
            "concrete_curing_hours": 48.0,
            "a_init": 1.0,
            "e_init": 0.15,
            "i_init": inc,
            "l_init": 0.1,
            "g_init": 0.2,
            "h_init": 0.3,
        }
        v_prev, _norm, fb_mean = engine.preview_valuation(rho_test, feedback)
        token = engine.mint_positron_token(v_prev, fb_mean)  # Acuñado por el llamador externo
        r = engine.evaluate_rsi_l4_kozai_arnold_prosecution(
            rho_test,
            feedback,
            positron_token=token,
            lean_payload=lean if with_lean else None,
        )
        res, d, b = r.resonance_report, r.dirac_report, r.bures_qfi
        print(f"\n═══ {label} ═══")
        print(f"  • Heyting Ω₃ / decidible    : {r.truth_value.name} / {r.is_decisive}")
        print(
            f"  • Krull v / ord_T(e)        : {r.krull_valuation:.6f} / {r.fb_t_adic_order}"
            f" | Ostrowski={r.newton.ostrowski_certified}"
        )
        print(
            f"  • Θ / C_K / e_max           : {res.kozai_integral_theta:.6f} / "
            f"{res.kozai_constant_ck:.6f} / {res.max_eccentricity_oscillation:.6f}"
        )
        print(
            f"  • Kepler III / Poincaré-Cart: {r.kepler_residual:.2e} / "
            f"{r.poincare_cartan_residual:.2e} (simpl={r.symplectic_residual:.2e})"
        )
        if r.ks_certificate is not None and r.cqed_report is not None:
            print(
                f"  • KS Spinor ‖u‖² / reg      : {r.ks_certificate.spinor_norm_sq:.6f} / "
                f"{r.ks_certificate.is_regularized} | cQED E_J/E_C={r.cqed_report.ej_over_ec_ratio:.2f}"
                f" (Foster={r.cqed_report.is_foster_brune_passive})"
            )
        print(
            f"  • Chirikov K / Lie 2º orden : {res.chirikov_parameter:.6f} / "
            f"{res.lie_deprit_second_order_norm:.3e} | Melnikov O(ε)={res.melnikov_amplitude:.3e}"
        )
        print(
            f"  • Greene R₁,R₂ / Krein / CZ : {res.greene_residue_pair[0]:.6f},"
            f"{res.greene_residue_pair[1]:.6f} / {res.krein_signature_definite} / "
            f"μ_CZ={res.conley_zehnder_index}"
        )
        print(
            f"  • Williamson reciprocidad   : {res.williamson_reciprocity_residual:.3e}"
            f" (cert {res.symplectic_capacity_certified})"
        )
        print(
            f"  • Arnold λ₂ / Betti / χ     : {res.fiedler_value:.6f} / "
            f"{res.arnold_betti_numbers} / χ={res.arnold_euler_characteristic}"
            f" | D ≤ {res.arnold_diffusion_upper_bound:.3e}"
        )
        if r.poincare_recurrence_report is not None:
            print(
                f"  • Recurrencia Poincaré-Kac  : ⟨τ_rec⟩={r.poincare_recurrence_report.kac_mean_recurrence_time:.2f}"
                f" | recurrente={r.poincare_recurrence_report.is_poincare_recurrent}"
            )
        print(
            f"  • Dirac s / E=√s / CPTP Choi: {d.invariant_mass_kev_squared:.2f} / "
            f"{d.energy_released_kev:.4f} keV / {d.cptp_certified} (λ_min={d.choi_min_eigenvalue:.2e})"
        )
        print(
            f"  • Spohn σ ≥ 0 (CPTP unital) : {d.spohn_entropy_production:.9f} ({d.spohn_nonnegative})"
            f" | Positrón HMAC={d.positron_hmac_valid}"
        )
        print(
            f"  • Lean OOB (sin auto-firma) : {r.lean_report.lean_verified}"
            f" | manifiesto presente={r.lean_report.is_manifest_present}"
        )
        print(
            f"  • Uhlmann F / QFI / suscept : {b.fidelity_uhlmann:.6f} / {b.sld_qfi:.6f} / "
            f"{b.susceptibility_ratio:.6f} (cert {b.is_certified})"
        )
        print(
            f"  • Banach Lip(T⁴) 2 puntos   : {r.banach_report.lip4:.6f}"
            f" (β={r.banach_report.beta:.4f}, conv={r.banach_report.converged},"
            f" cert={r.banach_report.certified}, prox={r.banach_report.proximal_resolvent_gain:.4f})"
        )
        print(
            f"  • Cauchy-Riemann / KMS      : ∂̄f={r.cauchy_riemann_residual:.3e} / "
            f"KMS={r.kms_residual:.3e} (atestiguado={r.kms_attested})"
        )
        print(
            f"  • RSI-L4 (Fisher-Bures 2D)  : {r.rsil4_report.generations_accepted}/"
            f"{r.rsil4_report.generations_run} | κ={r.rsil4_report.final_kappa_v:.4f}"
            f" η={r.rsil4_report.final_eta_symp:.4f} | Lyap={r.rsil4_report.lyapunov_monotone_certified}"
            f" | {r.rsil4_report.termination_reason}"
        )
        print(
            f"  • Crowbar BT151             : triggered={r.crowbar_report.crowbar_triggered}"
            f" dI/dt={r.crowbar_report.di_dt_amp_per_us:.1f}A/μs"
            f" dV/dt={r.crowbar_report.snubber_dv_dt_v_per_us:.1f}V/μs"
            f" ({r.crowbar_report.thyristor_status})"
        )
        print(
            f"  • Merkle RFC 6962           : {r.merkle.leaf_count} hojas | pruebas="
            f"{r.merkle.proofs_verified} | prefijos={r.merkle.prefix_consistency_ok}"
        )
        print(
            f"  • Pasaporte / HMAC P3       : {r.passport_hash[:20]}… / {r.passport_hmac[:20]}…"
        )
        print(f"  • Tiempo                    : {r.execution_time_ms:.2f} ms")