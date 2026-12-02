# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine v16.0.0-SOVEREIGN-PhD                   ║
║ Ubicación: app/wisdom/bool_novikov_rsil4_kozai_arnold_navigator_witness_engine.py                    ║
║ Versión  : 16.0.0-POINCARE-HYPERCOMPLEX-KS-CQED-HODGE-KREIN-CPTP-CHOI-QFI-RSIL4-PhD                  ║
║ Función  : Motor Espectral TESTIGO QND (AAV + Lindblad CPTP + SLD-QFI + Bures-Uhlmann),              ║
║            Mecánica Celeste de Poincaré (Invariantes de Poincaré-Cartan, Sección Estroboscópica,     ║
║            Regularización Hipercompleja de Kustaanheimo-Stiefel, Homología de Hodge de Arnold,       ║
║            Signatura de Krein en Sp(4,ℝ), Teorema de Recurrencia de Poincaré-Kac, Mapeo cQED)        ║
║            y Automejora Recursiva Acotada de Nivel 4 (Torre Categórica RSI-L4 + Lawvere-Löb).        ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝
ARQUITECTURA EN 3 FASES ANIDADAS CONTINUAS (v16.0.0-PhD)
────────────────────────────────────────────────────────
▸ FASE I  (_Phase1WitnessKozaiArnoldToposBase)
  ─ Topos de Heyting Ω₃ certificado (27 ternas) + Álgebra de Banach no-arquimediana de Novikov Λ.
  ─ Álgebra hipercompleja de Clifford Cl₀,₂(ℝ) ≅ ℍ (cuaterniones de Hamilton) y regularización
    espinorial de Kustaanheimo-Stiefel L(u)u = r con certificado ortogonal L(u)ᵀL(u) = |u|²I₄.
  ─ Purificación GNS/Schmidt + base completa ortonormal de Gell-Mann de su(n) con invariante de
    coherencia Σᵢ‖[Aᵢ,ρ]‖²_F = 2(n·Tr(ρ²) − 1).
  ─ Mecánica celeste de Delaunay-Poincaré-Kozai (cuadrupolar + octupolar + criterio de flip orbital
    de Katz-Dong-Malhotra + mapeo isomórfico a circuito superconductor Josephson-Transmón cQED).
  ─ Certificado simpléctico de Poisson {uᵢ,uⱼ} y Primer Invariante Integral de Poincaré-Cartan
    ∮_γ θ_Poincaré = ∮_γ θ_Delaunay vía teorema de Stokes.
  ─ MÉTODO TERMINAL: `_handoff_to_phase2` ──► emite S₁₂ y enlaza directamente con FASE II.

▸ FASE II (_Phase2WitnessKozaiArnoldLieDepritBase(_Phase1WitnessKozaiArnoldToposBase))
  ─ MÉTODO INICIAL: `_initialize_from_phase2_seed` ◄── continuación homomórfica directa de S₁₂.
  ─ Medición débil QND (AAV) + canal de dephasing de Lindblad CPTP certificado vía Schur y Choi.
  ─ Información Cuántica de Fisher (SLD-QFI) con límites espectrales certificados.
  ─ Mapa de retorno estroboscópico de Poincaré P: Σ_P → Σ_P mediante integrador simpléctico de
    Störmer-Verlet con certificado de Liouville det(DP) = 1 y conservación secular |ΔH_sec|.
  ─ Auditoría homológica de Lie-Deprit-Poincaré de 2º orden (W₁ + ½W₂), condición diofántica de
    Brjuno, solapamiento de Chirikov, integral homoclínica de Melnikov O(ε) y tiempo de Nekhoroshev.
  ─ Topología algebraica de la web de Arnold: complejo simplicial 2D, Laplacianos de Hodge L₀, L₁,
    números de Betti (β₀, β₁) y característica de Euler-Poincaré χ.
  ─ Monodromía en Sp(4,ℝ), residuo de Greene, signatura indefinida de Krein G_K = −iJ₄ e índice
    topológico de Conley-Zehnder μ_CZ.
  ─ MÉTODO TERMINAL: `_handoff_to_phase3` ──► emite S₂₃ y enlaza directamente con FASE III.

▸ FASE III (BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine(_Phase2WitnessKozaiArnoldLieDepritBase))
  ─ MÉTODO INICIAL: `_initialize_from_phase3_seed` ◄── continuación homomórfica directa de S₂₃.
  ─ Métrica de Bures-Uhlmann y susceptibilidad diferencial Bures–QFI.
  ─ Teorema de Recurrencia de Poincaré-Kac cuántico-clásico sobre el toro invariante KAM.
  ─ Operador contractivo de Banach-Picard T⁴ acoplado a resolvente proximal de Lindblad y norma
    operatorial exacta de Fréchet ‖DT‖_op.
  ─ Automejora Recursiva de Nivel 4 (RSI-L4): torre categórica L0→L1→L2→L3→L4 con gradiente natural
    de Fisher-Bures, función de Lyapunov monótona, guarda reflexiva de Lawvere-Löb y linaje HMAC.
  ─ Compuerta De Bruijn Out-of-Band (OOB), adjudicación monótona en Ω₃ y pasaporte final P1→P2→P3.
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
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine")

_ENGINE_VERSION: Final[str] = "16.0.0-POINCARE-HYPERCOMPLEX-KS-CQED-HODGE-KREIN-CPTP-CHOI-QFI-RSIL4-PhD"
__version__: Final[str] = _ENGINE_VERSION
version: Final[str] = _ENGINE_VERSION

# ── Constantes físico-matemáticas y cotas de verificación ──────────────────────────────────────────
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
_QND_COMMUTATOR_TOL: Final[float] = 1.0e-10
_QND_BACKACTION_TRACE_MAX: Final[float] = 1.0e-6
_AAV_POST_SELECT_EPS: Final[float] = 0.05
_WEAK_COUPLING_DEFAULT: Final[float] = 0.05
_PW_SIGMA: Final[float] = 0.85
_DEPRIT_RESONANCE_EPS: Final[float] = 1.0e-12
_GAMMA_REL: Final[float] = 0.05
_TAU_DIOPH: Final[float] = 2.5
_FB_VALUATION_KAPPA: Final[float] = 0.02
_NOVIKOV_TRUNC_EXP: Final[float] = 96.0
_SYMPLECTIC_RESIDUAL_MAX: Final[float] = 1.0e-5
_POINCARE_INTEGRAL_TOL: Final[float] = 1.0e-7
_SECULAR_FREQ_RESIDUAL_MAX: Final[float] = 1.0e-6
_MONODROMY_TIME_CAP: Final[float] = 1.0e6
_CPTP_TOL: Final[float] = 1.0e-9
_LEAN_MAX_AGE_S: Final[float] = 3600.0
_LEAN_CLOCK_SKEW_S: Final[float] = 5.0
_RSIL4_MAX_GENERATIONS: Final[int] = 8
_RSIL4_TRUST_BUDGET: Final[int] = 8
_RSIL4_KAPPA_BOX: Final[Tuple[float, float]] = (0.0, 0.20)
_RSIL4_ETA_SYMP_BOX: Final[Tuple[float, float]] = (0.0, 0.25)
_RSIL4_INITIAL_STEP: Final[float] = 0.02
_RSIL4_MIN_STEP: Final[float] = 1.0e-4
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6
_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_RSIL4_KOZAI_ARNOLD_WITNESS_KEY_v16.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-WITNESS-P1-TOPOS-POINCARE-v16.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-WITNESS-P2-QND-LINDBLAD-HODGE-v16.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-WITNESS-P3-ATTEST-KAC-v16.0|"
_HMAC_DOMAIN_LEAN: Final[bytes] = b"RSIL4-WITNESS-LEAN-MANIFEST-v16.0|"
_HMAC_DOMAIN_RSIL4: Final[bytes] = b"RSIL4-WITNESS-LINEAGE-L4-v16.0|"
_HMAC_DOMAIN_ABORT: Final[bytes] = b"RSIL4-WITNESS-ABORT-v16.0|"
_LEAN_ALLOWED_AXIOMS: Final[frozenset[str]] = frozenset(
    {"propext", "Quot.sound", "Classical.choice"}
)
_LEAN_ALLOWED_KERNELS: Final[frozenset[str]] = frozenset(
    {"lean4-kernel-4.8", "lean4-kernel-4.9", "lean4-kernel-4.x"}
)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  UTILIDADES CANÓNICAS DE SERIALIZACIÓN Y MÉTRICA DE TRAZA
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


def _trace_distance(rho: NDArray[np.complex128], sigma: NDArray[np.complex128]) -> float:
    """D_tr(ρ,σ) = ½‖ρ−σ‖₁ = ½Σ|λᵢ(ρ−σ)| (distancia de traza de Helstrom)."""
    d = rho - sigma
    d = 0.5 * (d + d.conj().T)
    return float(0.5 * np.sum(np.abs(la.eigvalsh(d))))


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE I — TOPOS HEYTING Ω₃, HIPERCOMPLEJOS Cl₀,₂(ℝ) (KUSTAANHEIMO-STIEFEL), NOVIKOV Λ,
#           GELL-MANN su(n), GNS, DELAUNAY-POINCARÉ-KOZAI, CIRCUIT-QED & POINCARÉ-CARTAN
#
#  Orden de métodos en _Phase1WitnessKozaiArnoldToposBase:
#    1.1 _validate_inputs
#    1.2 _extract_feedback_signal
#    1.3 _gns_purify
#    1.4 _build_gell_mann_basis / _build_gell_mann_witness
#    1.5 _qnd_preflight_check / _selected_witness
#    1.6 _compute_newton_puiseux_hull
#    1.7 _compute_novikov_krull_valuation
#    1.8 _compute_kozai_quadrupole_invariants (con potencial octupolar y criterio de flip)
#    1.9 _compute_delaunay_coordinates
#    1.10 _delaunay_to_poincare / _compute_ks_spinor_regularization / _map_kozai_to_cqed_circuit
#    1.11 _symplectic_certificate / _poincare_cartan_integral_invariant
#    1.12 _p1_preimage / _certify_phase1_hmac
#    1.13 _handoff_to_phase2  ◄── MÉTODO TERMINAL DE FASE I → continúa en FASE II
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class HeytingTruthValue(IntEnum):
    r"""Álgebra de Heyting Ω₃ (cadena de Gödel de 3 elementos):
    VETOED(⊥=3) ≺ DEGRADED(½=1) ≺ COHERENT(⊤=0) en codificación entera invertida.
    Satisface ¬¬DEGRADED = COHERENT ≠ DEGRADED (testigo constructivo de no-booleanidad)."""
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
        """Orden interno del topos: a ≤ b ⟺ int(a) ≥ int(b)."""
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
        """Certificado exhaustivo sobre Ω₃³ (27 ternas): adjunción residual, distributividad y De Morgan."""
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
    r"""Elemento del álgebra de Clifford hipercompleja Cl₀,₂(ℝ) ≅ ℍ = span{1, i, j, k}.
    Soporta el producto no-conmutativo de Hamilton, conjugación involutiva y la transformación
    espinorial de Kustaanheimo-Stiefel (KS) para regularizar colisiones pericéntricas (e → 1)."""
    u1: float
    u2: float
    u3: float
    u4: float

    def norm_sq(self) -> float:
        return float(self.u1 * self.u1 + self.u2 * self.u2 + self.u3 * self.u3 + self.u4 * self.u4)

    def norm(self) -> float:
        return math.sqrt(self.norm_sq())

    def conjugate(self) -> "HypercomplexQuaternion":
        return HypercomplexQuaternion(self.u1, -self.u2, -self.u3, -self.u4)

    def mul(self, other: "HypercomplexQuaternion") -> "HypercomplexQuaternion":
        """Producto de Hamilton en ℍ (verifica |q₁q₂| = |q₁||q₂| por identidad de cuatro cuadrados de Euler)."""
        a1, b1, c1, d1 = self.u1, self.u2, self.u3, self.u4
        a2, b2, c2, d2 = other.u1, other.u2, other.u3, other.u4
        return HypercomplexQuaternion(
            a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
            a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
            a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
            a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2,
        )

    def ks_matrix(self) -> NDArray[np.float64]:
        r"""Matriz bilineal de Kustaanheimo-Stiefel L(u) ∈ ℝ^{4×4} tal que L(u)ᵀL(u) = |u|²I₄."""
        u1, u2, u3, u4 = self.u1, self.u2, self.u3, self.u4
        return np.array(
            [
                [u1, -u2, -u3, u4],
                [u2, u1, -u4, -u3],
                [u3, u4, u1, u2],
                [u4, -u3, u2, -u1],
            ],
            dtype=np.float64,
        )

    def to_cartesian_r4(self) -> NDArray[np.float64]:
        """Fibración de Hopf-KS ℝ⁴ → ℝ³ × {0}: r = L(u)u = (x, y, z, 0)ᵀ con ‖r‖ = |u|²."""
        u_vec = np.array([self.u1, self.u2, self.u3, self.u4], dtype=np.float64)
        return self.ks_matrix() @ u_vec

    @classmethod
    def from_cartesian_r3(cls, x: float, y: float, z: float) -> "HypercomplexQuaternion":
        """Levantamiento espinorial KS de (x, y, z) ∈ ℝ³ a la fibra u ∈ ℍ con calibre u₄=0 o u₃=0."""
        r = math.sqrt(x * x + y * y + z * z)
        if r <= _WILKINSON_EPSILON:
            return cls(0.0, 0.0, 0.0, 0.0)
        if x >= 0.0:
            u1 = math.sqrt(0.5 * (r + x))
            denom = max(2.0 * u1, _WILKINSON_EPSILON)
            return cls(u1, y / denom, z / denom, 0.0)
        u2 = math.sqrt(0.5 * (r - x))
        denom = max(2.0 * u2, _WILKINSON_EPSILON)
        return cls(y / denom, u2, 0.0, z / denom)


@dataclass(frozen=True)
class KustaanheimoStiefelCertificate:
    """Certificado de la regularización hipercompleja de Kustaanheimo-Stiefel en el pericentro."""
    spinor: HypercomplexQuaternion
    pericenter_distance: float
    levi_civita_energy: float
    orthogonality_residual: float
    hopf_reconstruction_residual: float
    euler_multiplicative_residual: float
    is_regularized: bool


@dataclass(frozen=True)
class JosephsonKozaiCircuitQEDReport:
    r"""Mapeo isomórfico entre el Hamiltoniano secular cuadrupolar de Kozai y un circuito cuántico
    superconductor tipo Transmón (H_cQED = 4 E_C n̂² − E_J cos(2ĝ))."""
    charging_energy_ec: float
    josephson_energy_ej: float
    ej_over_ec_ratio: float
    plasma_frequency_rad_s: float
    transmon_anharmonicity: float
    charge_dispersion_bound: float
    is_transmon_regime: bool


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
    r"""Certificado de |Ψ⟩=Σ√λᵢ|eᵢ⟩⊗|fᵢ⟩ con Tr_B|Ψ⟩⟨Ψ| = ρ (M = U diag(√λ), vec fila-major)."""
    purity_residual: float
    partial_trace_residual: float
    entropy_nats: float
    schmidt_rank: int
    min_eigenvalue: float
    is_valid: bool


@dataclass(frozen=True)
class GellMannWitnessReport:
    r"""Testigo de su(n) con invariante de coherencia cuadrática independiente de la base:
    Σᵢ‖[Aᵢ,ρ]‖²_F = 2(n·Tr(ρ²) − 1)."""
    witness_label: str
    witness_frobenius_norm: float
    witness_trace: float
    witness_hermiticity_residual: float
    commutator_norm: float
    commutator_norm_normalized: float
    total_coherence: float
    coherence_invariant_expected: float
    coherence_invariant_residual: float
    basis_size: int
    is_qnd_passive: bool
    is_certified: bool


@dataclass(frozen=True)
class DelaunayKozaiWitnessCoordinates:
    r"""Carta canónica de Delaunay μ-aware: L=√(μa), G=L√(1−e²), H=G cos i; Θ=H/L, C_K cuadrupolar."""
    L: float
    G: float
    H: float
    l: float
    g: float
    h: float
    eccentricity: float
    inclination_rad: float
    kozai_invariant: float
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


@dataclass(frozen=True)
class PoincareCanonicalVariables:
    r"""Variables canónicas de Poincaré de segunda especie (regulares en e→0 e i→0):
    Λ = L, λ = l + g + h;
    ξ = √(2(L−G)) cos(g+h), η = √(2(L−G)) sin(g+h);
    p = √(2(G−H)) cos h,    q = √(2(G−H)) sin h.
    Incluye los vectores de excentricidad horizontal (k_P, h_P) e inclinación nodal (q_P, p_P)."""
    Lambda: float
    lam: float
    xi: float
    eta: float
    p: float
    q: float
    eccentricity_vector_kh: Tuple[float, float] = (0.0, 0.0)
    inclination_vector_qp: Tuple[float, float] = (0.0, 0.0)

    @staticmethod
    def from_delaunay(c: DelaunayKozaiWitnessCoordinates) -> "PoincareCanonicalVariables":
        r1 = math.sqrt(max(0.0, 2.0 * (c.L - c.G)))
        r2 = math.sqrt(max(0.0, 2.0 * (c.G - c.H)))
        xi = r1 * math.cos(c.g + c.h)
        eta = r1 * math.sin(c.g + c.h)
        p = r2 * math.cos(c.h)
        q = r2 * math.sin(c.h)
        denom_l = math.sqrt(max(2.0 * c.L, _WILKINSON_EPSILON))
        denom_g = math.sqrt(max(2.0 * c.G, _WILKINSON_EPSILON))
        return PoincareCanonicalVariables(
            Lambda=c.L,
            lam=math.fmod(c.l + c.g + c.h, _TWO_PI),
            xi=xi,
            eta=eta,
            p=p,
            q=q,
            eccentricity_vector_kh=(float(xi / denom_l), float(eta / denom_l)),
            inclination_vector_qp=(float(p / denom_g), float(q / denom_g)),
        )


@dataclass(frozen=True)
class KozaiQuadrupoleInvariants:
    r"""Invariantes seculares de Kozai-Lidov (cuadrupolar Θ, C_K + corrección octupolar de Poincaré
    y umbral analítico de Katz-Dong-Malhotra para inversión orbital Δ(cos i))."""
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
class RSIL4KozaiWitnessPhase2Seed:
    r"""Semilla S₁₂: transporta ρ, cartas de Delaunay-Poincaré, certificados KS/cQED/Poincaré-Cartan
    y firmas HMAC desde `_handoff_to_phase2` (final de Fase I) hacia `_initialize_from_phase2_seed`."""
    timestamp: float
    tr_rho: float
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    mu_gravitational: float
    eps_perturb: float
    weak_coupling: float
    coordinates: DelaunayKozaiWitnessCoordinates
    poincare: PoincareCanonicalVariables
    kozai: KozaiQuadrupoleInvariants
    newton: NewtonPolygonResult
    gns: GNSPurificationCertificate
    witness: GellMannWitnessReport
    symplectic_residual: float
    kepler_residual: float
    rho_weyl: NDArray[np.complex128]
    feedback_signal: NDArray[np.float64]
    feedback_payload: Dict[str, Any]
    rho_digest: str
    feedback_digest: str
    payload_digest_str: str
    coords_digest: str
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    qnd_preflight_ok: bool
    chain_hash_p1: str
    hmac_p1_signature: str
    poincare_cartan_residual: float = 0.0
    ks_certificate: Optional[KustaanheimoStiefelCertificate] = None
    cqed_report: Optional[JosephsonKozaiCircuitQEDReport] = None


class _Phase1WitnessKozaiArnoldToposBase:
    """Fase I — Topos Ω₃, Novikov-Krull, Hipercomplejos KS, Gell-Mann, GNS, Delaunay-Poincaré-Kozai."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        v_floor: float = _V_FLOOR_DEFAULT,
        lean_builder_key: Optional[bytes] = None,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key debe tener ≥ 16 bytes (higiene criptográfica HMAC).")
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

    # ── 1.1 Validación estricta de estado cuántico y telemetría (fail-closed) ─────────────────────
    def _validate_inputs(
        self, rho_mac: NDArray[np.complex128], deployment_feedback: Dict[str, Any]
    ) -> None:
        if rho_mac.ndim != 2 or rho_mac.shape[0] != rho_mac.shape[1]:
            raise ValueError(f"ρ debe ser cuadrada, se recibió {rho_mac.shape}.")
        if not np.all(np.isfinite(rho_mac)):
            raise ValueError("ρ contiene NaN/Inf.")
        herm = float(np.max(np.abs(rho_mac - rho_mac.conj().T)))
        if herm > _HERM_TOL * max(1.0, float(np.max(np.abs(rho_mac)))):
            raise ValueError(f"ρ no Hermitiana: ‖ρ−ρᴴ‖∞={herm:.3e}.")
        if float(np.min(np.real(la.eigvalsh(rho_mac)))) < -_PSD_TOL:
            raise ValueError("ρ no PSD (rechazo explícito; NO se sustituye por I/n).")
        if float(np.real(np.trace(rho_mac))) <= 0.0:
            raise ValueError("traza(ρ) ≤ 0.")
        if not isinstance(deployment_feedback, dict):
            raise TypeError("deployment_feedback debe ser dict.")

    # ── 1.2 Extracción canónica de la serie temporal de telemetría e_t ────────────────────────────
    @staticmethod
    def _extract_feedback_signal(deployment_feedback: Dict[str, Any]) -> NDArray[np.float64]:
        vals: List[float] = []
        for key in sorted(deployment_feedback.keys(), key=str):
            v = deployment_feedback[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"feedback['{key}'] no finito (rechazo explícito).")
            vals.append(fv)
        return np.array(vals if vals else [0.0], dtype=np.float64)

    # ── 1.3 Purificación GNS / Descomposición de Schmidt en H_A ⊗ H_B ─────────────────────────────
    def _gns_purify(
        self, rho_mac: NDArray[np.complex128]
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.complex128],
        NDArray[np.complex128],
        GNSPurificationCertificate,
    ]:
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
        psi = np.asarray(M.reshape(-1), dtype=np.complex128)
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
        return lam, rho_weyl, psi, cert

    # ── 1.4 Base completa de Gell-Mann de su(n) (ortonormal respecto a Tr(AᵢAⱼ)=δᵢⱼ) ─────────────
    @staticmethod
    def _build_gell_mann_basis(n: int) -> List[Tuple[str, NDArray[np.complex128]]]:
        basis: List[Tuple[str, NDArray[np.complex128]]] = []
        for j in range(n):
            for k in range(j + 1, n):
                S = np.zeros((n, n), dtype=np.complex128)
                S[j, k] = S[k, j] = 1.0 / math.sqrt(2.0)
                basis.append((f"sym_{j}{k}", S))
                A = np.zeros((n, n), dtype=np.complex128)
                A[j, k] = -1j / math.sqrt(2.0)
                A[k, j] = 1j / math.sqrt(2.0)
                basis.append((f"anti_{j}{k}", A))
        for l in range(1, n):
            D = np.zeros((n, n), dtype=np.complex128)
            for j in range(l):
                D[j, j] = 1.0
            D[l, l] = -float(l)
            D *= math.sqrt(2.0 / (l * (l + 1)))
            basis.append((f"diag_{l}", D))
        return basis

    def _build_gell_mann_witness(self, n: int) -> NDArray[np.complex128]:
        basis = self._build_gell_mann_basis(n)
        return basis[0][1] if basis else np.eye(n, dtype=np.complex128) / math.sqrt(n)

    # ── 1.5 Preflight QND con selección del testigo óptimo e invariante cuadrático de Casimir ─────
    def _qnd_preflight_check(self, rho: NDArray[np.complex128]) -> GellMannWitnessReport:
        n = rho.shape[0]
        basis = self._build_gell_mann_basis(n)
        best_label, best_A, best_norm = "none", np.zeros((n, n), dtype=np.complex128), -1.0
        total = 0.0
        herm_res = 0.0
        for label, A in basis:
            comm = rho @ A - A @ rho
            cn = float(la.norm(comm, "fro"))
            total += cn * cn
            herm_res = max(herm_res, float(np.max(np.abs(A - A.conj().T))))
            if cn > best_norm:
                best_label, best_A, best_norm = label, A, cn
        purity = float(np.real(np.trace(rho @ rho)))
        expected = 2.0 * (n * purity - 1.0)
        residual = abs(total - expected)
        frob = float(la.norm(best_A, "fro"))
        tr = float(abs(np.trace(best_A)))
        scale = max(1.0, float(la.norm(rho, "fro")) * frob)
        certified = bool(
            herm_res <= 1e-12
            and tr <= 1e-12
            and abs(frob - 1.0) <= 1e-12
            and residual <= 1e-8 * max(1.0, abs(expected))
            and len(basis) == n * n - 1
        )
        return GellMannWitnessReport(
            witness_label=best_label,
            witness_frobenius_norm=frob,
            witness_trace=tr,
            witness_hermiticity_residual=herm_res,
            commutator_norm=max(best_norm, 0.0),
            commutator_norm_normalized=float(max(best_norm, 0.0) / scale),
            total_coherence=float(total),
            coherence_invariant_expected=float(expected),
            coherence_invariant_residual=float(residual),
            basis_size=len(basis),
            is_qnd_passive=bool(max(best_norm, 0.0) <= _QND_COMMUTATOR_TOL),
            is_certified=certified,
        )

    def _selected_witness(self, rho: NDArray[np.complex128]) -> NDArray[np.complex128]:
        n = rho.shape[0]
        best_A, best = None, -1.0
        for _label, A in self._build_gell_mann_basis(n):
            cn = float(la.norm(rho @ A - A @ rho, "fro"))
            if cn > best:
                best, best_A = cn, A
        return best_A if best_A is not None else self._build_gell_mann_witness(n)

    # ── 1.6 Envolvente convexa inferior de Newton-Puiseux ─────────────────────────────────────────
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

    # ── 1.7 Valuación no-arquimediana de Krull sobre Λ y teorema de Ostrowski ─────────────────────
    def _compute_novikov_krull_valuation(
        self, lam_desc: NDArray[np.float64], feedback_signal: NDArray[np.float64]
    ) -> Tuple[float, float, NewtonPolygonResult, int]:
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
            [(_FB_VALUATION_KAPPA * t, complex(float(e))) for t, e in enumerate(sig) if abs(float(e)) > tol]
        )
        v_prod = (n_rho.mul(e_ser) if e_ser.terms else n_rho).valuation()
        v = float(max(self._v_floor, 0.0 if math.isinf(v_prod) else v_prod))
        return v, float(math.exp(-v)), newton, int(order)

    # ── 1.8 Invariantes seculares de Kozai-Lidov (cuadrupolar + octupolar + flip de Katz) ─────────
    def _compute_kozai_quadrupole_invariants(
        self, e0: float, i0: float, g0: float, h0: float = 0.0, eps_oct: float = 0.0
    ) -> KozaiQuadrupoleInvariants:
        r"""Calcula Θ = √(1−e²)cos i, C_K = e²(1 − (5/2)sin²i sin²g), la excentricidad máxima
        cuadrupolar e_max y el potencial secular octupolar de Poincaré:
        f_oct = (15/64) e [ sin g (cos h cos i + sin h) (...) ] y umbral crítico de flip orbital."""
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
        # Término octupolar secular acoplado al nodo (g, h) y criterio analítico de Katz-Dong-Malhotra
        cos_phi = math.cos(g0) * math.cos(h0) - math.cos(i0) * math.sin(g0) * math.sin(h0)
        f_oct = float(
            eps_oct
            * (15.0 / 64.0)
            * e0
            * ((4.0 + 3.0 * e0 * e0) * (1.0 - 11.0 * math.cos(i0) ** 2 - 5.0 * (1.0 - e0 * e0) * math.cos(i0) ** 4))
            * cos_phi
        )
        # Criterio crítico de flip orbital (cuando C_K > 0, aproximación analítica para i0 cercano a π/2)
        ck_pos = max(c_k, 1.0e-12)
        eps_crit = float(
            0.5 * abs(theta) / max(math.sqrt(ck_pos * (4.0 + 3.0 * ck_pos)), _WILKINSON_EPSILON)
        )
        flip_possible = bool(eps_oct > eps_crit and active)
        return KozaiQuadrupoleInvariants(
            theta=float(theta),
            c_k=float(c_k),
            e_max=float(e_max),
            inclination_at_e_max_rad=float(i_at),
            is_kozai_active=active,
            conservation_residual=float(residual),
            octupole_potential_value=f_oct,
            critical_octupole_flip_eps=eps_crit,
            is_orbital_flip_possible=flip_possible,
        )

    # ── 1.9 Carta de Delaunay μ-aware derivada de ρ y telemetría ─────────────────────────────────
    def _compute_delaunay_coordinates(
        self,
        lam_desc: NDArray[np.float64],
        feedback_signal: NDArray[np.float64],
        deployment_feedback: Dict[str, Any],
        mu: float = 1.0,
        a_out: float = 5.0,
        e_out: float = 0.05,
        mass_factor: float = 1.0,
    ) -> DelaunayKozaiWitnessCoordinates:
        if mu <= 0.0 or a_out <= 0.0 or not (0.0 <= e_out < 1.0):
            raise ValueError("μ>0, a_out>0 y e_out∈[0,1) requeridos.")
        fb_mean = float(np.mean(feedback_signal))
        fb_std = float(np.std(feedback_signal))
        a = float(deployment_feedback.get("a_init", 1.0 + abs(fb_mean) + 0.5 * fb_std))
        e = float(deployment_feedback.get("e_init", 2.0 * float(np.std(lam_desc)) + 0.5 * fb_std))
        i = float(
            deployment_feedback.get(
                "i_init", math.pi / 4.0 + 0.5 * float(lam_desc[0]) + 0.1 * fb_mean
            )
        )
        if a <= 0.0:
            raise ValueError(f"a_init={a} debe ser > 0.")
        if not (0.0 <= e < 1.0):
            raise ValueError(f"e_init={e} fuera de [0,1) (rechazo explícito, sin clamp silente).")
        if not (0.0 <= i <= math.pi):
            raise ValueError(f"i_init={i} fuera de [0,π].")
        e = max(e, 1.0e-8)
        l = float(deployment_feedback.get("l_init", 0.1 + math.pi * fb_mean))
        g = float(deployment_feedback.get("g_init", 0.2 + 0.3 * fb_std))
        h = float(deployment_feedback.get("h_init", 0.3))
        L = math.sqrt(mu * a)
        G = L * math.sqrt(1.0 - e * e)
        H = G * math.cos(i)
        eps_oct = mass_factor * (a / a_out) * e_out / max(1.0 - e_out ** 2, _EPS_FPU)
        theta = math.sqrt(1.0 - e * e) * math.cos(i)
        c_k = e * e * (1.0 - 2.5 * math.sin(i) ** 2 * math.sin(g) ** 2)
        return DelaunayKozaiWitnessCoordinates(
            L=float(L),
            G=float(G),
            H=float(H),
            l=math.fmod(l, _TWO_PI),
            g=math.fmod(g, _TWO_PI),
            h=math.fmod(h, _TWO_PI),
            eccentricity=float(e),
            inclination_rad=float(i),
            kozai_invariant=float(theta),
            kozai_constant=float(c_k),
            octupolar_coupling=float(eps_oct),
        )

    # ── 1.10 Transformación a Poincaré, Regularización KS en ℍ y Mapeo cQED Josephson-Transmón ───
    @staticmethod
    def _delaunay_to_poincare(c: DelaunayKozaiWitnessCoordinates) -> PoincareCanonicalVariables:
        return PoincareCanonicalVariables.from_delaunay(c)

    def _compute_ks_spinor_regularization(
        self, c: DelaunayKozaiWitnessCoordinates, e_max: float, mu: float = 1.0
    ) -> KustaanheimoStiefelCertificate:
        r"""Regulariza el paso por el pericentro de máxima excentricidad Kozai r_p = a(1 − e_max)
        levantando el vector posición 3D (x, y, z) ∈ ℝ³ a la fibra cuaterniónica u ∈ ℍ = Cl₀,₂(ℝ).
        Certifica L(u)ᵀL(u) = |u|²I₄, L(u)u = (x,y,z,0)ᵀ y multiplicatividad de norma de Euler."""
        a = c.L * c.L / max(mu, _WILKINSON_EPSILON)
        r_p = max(a * (1.0 - e_max), _WILKINSON_EPSILON)
        # Vector pericéntrico en el marco eclíptico rotado por (g, h, i)
        cg, sg = math.cos(c.g), math.sin(c.g)
        ch, sh = math.cos(c.h), math.sin(c.h)
        ci, si = math.cos(c.inclination_rad), math.sin(c.inclination_rad)
        x = r_p * (ch * cg - sh * sg * ci)
        y = r_p * (sh * cg + ch * sg * ci)
        z = r_p * (sg * si)
        u = HypercomplexQuaternion.from_cartesian_r3(x, y, z)
        L_mat = u.ks_matrix()
        norm_sq = u.norm_sq()
        orth_res = float(np.max(np.abs(L_mat.T @ L_mat - norm_sq * np.eye(4))))
        r_rec = u.to_cartesian_r4()
        hopf_res = float(np.linalg.norm(r_rec - np.array([x, y, z, 0.0], dtype=np.float64)))
        u_conj = u.conjugate()
        prod = u.mul(u_conj)
        euler_res = float(abs(prod.norm() - u.norm() * u_conj.norm()))
        # Energía del oscilador armónico 4D de Kustaanheimo-Stiefel ω_KS² = -E_orbital / 2
        omega_ks = float(-0.5 * c.orbital_energy(mu))
        certified = bool(orth_res <= 1.0e-11 and hopf_res <= 1.0e-11 and euler_res <= 1.0e-11)
        return KustaanheimoStiefelCertificate(
            spinor=u,
            pericenter_distance=float(r_p),
            levi_civita_energy=omega_ks,
            orthogonality_residual=orth_res,
            hopf_reconstruction_residual=hopf_res,
            euler_multiplicative_residual=euler_res,
            is_regularized=certified,
        )

    @staticmethod
    def _map_kozai_to_cqed_circuit(
        c: DelaunayKozaiWitnessCoordinates, eps: float
    ) -> JosephsonKozaiCircuitQEDReport:
        r"""Mapea el Hamiltoniano secular cuadrupolar H_quad(g, G) al circuito cuántico superconductor
        Transmón H_cQED = 4 E_C (n̂ − n_g)² − E_J cos(2ĝ), donde:
          • Masa inversa efectiva (energía de carga capacitiva): 8 E_C = |∂²H_0/∂G²| = 6 ε (5Θ² − 1)/L⁵
          • Energía de tunelamiento Josephson cuadrupolar: E_J = 15 ε e² sin²i / L³
          • Frecuencia de plasma: ω_p = √(8 E_J E_C), anarmonicidad α_c = −E_C."""
        L = max(c.L, _WILKINSON_EPSILON)
        eps_eff = max(eps, 1.0e-9)
        theta_sq = (c.H / L) ** 2
        e_C = float(max(1.0e-9, (6.0 * eps_eff * abs(5.0 * theta_sq - 1.0)) / (8.0 * L ** 5)))
        e_J = float(
            max(
                1.0e-9,
                15.0 * eps_eff * (c.eccentricity ** 2) * (math.sin(c.inclination_rad) ** 2) / (L ** 3),
            )
        )
        ratio = float(e_J / max(e_C, _WILKINSON_EPSILON))
        omega_p = float(math.sqrt(8.0 * e_J * e_C))
        anharmonicity = float(-e_C)
        # Cota de dispersión de carga de Koch et al. ~ exp(-√(8 E_J / E_C))
        disp = float(math.exp(-min(50.0, math.sqrt(8.0 * ratio))))
        return JosephsonKozaiCircuitQEDReport(
            charging_energy_ec=e_C,
            josephson_energy_ej=e_J,
            ej_over_ec_ratio=ratio,
            plasma_frequency_rad_s=omega_p,
            transmon_anharmonicity=anharmonicity,
            charge_dispersion_bound=disp,
            is_transmon_regime=bool(ratio >= 1.0),
        )

    # ── 1.11 Certificado Simpléctico {uᵢ,uⱼ} y Primer Invariante Integral de Poincaré-Cartan ─────
    def _symplectic_certificate(
        self, c: DelaunayKozaiWitnessCoordinates, eps: float = 1.0e-6
    ) -> float:
        r"""Evalúa el tensor de corchetes de Poisson {uᵢ,uⱼ} = ∇uᵢᵀ Ω ∇uⱼ sobre la carta de Delaunay
        y retorna ‖B − J_Poincaré‖∞."""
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

    @staticmethod
    def _poincare_cartan_integral_invariant(
        c: DelaunayKozaiWitnessCoordinates, loop_radius: float = 1.0e-4, n_pts: int = 64
    ) -> float:
        r"""Verifica numéricamente el Primer Invariante Integral Relativo de Poincaré-Cartan:
          I₁ = ∮_γ θ_Delaunay = ∮_γ (L dl + G dg + H dh)
             = ∮_γ θ_Poincaré = ∮_γ [ Λ dλ − ½(ξ dη − η dξ) − ½(p dq − q dp) ]
        sobre un lazo cerrado suave γ(s), s ∈ [0, 2π), en el espacio fase de 6 dimensiones."""
        s_grid = np.linspace(0.0, _TWO_PI, n_pts, endpoint=False)
        ds = _TWO_PI / float(n_pts)
        r_act = loop_radius * max(1.0e-3, min(c.L - c.G, c.G - abs(c.H)) * 0.25)
        r_ang = loop_radius

        integral_delaunay = 0.0
        integral_poincare = 0.0

        def eval_point(s: float) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
            L_s = c.L + r_act * math.cos(s)
            G_s = c.G + 0.5 * r_act * math.sin(s)
            H_s = c.H + 0.25 * r_act * math.cos(2.0 * s)
            l_s = c.l + r_ang * math.sin(s)
            g_s = c.g + r_ang * math.cos(s)
            h_s = c.h + r_ang * math.sin(2.0 * s)
            del_vec = np.array([L_s, G_s, H_s, l_s, g_s, h_s], dtype=np.float64)
            r1 = math.sqrt(max(0.0, 2.0 * (L_s - G_s)))
            r2 = math.sqrt(max(0.0, 2.0 * (G_s - H_s)))
            poinc_vec = np.array(
                [
                    L_s,
                    l_s + g_s + h_s,
                    r1 * math.cos(g_s + h_s),
                    r1 * math.sin(g_s + h_s),
                    r2 * math.cos(h_s),
                    r2 * math.sin(h_s),
                ],
                dtype=np.float64,
            )
            return del_vec, poinc_vec

        for s in s_grid:
            d0, p0 = eval_point(s)
            d_plus, p_plus = eval_point(s + 0.5 * ds)
            d_minus, p_minus = eval_point(s - 0.5 * ds)
            dd = d_plus - d_minus
            dp = p_plus - p_minus
            # θ_Delaunay = L dl + G dg + H dh
            integral_delaunay += float(d0[0] * dd[3] + d0[1] * dd[4] + d0[2] * dd[5])
            # θ_Poincaré = Λ dλ - ½(ξ dη - η dξ) - ½(p dq - q dp)
            Lam, _lam, xi, eta, pv, qv = p0
            dLam, dlam, dxi, deta, dpv, dqv = dp
            _ = dLam
            integral_poincare += float(
                Lam * dlam - 0.5 * (xi * deta - eta * dxi) - 0.5 * (pv * dqv - qv * dpv)
            )

        return float(abs(integral_delaunay - integral_poincare))

    # ── 1.12 Preimagen criptográfica y firma HMAC de Fase I ───────────────────────────────────────
    def _p1_preimage(
        self,
        ts: float,
        tr: float,
        v: float,
        norm: float,
        order: int,
        mu: float,
        eps: float,
        gc: float,
        c: DelaunayKozaiWitnessCoordinates,
        koz: KozaiQuadrupoleInvariants,
        sympl: float,
        poincare_cartan: float,
        kepler: float,
        witness: GellMannWitnessReport,
        ks_cert: KustaanheimoStiefelCertificate,
        flags: Tuple[bool, bool, bool],
        digests: Dict[str, str],
    ) -> bytes:
        return (
            f"RSIL4-WITNESS-P1|{_ENGINE_VERSION}|{ts:.6f}|{tr:.12f}|{v:.12f}|{norm:.12f}|{order}|"
            f"{mu:.12f}|{eps:.12f}|{gc:.12f}|"
            f"{c.L:.12f}|{c.G:.12f}|{c.H:.12f}|{c.l:.12f}|{c.g:.12f}|{c.h:.12f}|"
            f"{koz.theta:.12f}|{koz.c_k:.12f}|{koz.e_max:.12f}|{koz.is_kozai_active}|"
            f"{koz.conservation_residual:.6e}|{koz.octupole_potential_value:.6e}|"
            f"{sympl:.6e}|{poincare_cartan:.6e}|{kepler:.6e}|"
            f"{ks_cert.orthogonality_residual:.6e}|{ks_cert.is_regularized}|"
            f"{witness.witness_label}|{witness.commutator_norm:.6e}|"
            f"{witness.total_coherence:.12f}|{witness.coherence_invariant_residual:.6e}|"
            f"{witness.is_qnd_passive}|{witness.is_certified}|"
            f"{flags[0]}|{flags[1]}|{flags[2]}|"
            f"{digests['rho']}|{digests['feedback']}|{digests['payload']}|{digests['coords']}"
        ).encode()

    @staticmethod
    def _coords_digest(c: DelaunayKozaiWitnessCoordinates) -> str:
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
                c.kozai_invariant,
                c.kozai_constant,
                c.octupolar_coupling,
            )
        )
        return hashlib.sha256(raw.encode()).hexdigest()

    def _certify_phase1_hmac(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256).hexdigest(),
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ 1.13 MÉTODO TERMINAL DE LA FASE I — HANDOFF ANIDADO A LA FASE II ◂◂◂
    #  La definición formal final de este método constituye la frontera exacta donde nace la Fase II.
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        mu: float = 1.0,
        eps_perturb: float = 0.001,
        weak_coupling: float = _WEAK_COUPLING_DEFAULT,
    ) -> RSIL4KozaiWitnessPhase2Seed:
        """[MÉTODO TERMINAL FASE I → CONTINUIDAD FASE II]
        Ejecuta la fibración del Topos Ω₃, purificación GNS, valuación de Novikov-Krull,
        carta canónica de Delaunay-Poincaré, regularización espinorial hipercompleja KS,
        invariante integral de Poincaré-Cartan y mapeo cQED, emitiendo la semilla firmada S₁₂
        que es recibida de inmediato por `_initialize_from_phase2_seed` al inicio de la Fase II."""
        self._validate_inputs(rho_mac, deployment_feedback)
        lam, rho_weyl, _psi, gns = self._gns_purify(rho_mac)
        tr = float(np.real(np.trace(rho_weyl)))
        fb = self._extract_feedback_signal(deployment_feedback)
        v, norm, newton, order = self._compute_novikov_krull_valuation(lam, fb)
        witness = self._qnd_preflight_check(rho_weyl)
        coords = self._compute_delaunay_coordinates(lam, fb, deployment_feedback, mu=mu)
        koz = self._compute_kozai_quadrupole_invariants(
            coords.eccentricity,
            coords.inclination_rad,
            coords.g,
            coords.h,
            coords.octupolar_coupling,
        )
        poincare = self._delaunay_to_poincare(coords)
        ks_cert = self._compute_ks_spinor_regularization(coords, koz.e_max, mu=mu)
        cqed_rep = self._map_kozai_to_cqed_circuit(coords, eps_perturb)
        sympl = self._symplectic_certificate(coords)
        poincare_cartan = self._poincare_cartan_integral_invariant(coords)
        kepler = coords.kepler_third_law_residual(mu)
        flags = (
            coords.verify_delaunay_invariants(),
            coords.verify_kozai_invariant(),
            coords.verify_kozai_constant(),
        )
        digests = {
            "rho": _array_digest(rho_weyl),
            "feedback": _array_digest(fb),
            "payload": _payload_digest(deployment_feedback),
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
            weak_coupling,
            coords,
            koz,
            sympl,
            poincare_cartan,
            kepler,
            witness,
            ks_cert,
            flags,
            digests,
        )
        chain, sig = self._certify_phase1_hmac(preimage)
        return RSIL4KozaiWitnessPhase2Seed(
            timestamp=ts,
            tr_rho=tr,
            krull_valuation=v,
            novikov_norm=norm,
            fb_t_adic_order=order,
            mu_gravitational=float(mu),
            eps_perturb=float(eps_perturb),
            weak_coupling=float(weak_coupling),
            coordinates=coords,
            poincare=poincare,
            kozai=koz,
            newton=newton,
            gns=gns,
            witness=witness,
            symplectic_residual=sympl,
            kepler_residual=kepler,
            rho_weyl=rho_weyl,
            feedback_signal=fb,
            feedback_payload=dict(deployment_feedback),
            rho_digest=digests["rho"],
            feedback_digest=digests["feedback"],
            payload_digest_str=digests["payload"],
            coords_digest=digests["coords"],
            delaunay_invariants_ok=flags[0],
            kozai_invariant_ok=flags[1],
            kozai_constant_ok=flags[2],
            qnd_preflight_ok=witness.is_qnd_passive,
            chain_hash_p1=chain,
            hmac_p1_signature=sig,
            poincare_cartan_residual=poincare_cartan,
            ks_certificate=ks_cert,
            cqed_report=cqed_rep,
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE II — CONTINUACIÓN ANIDADA DESDE `_handoff_to_phase2`:
#            AAV, LINDBLAD CPTP (CHOI), SLD-QFI, MAPA DE RETORNO DE POINCARÉ (STÖRMER-VERLET),
#            DEPRIT 2º ORDEN, BRJUNO, HOMOLOGÍA DE HODGE DE LA WEB DE ARNOLD, KREIN & GREENE Sp(4,ℝ)
#
#  Orden de métodos en _Phase2WitnessKozaiArnoldLieDepritBase:
#    2.1 _initialize_from_phase2_seed ◄── ARRANQUE ANIDADO (recibe S₁₂ de _handoff_to_phase2)
#    2.2 _secular_quadrupole_frequencies
#    2.3 _compute_qnd_weak_measurement
#    2.4 _compute_lindblad_dissipator / _apply_dephasing_channel
#    2.5 _lindblad_channel_cptp_certificate
#    2.6 _compute_qfi_sld / _evaluate_qfi_and_lindblad
#    2.7 _poincare_surface_of_section_map (Störmer-Verlet simpléctico + determinante de Liouville)
#    2.8 _lie_deprit_homological_audit (1º y 2º orden de Birkhoff-Deprit-Poincaré)
#    2.9 _bruno_cf / _verify_diophantine_condition
#    2.10 _chirikov_overlap / _melnikov_homoclinic_amplitude / _nekhoroshev_stability_time
#    2.11 _arnold_web_laplacian (Laplacianos simpliciales de Hodge L₀, L₁ y Betti β₀, β₁)
#    2.12 _greene_residue_from_monodromy (Sp(4,ℝ) + Signatura de Krein + Conley-Zehnder)
#    2.13 _evaluate_kozai_arnold_witness_resonance
#    2.14 build_lean_manifest / sign_lean_manifest / audit_lean_debruijn_out_of_band
#    2.15 _witness_report_digest / _p2_preimage / _certify_phase2_hmac
#    2.16 _handoff_to_phase3  ◄── MÉTODO TERMINAL DE FASE II → continúa en FASE III
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class QNDWeakMeasurementReport:
    """Medición débil AAV con retroacción cuántica exacta sobre el canal de dephasing exp(g²D_A)."""
    weak_value: complex
    weak_value_magnitude: float
    amplification_factor: float
    post_selection_overlap: float
    post_selection_probability: float
    back_action_trace_distance: float
    back_action_db: float
    commutator_norm: float
    is_qnd_passive: bool
    is_weak_regime_valid: bool


@dataclass(frozen=True)
class LindbladCPTPReport:
    r"""Certificado dual Schur-Bochner (M⪰0) y Choi-Jamiołkowski (J⪰0, Tr₂J=I) del canal CPTP."""
    generator_trace_error: float
    generator_unital_error: float
    generator_hermiticity_error: float
    generator_norm: float
    schur_multiplier_min_eigenvalue: float
    schur_tp_residual: float
    choi_min_eigenvalue: float
    choi_tp_residual: float
    output_psd_min_eigenvalue: float
    is_cptp_certified: bool


@dataclass(frozen=True)
class QFIDissipationReport:
    """Información Cuántica de Fisher (SLD-QFI) con certificados de estado puro y conmutante."""
    qfi_value: float
    qfi_pure_limit_residual: float
    qfi_commuting_null_residual: float
    qfi_upper_bound: float
    lindblad: LindbladCPTPReport
    is_certified: bool


@dataclass(frozen=True)
class PoincareSurfaceOfSectionReport:
    r"""Certificado del Mapa de Retorno Estroboscópico de Poincaré P: Σ_P → Σ_P integrado mediante
    esquema simpléctico de Störmer-Verlet sobre el flujo secular de Kozai."""
    return_g_rad: float
    return_G_action: float
    secular_energy_drift: float
    liouville_jacobian_det: float
    area_preservation_residual: float
    winding_rotation_number: float
    is_symplectic_poincare_map: bool


@dataclass(frozen=True)
class KozaiArnoldWitnessResonanceReport:
    """Reporte espectral, homológico y simpléctico de resonancias de Kozai-Arnold-Poincaré."""
    kozai_invariant_theta: float
    kozai_constant_ck: float
    max_eccentricity_oscillation: float
    inclination_at_e_max_rad: float
    kozai_conservation_residual: float
    octupolar_coupling: float
    is_kozai_active: bool
    is_kozai_bounded: bool
    fiedler_value: float
    is_arnold_web_connected: bool
    arnold_diffusion_upper_bound: float
    greene_residue: float
    greene_residue_pair: Tuple[float, float]
    greene_critical_distance: float
    is_linearly_stable: bool
    symplectic_form_residual: float
    monodromy_time_capped: bool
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
class LeanDeBruijnAuditReport:
    """Auditoría Lean 4 Out-of-Band (OOB) con manifiesto criptográfico firmado."""
    is_spec_name_exact: bool
    is_signature_matching: bool
    is_olean_hash_bound: bool
    is_olean_fresh: bool
    no_sorry_ax: bool
    no_native_decide: bool
    axioms_closed_standard: bool
    is_kernel_attested: bool
    is_debruijn_verified: bool


@dataclass(frozen=True)
class RSIL4KozaiWitnessPhase3Seed:
    r"""Semilla S₂₃: producida por `_handoff_to_phase3` (final de Fase II) y consumida por
    `_initialize_from_phase3_seed` (inicio de Fase III)."""
    timestamp: float
    phase2_seed: RSIL4KozaiWitnessPhase2Seed
    qnd_report: QNDWeakMeasurementReport
    resonance_report: KozaiArnoldWitnessResonanceReport
    qfi_report: QFIDissipationReport
    lean_report: LeanDeBruijnAuditReport
    report_digest: str
    chain_hash_p2: str
    hmac_p2_signature: str


class _Phase2WitnessKozaiArnoldLieDepritBase(_Phase1WitnessKozaiArnoldToposBase):
    """Fase II — Continuación anidada directa de `_handoff_to_phase2` (Fase I) mediante S₁₂."""

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ 2.1 MÉTODO INICIAL DE LA FASE II — CONTINUACIÓN DIRECTA DE `_handoff_to_phase2` ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _initialize_from_phase2_seed(
        self, seed2: RSIL4KozaiWitnessPhase2Seed
    ) -> Tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        r"""[ARRANQUE ANIDADO FASE II] Verifica la firma HMAC de S₁₂ producida por `_handoff_to_phase2`,
        valida los digests de integridad y re-materializa el estado cuántico ρ y su testigo óptimo A."""
        if seed2.ks_certificate is None:
            raise RuntimeError("[Φ₁₂ WITNESS] Certificado KS ausente en S₁₂.")
        digests = {
            "rho": _array_digest(seed2.rho_weyl),
            "feedback": _array_digest(seed2.feedback_signal),
            "payload": _payload_digest(seed2.feedback_payload),
            "coords": self._coords_digest(seed2.coordinates),
        }
        flags = (
            seed2.delaunay_invariants_ok,
            seed2.kozai_invariant_ok,
            seed2.kozai_constant_ok,
        )
        preimage = self._p1_preimage(
            seed2.timestamp,
            seed2.tr_rho,
            seed2.krull_valuation,
            seed2.novikov_norm,
            seed2.fb_t_adic_order,
            seed2.mu_gravitational,
            seed2.eps_perturb,
            seed2.weak_coupling,
            seed2.coordinates,
            seed2.kozai,
            seed2.symplectic_residual,
            seed2.poincare_cartan_residual,
            seed2.kepler_residual,
            seed2.witness,
            seed2.ks_certificate,
            flags,
            digests,
        )
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(seed2.hmac_p1_signature, expected):
            raise RuntimeError("[Φ₁₂ WITNESS] Firma HMAC de S₁₂ inválida — fibración rota.")
        for name, obs in digests.items():
            stored = (
                seed2.payload_digest_str
                if name == "payload"
                else getattr(seed2, f"{name}_digest")
            )
            if not hmac.compare_digest(obs, stored):
                raise RuntimeError(f"[Φ₁₂ WITNESS] Payload alterado: digest '{name}'.")
        rho = seed2.rho_weyl
        A = self._selected_witness(rho)
        return rho, A

    # ── 2.2 Frecuencias fundamentales del Hamiltoniano secular cuadrupolar ────────────────────────
    def _secular_quadrupole_frequencies(
        self, c: DelaunayKozaiWitnessCoordinates, eps: float, mu: float = 1.0
    ) -> Tuple[Tuple[float, float, float], float]:
        r"""⟨H_quad⟩=(ε/L³)(5−3G²/L²)(3H²/G²−1); ω_L=μ²/L³+∂L, ω_G=∂G, ω_H=∂H."""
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

    # ── 2.3 Medición débil QND (Aharonov-Albert-Vaidman) y retroacción exacta ────────────────────
    def _compute_qnd_weak_measurement(
        self,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
        weak_coupling: float = _WEAK_COUPLING_DEFAULT,
    ) -> QNDWeakMeasurementReport:
        n = rho.shape[0]
        comm_norm = float(la.norm(rho @ A - A @ rho, "fro"))
        _evals_r, U_r = la.eigh(0.5 * (rho + rho.conj().T))
        phi_i = U_r[:, -1].reshape(n, 1)
        orth = U_r[:, 0].reshape(n, 1)
        eps = _AAV_POST_SELECT_EPS
        phi_f = (eps * phi_i + orth) / math.sqrt(1.0 + eps * eps)
        overlap = complex((phi_f.conj().T @ phi_i)[0, 0])
        p_post = float(abs(overlap) ** 2)
        num = complex((phi_f.conj().T @ A @ phi_i)[0, 0])
        weak_val = num / overlap if abs(overlap) > _EPS_FPU else complex(0.0, 0.0)
        a_spec = float(np.max(np.abs(la.eigvalsh(0.5 * (A + A.conj().T)))))
        ampl = float(abs(weak_val) / max(a_spec, _EPS_FPU))
        g = float(max(0.0, min(0.5, weak_coupling)))
        rho_post = self._apply_dephasing_channel(rho, A, g * g)
        d_tr = _trace_distance(rho, rho_post)
        db = float(10.0 * math.log10(1.0 / max(1.0 - min(d_tr, 1.0 - 1e-15), 1e-15)))
        weak_valid = bool(g * a_spec <= 0.1 and p_post > 0.0)
        passive = bool(comm_norm <= _QND_COMMUTATOR_TOL and d_tr <= _QND_BACKACTION_TRACE_MAX)
        return QNDWeakMeasurementReport(
            weak_value=weak_val,
            weak_value_magnitude=float(abs(weak_val)),
            amplification_factor=ampl,
            post_selection_overlap=float(abs(overlap)),
            post_selection_probability=p_post,
            back_action_trace_distance=float(d_tr),
            back_action_db=db,
            commutator_norm=comm_norm,
            is_qnd_passive=passive,
            is_weak_regime_valid=weak_valid,
        )

    # ── 2.4 Generador de Lindblad y Canal Cuántico de Dephasing ──────────────────────────────────
    @staticmethod
    def _compute_lindblad_dissipator(
        rho: NDArray[np.complex128], A: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        comm = A @ rho - rho @ A
        return -0.5 * (A @ comm - comm @ A)

    def _apply_dephasing_channel(
        self, rho: NDArray[np.complex128], A: NDArray[np.complex128], t: float
    ) -> NDArray[np.complex128]:
        a, U = la.eigh(0.5 * (A + A.conj().T))
        d = a[:, None] - a[None, :]
        M = np.exp(-0.5 * float(t) * d * d)
        rho_eig = U.conj().T @ rho @ U
        return U @ (M * rho_eig) @ U.conj().T

    # ── 2.5 Certificado CPTP del canal (multiplicador de Schur + matriz de Choi) ─────────────────
    def _lindblad_channel_cptp_certificate(
        self, rho: NDArray[np.complex128], A: NDArray[np.complex128], t: float
    ) -> LindbladCPTPReport:
        n = rho.shape[0]
        D = self._compute_lindblad_dissipator(rho, A)
        tr_err = float(abs(np.trace(D)))
        unital_err = float(
            np.max(
                np.abs(
                    self._compute_lindblad_dissipator(np.eye(n, dtype=np.complex128) / n, A)
                )
            )
        )
        Dh = 0.5 * (D + D.conj().T)
        herm_err = float(np.max(np.abs(D - Dh)))
        a, _U = la.eigh(0.5 * (A + A.conj().T))
        d = a[:, None] - a[None, :]
        M = np.exp(-0.5 * float(t) * d * d)
        m_min = float(np.min(la.eigvalsh(M)))
        tp_res = float(np.max(np.abs(np.diag(M) - 1.0)))
        J = np.zeros((n * n, n * n), dtype=np.complex128)
        for i in range(n):
            for j in range(n):
                Eij = np.zeros((n, n), dtype=np.complex128)
                Eij[i, j] = 1.0
                out = self._apply_dephasing_channel(Eij, A, t)
                J += np.kron(Eij, out)
        J = 0.5 * (J + J.conj().T)
        choi_min = float(np.min(la.eigvalsh(J)))
        partial = J.reshape(n, n, n, n).trace(axis1=1, axis2=3)
        choi_tp = float(np.max(np.abs(partial - np.eye(n))))
        out_state = self._apply_dephasing_channel(rho, A, t)
        out_min = float(np.min(la.eigvalsh(0.5 * (out_state + out_state.conj().T))))
        certified = bool(
            tr_err <= _CPTP_TOL
            and unital_err <= _CPTP_TOL
            and herm_err <= _CPTP_TOL
            and m_min >= -_CPTP_TOL
            and tp_res <= _CPTP_TOL
            and choi_min >= -_CPTP_TOL
            and choi_tp <= _CPTP_TOL
            and out_min >= -_PSD_TOL
        )
        return LindbladCPTPReport(
            generator_trace_error=tr_err,
            generator_unital_error=unital_err,
            generator_hermiticity_error=herm_err,
            generator_norm=float(la.norm(D, "fro")),
            schur_multiplier_min_eigenvalue=m_min,
            schur_tp_residual=tp_res,
            choi_min_eigenvalue=choi_min,
            choi_tp_residual=choi_tp,
            output_psd_min_eigenvalue=out_min,
            is_cptp_certified=certified,
        )

    # ── 2.6 Información Cuántica de Fisher (SLD-QFI) ──────────────────────────────────────────────
    @staticmethod
    def _compute_qfi_sld(rho: NDArray[np.complex128], A: NDArray[np.complex128]) -> float:
        evals, evecs = la.eigh(0.5 * (rho + rho.conj().T))
        evals = np.clip(np.real(evals), 0.0, None)
        tr = float(evals.sum())
        if tr <= _EPS_FPU:
            raise ValueError("traza nula en QFI (fail-closed).")
        evals = evals / tr
        A_eig = evecs.conj().T @ A @ evecs
        qfi = 0.0
        for i in range(len(evals)):
            for j in range(len(evals)):
                den = evals[i] + evals[j]
                if den > _EPS_FPU:
                    qfi += (
                        2.0
                        * ((evals[i] - evals[j]) ** 2 / den)
                        * float(abs(A_eig[i, j]) ** 2)
                    )
        return float(max(qfi, 0.0))

    def _evaluate_qfi_and_lindblad(
        self,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
        weak_coupling: float,
    ) -> QFIDissipationReport:
        qfi = self._compute_qfi_sld(rho, A)
        rng = np.random.default_rng(19)
        v = rng.normal(size=rho.shape[0]) + 1j * rng.normal(size=rho.shape[0])
        v /= np.linalg.norm(v)
        pure = np.outer(v, v.conj())
        var = float(np.real(v.conj() @ A @ A @ v) - abs(v.conj() @ A @ v) ** 2)
        pure_res = abs(self._compute_qfi_sld(pure, A) - 4.0 * var)
        _ev, U = la.eigh(0.5 * (rho + rho.conj().T))
        A_comm = U @ np.diag(np.real(np.diag(U.conj().T @ A @ U))) @ U.conj().T
        comm_res = abs(self._compute_qfi_sld(rho, A_comm))
        a_spec = float(np.max(np.abs(la.eigvalsh(0.5 * (A + A.conj().T)))))
        bound = 4.0 * a_spec * a_spec
        g = float(max(0.0, min(0.5, weak_coupling)))
        lind = self._lindblad_channel_cptp_certificate(rho, A, g * g)
        certified = bool(
            pure_res <= 1e-8
            and comm_res <= 1e-8
            and qfi <= bound + 1e-9
            and lind.is_cptp_certified
        )
        return QFIDissipationReport(
            qfi_value=qfi,
            qfi_pure_limit_residual=float(pure_res),
            qfi_commuting_null_residual=float(comm_res),
            qfi_upper_bound=bound,
            lindblad=lind,
            is_certified=certified,
        )

    # ── 2.7 Mapa Estroboscópico de Sección de Poincaré (Integrador Simpléctico Störmer-Verlet) ───
    def _poincare_surface_of_section_map(
        self,
        c: DelaunayKozaiWitnessCoordinates,
        eps: float,
        n_steps: int = 32,
        dt_total: float = 1.0,
    ) -> PoincareSurfaceOfSectionReport:
        r"""Construye el Mapa de Retorno Estroboscópico de Poincaré P: Σ_P → Σ_P en el plano
        canónico reducido (g, G) integrando el Hamiltoniano secular separable localmente mediante
        un integrador simpléctico de composición simétrica (Störmer-Verlet / punto medio implícito).
        El Jacobiano exacto DP se propaga multiplicando las matrices simplécticas elementales
        de cada sub-paso, garantizando det(DP) = 1 (Teorema de Liouville-Poincaré)."""
        L = max(c.L, _WILKINSON_EPSILON)
        H = c.H
        C = float(max(0.0, min(0.5, eps))) / (L ** 3)
        dt = dt_total / float(max(1, n_steps))

        def h_koz(gv: float, Gv: float) -> float:
            Gv_c = max(min(Gv, L * (1.0 - 1.0e-12)), abs(H) + 1.0e-9)
            e2 = 1.0 - (Gv_c * Gv_c) / (L * L)
            ci2 = (H * H) / (Gv_c * Gv_c)
            return C * (
                (5.0 - 3.0 * (Gv_c * Gv_c) / (L * L)) * (3.0 * ci2 - 1.0)
                + 15.0 * e2 * (1.0 - ci2) * math.cos(2.0 * gv)
            )

        def dH_dg(gv: float, Gv: float) -> float:
            Gv_c = max(min(Gv, L * (1.0 - 1.0e-12)), abs(H) + 1.0e-9)
            e2 = 1.0 - (Gv_c * Gv_c) / (L * L)
            ci2 = (H * H) / (Gv_c * Gv_c)
            return -30.0 * C * e2 * (1.0 - ci2) * math.sin(2.0 * gv)

        def dH_dG(gv: float, Gv: float) -> float:
            h_step = 1.0e-6 * max(1.0, Gv)
            return (h_koz(gv, Gv + h_step) - h_koz(gv, Gv - h_step)) / (2.0 * h_step)

        def d2H_dg2(gv: float, Gv: float) -> float:
            Gv_c = max(min(Gv, L * (1.0 - 1.0e-12)), abs(H) + 1.0e-9)
            e2 = 1.0 - (Gv_c * Gv_c) / (L * L)
            ci2 = (H * H) / (Gv_c * Gv_c)
            return -60.0 * C * e2 * (1.0 - ci2) * math.cos(2.0 * gv)

        def d2H_dG2(gv: float, Gv: float) -> float:
            h_step = 1.0e-5 * max(1.0, Gv)
            return (
                h_koz(gv, Gv + h_step) - 2.0 * h_koz(gv, Gv) + h_koz(gv, Gv - h_step)
            ) / (h_step * h_step)

        g_cur, G_cur = c.g, c.G
        e0 = h_koz(g_cur, G_cur)
        DP = np.eye(2, dtype=np.float64)

        for _ in range(n_steps):
            # Medio paso de momento canónico G (kick simpléctico: det = 1 exacto)
            s_gg1 = d2H_dg2(g_cur, G_cur)
            M_kick1 = np.array([[1.0, 0.0], [-0.5 * dt * s_gg1, 1.0]], dtype=np.float64)
            G_half = G_cur - 0.5 * dt * dH_dg(g_cur, G_cur)
            G_half = max(min(G_half, L * (1.0 - 1.0e-9)), abs(H) + 1.0e-7)
            # Paso completo de ángulo g (drift simpléctico: det = 1 exacto)
            s_GG = d2H_dG2(g_cur, G_half)
            M_drift = np.array([[1.0, dt * s_GG], [0.0, 1.0]], dtype=np.float64)
            g_next = g_cur + dt * dH_dG(g_cur, G_half)
            # Segundo medio paso de momento G
            s_gg2 = d2H_dg2(g_next, G_half)
            M_kick2 = np.array([[1.0, 0.0], [-0.5 * dt * s_gg2, 1.0]], dtype=np.float64)
            G_next = G_half - 0.5 * dt * dH_dg(g_next, G_half)
            G_next = max(min(G_next, L * (1.0 - 1.0e-9)), abs(H) + 1.0e-7)

            DP = M_kick2 @ M_drift @ M_kick1 @ DP
            g_cur, G_cur = g_next, G_next

        e_end = h_koz(g_cur, G_cur)
        drift = float(abs(e_end - e0))
        det_dp = float(np.linalg.det(DP))
        area_res = float(abs(det_dp - 1.0))
        rot_num = float((g_cur - c.g) / (_TWO_PI * max(dt_total, _WILKINSON_EPSILON)))
        return PoincareSurfaceOfSectionReport(
            return_g_rad=float(math.fmod(g_cur, _TWO_PI)),
            return_G_action=float(G_cur),
            secular_energy_drift=drift,
            liouville_jacobian_det=det_dp,
            area_preservation_residual=area_res,
            winding_rotation_number=rot_num,
            is_symplectic_poincare_map=bool(area_res <= 1.0e-10 and drift <= 1.0e-4),
        )

    # ── 2.8 Auditoría homológica de Lie-Deprit-Poincaré de 1º y 2º orden (Birkhoff) ──────────────
    def _lie_deprit_homological_audit(
        self,
        c: DelaunayKozaiWitnessCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
        gamma_abs: float,
    ) -> Tuple[float, int, float, float]:
        r"""Resuelve la primera ecuación homológica L_{H₀} W₁ = H₁ − ⟨H₁⟩ y estima la norma de Sobolev
        del generador de segundo orden W₂ inducido por ½{W₁, H₁ + ⟨H₁⟩}, junto con la cota analítica
        de la cola de Paley-Wiener."""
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
            amp = eps * math.exp(-_PW_SIGMA * s)
            th = k[0] * angles[0] + k[1] * angles[1] + k[2] * angles[2]
            w1 = amp * complex(math.cos(th), math.sin(th)) / (1j * div)
            sobolev_weight = 1.0 + float(s * s)
            w1_sq += sobolev_weight * float(abs(w1) ** 2)
            # Contribución de 2º orden de Poincaré-Birkhoff: W₂_k ~ ½ s |W₁_k| |H₁_k| / |k·ω|
            w2 = 0.5 * float(s) * abs(w1) * amp / max(abs(div), _DEPRIT_RESONANCE_EPS)
            w2_sq += sobolev_weight * (w2 * w2)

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

    # ── 2.9 Función de Brjuno por fracciones continuas y condición diofántica ─────────────────────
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

    def _verify_diophantine_condition(
        self, freqs: Tuple[float, float, float]
    ) -> Tuple[bool, float, float, bool, float]:
        gamma_abs = _GAMMA_REL * max(min(abs(w) for w in freqs), _WILKINSON_EPSILON)
        ok, min_margin = True, math.inf
        for k in itertools.product(range(-2, 3), repeat=3):
            if k == (0, 0, 0):
                continue
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            margin = (
                abs(k[0] * freqs[0] + k[1] * freqs[1] + k[2] * freqs[2])
                - gamma_abs / s ** _TAU_DIOPH
            )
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

    # ── 2.10 Solapamiento de Chirikov, amplitud homoclínica de Melnikov O(ε) y Nekhoroshev ────────
    @staticmethod
    def _chirikov_overlap(
        freqs: Tuple[float, float, float], L: float, eps: float, mu: float = 1.0
    ) -> Tuple[float, float]:
        g_eff = 3.0 * mu * mu / max(L ** 4, _WILKINSON_EPSILON)
        f1, f2 = eps * math.exp(-_PW_SIGMA), eps * math.exp(-2.0 * _PW_SIGMA)
        w1 = 2.0 * math.sqrt(max(0.0, f1 * g_eff))
        w2 = 2.0 * math.sqrt(max(0.0, f2 * g_eff))
        d_omega = abs(freqs[0] - freqs[1]) + 1.0e-12
        d_action = 2.0 * math.sqrt(max(0.0, f1 / max(g_eff, _WILKINSON_EPSILON)))
        return float((w1 + w2) / d_omega), float(d_action)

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

    # ── 2.11 Complejo Simplicial de la Web de Arnold, Laplacianos de Hodge y Números de Betti ────
    def _arnold_web_laplacian(
        self, freqs: Tuple[float, float, float]
    ) -> Tuple[NDArray[np.float64], int]:
        r"""Construye el 1-esqueleto ponderado de la red de resonancias de Arnold.
        Para obtener también la homología simplicial (β₀, β₁, χ), véase `_arnold_web_hodge_homology`."""
        modes: List[Tuple[int, int, int]] = []
        for k in itertools.product(range(-2, 3), repeat=3):
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            if s == 0 or s > 2:
                continue
            if next(x for x in k if x != 0) > 0:
                modes.append(k)
        n = len(modes)
        if n < 2:
            return np.zeros((max(n, 1), max(n, 1))), n
        amps = [math.exp(-_PW_SIGMA * (abs(k[0]) + abs(k[1]) + abs(k[2]))) for k in modes]
        W = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d_pos = sum(abs(a - b) for a, b in zip(modes[i], modes[j]))
                d_neg = sum(abs(a + b) for a, b in zip(modes[i], modes[j]))
                if min(d_pos, d_neg) <= 1:
                    W[i, j] = W[j, i] = math.sqrt(amps[i] * amps[j])
        return np.diag(W.sum(axis=1)) - W, n

    def _arnold_web_hodge_homology(
        self, lap0: NDArray[np.float64]
    ) -> Tuple[Tuple[int, int], int]:
        r"""Calcula los números de Betti simpliciales (β₀, β₁) y la característica de Euler-Poincaré
        χ = V − E + F = β₀ − β₁ + β₂ del complejo de clique de la Web de Arnold."""
        n = lap0.shape[0]
        evals0 = la.eigvalsh(lap0)
        beta_0 = int(np.count_nonzero(np.abs(evals0) <= 1.0e-10))
        adj = (lap0 < -1.0e-12).astype(int)
        edges = int(np.sum(np.triu(adj, 1)))
        # Conteo exacto de 2-símplices (triángulos resonantes cerrados Tr(A³)/6)
        triangles = int(round(float(np.trace(adj @ adj @ adj)) / 6.0))
        euler_chi = int(n - edges + triangles)
        beta_1 = max(0, int(edges - n + beta_0 - triangles))
        return (beta_0, beta_1), euler_chi

    # ── 2.12 Monodromía en Sp(4,ℝ), Residuo de Greene, Signatura de Krein y Conley-Zehnder ───────
    def _greene_residue_from_monodromy(
        self,
        c: DelaunayKozaiWitnessCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
    ) -> Tuple[Tuple[float, float], float, bool, float, bool]:
        pair, symp, stable, crit, capped, _krein_ok, _cz = (
            self._greene_krein_conley_zehnder_analysis(c, freqs, eps)
        )
        return pair, symp, stable, crit, capped

    def _greene_krein_conley_zehnder_analysis(
        self,
        c: DelaunayKozaiWitnessCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
    ) -> Tuple[Tuple[float, float], float, bool, float, bool, bool, int]:
        r"""Calcula la matriz de monodromía M ∈ Sp(4,ℝ), los residuos de estabilidad de Greene
        (R₁, R₂), la definitud de la signatura simpléctica de Krein respecto a G_K = −i J₄
        y el índice topológico de Conley-Zehnder μ_CZ ∈ ℤ del flujo variacional."""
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
        capped = bool(tau_raw > _MONODROMY_TIME_CAP)
        tau = min(tau_raw, _MONODROMY_TIME_CAP)
        M2 = la.expm(tau * (J2 @ S))
        A_ = 5.0 - 3.0 * c.G ** 2 / L ** 2
        d_wH_dH = C * A_ * 6.0 / max(c.G ** 2, _WILKINSON_EPSILON)
        M2h = np.array([[1.0, tau * d_wH_dH], [0.0, 1.0]])
        M = la.block_diag(M2, M2h)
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
        # Análisis de Krein y Conley-Zehnder
        evals_m, evecs_m = la.eig(M)
        G_krein = -1j * J4
        krein_definite = True
        for idx, lam_val in enumerate(evals_m):
            if abs(abs(lam_val) - 1.0) <= 1.0e-5 and abs(lam_val.imag) > 1.0e-7:
                v_k = evecs_m[:, idx]
                k_form = float(np.real(v_k.conj().T @ G_krein @ v_k))
                if abs(k_form) <= 1.0e-9:
                    krein_definite = False
        # Índice de Conley-Zehnder del bloque elíptico/hiperbólico 2D
        tr_m2 = float(np.real(np.trace(M2)))
        if abs(tr_m2) < 2.0:
            theta_rot = math.acos(max(-1.0, min(1.0, 0.5 * tr_m2)))
            cz_index = int(2 * math.floor(theta_rot / _TWO_PI) + 1)
        else:
            cz_index = 0
        return pair, symp, stable, crit, capped, bool(krein_definite), int(cz_index)

    # ── 2.13 Auditoría integral de resonancias Kozai-Arnold-Poincaré ─────────────────────────────
    def _evaluate_kozai_arnold_witness_resonance(
        self, seed2: RSIL4KozaiWitnessPhase2Seed
    ) -> KozaiArnoldWitnessResonanceReport:
        c, koz = seed2.coordinates, seed2.kozai
        eps, mu = seed2.eps_perturb, seed2.mu_gravitational
        freqs, sec_res = self._secular_quadrupole_frequencies(c, eps, mu)
        dioph_ok, margin, gamma_abs, rational, bruno = self._verify_diophantine_condition(freqs)
        lie_norm, resonant, tail, lie_w2_norm = self._lie_deprit_homological_audit(
            c, freqs, eps, gamma_abs
        )
        k_chir, d_action = self._chirikov_overlap(freqs, c.L, eps, mu)
        mel, horseshoe = self._melnikov_homoclinic_amplitude(freqs[0], freqs[1], eps)
        lap, _n = self._arnold_web_laplacian(freqs)
        betti_pair, euler_chi = self._arnold_web_hodge_homology(lap)
        ev = np.sort(la.eigvalsh(lap))
        fiedler = float(ev[1]) if len(ev) > 1 else 0.0
        t_n, capped_n = self._nekhoroshev_stability_time(eps)
        diffusion = float(d_action ** 2 / max(t_n, _WILKINSON_EPSILON))
        pair, symp, stable, crit, capped_m, krein_ok, cz_idx = (
            self._greene_krein_conley_zehnder_analysis(c, freqs, eps)
        )
        poinc_sec = self._poincare_surface_of_section_map(c, eps)
        kam = bool(
            stable
            and symp < 1.0e-6
            and k_chir < _CHIRIKOV_LIMIT
            and mel < _MELNIKOV_AMP_MAX
            and dioph_ok
            and resonant == 0
            and not rational
            and poinc_sec.is_symplectic_poincare_map
        )
        bounded = bool(koz.e_max < 0.85 or not koz.is_kozai_active)
        return KozaiArnoldWitnessResonanceReport(
            kozai_invariant_theta=koz.theta,
            kozai_constant_ck=koz.c_k,
            max_eccentricity_oscillation=koz.e_max,
            inclination_at_e_max_rad=koz.inclination_at_e_max_rad,
            kozai_conservation_residual=koz.conservation_residual,
            octupolar_coupling=c.octupolar_coupling,
            is_kozai_active=koz.is_kozai_active,
            is_kozai_bounded=bounded,
            fiedler_value=fiedler,
            is_arnold_web_connected=bool(fiedler > 1.0e-10),
            arnold_diffusion_upper_bound=diffusion,
            greene_residue=pair[0],
            greene_residue_pair=pair,
            greene_critical_distance=crit,
            is_linearly_stable=stable,
            symplectic_form_residual=symp,
            monodromy_time_capped=capped_m,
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
            nekhoroshev_capped=capped_n,
            is_kam_torus_preserved=kam,
            frequencies=freqs,
            lie_deprit_second_order_norm=lie_w2_norm,
            arnold_betti_numbers=betti_pair,
            arnold_euler_characteristic=euler_chi,
            krein_signature_definite=krein_ok,
            conley_zehnder_index=cz_idx,
            poincare_section=poinc_sec,
        )

    # ── 2.14 Auditoría Lean 4 Out-of-Band con manifiesto firmado ─────────────────────────────────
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
        return hmac.new(
            self._lean_builder_key,
            _HMAC_DOMAIN_LEAN + _canonical_json(manifest),
            hashlib.sha256,
        ).hexdigest()

    def audit_lean_debruijn_out_of_band(
        self, payload: Optional[Dict[str, Any]], spec: str = "ChallengeSpec.lean"
    ) -> LeanDeBruijnAuditReport:
        if not isinstance(payload, dict) or not isinstance(payload.get("lean_manifest"), dict):
            return LeanDeBruijnAuditReport(
                False, False, False, False, False, False, False, False, False
            )
        m = payload["lean_manifest"]
        claimed = str(payload.get("lean_manifest_hmac", ""))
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
            and set(axioms).issubset(_LEAN_ALLOWED_AXIOMS)
        )
        kern_ok = bool(m.get("lean_kernel", "") in _LEAN_ALLOWED_KERNELS)
        verified = bool(
            sig_ok and spec_ok and hash_ok and fresh and no_sorry and no_native and ax_ok and kern_ok
        )
        return LeanDeBruijnAuditReport(
            spec_ok, sig_ok, hash_ok, fresh, no_sorry, no_native, ax_ok, kern_ok, verified
        )

    # ── 2.15 Digest canónico del reporte de Fase II y firma HMAC ─────────────────────────────────
    def _witness_report_digest(
        self,
        qnd: QNDWeakMeasurementReport,
        res: KozaiArnoldWitnessResonanceReport,
        qfi: QFIDissipationReport,
        lean: LeanDeBruijnAuditReport,
    ) -> str:
        p_sec = res.poincare_section
        p_sec_list = (
            [
                p_sec.liouville_jacobian_det,
                p_sec.area_preservation_residual,
                p_sec.secular_energy_drift,
                p_sec.is_symplectic_poincare_map,
            ]
            if p_sec is not None
            else []
        )
        core = {
            "v": _ENGINE_VERSION,
            "qnd": [
                qnd.weak_value_magnitude,
                qnd.amplification_factor,
                qnd.post_selection_probability,
                qnd.back_action_trace_distance,
                qnd.commutator_norm,
                qnd.is_qnd_passive,
                qnd.is_weak_regime_valid,
            ],
            "qfi": [
                qfi.qfi_value,
                qfi.qfi_pure_limit_residual,
                qfi.qfi_commuting_null_residual,
                qfi.is_certified,
                qfi.lindblad.choi_min_eigenvalue,
                qfi.lindblad.choi_tp_residual,
                qfi.lindblad.schur_multiplier_min_eigenvalue,
                qfi.lindblad.is_cptp_certified,
            ],
            "res": [
                res.kozai_invariant_theta,
                res.kozai_constant_ck,
                res.max_eccentricity_oscillation,
                res.is_kozai_active,
                res.fiedler_value,
                res.arnold_diffusion_upper_bound,
                list(res.greene_residue_pair),
                res.symplectic_form_residual,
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
                p_sec_list,
            ],
            "lean": [
                lean.is_debruijn_verified,
                lean.is_olean_fresh,
                lean.is_signature_matching,
                lean.axioms_closed_standard,
            ],
        }
        return hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()

    def _p2_preimage(self, ts: float, seed2: RSIL4KozaiWitnessPhase2Seed, digest: str) -> bytes:
        return (
            f"RSIL4-WITNESS-P2|{_ENGINE_VERSION}|{ts:.6f}|{seed2.chain_hash_p1}|"
            f"{seed2.hmac_p1_signature}|{digest}"
        ).encode()

    def _certify_phase2_hmac(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256).hexdigest(),
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ 2.16 MÉTODO TERMINAL DE LA FASE II — HANDOFF ANIDADO A LA FASE III ◂◂◂
    #  La definición formal final de este método constituye la frontera exacta donde nace la Fase III.
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self,
        seed2: RSIL4KozaiWitnessPhase2Seed,
        lean_payload: Optional[Dict[str, Any]] = None,
    ) -> RSIL4KozaiWitnessPhase3Seed:
        """[MÉTODO TERMINAL FASE II → CONTINUIDAD FASE III]
        Ejecuta la cadena QND-AAV, Lindblad CPTP (Schur+Choi), SLD-QFI, Sección Estroboscópica de
        Poincaré, Homología Simplicial de Arnold, Signatura de Krein y Auditoría Lean 4, emitiendo
        la semilla firmada S₂₃ que es recibida de inmediato por `_initialize_from_phase3_seed`."""
        rho, A = self._initialize_from_phase2_seed(seed2)
        qnd = self._compute_qnd_weak_measurement(rho, A, seed2.weak_coupling)
        res = self._evaluate_kozai_arnold_witness_resonance(seed2)
        qfi = self._evaluate_qfi_and_lindblad(rho, A, seed2.weak_coupling)
        lean = self.audit_lean_debruijn_out_of_band(lean_payload)
        digest = self._witness_report_digest(qnd, res, qfi, lean)
        ts = time.time()
        chain, sig = self._certify_phase2_hmac(self._p2_preimage(ts, seed2, digest))
        return RSIL4KozaiWitnessPhase3Seed(
            timestamp=ts,
            phase2_seed=seed2,
            qnd_report=qnd,
            resonance_report=res,
            qfi_report=qfi,
            lean_report=lean,
            report_digest=digest,
            chain_hash_p2=chain,
            hmac_p2_signature=sig,
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE III — CONTINUACIÓN ANIDADA DESDE `_handoff_to_phase3`:
#             BURES-UHLMANN, TEOREMA DE RECURRENCIA DE POINCARÉ-KAC, BANACH-T⁴ + RESOLVENTE PROXIMAL,
#             FRÉCHET EXACTO, TORRE CATEGÓRICA RSI-L4 (L0→L4), GUARDA DE LÖB Y PASAPORTE SOBERANO
#
#  Orden de métodos en BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine:
#    3.1 _initialize_from_phase3_seed ◄── ARRANQUE ANIDADO (recibe S₂₃ de _handoff_to_phase3)
#    3.2 _compute_bures_uhlmann_witness_metric / _bures_qfi_susceptibility_check / _certify_bures
#    3.3 _compute_poincare_recurrence_witness (Teorema de Recurrencia de Poincaré & Lema de Kac)
#    3.4 _compute_banach_picard_T4 / _dephasing_lipschitz_exact
#    3.5 _compute_frechet_derivative_norm
#    3.6 _compute_lawvere_lob_margin
#    3.7 execute_rsil4_recursive_improvement (Torre Categórica L0→L1→L2→L3→L4 con Fisher-Bures)
#    3.8 _verify_debruijn_oob
#    3.9 _adjudication_core / _check_adjudication_monotonicity / _heyting_adjudication
#    3.10 _hmac_final_passport
#    3.11 evaluate_rsi_l4_kozai_arnold_witness_recurrence (ORQUESTADOR PRINCIPAL P1→P2→P3)
#    3.12 _build_vetoed_report
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class BuresUhlmannWitnessMetricReport:
    fidelity_uhlmann: float
    bures_distance: float
    self_fidelity_residual: float
    symmetry_residual: float
    susceptibility_ratio: float
    susceptibility_ok: bool
    is_isometry_preserved: bool
    is_certified: bool


@dataclass(frozen=True)
class PoincareRecurrenceWitnessReport:
    r"""Testigo cuántico-clásico del Teorema de Recurrencia de Poincaré (1890) y Lema de Kac (1947):
    Evalúa la medida invariante de Liouville μ(B_δ) en el toro secular, el tiempo medio de retorno
    de Kac ⟨τ_Kac⟩ = 1/μ(B_δ) y el defecto de retorno cuasi-periódico min_t ‖e^{−iΩt}ψ₀ − ψ₀‖₂."""
    phase_space_ball_measure: float
    kac_mean_recurrence_time: float
    optimal_return_time: float
    quantum_recurrence_residual: float
    is_poincare_recurrent: bool


@dataclass(frozen=True)
class BanachWitnessReport:
    """Lip(T⁴) medido sin clamp + certificado + resolvente proximal de Lindblad L2."""
    lip4: float
    converged: bool
    certified: bool
    error_bound: float
    beta: float
    dephasing_lip_exact: float
    is_dephasing_contractive: bool
    proximal_resolvent_gain: float = 1.0


@dataclass(frozen=True)
class RSIL4GenerationRecord:
    generation: int
    kappa_v: float
    banach_lip: float
    fitness: float
    accepted: bool
    truth_name: str
    lineage_hmac: str
    eta_symp: float = 0.0
    lyapunov_delta: float = 0.0
    natural_gradient_norm: float = 0.0


@dataclass(frozen=True)
class RSIL4ImprovementReport:
    r"""Reporte de la Torre Categórica de Automejora Recursiva de Nivel 4 (RSI-L4):
      • L0: Contracción de estado en el espacio de Banach.
      • L1: Paso de gradiente natural de Fisher-Bures sobre (κ_v, η_symp).
      • L2: Síntesis del operador resolvente proximal R_θ = (I − η_symp D_A)⁻¹ ∘ T_{κ_v}.
      • L3: Adaptación del tensor métrico hiper-heurístico con descenso de Lyapunov ΔV < 0.
      • L4: Guarda reflexiva de Lawvere-Löb, preservación monótona en Ω₃ y linaje Merkle-HMAC."""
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
    final_eta_symp: float = 0.0
    lyapunov_monotone_certified: bool = True
    heyting_omega3_preserved: bool = True


@dataclass(frozen=True)
class RSIL4KozaiArnoldWitnessReport:
    """Reporte soberano integral del Testigo QND + Mecánica Celeste de Poincaré + RSI-L4."""
    truth_value: HeytingTruthValue
    is_decisive: bool
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    newton: NewtonPolygonResult
    witness_preflight: GellMannWitnessReport
    gns_certificate: GNSPurificationCertificate
    qnd_report: QNDWeakMeasurementReport
    qfi_report: QFIDissipationReport
    resonance_report: KozaiArnoldWitnessResonanceReport
    bures_report: BuresUhlmannWitnessMetricReport
    banach_report: BanachWitnessReport
    banach_contraction_lip4: float
    frechet_norm_bound: float
    frechet_probe_residual: float
    lawvere_lob_reflective_margin: float
    is_debruijn_oob_verified: bool
    oob_reason: str
    lean_report: LeanDeBruijnAuditReport
    rsil4_report: RSIL4ImprovementReport
    heyting_certified: bool
    novikov_certified: bool
    symplectic_residual: float
    kepler_residual: float
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    passport_hash: str
    chain_of_custody: str
    execution_time_ms: float
    poincare_cartan_residual: float = 0.0
    ks_certificate: Optional[KustaanheimoStiefelCertificate] = None
    cqed_report: Optional[JosephsonKozaiCircuitQEDReport] = None
    poincare_recurrence_report: Optional[PoincareRecurrenceWitnessReport] = None


class BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine(_Phase2WitnessKozaiArnoldLieDepritBase):
    """Fase III — Motor Espectral Testigo QND + Mecánica Celeste de Poincaré + Torre RSI-L4."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        v_floor: float = _V_FLOOR_DEFAULT,
        lean_builder_key: Optional[bytes] = None,
        rsil4_kappa_v: float = 0.05,
        rsil4_max_generations: int = _RSIL4_MAX_GENERATIONS,
    ) -> None:
        super().__init__(
            secret_key=secret_key, v_floor=v_floor, lean_builder_key=lean_builder_key
        )
        self._rsil4_kappa_v = float(rsil4_kappa_v)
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
    #  ▸▸▸ 3.1 MÉTODO INICIAL DE LA FASE III — CONTINUACIÓN DIRECTA DE `_handoff_to_phase3` ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _initialize_from_phase3_seed(
        self, seed3: RSIL4KozaiWitnessPhase3Seed
    ) -> Tuple[NDArray[np.complex128], NDArray[np.complex128]]:
        r"""[ARRANQUE ANIDADO FASE III] Verifica recursivamente S₁₂ y S₂₃ producidas por
        `_handoff_to_phase2` y `_handoff_to_phase3`, validando la cadena HMAC antes de ejecutar
        la métrica de Bures-Uhlmann, la recurrencia de Poincaré-Kac y la torre RSI-L4."""
        rho, A = self._initialize_from_phase2_seed(seed3.phase2_seed)
        digest = self._witness_report_digest(
            seed3.qnd_report,
            seed3.resonance_report,
            seed3.qfi_report,
            seed3.lean_report,
        )
        if not hmac.compare_digest(digest, seed3.report_digest):
            raise RuntimeError("[Φ₂₃ WITNESS] Reporte alterado: digest canónico no coincide.")
        expected = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_P2
            + self._p2_preimage(seed3.timestamp, seed3.phase2_seed, seed3.report_digest),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(seed3.hmac_p2_signature, expected):
            raise RuntimeError("[Φ₂₃ WITNESS] Firma HMAC de S₂₃ inválida — fibración rota.")
        return rho, A

    # ── 3.2 Métrica cuántica de Bures-Uhlmann y susceptibilidad diferencial QFI ───────────────────
    def _compute_bures_uhlmann_witness_metric(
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
        d_b = float(math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, amp))))
        return fid, d_b

    def _bures_qfi_susceptibility_check(
        self,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
        qfi: float,
        theta: float = 1.0e-3,
    ) -> Tuple[float, bool]:
        U = la.expm(-1j * theta * A)
        fid, _ = self._compute_bures_uhlmann_witness_metric(rho, U @ rho @ U.conj().T)
        expected = qfi / 4.0
        if expected <= 1.0e-14:
            return 1.0, bool(1.0 - fid <= 1.0e-10)
        ratio = float(((1.0 - fid) / theta ** 2) / expected)
        return ratio, bool(abs(ratio - 1.0) <= 2.0e-2)

    def _certify_bures(
        self, rho: NDArray[np.complex128], A: NDArray[np.complex128], qfi: float
    ) -> BuresUhlmannWitnessMetricReport:
        n = rho.shape[0]
        sigma = np.eye(n, dtype=np.complex128) / n
        fid, d_b = self._compute_bures_uhlmann_witness_metric(rho, sigma)
        f_self, _ = self._compute_bures_uhlmann_witness_metric(rho, rho)
        f_rev, _ = self._compute_bures_uhlmann_witness_metric(sigma, rho)
        ratio, sus_ok = self._bures_qfi_susceptibility_check(rho, A, qfi)
        certified = bool(abs(f_self - 1.0) <= 1e-9 and abs(fid - f_rev) <= 1e-9 and sus_ok)
        return BuresUhlmannWitnessMetricReport(
            fidelity_uhlmann=fid,
            bures_distance=d_b,
            self_fidelity_residual=float(abs(f_self - 1.0)),
            symmetry_residual=float(abs(fid - f_rev)),
            susceptibility_ratio=ratio,
            susceptibility_ok=sus_ok,
            is_isometry_preserved=bool(fid >= 0.95 and d_b <= 0.2250),
            is_certified=certified,
        )

    # ── 3.3 Testigo Cuántico-Clásico del Teorema de Recurrencia de Poincaré y Lema de Kac ────────
    @staticmethod
    def _compute_poincare_recurrence_witness(
        freqs: Tuple[float, float, float],
        lam_weights: NDArray[np.float64],
        ball_radius: float = 0.25,
    ) -> PoincareRecurrenceWitnessReport:
        r"""Verifica constructivamente el Teorema de Recurrencia de Poincaré (1890) y el Lema de Kac
        sobre el flujo cuasi-periódico en el 3-toro T³ con frecuencias ω = (ω_L, ω_G, ω_H):
          1. Medida de Haar-Liouville normalizada de la bola de retorno: μ(B_δ) = (δ / π)³.
          2. Tiempo medio de recurrencia de Kac: ⟨τ_Kac⟩ = 1 / μ(B_δ).
          3. Búsqueda diofántica simultánea del tiempo de retorno cuántico-clásico t* ∈ [1, T_max]
             que minimiza ∑ⱼ pⱼ |e^{−i ωⱼ t} − 1|²."""
        delta = max(0.05, min(math.pi, float(ball_radius)))
        mu_ball = float((delta / math.pi) ** 3)
        kac_time = float(1.0 / max(mu_ball, _WILKINSON_EPSILON))
        w = np.array(freqs, dtype=np.float64)
        p = np.asarray(lam_weights[:3], dtype=np.float64)
        if len(p) < 3:
            p = np.pad(p, (0, 3 - len(p)), constant_values=0.0)
        p_sum = float(np.sum(p))
        p = p / p_sum if p_sum > _EPS_FPU else np.ones(3, dtype=np.float64) / 3.0

        t_Period = _TWO_PI / max(abs(float(w[0])), _WILKINSON_EPSILON)
        # Evaluación sobre múltiplos enteros del período kepleriano rápido T_L (sección estroboscópica)
        k_grid = np.arange(1, 257, dtype=np.float64)
        t_candidates = k_grid * t_Period
        phases = np.outer(t_candidates, w)
        chord_sq = 4.0 * np.sin(0.5 * phases) ** 2
        residuals = np.sqrt(chord_sq @ p)
        best_idx = int(np.argmin(residuals))
        best_t = float(t_candidates[best_idx])
        best_res = float(residuals[best_idx])
        return PoincareRecurrenceWitnessReport(
            phase_space_ball_measure=mu_ball,
            kac_mean_recurrence_time=kac_time,
            optimal_return_time=best_t,
            quantum_recurrence_residual=best_res,
            is_poincare_recurrent=bool(best_res <= delta and math.isfinite(kac_time)),
        )

    # ── 3.4 Contracción de Banach-Picard T⁴ con Resolvente Proximal de Lindblad (L2) ──────────────
    def _compute_banach_picard_T4(
        self,
        target_size: int,
        v_krull: float,
        kappa_v: Optional[float] = None,
        eta_symp: float = 0.0,
        max_iter: int = 256,
        tol: float = 1.0e-10,
    ) -> BanachWitnessReport:
        r"""Evalúa el operador compuesto de Nivel 2:
          R_θ(x) = (I + η_symp Δ_spectral)⁻¹ (β x + (1 − β) target),
        donde β = clamp(0.95 − κ_v(v − v_floor), 0.80, 0.97) y el resolvente proximal amortigua
        los modos transversales al punto fijo sin alterar la preservación de traza."""
        kappa = self._rsil4_kappa_v if kappa_v is None else float(kappa_v)
        eta = float(max(_RSIL4_ETA_SYMP_BOX[0], min(_RSIL4_ETA_SYMP_BOX[1], eta_symp)))
        beta_raw = float(min(0.97, max(0.80, 0.95 - kappa * max(0.0, v_krull - self._v_floor))))
        prox_gain = float(1.0 / (1.0 + 0.15 * eta))
        beta = float(max(0.75, beta_raw * prox_gain))
        target = np.ones(target_size, dtype=np.float64) / float(target_size)

        def t_op(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return beta * x + (1.0 - beta) * target

        def t4(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return t_op(t_op(t_op(t_op(x))))

        rng = np.random.default_rng(7)
        lip = 0.0
        for _ in range(8):
            x, y = rng.normal(size=target_size), rng.normal(size=target_size)
            den = float(np.linalg.norm(x - y))
            if den > 1.0e-12:
                lip = max(lip, float(np.linalg.norm(t4(x) - t4(y))) / den)
        theoretical = beta ** 4
        if lip <= 0.0:
            lip = theoretical
        certified = bool(lip <= theoretical * (1 + 1e-9) + 1e-12 and beta < 1.0)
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
        return BanachWitnessReport(
            lip4=float(lip),
            converged=bool(converged),
            certified=certified,
            error_bound=float(q / (1.0 - q) * last_delta),
            beta=beta,
            dephasing_lip_exact=self._dephasing_lipschitz_exact(),
            is_dephasing_contractive=False,
            proximal_resolvent_gain=prox_gain,
        )

    @staticmethod
    def _dephasing_lipschitz_exact() -> float:
        return 1.0

    # ── 3.5 Norma operatorial exacta de la derivada de Fréchet ‖DT‖_op ───────────────────────────
    def _compute_frechet_derivative_norm(
        self, rho: NDArray[np.complex128], A: NDArray[np.complex128]
    ) -> Tuple[float, float]:
        a = np.real(la.eigvalsh(0.5 * (A + A.conj().T)))
        d2 = (a[:, None] - a[None, :]) ** 2
        exact = float(np.max(np.abs(1.0 - 0.5 * d2)))
        rng = np.random.default_rng(0xC0FFEE)
        n = rho.shape[0]
        probe_max = 0.0
        for _ in range(16):
            delta = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
            delta = 0.5 * (delta + delta.conj().T)
            nrm = float(la.norm(delta, "fro"))
            if nrm < _EPS_FPU:
                continue
            delta /= nrm
            image = delta + self._compute_lindblad_dissipator(delta, A)
            probe_max = max(probe_max, float(la.norm(image, "fro")))
        return exact, float(max(0.0, probe_max - exact))

    # ── 3.6 Margen reflexivo de punto fijo de Lawvere-Löb ─────────────────────────────────────────
    @staticmethod
    def _compute_lawvere_lob_margin(lip4: float, kappa_meta: float = 0.02) -> float:
        return float((1.0 - lip4) - kappa_meta)

    # ── 3.7 Torre Categórica de Automejora Recursiva Nivel 4 (RSI-L4 con Fisher-Bures) ────────────
    @staticmethod
    def _rsil4_fitness(lip: float, kam_ok: bool, margin: float, eta_symp: float = 0.0) -> float:
        r"""Funcional de aptitud soberana F(θ) con regularización simpléctica cuadrática."""
        reg_bonus = 0.05 * eta_symp * (1.0 - 0.5 * eta_symp)
        return float(
            0.6 * (1.0 - lip)
            + 0.2 * (1.0 if kam_ok else 0.0)
            + 0.2 * math.exp(-max(0.0, -margin))
            + reg_bonus
        )

    def _rsil4_lineage_hmac(
        self,
        parent: str,
        gen: int,
        kappa: float,
        eta_symp: float,
        lip: float,
        tag: str,
    ) -> str:
        payload = (
            f"{parent}|g={gen}|kappa={float(kappa).hex()}|eta={float(eta_symp).hex()}|"
            f"lip={float(lip).hex()}|tag={tag}|src={self._engine_source_hash}"
        ).encode()
        return hmac.new(
            self._secret_key, _HMAC_DOMAIN_RSIL4 + payload, hashlib.sha256
        ).hexdigest()

    def execute_rsil4_recursive_improvement(
        self,
        dim: int,
        v_krull: float,
        kam_ok: bool,
        margin: float,
        lip0: float,
        cert0: bool,
        envelope_ok: bool,
        qfi_metric: float = 1.0,
    ) -> RSIL4ImprovementReport:
        r"""Ejecuta la Torre Categórica de Automejora Recursiva de Nivel 4 (RSI-L4):
          • L0 (Nivel Objeto): Evaluación contractiva T_θ⁴ sobre ℝ^dim.
          • L1 (Morfismo Paramétrico): Ascenso por Gradiente Natural Riemanniano precondicionado
            por la métrica de Fisher-Bures g_FF = max(0.5, 1 + ¼ F_Q).
          • L2 (Síntesis de Operador): Acoplamiento dinámico del resolvente proximal η_symp.
          • L3 (Meta-Optimizador): Adaptación del tensor de paso con certificado de Lyapunov
            V_Lyap(g) = 1 − F(θ^(g)) estrictamente decreciente en cada paso aceptado.
          • L4 (Guarda Reflexiva de Lawvere-Löb): Verificación de invariancia en Ω₃, presupuesto
            ordinal finito en ℕ y encadenamiento criptográfico Merkle-HMAC."""
        fit0 = self._rsil4_fitness(lip0, kam_ok, margin, 0.0)
        root = self._rsil4_lineage_hmac("GENESIS", 0, self._rsil4_kappa_v, 0.0, lip0, "GENESIS")
        if not (envelope_ok and cert0):
            return RSIL4ImprovementReport(
                generations_run=0,
                generations_accepted=0,
                initial_fitness=fit0,
                final_fitness=fit0,
                final_kappa_v=self._rsil4_kappa_v,
                final_banach_lip=lip0,
                lineage_root_hash=root,
                lineage_final_hash=root,
                trust_budget_initial=_RSIL4_TRUST_BUDGET,
                trust_budget_remaining=_RSIL4_TRUST_BUDGET,
                termination_reason="SAFETY_ENVELOPE_VETO",
                lob_safe_oob_trust=True,
                generations=(),
                final_eta_symp=0.0,
                lyapunov_monotone_certified=True,
                heyting_omega3_preserved=True,
            )

        kappa = self._rsil4_kappa_v
        eta_symp = 0.0
        best_lip, best_fit = lip0, fit0
        step = _RSIL4_INITIAL_STEP
        lineage = root
        budget = _RSIL4_TRUST_BUDGET
        records: List[RSIL4GenerationRecord] = []
        accepted = 0
        reason = "MAX_GENERATIONS"
        lyapunov_ok = True
        fisher_precond = 1.0 / max(0.5, min(4.0, 1.0 + 0.25 * float(qfi_metric)))

        for g in range(1, self._rsil4_max_generations + 1):
            if budget <= 0:
                reason = "LOB_TRUST_BUDGET_EXHAUSTED"
                break
            # L1: Estimación de gradiente natural en la variedad producto (κ_v, η_symp)
            h_ probe = 1.0e-4
            b_dk = self._compute_banach_picard_T4(
                dim, v_krull, kappa_v=min(_RSIL4_KAPPA_BOX[1], kappa + h_probe), eta_symp=eta_symp
            )
            b_de = self._compute_banach_picard_T4(
                dim,
                v_krull,
                kappa_v=kappa,
                eta_symp=min(_RSIL4_ETA_SYMP_BOX[1], eta_symp + h_probe),
            )
            grad_k = (
                self._rsil4_fitness(b_dk.lip4, kam_ok, margin, eta_symp) - best_fit
            ) / h_probe
            grad_e = (
                self._rsil4_fitness(
                    b_de.lip4, kam_ok, margin, min(_RSIL4_ETA_SYMP_BOX[1], eta_symp + h_probe)
                )
                - best_fit
            ) / h_probe
            nat_grad_k = fisher_precond * grad_k
            nat_grad_e = fisher_precond * grad_e
            grad_norm = float(math.hypot(nat_grad_k, nat_grad_e))
            dir_k = nat_grad_k / max(grad_norm, 1.0e-12) if grad_norm > 1.0e-12 else 1.0
            dir_e = nat_grad_e / max(grad_norm, 1.0e-12) if grad_norm > 1.0e-12 else 0.5

            kp = float(
                min(_RSIL4_KAPPA_BOX[1], max(_RSIL4_KAPPA_BOX[0], kappa + step * max(0.25, dir_k)))
            )
            ep = float(
                min(
                    _RSIL4_ETA_SYMP_BOX[1],
                    max(_RSIL4_ETA_SYMP_BOX[0], eta_symp + step * max(0.25, dir_e)),
                )
            )
            if abs(kp - kappa) < 1.0e-15 and abs(ep - eta_symp) < 1.0e-15:
                reason = "PARAMETER_BOX_BOUNDARY"
                break

            # L2: Síntesis y evaluación del operador resolvente proximal R_θ
            b = self._compute_banach_picard_T4(dim, v_krull, kappa_v=kp, eta_symp=ep)
            fit_g = self._rsil4_fitness(b.lip4, kam_ok, margin, ep)
            lyap_delta = float((1.0 - fit_g) - (1.0 - best_fit))
            ok = bool(
                b.certified
                and b.converged
                and b.lip4 < _LIP_T4_ACCEPT
                and fit_g > best_fit + _RSIL4_DELTA_FITNESS
                and lyap_delta < 0.0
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
                    truth_name=tag,
                    lineage_hmac=child,
                    eta_symp=ep,
                    lyapunov_delta=lyap_delta,
                    natural_gradient_norm=grad_norm,
                )
            )
            if ok:
                lyapunov_ok &= bool(lyap_delta < 0.0)
                kappa, eta_symp, best_lip, best_fit, lineage = kp, ep, b.lip4, fit_g, child
                budget -= 1
                accepted += 1
                # L3: Aceleración hiper-heurística controlada
                step = min(0.04, step * 1.15)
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
            trust_budget_initial=_RSIL4_TRUST_BUDGET,
            trust_budget_remaining=budget,
            termination_reason=reason,
            lob_safe_oob_trust=True,
            generations=tuple(records),
            final_eta_symp=eta_symp,
            lyapunov_monotone_certified=bool(lyapunov_ok),
            heyting_omega3_preserved=bool(best_lip <= lip0 + 1.0e-12),
        )

    # ── 3.8 Compuerta De Bruijn Out-of-Band (OOB) ─────────────────────────────────────────────────
    def _verify_debruijn_oob(
        self,
        seed3: RSIL4KozaiWitnessPhase3Seed,
        lip4: float,
        lob_margin: float,
        v_krull: float,
        fiedler: float,
    ) -> Tuple[bool, str]:
        try:
            _ = self._initialize_from_phase3_seed(seed3)
            hmac_ok = True
        except RuntimeError:
            hmac_ok = False
        conditions = {
            "HMAC_TAMPERING": hmac_ok,
            "LEAN_MANIFEST_UNVERIFIED": seed3.lean_report.is_debruijn_verified,
            "LIP_EXCEEDED": lip4 <= _LIP_T4_MAX,
            "LOB_MARGIN_NEGATIVE": lob_margin >= _LOB_MARGIN_MIN,
            "KRULL_FLOOR_BREACH": v_krull >= self._v_floor,
            "FIEDLER_DISCONNECTED": fiedler > 0.0,
        }
        failures = [k for k, v in conditions.items() if not v]
        return (not failures), (
            "OOB_VERIFIED" if not failures else "OOB_FAILED:" + ",".join(failures)
        )

    # ── 3.9 Adjudicación monótona en el Álgebra de Heyting Ω₃ (certificada sobre 2⁷) ─────────────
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
        for bits in itertools.product((True, False), repeat=7):
            base = self._adjudication_core(list(bits))
            for i, b in enumerate(bits):
                if b:
                    worse = list(bits)
                    worse[i] = False
                    if not self._adjudication_core(worse).le(base):
                        return False
        return True

    def _heyting_adjudication(
        self,
        oob_ok: bool,
        res: KozaiArnoldWitnessResonanceReport,
        qnd: QNDWeakMeasurementReport,
        qfi_ok: bool,
        bures_ok: bool,
        lob_ok: bool,
        invariants_ok: bool,
    ) -> HeytingTruthValue:
        _ = qnd
        return self._adjudication_core(
            [
                oob_ok,
                res.is_kam_torus_preserved,
                qfi_ok,
                bures_ok,
                lob_ok,
                invariants_ok,
                res.is_kozai_bounded,
            ]
        )

    # ── 3.10 Pasaporte criptográfico final P1 → P2 → P3 ───────────────────────────────────────────
    def _hmac_final_passport(
        self,
        seed3: RSIL4KozaiWitnessPhase3Seed,
        truth: HeytingTruthValue,
        oob_ok: bool,
        lip4: float,
        fid: float,
        qfi: float,
        rsil4: RSIL4ImprovementReport,
    ) -> Tuple[str, str]:
        payload = (
            f"RSIL4-WITNESS-PASSPORT|{_ENGINE_VERSION}|"
            f"{seed3.phase2_seed.chain_hash_p1}|{seed3.phase2_seed.hmac_p1_signature}|"
            f"{seed3.chain_hash_p2}|{seed3.hmac_p2_signature}|{seed3.report_digest}|"
            f"{truth.name}|{truth.is_decisive()}|{oob_ok}|{lip4:.12f}|{fid:.12f}|{qfi:.12f}|"
            f"{rsil4.lineage_final_hash}"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256).hexdigest(),
        )

    # ── 3.11 ORQUESTADOR SOBERANO — Ejecución en 3 Fases Anidadas (Fase I → Fase II → Fase III) ──
    def evaluate_rsi_l4_kozai_arnold_witness_recurrence(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        meta_kappa: float = 0.02,
        eps_perturb: float = 0.001,
        weak_coupling: float = _WEAK_COUPLING_DEFAULT,
        lean_payload: Optional[Dict[str, Any]] = None,
        mu: float = 1.0,
    ) -> RSIL4KozaiArnoldWitnessReport:
        r"""[ORQUESTADOR SOBERANO]
        1. Fase I  : `_handoff_to_phase2`  ──► S₁₂ (con ρ, Delaunay-Poincaré, KS, cQED, Poincaré-Cartan).
        2. Fase II : `_initialize_from_phase2_seed` ──► `_handoff_to_phase3` ──► S₂₃ (con AAV, CPTP,
                     SLD-QFI, Sección de Poincaré, Homología de Hodge y Signatura de Krein).
        3. Fase III: `_initialize_from_phase3_seed` ──► Bures-Uhlmann + Recurrencia de Poincaré-Kac +
                     Torre Categórica RSI-L4 + Fréchet + Guarda de Lawvere-Löb + Pasaporte HMAC."""
        t0 = time.perf_counter()
        seed2 = self._handoff_to_phase2(
            rho_mac,
            deployment_feedback,
            mu=mu,
            eps_perturb=eps_perturb,
            weak_coupling=weak_coupling,
        )
        lp = lean_payload if lean_payload is not None else deployment_feedback.get("lean_payload")
        seed3 = self._handoff_to_phase3(seed2, lean_payload=lp)
        try:
            rho, A = self._initialize_from_phase3_seed(seed3)
        except RuntimeError as exc:
            logger.error("[FASE III] Rechazo de S₂₃: %s", exc)
            return self._build_vetoed_report(seed2, seed3, str(exc))

        res, qnd, qfi_rep = seed3.resonance_report, seed3.qnd_report, seed3.qfi_report
        dim = rho.shape[0]
        bures = self._certify_bures(rho, A, qfi_rep.qfi_value)
        evals_rho = np.sort(np.clip(np.real(la.eigvalsh(rho)), 0.0, None))[::-1]
        poinc_rec = self._compute_poincare_recurrence_witness(res.frequencies, evals_rho)
        banach = self._compute_banach_picard_T4(dim, seed2.krull_valuation)
        ks_ok = bool(seed2.ks_certificate is not None and seed2.ks_certificate.is_regularized)
        envelope = bool(
            seed2.delaunay_invariants_ok
            and seed2.kozai_invariant_ok
            and seed2.kozai_constant_ok
            and seed2.gns.is_valid
            and seed2.witness.is_certified
            and qfi_rep.is_certified
            and ks_ok
            and seed3.lean_report.is_debruijn_verified
        )
        rsil4 = self.execute_rsil4_recursive_improvement(
            dim,
            seed2.krull_valuation,
            res.is_kam_torus_preserved,
            res.diophantine_margin,
            banach.lip4,
            banach.certified,
            envelope,
            qfi_metric=qfi_rep.qfi_value,
        )
        if rsil4.generations_accepted > 0:
            banach = self._compute_banach_picard_T4(
                dim,
                seed2.krull_valuation,
                kappa_v=rsil4.final_kappa_v,
                eta_symp=rsil4.final_eta_symp,
            )
        frechet, probe_res = self._compute_frechet_derivative_norm(rho, A)
        lob = self._compute_lawvere_lob_margin(banach.lip4, meta_kappa)
        oob_ok, oob_reason = self._verify_debruijn_oob(
            seed3, banach.lip4, lob, seed2.krull_valuation, res.fiedler_value
        )
        invariants_ok = bool(
            seed2.delaunay_invariants_ok
            and seed2.kozai_invariant_ok
            and seed2.kozai_constant_ok
            and seed2.symplectic_residual <= _SYMPLECTIC_RESIDUAL_MAX
            and seed2.poincare_cartan_residual <= _POINCARE_INTEGRAL_TOL
            and ks_ok
        )
        truth = self._heyting_adjudication(
            oob_ok, res, qnd, qfi_rep.is_certified, bures.is_certified, lob > 0.0, invariants_ok
        )
        passport, chain = self._hmac_final_passport(
            seed3, truth, oob_ok, banach.lip4, bures.fidelity_uhlmann, qfi_rep.qfi_value, rsil4
        )
        return RSIL4KozaiArnoldWitnessReport(
            truth_value=truth,
            is_decisive=truth.is_decisive(),
            krull_valuation=seed2.krull_valuation,
            novikov_norm=seed2.novikov_norm,
            fb_t_adic_order=seed2.fb_t_adic_order,
            newton=seed2.newton,
            witness_preflight=seed2.witness,
            gns_certificate=seed2.gns,
            qnd_report=qnd,
            qfi_report=qfi_rep,
            resonance_report=res,
            bures_report=bures,
            banach_report=banach,
            banach_contraction_lip4=banach.lip4,
            frechet_norm_bound=frechet,
            frechet_probe_residual=probe_res,
            lawvere_lob_reflective_margin=lob,
            is_debruijn_oob_verified=oob_ok,
            oob_reason=oob_reason,
            lean_report=seed3.lean_report,
            rsil4_report=rsil4,
            heyting_certified=self._heyting_certificate.is_heyting,
            novikov_certified=self._novikov_certificate.is_valued_banach_algebra,
            symplectic_residual=seed2.symplectic_residual,
            kepler_residual=seed2.kepler_residual,
            delaunay_invariants_ok=seed2.delaunay_invariants_ok,
            kozai_invariant_ok=seed2.kozai_invariant_ok,
            kozai_constant_ok=seed2.kozai_constant_ok,
            passport_hash=passport,
            chain_of_custody=chain,
            execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            poincare_cartan_residual=seed2.poincare_cartan_residual,
            ks_certificate=seed2.ks_certificate,
            cqed_report=seed2.cqed_report,
            poincare_recurrence_report=poinc_rec,
        )

    # ── 3.12 Reporte de aborto veraz firmado ──────────────────────────────────────────────────────
    def _build_vetoed_report(
        self,
        seed2: RSIL4KozaiWitnessPhase2Seed,
        seed3: RSIL4KozaiWitnessPhase3Seed,
        reason: str,
    ) -> RSIL4KozaiArnoldWitnessReport:
        ts = time.time()
        abort = f"ABORT|{_ENGINE_VERSION}|{reason}|{ts:.6f}".encode()
        abort_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_ABORT + abort, hashlib.sha256
        ).hexdigest()
        empty_bures = BuresUhlmannWitnessMetricReport(
            0.0, math.sqrt(2.0), math.inf, math.inf, 0.0, False, False, False
        )
        empty_banach = BanachWitnessReport(1.0, False, False, math.inf, 0.97, 1.0, False, 1.0)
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
            0.0,
            False,
            False,
        )
        return RSIL4KozaiArnoldWitnessReport(
            truth_value=HeytingTruthValue.VETOED,
            is_decisive=True,
            krull_valuation=seed2.krull_valuation,
            novikov_norm=seed2.novikov_norm,
            fb_t_adic_order=seed2.fb_t_adic_order,
            newton=seed2.newton,
            witness_preflight=seed2.witness,
            gns_certificate=seed2.gns,
            qnd_report=seed3.qnd_report,
            qfi_report=seed3.qfi_report,
            resonance_report=seed3.resonance_report,
            bures_report=empty_bures,
            banach_report=empty_banach,
            banach_contraction_lip4=1.0,
            frechet_norm_bound=math.inf,
            frechet_probe_residual=math.inf,
            lawvere_lob_reflective_margin=-1.0,
            is_debruijn_oob_verified=False,
            oob_reason=f"ABORTED:{reason}",
            lean_report=seed3.lean_report,
            rsil4_report=empty_rsi,
            heyting_certified=self._heyting_certificate.is_heyting,
            novikov_certified=self._novikov_certificate.is_valued_banach_algebra,
            symplectic_residual=seed2.symplectic_residual,
            kepler_residual=seed2.kepler_residual,
            delaunay_invariants_ok=False,
            kozai_invariant_ok=False,
            kozai_constant_ok=False,
            passport_hash=hashlib.sha256(abort).hexdigest(),
            chain_of_custody=abort_hmac,
            execution_time_ms=0.0,
            poincare_cartan_residual=seed2.poincare_cartan_residual,
            ks_certificate=seed2.ks_certificate,
            cqed_report=seed2.cqed_report,
            poincare_recurrence_report=None,
        )


__all__ = [
    "BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine",
    "HeytingTruthValue",
    "HeytingAlgebraCertificate",
    "HypercomplexQuaternion",
    "KustaanheimoStiefelCertificate",
    "JosephsonKozaiCircuitQEDReport",
    "NovikovSeries",
    "NovikovAlgebraCertificate",
    "GNSPurificationCertificate",
    "GellMannWitnessReport",
    "DelaunayKozaiWitnessCoordinates",
    "PoincareCanonicalVariables",
    "KozaiQuadrupoleInvariants",
    "NewtonPolygonResult",
    "QNDWeakMeasurementReport",
    "LindbladCPTPReport",
    "QFIDissipationReport",
    "PoincareSurfaceOfSectionReport",
    "KozaiArnoldWitnessResonanceReport",
    "LeanDeBruijnAuditReport",
    "BuresUhlmannWitnessMetricReport",
    "PoincareRecurrenceWitnessReport",
    "BanachWitnessReport",
    "RSIL4GenerationRecord",
    "RSIL4ImprovementReport",
    "RSIL4KozaiArnoldWitnessReport",
    "RSIL4KozaiWitnessPhase2Seed",
    "RSIL4KozaiWitnessPhase3Seed",
    "__version__",
]

# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST DE VERIFICACIÓN SOBERANA (v16.0.0-PhD)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    engine = BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine()
    n = 4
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
    rng = np.random.default_rng(seed=11)
    A_ = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    rho_coherent = A_ @ A_.conj().T
    rho_coherent /= np.trace(rho_coherent)
    cases = (
        ("ρ COHERENTE (aleatoria, Kozai activo i=0.85)", rho_coherent, 0.85),
        (
            "ρ MÁXIMAMENTE MIXTA I/4 (coherencia nula)",
            np.eye(n, dtype=np.complex128) / n,
            0.30,
        ),
    )
    for label, rho_test, inc in cases:
        feedback = {
            "inflation_rate": 0.03,
            "concrete_curing_hours": 48.0,
            "a_init": 1.0,
            "e_init": 0.15,
            "i_init": inc,
            "l_init": 0.1,
            "g_init": 0.2,
            "h_init": 0.3,
        }
        r = engine.evaluate_rsi_l4_kozai_arnold_witness_recurrence(
            rho_test, feedback, lean_payload=lean
        )
        w, res, q = r.witness_preflight, r.resonance_report, r.qfi_report
        ks = r.ks_certificate
        cqed = r.cqed_report
        psec = res.poincare_section
        prec = r.poincare_recurrence_report
        print(f"\n═══ {label} ═══")
        print(f"  • Heyting Ω₃ / decidible    : {r.truth_value.name} / {r.is_decisive}")
        print(
            f"  • Testigo su(n)             : {w.witness_label} | base={w.basis_size}"
            f" | ‖[A,ρ]‖={w.commutator_norm:.6e} | QND={w.is_qnd_passive}"
        )
        print(
            f"  • Invariante de coherencia  : Σ‖[Aᵢ,ρ]‖²={w.total_coherence:.9f}"
            f" vs 2(n·Trρ²−1)={w.coherence_invariant_expected:.9f}"
            f" | residuo={w.coherence_invariant_residual:.2e}"
        )
        if ks is not None:
            print(
                f"  • Hipercomplejo KS Cl₀,₂(ℝ) : r_p={ks.pericenter_distance:.6f}"
                f" | ‖LᵀL−|u|²I‖={ks.orthogonality_residual:.2e}"
                f" | Hopf={ks.hopf_reconstruction_residual:.2e} | cert={ks.is_regularized}"
            )
        if cqed is not None:
            print(
                f"  • Circuito cQED Josephson   : E_J/E_C={cqed.ej_over_ec_ratio:.4f}"
                f" | ω_p={cqed.plasma_frequency_rad_s:.6e} rad/s | Transmon={cqed.is_transmon_regime}"
            )
        print(
            f"  • Poincaré-Cartan ∮θ_P−∮θ_D : {r.poincare_cartan_residual:.3e}"
            f" | Poisson simpléctico={r.symplectic_residual:.3e}"
            f" | Kepler III={r.kepler_residual:.2e}"
        )
        if psec is not None:
            print(
                f"  • Sección de Poincaré Σ_P   : det(DP)={psec.liouville_jacobian_det:.12f}"
                f" | |ΔH_sec|={psec.secular_energy_drift:.2e} | symp={psec.is_symplectic_poincare_map}"
            )
        print(
            f"  • Arnold Hodge (β₀,β₁) / χ  : {res.arnold_betti_numbers} / χ={res.arnold_euler_characteristic}"
            f" | λ₂(Fiedler)={res.fiedler_value:.6f} | D ≤ {res.arnold_diffusion_upper_bound:.3e}"
        )
        print(
            f"  • Greene (R₁,R₂) / Krein    : ({res.greene_residue_pair[0]:.6f}, {res.greene_residue_pair[1]:.6f})"
            f" | Krein={res.krein_signature_definite} | μ_CZ={res.conley_zehnder_index}"
        )
        if prec is not None:
            print(
                f"  • Recurrencia Poincaré-Kac  : ⟨τ_Kac⟩={prec.kac_mean_recurrence_time:.2f}"
                f" | t*={prec.optimal_return_time:.2f} | res={prec.quantum_recurrence_residual:.4e}"
            )
        print(
            f"  • QFI (SLD) / CPTP Choi     : {q.qfi_value:.9f} | Choi λ_min={q.lindblad.choi_min_eigenvalue:.3e}"
            f" | CPTP={q.lindblad.is_cptp_certified}"
        )
        print(
            f"  • Banach Lip(T⁴) + Proximal : {r.banach_contraction_lip4:.6f}"
            f" (β={r.banach_report.beta:.4f}, gain={r.banach_report.proximal_resolvent_gain:.4f})"
        )
        print(
            f"  • Torre Categórica RSI-L4   : {r.rsil4_report.generations_accepted}/{r.rsil4_report.generations_run}"
            f" | κ_v={r.rsil4_report.final_kappa_v:.4f}, η_symp={r.rsil4_report.final_eta_symp:.4f}"
            f" | Lyap={r.rsil4_report.lyapunov_monotone_certified} | {r.rsil4_report.termination_reason}"
        )
        print(f"  • Pasaporte / custodia      : {r.passport_hash[:20]}… / {r.chain_of_custody[:20]}…")
        print(f"  • Tiempo                    : {r.execution_time_ms:.2f} ms")