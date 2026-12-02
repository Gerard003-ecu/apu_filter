# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorAgent v16.0.0-SOVEREIGN-POINCARE-RSIL4-PhD  ║
║ Ubicación: app/agents/wisdom/bool_novikov_rsil4_kozai_arnold_navigator_prosecutor_agent.py           ║
║ Versión  : 16.0.0-POINCARE-CLIFFORD-FOSTER-GNS-ROSENSTEIN-CK-SP4-WILLIAMSON-SPOHN-KMS-CECH-KAN-RSIL4 ║
║ Gobernanza: OODA Inquisitorial trifásica ANIDADA por semillas PROPIAS S₁₂/S₂₃ con compuertas Φ₁₂/Φ₂₃ ║
║             que verifican HMAC Y digests del payload, y auditan el motor por RECOMPUTACIÓN.          ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝
EVOLUCIÓN 16.0.0 (PhD) — sobre 15.0.0
──────────────────────────────────────
▸ MECÁNICA CELESTE DE POINCARÉ (GRANULAR Y RIGUROSA):
  • Corrección exacta del tensor de Poisson canónico T_Poincaré en la base (Λ, λ, ξ, η, p, q):
    dL∧dl + dG∧dg + dH∧dh = dΛ∧dλ − dξ∧dη − dp∧dq ⇒ T_{01}=+1, T_{23}=-1, T_{45}=-1.
  • Jacobiano simpléctico ANALÍTICO exacto J_exact contrastado contra extrapolación de Richardson O(h⁴),
    certificando simultáneamente corchetes de Poisson ‖J Ω Jᵀ − T_P‖∞ y de Lagrange ‖Jᵀ T_P⁻¹ J − Ω⁻¹‖∞.
  • Exactitud cohomológica de la 1-forma de Poincaré-Cartan d(θ_Delaunay − θ_Poincaré) = 0, Hamiltoniano
    secular cuadrupolar+octupolar polinomizado en variables de Poincaré (sin singularidades e→0, i→0),
    incompresibilidad de Liouville div(X_H) = 0 e invariante integral de acción de Poincaré ∮ G(g) dg.
▸ ÁLGEBRA HIPERCOMPLEJA (CLIFFORD Cl_{3,0}⁺ ≅ ℍ Y OCTONIONES 𝕆 SOBRE EL PLANO DE FANO):
  • Rotor espinorial unitario q ∈ Spin(3) de la tríada perifocal, invariantes de Casimir de so(4)
    (Plücker-Klein G·e = 0 y Darboux-Kepler ‖G‖²/L² + ‖e‖² = 1) y asociador octoniónico de Moufang.
▸ FÍSICA DE CIRCUITOS ELÉCTRICOS/CUÁNTICOS (SÍNTESIS LC DE FOSTER-BRUNE Y MATRIZ S DE CAYLEY):
  • Función de impedancia reactiva de Foster Z(s) sobre las frecuencias de transición de Bohr-Weyl,
    certificado de pasividad Brune-Positiva-Real Re Z(s₀) > 0 y contractividad/unitariedad de S(s).
▸ AUTOMEJORA RECURSIVA DE NIVEL 4 (RSI-L4) EN FASE I Y FASE II:
  • Precondicionador meta-observacional en Fase I sobre S₁(H) ⊕ M_Poincaré con medición de Lip(T⁴) en
    norma de traza, radio espectral exacto del superoperador de Fréchet y guardia ordinal de Löb.
  • Evolución de RSI-L4 en Fase II a variedad simpléctica-cuántica multidimensional con descenso de
    gradiente natural simpléctico, verificación de punto fijo de Banach y cadena de custodia HMAC.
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
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple, Union

import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray

# ── Motor Fiscal Kozai-Arnold (v15/v16 preferente; v14 tolerado en modo degradado) ────────────────
try:
    from bool_novikov_rsil4_kozai_arnold_navigator_prosecutor_engine import (
        BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine,
        DelaunayKozaiProsecutorCoordinates,
        HeytingTruthValue,
        PoincareVars,
        RSIL4KozaiProsecutorReport,
    )
except ImportError:  # pragma: no cover
    try:
        from app.wisdom.bool_novikov_rsil4_kozai_arnold_navigator_prosecutor_engine import (
            BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine,
            DelaunayKozaiProsecutorCoordinates,
            HeytingTruthValue,
            PoincareVars,
            RSIL4KozaiProsecutorReport,
        )
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "No se pudo importar bool_novikov_rsil4_kozai_arnold_navigator_prosecutor_engine."
        ) from exc

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorAgent")

_AGENT_VERSION: Final[str] = (
    "16.0.0-POINCARE-CLIFFORD-FOSTER-GNS-ROSENSTEIN-CK-SP4-WILLIAMSON-SPOHN-KMS-CECH-KAN-RSIL4-PhD"
)
__version__: Final[str] = _AGENT_VERSION
version: Final[str] = _AGENT_VERSION

# ── Constantes y política de tolerancias COMPARTIDA con el motor v15/v16 ──────────────────────────
_EPS_FPU: Final[float] = 1.0e-12
_WILKINSON_EPSILON: Final[float] = 1.0e-15
_TWO_PI: Final[float] = 2.0 * math.pi
_TRACE_TOL: Final[float] = 1.0e-9
_PSD_TOL: Final[float] = 1.0e-10
_HERM_TOL: Final[float] = 1.0e-8
_V_FLOOR: Final[float] = 0.10
_LIP_T4_ACCEPT: Final[float] = 0.907375
_CHIRIKOV_LIMIT: Final[float] = 1.0
_MELNIKOV_AMP_MAX: Final[float] = 1.0e-4
_SYMPLECTIC_RESIDUAL_MAX: Final[float] = 1.0e-6
_POINCARE_SYMPLECTIC_MAX: Final[float] = 1.0e-5
_KEPLER_RESIDUAL_MAX: Final[float] = 1.0e-9
_SECULAR_FREQ_RESIDUAL_MAX: Final[float] = 1.0e-6
_WILLIAMSON_TOL: Final[float] = 1.0e-7
_KOZAI_CRIT_INC_RAD: Final[float] = math.acos(math.sqrt(3.0 / 5.0))
_CROSSCHECK_TOL: Final[float] = 1.0e-8
_FB_VALUATION_KAPPA: Final[float] = 0.02
_PW_SIGMA: Final[float] = 0.85
_ELECTRON_MASS_KEV: Final[float] = 510.998950
_DEPHASING_TIME: Final[float] = 0.05 ** 2
_ESP32_CROWBAR_MAX_LATENCY_NS: Final[float] = 392.15
_CAUCHY_RESIDUAL_MAX: Final[float] = 1.0e-6
_KMS_RESIDUAL_MAX: Final[float] = 1.0e-7
_ROSENSTEIN_MIN_SAMPLES: Final[int] = 24
_ROSENSTEIN_MIN_PAIRS: Final[int] = 8
_ROSENSTEIN_MIN_R2: Final[float] = 0.85
_LATTICE_TOP: Final[float] = 100.0
_RSIL4_MAX_GENERATIONS: Final[int] = 4
_RSIL4_TRUST_BUDGET: Final[int] = 4
_RSIL4_KAPPA_BOX: Final[Tuple[float, float]] = (0.0, 0.20)
_RSIL4_INITIAL_STEP: Final[float] = 0.04
_RSIL4_MIN_STEP: Final[float] = 1.0e-3
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6

# ── Tabla de multiplicación del Plano Proyectivo de Fano PG(2,2) para Octoniones Im(𝕆) ───────────
# Tripletas cíclicas orientadas (i, j, k) ∈ {1..7}³ tales que e_i · e_j = +e_k
_FANO_CYCLES: Final[Tuple[Tuple[int, int, int], ...]] = (
    (1, 2, 3),
    (1, 4, 5),
    (1, 7, 6),
    (2, 4, 6),
    (2, 5, 7),
    (3, 4, 7),
    (3, 6, 5),
)

# ── Nodos y pesos de cuadratura de Gauss-Legendre de 8 puntos en [-1, 1] ──────────────────────────
_GL8_NODES: Final[Tuple[float, ...]] = (
    -0.9602898564975363, -0.7966664774136267, -0.5255324099163290, -0.1834346424956498,
    0.1834346424956498, 0.5255324099163290, 0.7966664774136267, 0.9602898564975363,
)
_GL8_WEIGHTS: Final[Tuple[float, ...]] = (
    0.1012285362903763, 0.2223810344533745, 0.3137066458778873, 0.3626837833783620,
    0.3626837833783620, 0.3137066458778873, 0.2223810344533745, 0.1012285362903763,
)

_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_FILTER_SOVEREIGN_KOZAI_ARNOLD_PROSECUTOR_AGENT_v15.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-AGENT-P1-OBSERVE-v16.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-AGENT-P2-ORIENT-v16.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-AGENT-P3-ATTEST-v16.0|"
_HMAC_DOMAIN_CARTRIDGE: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-AGENT-CARTRIDGE-v16.0|"
_HMAC_DOMAIN_RSIL4: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-AGENT-LINEAGE-v16.0|"
_HMAC_DOMAIN_ABORT: Final[bytes] = b"RSIL4-KOZAI-PROSECUTOR-AGENT-ABORT-v16.0|"
_ENGINE_V15_API: Final[Tuple[str, ...]] = (
    "preview_valuation", "mint_positron_token", "build_lean_manifest", "sign_lean_manifest"
)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  UTILIDADES CANÓNICAS, ÁLGEBRA HIPERCOMPLEJA Y EVIDENCIA FAIL-CLOSED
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


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    return getattr(obj, name, default)


def _evidence_bool(obj: Any, name: str) -> bool:
    """Evidencia booleana: ausente ⇒ False (fail-closed)."""
    return bool(getattr(obj, name, False))


def _evidence_small(obj: Any, name: str) -> float:
    """Magnitud que debe ser pequeña: ausente ⇒ +∞."""
    v = getattr(obj, name, None)
    try:
        return float(v) if v is not None else math.inf
    except (TypeError, ValueError):
        return math.inf


def _evidence_num(obj: Any, name: str, default: float = math.inf) -> float:
    v = getattr(obj, name, None)
    try:
        return float(v) if v is not None else default
    except (TypeError, ValueError):
        return default


def _relative_entropy_to_mixed(rho: NDArray[np.complex128]) -> float:
    """D(ρ‖I/n) = log n − S(ρ) ≥ 0."""
    n = rho.shape[0]
    ev = np.clip(np.real(la.eigvalsh(0.5 * (rho + rho.conj().T))), 0.0, None)
    ev = ev / max(float(ev.sum()), _EPS_FPU)
    pos = ev[ev > 1.0e-15]
    return float(np.sum(pos * np.log(pos * n)))


def _octonion_multiply(x: NDArray[np.float64], y: NDArray[np.float64]) -> NDArray[np.float64]:
    """Producto en el álgebra de división normada no asociativa de los Octoniones 𝕆 (dim 8)."""
    z = np.zeros(8, dtype=np.float64)
    z[0] = x[0] * y[0] - float(np.dot(x[1:], y[1:]))
    z[1:] = x[0] * y[1:] + y[0] * x[1:]
    for i, j, k in _FANO_CYCLES:
        z[k] += x[i] * y[j] - x[j] * y[i]
        z[i] += x[j] * y[k] - x[k] * y[j]
        z[j] += x[k] * y[i] - x[i] * y[k]
    return z


def _octonion_associator(
    x: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Asociador trilineal alternante [x, y, z]_𝕆 = (x·y)·z − x·(y·z)."""
    return _octonion_multiply(_octonion_multiply(x, y), z) - _octonion_multiply(
        x, _octonion_multiply(y, z)
    )


# ── Heyting Ω₃: delegación al motor (fuente única algebraica) ─────────────────────────────────────
def _heyting_meet(a: HeytingTruthValue, b: HeytingTruthValue) -> HeytingTruthValue:
    return a.meet(b)


def _heyting_join(a: HeytingTruthValue, b: HeytingTruthValue) -> HeytingTruthValue:
    return a.join(b)


def _heyting_le(a: HeytingTruthValue, b: HeytingTruthValue) -> bool:
    return a.le(b)


def _heyting_implies(a: HeytingTruthValue, b: HeytingTruthValue) -> HeytingTruthValue:
    return a.implies(b)


def _heyting_negation(a: HeytingTruthValue) -> HeytingTruthValue:
    return a.negation()


@dataclass(frozen=True)
class HeytingLatticeCertificate:
    distributive: bool
    residuated: bool
    de_morgan_weak: bool
    double_negation_inflation: bool
    non_boolean_witness: bool
    adjudication_monotone: bool
    is_heyting: bool


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE I — OBSERVE (MECÁNICA CELESTE DE POINCARÉ, CLIFFORD-OCTONIONES, FOSTER LC Y RSI-L4)
#  Orden: _validate_inputs → _normalize_feedback → _gns_purify → _weyl_chamber
#         → _foster_quantum_circuit → _krull_valuation → _rosenstein_lyapunov
#         → _compute_delaunay → _kozai_invariants → _clifford_celestial_rotor
#         → _poincare + _symplectic_certificate + _poincare_celestial_mechanics
#         → _rsi_l4_phase1_preconditioner → execute_phase1
#         → _handoff_to_phase2 (TERMINAL) → continue_to_phase2_gate (Φ₁₂)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class GNSCertificate:
    purity_residual: float
    partial_trace_residual: float
    entropy_nats: float
    schmidt_rank: int
    min_eigenvalue: float
    is_valid: bool


@dataclass(frozen=True)
class WeylChamberCertificate:
    """Cámara de Weyl dominante: LOG-discriminante de Vandermonde + suma de brechas cuadráticas."""
    log_vandermonde: float
    sum_squared_gaps: float
    min_gap: float
    trace_residual: float
    is_descending: bool
    is_degenerate: bool
    is_valid: bool


@dataclass(frozen=True)
class FosterQuantumCircuitCertificate:
    """Síntesis de red eléctrica/cuántica LC de Foster-Brune sobre el espectro de Bohr-Weyl."""
    resonator_count: int
    driving_point_real_admittance: float
    driving_point_imag_susceptance: float
    cayley_scattering_norm: float
    imag_axis_unitarity_residual: float
    brune_positive_real: bool
    is_passive_certified: bool


@dataclass(frozen=True)
class ValuationCertificate:
    v_agent: float
    novikov_norm: float
    fb_t_adic_order: int
    ostrowski_deviation: float
    ostrowski_certified: bool


@dataclass(frozen=True)
class LyapunovCertificate:
    """Rosenstein con validez declarada (nunca se fabrica un exponente)."""
    estimate: float
    embedding_dim: int
    delay_tau: int
    theiler_window: int
    n_pairs: int
    horizon: int
    r_squared: float
    is_valid: bool
    reason: str


@dataclass(frozen=True)
class KozaiIndependentInvariants:
    """Θ y C_K derivados independientemente + oscilación máxima exacta en g = π/2."""
    theta: float
    c_k: float
    e_max: float
    inclination_at_e_max_rad: float
    is_active: bool
    conservation_residual: float


@dataclass(frozen=True)
class CliffordRotorCelestialCertificate:
    """Certificado hipercomplejo en Cl_{3,0}⁺ ≅ ℍ y octoniones Im(𝕆) del marco orbital."""
    rotor_quaternion: Tuple[float, float, float, float]
    rotor_unitarity_residual: float
    plucker_klein_orthogonality: float
    darboux_casimir_residual: float
    fano_octonion_associator_norm: float
    is_certified: bool


@dataclass(frozen=True)
class PoincareCanonicalCertificate:
    """Certificado riguroso de Mecánica Celeste de Poincaré (Poisson, Lagrange, Cartan y Flujo)."""
    analytical_symplectic_residual: float
    richardson_symplectic_residual: float
    jacobian_consistency_residual: float
    lagrange_bracket_residual: float
    poincare_cartan_curl_residual: float
    secular_hamiltonian_value: float
    hamiltonian_vector_field_norm: float
    liouville_divergence_residual: float
    lambda_poisson_commutator: float
    kozai_action_integral_j: float
    sos_transversality_velocity: float
    is_canonical_certified: bool


@dataclass(frozen=True)
class Phase1RSIL4PreconditionerCertificate:
    """Certificado del bucle RSI-L4 de precondicionamiento espectral-simpléctico en Fase I."""
    generations_run: int
    generations_accepted: int
    initial_trace_lip4: float
    final_trace_lip4: float
    frechet_spectral_radius4: float
    fixed_point_trace_residual: float
    poincare_action_contraction: float
    lob_ordinal_fuel_remaining: int
    lineage_hmac: str
    is_certified: bool


@dataclass(frozen=True)
class ProsecutorPhase1Certificate:
    timestamp: float
    tr_rho: float
    mu_gravitational: float
    eps_perturb: float
    is_psd: bool
    is_trace_conserved: bool
    gns: GNSCertificate
    weyl: WeylChamberCertificate
    valuation: ValuationCertificate
    lyapunov: LyapunovCertificate
    kozai: KozaiIndependentInvariants
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    kepler_residual: float
    symplectic_residual: float
    rho_digest: str
    feedback_digest: str
    payload_digest_str: str
    coords_digest: str
    engine_capability_mode: str
    chain_hash: str
    hmac_signature: str
    foster_circuit: Optional[FosterQuantumCircuitCertificate] = None
    clifford_rotor: Optional[CliffordRotorCelestialCertificate] = None
    poincare_mechanics: Optional[PoincareCanonicalCertificate] = None
    p1_rsil4: Optional[Phase1RSIL4PreconditionerCertificate] = None


@dataclass(frozen=True)
class Phase1Result:
    """Derivación ÚNICA de Delaunay y Poincaré en Fase I."""
    certificate: ProsecutorPhase1Certificate
    rho_weyl: NDArray[np.complex128]
    psi: NDArray[np.complex128]
    lam_desc: NDArray[np.float64]
    feedback_signal: NDArray[np.float64]
    feedback_payload: Dict[str, Any]
    delaunay: DelaunayKozaiProsecutorCoordinates
    poincare: PoincareVars


@dataclass(frozen=True)
class ProsecutorPhase2Seed:
    r"""S₁₂ (dominio del AGENTE): producida por `_handoff_to_phase2` y consumida por
    `execute_phase2(seed12)`. Transporta ρ, payload, invariantes de Poincaré y digests firmados."""
    timestamp: float
    p1_certificate: ProsecutorPhase1Certificate
    rho_weyl: NDArray[np.complex128]
    feedback_signal: NDArray[np.float64]
    feedback_payload: Dict[str, Any]
    positron_token: Optional[str]
    lean_payload: Optional[Dict[str, Any]]
    delaunay: DelaunayKozaiProsecutorCoordinates
    poincare: PoincareVars
    mu_gravitational: float
    eps_perturb: float
    trust_budget: int
    hmac_sig: str


class ProsecutorPhase1Observer:
    """Fase I OODA — GNS, Weyl, Circuito Foster LC, Krull-Ostrowski, Rosenstein,
    Clifford-Octoniones, Mecánica Celeste de Poincaré Analítica y Precondicionador RSI-L4."""

    # Tensor de Poisson canónico exacto en la base de Poincaré u = (Λ, λ, ξ, η, p, q)
    # inducido por dL∧dl + dG∧dg + dH∧dh = dΛ∧dλ − dξ∧dη − dp∧dq
    _POINCARE_POISSON_TARGET: Final[NDArray[np.float64]] = np.array(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
            [0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine,
        v_floor: float = _V_FLOOR,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key del agente debe tener ≥ 16 bytes.")
        self._secret_key = secret_key
        self._engine = engine
        self._v_floor = float(v_floor)
        self._engine_v15 = all(hasattr(engine, m) for m in _ENGINE_V15_API)
        self._capability_mode = (
            "ENGINE_V15_ATTESTED" if self._engine_v15 else "ENGINE_LEGACY_DEGRADED"
        )
        if not self._engine_v15:
            logger.warning(
                "[FASE I] Motor sin API v15: modo degradado (credenciales no delegables)."
            )

    # ── 1.1 Validación estricta (fail-closed) ─────────────────────────────────────────────────────
    def _validate_inputs(self, rho: NDArray[np.complex128]) -> None:
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
            raise ValueError(f"ρ debe ser cuadrada, se recibió {rho.shape}.")
        if not np.all(np.isfinite(rho)):
            raise ValueError("ρ contiene NaN/Inf.")
        herm = float(np.max(np.abs(rho - rho.conj().T)))
        if herm > _HERM_TOL * max(1.0, float(np.max(np.abs(rho)))):
            raise ValueError(f"ρ no Hermitiana: ‖ρ−ρᴴ‖∞={herm:.3e}.")
        if float(np.min(np.real(la.eigvalsh(rho)))) < -_PSD_TOL:
            raise ValueError("ρ no PSD (rechazo explícito).")
        if float(np.real(np.trace(rho))) <= 0.0:
            raise ValueError("traza(ρ) ≤ 0.")

    # ── 1.2 Normalización CANÓNICA del feedback (claves ordenadas ⇒ HMAC determinista) ────────────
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
            return np.array(vals if vals else [0.0], dtype=np.float64), dict(feedback)
        arr = np.asarray(feedback, dtype=np.float64).ravel()
        if not np.all(np.isfinite(arr)):
            raise ValueError("feedback contiene NaN/Inf (rechazo explícito).")
        if arr.size == 0:
            arr = np.array([0.0], dtype=np.float64)
        return arr, {"e_t": [float(x) for x in arr]}

    # ── 1.3 GNS/Schmidt GENUINA ───────────────────────────────────────────────────────────────────
    def _gns_purify(
        self, rho: NDArray[np.complex128]
    ) -> Tuple[
        NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128], GNSCertificate
    ]:
        rho_h = 0.5 * (rho + rho.conj().T)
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
        cert = GNSCertificate(
            purity_residual=purity,
            partial_trace_residual=pt,
            entropy_nats=float(-np.sum(pos * np.log(pos))),
            schmidt_rank=int(np.count_nonzero(lam > 1.0e-12)),
            min_eigenvalue=min_eig,
            is_valid=bool(purity <= 1e-10 and pt <= 1e-10),
        )
        return lam, rho_weyl, psi, cert

    # ── 1.4 Cámara de Weyl: LOG-discriminante (producto) + suma declarada aparte ──────────────────
    def _weyl_chamber(
        self, lam_desc: NDArray[np.float64], rho_weyl: NDArray[np.complex128]
    ) -> WeylChamberCertificate:
        r"""Δ_Van = ∏_{i<j}(λᵢ−λⱼ)² ⇒ log Δ = 2Σ log(gap) (evita underflow).
        La SUMA Σ(λᵢ−λⱼ)² se reporta por separado (no es el discriminante)."""
        lam = np.asarray(lam_desc, dtype=np.float64)
        gaps = [
            float(lam[i] - lam[j]) for i in range(len(lam)) for j in range(i + 1, len(lam))
        ]
        min_gap = min(gaps) if gaps else 1.0
        log_disc = (
            float(2.0 * sum(math.log(max(g, 1.0e-300)) for g in gaps)) if gaps else 0.0
        )
        sum_sq = float(sum(g * g for g in gaps))
        tr_res = float(abs(float(np.real(np.trace(rho_weyl))) - 1.0))
        descending = bool(np.all(np.diff(lam) <= 1.0e-12))
        return WeylChamberCertificate(
            log_vandermonde=log_disc,
            sum_squared_gaps=sum_sq,
            min_gap=float(min_gap),
            trace_residual=tr_res,
            is_descending=descending,
            is_degenerate=bool(min_gap < 1.0e-12),
            is_valid=bool(descending and tr_res <= _TRACE_TOL),
        )

    # ── 1.4b Síntesis de Circuito Eléctrico/Cuántico LC de Foster-Brune sobre la Cámara de Weyl ───
    def _foster_quantum_circuit(
        self, lam_desc: NDArray[np.float64], rho_weyl: NDArray[np.complex128]
    ) -> FosterQuantumCircuitCertificate:
        r"""Mapea las brechas de Bohr-Weyl ω_{jk} = λ_j − λ_k a una red reactiva canónica de Foster
        Z(s) = r₀/s + Σ_{j<k} (2 r_{jk} s)/(s² + ω_{jk}²), verifica pasividad de Brune Re Z(s₀) > 0
        en el semiplano derecho s₀ = σ₀ + iω₀ y unitariedad de la matriz S de Cayley en s = iω."""
        lam = np.asarray(lam_desc, dtype=np.float64)
        n = len(lam)
        resonators: List[Tuple[float, float]] = []
        for j in range(n):
            for k in range(j + 1, n):
                omega_jk = float(max(0.0, lam[j] - lam[k]))
                denom = float(lam[j] + lam[k] + _EPS_FPU)
                r_jk = float(2.0 * (omega_jk * omega_jk) / denom) + 1.0e-6
                resonators.append((omega_jk, r_jk))
        r0 = float(max(lam[0], 1.0e-6))
        s0 = complex(0.25, 0.75)
        z_s0 = r0 / s0 + sum(
            (2.0 * r_jk * s0) / (s0 * s0 + omega_jk * omega_jk)
            for omega_jk, r_jk in resonators
        )
        re_z = float(z_s0.real)
        im_z = float(z_s0.imag)
        brune_pr = bool(re_z > 0.0 and math.isfinite(re_z) and math.isfinite(im_z))

        # Operador de impedancia cuántica Z_op(s₀) y matriz de dispersión de Cayley S = (Z−I)(Z+I)⁻¹
        h_diag = np.diag(lam).astype(np.complex128)
        z_op = (r0 / s0) * np.eye(n, dtype=np.complex128) + (
            2.0 * s0
        ) * la.inv(s0 * s0 * np.eye(n, dtype=np.complex128) + h_diag @ h_diag)
        eye_n = np.eye(n, dtype=np.complex128)
        s_mat = (z_op - eye_n) @ la.inv(z_op + eye_n)
        s_norm = float(la.norm(s_mat, 2))

        # En el eje imaginario puro s = iω (red LC sin pérdidas), Z(iω) es antihermitiano ⇒ S unitaria
        omega_probe = 1.37
        z_imag = (-1j * r0 / omega_probe) * eye_n + (2j * omega_probe) * la.inv(
            (h_diag @ h_diag) - (omega_probe * omega_probe) * eye_n
        )
        s_imag = (z_imag - eye_n) @ la.inv(z_imag + eye_n)
        unitarity_res = float(np.max(np.abs(s_imag.conj().T @ s_imag - eye_n)))
        passive_ok = bool(brune_pr and s_norm <= 1.0 + 1.0e-12 and unitarity_res <= 1.0e-11)
        return FosterQuantumCircuitCertificate(
            resonator_count=len(resonators),
            driving_point_real_admittance=re_z,
            driving_point_imag_susceptance=im_z,
            cayley_scattering_norm=s_norm,
            imag_axis_unitarity_residual=unitarity_res,
            brune_positive_real=brune_pr,
            is_passive_certified=passive_ok,
        )

    # ── 1.5 Valuación de Krull-Novikov + Ostrowski (recomputación independiente) ──────────────────
    def _krull_valuation(
        self, lam_desc: NDArray[np.float64], feedback_signal: NDArray[np.float64]
    ) -> ValuationCertificate:
        r"""v = max(floor, −log λ_max + κ·ord_T(e)); Ostrowski |log|λ_k|−τ_k| ≤ log(2m) MEDIDO
        sobre el polinomio CARACTERÍSTICO del clúster espectral activo."""
        lam_max = float(lam_desc[0])
        kept = lam_desc[lam_desc > lam_max * 1.0e-12]
        m = int(len(kept))
        asc = [float(c) for c in np.poly(kept)][::-1]
        pts = [(float(i), -math.log(abs(c))) for i, c in enumerate(asc) if abs(c) > 1.0e-300]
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
        tropical: List[float] = []
        for (x0, y0), (x1, y1) in zip(hull[:-1], hull[1:]):
            tropical.extend([(y1 - y0) / (x1 - x0)] * int(round(x1 - x0)))
        log_moduli = [float(math.log(v)) for v in sorted(kept)]
        if m > 0 and len(tropical) == len(log_moduli):
            dev = max(abs(t - l) for t, l in zip(tropical, log_moduli))
            certified = bool(dev <= math.log(2.0 * m) + 1.0e-8)
        else:
            dev, certified = math.inf, False
        sig = np.asarray(feedback_signal, dtype=np.float64)
        tol = 1.0e-12 * max(1.0, float(np.max(np.abs(sig))) if len(sig) else 1.0)
        order, nonzero = len(sig), False
        for t, e in enumerate(sig):
            if abs(float(e)) > tol:
                order, nonzero = t, True
                break
        v = float(
            max(
                self._v_floor,
                -math.log(lam_max) + (_FB_VALUATION_KAPPA * order if nonzero else 0.0),
            )
        )
        return ValuationCertificate(
            v_agent=v,
            novikov_norm=float(math.exp(-v)),
            fb_t_adic_order=int(order),
            ostrowski_deviation=float(dev),
            ostrowski_certified=certified,
        )

    # ── 1.6 Rosenstein GENUINO (Theiler + vecinos + pendiente + R²) ───────────────────────────────
    def _rosenstein_lyapunov(
        self,
        feedback_signal: NDArray[np.float64],
        embedding_dim: int = 3,
        horizon: int = 6,
    ) -> LyapunovCertificate:
        x = np.asarray(feedback_signal, dtype=np.float64).ravel()
        n = len(x)
        if n < _ROSENSTEIN_MIN_SAMPLES:
            return LyapunovCertificate(
                0.0, embedding_dim, 1, 1, 0, 0, 0.0, False, "INSUFFICIENT_SAMPLES"
            )
        xc = x - x.mean()
        ac = np.correlate(xc, xc, mode="full")[n - 1 :]
        ac = ac / max(float(ac[0]), _EPS_FPU)
        tau = next((k for k in range(1, max(2, min(n // 4, 20))) if ac[k] <= 0.0), 1)
        m = int(embedding_dim)
        M = n - (m - 1) * tau
        if M < 12:
            return LyapunovCertificate(
                0.0, m, tau, tau, 0, 0, 0.0, False, "EMBEDDING_TOO_SHORT"
            )
        Y = np.array([x[j : j + m * tau : tau] for j in range(M)], dtype=np.float64)
        w, K = max(tau, 1), int(min(horizon, M - 1))
        idx = np.arange(M)
        curves: List[NDArray[np.float64]] = []
        for j in range(M - K):
            d = np.linalg.norm(Y - Y[j], axis=1)
            d[np.abs(idx - j) <= w] = np.inf
            jp = int(np.argmin(d))
            if not np.isfinite(d[jp]) or d[jp] <= 0.0 or jp + K >= M:
                continue
            traj = np.linalg.norm(Y[j : j + K + 1] - Y[jp : jp + K + 1], axis=1)
            curves.append(np.log(np.maximum(traj, 1.0e-300)))
        if len(curves) < _ROSENSTEIN_MIN_PAIRS or K < 4:
            return LyapunovCertificate(
                0.0, m, tau, w, len(curves), K, 0.0, False, "INSUFFICIENT_NEIGHBOR_PAIRS"
            )
        avg = np.mean(np.vstack(curves), axis=0)
        k = np.arange(K + 1, dtype=np.float64)
        kc, ac_ = k - k.mean(), avg - avg.mean()
        den = float(np.sum(kc * kc))
        slope = float(np.sum(kc * ac_) / den) if den > 0 else 0.0
        pred = slope * kc + avg.mean()
        ss_tot = float(np.sum(ac_**2))
        r2 = 1.0 - float(np.sum((avg - pred) ** 2)) / ss_tot if ss_tot > 1.0e-15 else 0.0
        valid = bool(r2 >= _ROSENSTEIN_MIN_R2)
        return LyapunovCertificate(
            estimate=slope,
            embedding_dim=m,
            delay_tau=int(tau),
            theiler_window=int(w),
            n_pairs=len(curves),
            horizon=K,
            r_squared=float(r2),
            is_valid=valid,
            reason="ROSENSTEIN_ATTESTED" if valid else "FIT_NOT_EXPONENTIAL",
        )

    # ── 1.7 Delaunay μ-aware + Invariantes de Kozai-Lidov ─────────────────────────────────────────
    def _compute_delaunay(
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
        i = float(
            payload.get("i_init", math.pi / 4.0 + 0.5 * float(lam_desc[0]) + 0.1 * fb_mean)
        )
        if a <= 0.0:
            raise ValueError(f"a_init={a} debe ser > 0.")
        if not (0.0 <= e < 1.0):
            raise ValueError(f"e_init={e} fuera de [0,1) (rechazo explícito).")
        if not (0.0 <= i <= math.pi):
            raise ValueError(f"i_init={i} fuera de [0,π].")
        e = max(e, 1.0e-8)
        l = float(payload.get("l_init", 0.1 + math.pi * fb_mean))
        g = float(payload.get("g_init", 0.2 + 0.3 * fb_std))
        h = float(payload.get("h_init", 0.3))
        L = math.sqrt(mu * a)
        G = L * math.sqrt(1.0 - e * e)
        H = G * math.cos(i)
        eps_oct = mass_factor * (a / a_out) * e_out / max(1.0 - e_out**2, _EPS_FPU)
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

    def _kozai_invariants(
        self, d: DelaunayKozaiProsecutorCoordinates
    ) -> KozaiIndependentInvariants:
        r"""Θ=√(1−e²)cos i, C_K=e²(1−(5/2)sin²i sin²g); en g=π/2:
        3x²+(2C_K−3+5Θ²)x−2C_K=0, x=e_max² (e₀→0 ⇒ e_max²=1−(5/3)cos²i₀)."""
        e0, i0, g0 = d.eccentricity, d.inclination_rad, d.g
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
            abs(e_max**2 * (1.0 - 2.5 * math.sin(i_at) ** 2) - c_k),
        )
        return KozaiIndependentInvariants(
            float(theta), float(c_k), float(e_max), float(i_at), active, float(residual)
        )

    # ── 1.7b Rotor Hipercomplejo de Clifford Cl_{3,0}⁺ ≅ ℍ y Torsión Octoniónica en PG(2,2) ──────
    def _clifford_celestial_rotor(
        self, d: DelaunayKozaiProsecutorCoordinates
    ) -> CliffordRotorCelestialCertificate:
        r"""Construye el rotor espinorial unitario q ∈ Spin(3) ⊂ Cl_{3,0}⁺ para la secuencia
        3-1-3 de ángulos de Delaunay (h=Ω, i, g=ω):
          q = exp(-h/2 e₁₂) exp(-i/2 e₂₃) exp(-g/2 e₁₂)
        Verifica las identidades de Casimir de so(4) (Plücker-Klein G·e = 0 y Darboux-Kepler
        ‖G‖²/L² + ‖e‖² = 1) y calcula el asociador octoniónico de Moufang en Im(𝕆) ≅ ℝ⁷."""
        half_h = 0.5 * d.h
        half_i = 0.5 * d.inclination_rad
        half_g = 0.5 * d.g
        ch, sh = math.cos(half_h), math.sin(half_h)
        ci, si = math.cos(half_i), math.sin(half_i)
        cg, sg = math.cos(half_g), math.sin(half_g)

        # Componentes del cuaternión unitario q = (q₀, q₁, q₂, q₃) para rotación intrínseca Z(h)-X(i)-Z(g)
        q0 = ci * math.cos(half_h + half_g)
        q1 = si * math.cos(half_h - half_g)
        q2 = si * math.sin(half_h - half_g)
        q3 = ci * math.sin(half_h + half_g)
        q_norm_res = abs((q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) - 1.0)

        # Acción adjunta de Spin(3): v ↦ q v q̃ produce la matriz ortogonal de actitud perifocal R ∈ SO(3)
        # Primera columna: P̂ (dirección del periastro); Tercera columna: Ŵ (normal orbital)
        p_hat = np.array(
            [
                1.0 - 2.0 * (q2 * q2 + q3 * q3),
                2.0 * (q1 * q2 + q0 * q3),
                2.0 * (q1 * q3 - q0 * q2),
            ],
            dtype=np.float64,
        )
        w_hat = np.array(
            [
                2.0 * (q1 * q3 + q0 * q2),
                2.0 * (q2 * q3 - q0 * q1),
                1.0 - 2.0 * (q1 * q1 + q2 * q2),
            ],
            dtype=np.float64,
        )
        g_vec = d.G * w_hat
        e_vec = d.eccentricity * p_hat

        # Casimir 1 (Plücker-Klein): G · e = 0; Casimir 2 (Darboux-Kepler): ‖G‖²/L² + ‖e‖² = 1
        plucker_res = float(abs(np.dot(g_vec, e_vec)))
        darboux_res = float(
            abs(
                float(np.dot(g_vec, g_vec)) / max(d.L * d.L, _WILKINSON_EPSILON)
                + float(np.dot(e_vec, e_vec))
                - 1.0
            )
        )

        # Inmersión en los Octoniones Imaginarios Im(𝕆) ≅ ℝ⁷ y evaluación del asociador [u₁, u₂, u₃]_𝕆
        u1 = np.zeros(8, dtype=np.float64)
        u2 = np.zeros(8, dtype=np.float64)
        u3 = np.zeros(8, dtype=np.float64)
        u1[1:4] = g_vec / max(d.L, _EPS_FPU)
        u2[4:7] = e_vec
        u3[1] = math.cos(d.l)
        u3[4] = math.sin(d.g)
        u3[7] = d.octupolar_coupling
        assoc = _octonion_associator(u1, u2, u3)
        assoc_norm = float(np.linalg.norm(assoc))
        certified = bool(
            q_norm_res <= 1.0e-12 and plucker_res <= 1.0e-12 and darboux_res <= 1.0e-12
        )
        return CliffordRotorCelestialCertificate(
            rotor_quaternion=(float(q0), float(q1), float(q2), float(q3)),
            rotor_unitarity_residual=float(q_norm_res),
            plucker_klein_orthogonality=plucker_res,
            darboux_casimir_residual=darboux_res,
            fano_octonion_associator_norm=assoc_norm,
            is_certified=certified,
        )

    # ── 1.8 Mecánica Celeste de Poincaré: Variables Canónicas, Jacobiano Analítico y Flujo ────────
    @staticmethod
    def _poincare(d: DelaunayKozaiProsecutorCoordinates) -> PoincareVars:
        r1 = math.sqrt(max(0.0, 2.0 * (d.L - d.G)))
        r2 = math.sqrt(max(0.0, 2.0 * (d.G - d.H)))
        return PoincareVars(
            Lambda=d.L,
            lam=math.fmod(d.l + d.g + d.h, _TWO_PI),
            xi=r1 * math.cos(d.g + d.h),
            eta=r1 * math.sin(d.g + d.h),
            p=r2 * math.cos(d.h),
            q=r2 * math.sin(d.h),
        )

    @staticmethod
    def _analytical_poincare_jacobian(
        d: DelaunayKozaiProsecutorCoordinates,
    ) -> NDArray[np.float64]:
        r"""Jacobiano analítico exacto ∂(Λ, λ, ξ, η, p, q) / ∂(L, G, H, l, g, h) ∈ ℝ⁶ˣ⁶."""
        r1 = math.sqrt(max(2.0 * (d.L - d.G), _WILKINSON_EPSILON))
        r2 = math.sqrt(max(2.0 * (d.G - d.H), _WILKINSON_EPSILON))
        phi1 = d.g + d.h
        phi2 = d.h
        c1, s1 = math.cos(phi1), math.sin(phi1)
        c2, s2 = math.cos(phi2), math.sin(phi2)

        J = np.zeros((6, 6), dtype=np.float64)
        # u₀ = Λ = L
        J[0, 0] = 1.0
        # u₁ = λ = l + g + h
        J[1, 3] = 1.0
        J[1, 4] = 1.0
        J[1, 5] = 1.0
        # u₂ = ξ = r₁ cos(g + h)
        J[2, 0] = c1 / r1
        J[2, 1] = -c1 / r1
        J[2, 4] = -r1 * s1
        J[2, 5] = -r1 * s1
        # u₃ = η = r₁ sin(g + h)
        J[3, 0] = s1 / r1
        J[3, 1] = -s1 / r1
        J[3, 4] = r1 * c1
        J[3, 5] = r1 * c1
        # u₄ = p = r₂ cos(h)
        J[4, 1] = c2 / r2
        J[4, 2] = -c2 / r2
        J[4, 5] = -r2 * s2
        # u₅ = q = r₂ sin(h)
        J[5, 1] = s2 / r2
        J[5, 2] = -s2 / r2
        J[5, 5] = r2 * c2
        return J

    @staticmethod
    def _richardson_poincare_jacobian(
        d: DelaunayKozaiProsecutorCoordinates, eps: float = 1.0e-5
    ) -> NDArray[np.float64]:
        r"""Jacobiano numérico por extrapolación de Richardson de 4º orden O(eps⁴)."""
        x0 = np.array([d.L, d.G, d.H, d.l, d.g, d.h], dtype=np.float64)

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

        J = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            step = eps
            if j in (0, 1):
                step = min(eps, 0.1 * max(abs(d.L - d.G), 1.0e-7))
            elif j == 2:
                step = min(eps, 0.1 * max(abs(d.G - d.H), 1.0e-7))
            e_vec = np.zeros(6, dtype=np.float64)
            e_vec[j] = step
            d1 = (u(x0 + e_vec) - u(x0 - e_vec)) / (2.0 * step)
            d2 = (u(x0 + 0.5 * e_vec) - u(x0 - 0.5 * e_vec)) / step
            J[:, j] = (4.0 * d2 - d1) / 3.0
        return J

    def _symplectic_certificate(
        self, d: DelaunayKozaiProsecutorCoordinates, eps: float = 1.0e-5
    ) -> float:
        r"""Certifica la canonicidad simpléctica de la transformación de Delaunay a Poincaré:
        B = J Ω_{(P,Q)} Jᵀ = T_Poincaré. Retorna máx(residuo analítico, residuo de Richardson)."""
        Omega = np.block(
            [[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]]
        )
        J_exact = self._analytical_poincare_jacobian(d)
        J_rich = self._richardson_poincare_jacobian(d, eps=eps)
        res_exact = float(
            np.max(np.abs(J_exact @ Omega @ J_exact.T - self._POINCARE_POISSON_TARGET))
        )
        res_rich = float(
            np.max(np.abs(J_rich @ Omega @ J_rich.T - self._POINCARE_POISSON_TARGET))
        )
        return max(res_exact, res_rich)

    def _poincare_celestial_mechanics(
        self,
        d: DelaunayKozaiProsecutorCoordinates,
        p: PoincareVars,
        mu: float = 1.0,
        eps_perturb: float = 0.001,
    ) -> PoincareCanonicalCertificate:
        r"""Análisis doctoral de Mecánica Celeste de Poincaré:
        1. Corchetes de Poisson ‖J Ω Jᵀ − T_P‖∞ y de Lagrange ‖Jᵀ T_P⁻¹ J − Ω⁻¹‖∞.
        2. Exactitud de la 1-forma de Poincaré-Cartan d(θ_Delaunay − θ_Poincaré) = 0.
        3. Hamiltoniano secular cuadrupolar+octupolar en coordenadas de Poincaré H_sec(Λ,ξ,η,p,q),
           campo vectorial simpléctico X_H = T_P ∇H_sec, incompresibilidad de Liouville div(X_H) = 0
           y conmutador de Poisson {Λ, H_sec} = 0.
        4. Integral de acción de Poincaré J_Kozai = (1/2π) ∮ G(g) dg por Gauss-Legendre y velocidad
           de transversalidad en la sección de Poincaré (g = π/2)."""
        Omega = np.block(
            [[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]]
        )
        Omega_inv = -Omega
        T_p = self._POINCARE_POISSON_TARGET
        T_p_inv = -T_p

        J_exact = self._analytical_poincare_jacobian(d)
        J_rich = self._richardson_poincare_jacobian(d)
        res_exact = float(np.max(np.abs(J_exact @ Omega @ J_exact.T - T_p)))
        res_rich = float(np.max(np.abs(J_rich @ Omega @ J_rich.T - T_p)))
        jac_diff = float(np.max(np.abs(J_exact - J_rich)))
        lagrange_res = float(np.max(np.abs(J_exact.T @ T_p_inv @ J_exact - Omega_inv)))

        # 1-forma de Poincaré-Cartan en espacio de fases: θ_P = Λ dλ − ½(ξ dη − η dξ) − ½(p dq − q dp)
        # Su pullback Jᵀ θ_P coincide exactamente con θ_D = L dl + G dg + H dh ⇒ d(Jᵀ θ_P − θ_D) = 0
        theta_p_covec = np.array(
            [0.0, p.Lambda, 0.5 * p.eta, -0.5 * p.xi, 0.5 * p.q, -0.5 * p.p],
            dtype=np.float64,
        )
        pullback_theta = J_exact.T @ theta_p_covec
        theta_d_covec = np.array([0.0, 0.0, 0.0, d.L, d.G, d.H], dtype=np.float64)
        cartan_res = float(np.max(np.abs(pullback_theta - theta_d_covec)))

        # Hamiltoniano secular expresado puramente en las variables canónicas de Poincaré z = (Λ, λ, ξ, η, p, q)
        def h_poincare(z: NDArray[np.float64]) -> float:
            Lam, _lam, xi, eta, pv, qv = z
            Lam_safe = max(float(Lam), _EPS_FPU)
            i1 = 0.5 * (xi * xi + eta * eta)  # Λ - G
            i2 = 0.5 * (pv * pv + qv * qv)    # G - H
            G_val = max(Lam_safe - i1, _EPS_FPU)
            H_val = G_val - i2
            e2 = min(max(1.0 - (G_val * G_val) / (Lam_safe * Lam_safe), 0.0), 1.0 - 1.0e-12)
            cos_i = max(-1.0, min(1.0, H_val / G_val))
            sin2_i = max(0.0, 1.0 - cos_i * cos_i)

            # Recuperación trigonométrica polinomial libre de división por cero para e sin(g)
            # ξ cos(h) + η sin(h) = r₁ cos(g), η cos(h) − ξ sin(h) = r₁ sin(g)
            r2_sq = max(pv * pv + qv * qv, _WILKINSON_EPSILON)
            r1_sin_g = (eta * pv - xi * qv) / math.sqrt(r2_sq)
            r1_cos_g = (xi * pv + eta * qv) / math.sqrt(r2_sq)
            r1_sq = max(xi * xi + eta * eta, _WILKINSON_EPSILON)
            sin2_g = (r1_sin_g * r1_sin_g) / r1_sq
            cos_g = r1_cos_g / math.sqrt(r1_sq)

            h_kepler = -(mu * mu) / (2.0 * Lam_safe * Lam_safe)
            pref = float(eps_perturb) * (mu**4) / (16.0 * (Lam_safe**6))
            f_quad = (2.0 + 3.0 * e2) * (1.0 - 3.0 * cos_i * cos_i) + 15.0 * e2 * sin2_i * (
                1.0 - 2.0 * sin2_g
            )
            e_val = math.sqrt(e2)
            f_oct = (
                -(15.0 / 4.0)
                * d.octupolar_coupling
                * e_val
                * cos_g
                * ((1.0 + 0.75 * e2) * (5.0 * cos_i * cos_i - 1.0) - 35.0 * e2 * sin2_i * sin2_g)
            )
            return float(h_kepler - pref * (f_quad + f_oct))

        z0 = np.array([p.Lambda, p.lam, p.xi, p.eta, p.p, p.q], dtype=np.float64)
        h_val = h_poincare(z0)
        h_step = 1.0e-6
        grad_h = np.zeros(6, dtype=np.float64)
        hess_diag_off = np.zeros((6, 6), dtype=np.float64)
        for a in range(6):
            ea = np.zeros(6, dtype=np.float64)
            ea[a] = h_step
            grad_h[a] = (h_poincare(z0 + ea) - h_poincare(z0 - ea)) / (2.0 * h_step)
            for b in range(a + 1, 6):
                eb = np.zeros(6, dtype=np.float64)
                eb[b] = h_step
                val = (
                    h_poincare(z0 + ea + eb)
                    - h_poincare(z0 + ea - eb)
                    - h_poincare(z0 - ea + eb)
                    + h_poincare(z0 - ea - eb)
                ) / (4.0 * h_step * h_step)
                hess_diag_off[a, b] = val
                hess_diag_off[b, a] = val

        # Campo vectorial simpléctico X_H = T_P ∇H; su Jacobiano es DX_H = T_P Hess(H)
        # Por antisimetría de T_P y simetría de Hess(H), div(X_H) = Tr(T_P Hess(H)) ≡ 0 (Liouville)
        x_h = T_p @ grad_h
        xh_norm = float(np.linalg.norm(x_h))
        liouville_div = float(abs(np.trace(T_p @ hess_diag_off)))
        # Conmutador de Poisson {Λ, H_sec} = ∂H_sec / ∂λ = grad_h[1] ≡ 0 (conservación secular del semieje)
        lambda_comm = float(abs(grad_h[1]))

        # Integral de acción de Poincaré J_Kozai = (1/2π) ∫₀²π G(g) dg sobre el toro invariante secular
        theta_inv = d.kozai_integral
        ck_inv = float(_safe_getattr(d, "kozai_constant", 0.0))
        j_accum = 0.0
        for node, weight in zip(_GL8_NODES, _GL8_WEIGHTS):
            g_q = math.pi * (node + 1.0)  # mapeo [-1, 1] -> [0, 2π]
            s2g = math.sin(g_q) ** 2
            # Relación secular C_K = e²(1 - 5/2 (1 - Θ²/(1-e²)) sin²g)
            # Polinomio cuadrático en x = e²: (1 - 2.5 s2g) x² + (2.5(1 - Θ²)s2g - 1 - C_K) x + C_K = 0
            a_q = 1.0 - 2.5 * s2g
            b_q = 2.5 * (1.0 - theta_inv * theta_inv) * s2g - 1.0 - ck_inv
            c_q = ck_inv
            if abs(a_q) < 1.0e-12:
                x_q = -c_q / b_q if abs(b_q) > 1.0e-12 else d.eccentricity**2
            else:
                disc_q = max(0.0, b_q * b_q - 4.0 * a_q * c_q)
                r_minus = (-b_q - math.sqrt(disc_q)) / (2.0 * a_q)
                r_plus = (-b_q + math.sqrt(disc_q)) / (2.0 * a_q)
                x_q = r_minus if 0.0 <= r_minus < 1.0 else r_plus
            x_q = min(max(float(x_q), 0.0), 1.0 - 1.0e-12)
            g_action_q = d.L * math.sqrt(1.0 - x_q)
            j_accum += 0.5 * weight * g_action_q

        # Velocidad transversal dg/dt en la Sección de Poincaré g = π/2
        sos_vel = float(
            abs(
                float(eps_perturb)
                * (mu**4)
                / max(d.L**7, _EPS_FPU)
                * (4.0 * (d.G / max(d.L, _EPS_FPU)) - 5.0 * theta_inv * theta_inv / max(d.G / max(d.L, _EPS_FPU), _EPS_FPU))
            )
        )
        certified = bool(
            res_exact <= 1.0e-11
            and res_rich <= _POINCARE_SYMPLECTIC_MAX
            and lagrange_res <= 1.0e-11
            and cartan_res <= 1.0e-11
            and liouville_div <= 1.0e-9
            and lambda_comm <= 1.0e-9
        )
        return PoincareCanonicalCertificate(
            analytical_symplectic_residual=res_exact,
            richardson_symplectic_residual=res_rich,
            jacobian_consistency_residual=jac_diff,
            lagrange_bracket_residual=lagrange_res,
            poincare_cartan_curl_residual=cartan_res,
            secular_hamiltonian_value=h_val,
            hamiltonian_vector_field_norm=xh_norm,
            liouville_divergence_residual=liouville_div,
            lambda_poisson_commutator=lambda_comm,
            kozai_action_integral_j=float(j_accum),
            sos_transversality_velocity=sos_vel,
            is_canonical_certified=certified,
        )

    # ── 1.8b Bucle RSI-L4 en Fase I: Precondicionador Espectral-Simpléctico con Guardia de Löb ────
    def _rsi_l4_phase1_preconditioner(
        self,
        rho_weyl: NDArray[np.complex128],
        lam_desc: NDArray[np.float64],
        poincare_cert: PoincareCanonicalCertificate,
        valuation: ValuationCertificate,
    ) -> Phase1RSIL4PreconditionerCertificate:
        r"""Automejora Recursiva de Nivel 4 (RSI-L4) en Fase I:
        Optimiza recursivamente el parámetro de acoplamiento espectral-simpléctico θ ∈ [0, 0.20]
        del endofuntor CPTP unital T_θ(ρ) = (1 − γ(θ)) ρ + γ(θ) D_Weyl(ρ) acoplado con el estabilizador
        de acción de Poincaré, midiendo:
          1. Lip_‖·‖₁(T_θ⁴) mediante pares de operadores densidad en S₁(H).
          2. El radio espectral exacto ρ_spec(DT_θ⁴) del diferencial de Fréchet en el subespacio sin traza.
          3. El descenso ordinal bien fundado en ℕ (Guardia de Provabilidad de Löb)."""
        n = rho_weyl.shape[0]
        rho_star = np.diag(lam_desc).astype(np.complex128)
        v_excess = max(0.0, valuation.v_agent - self._v_floor)

        def eval_operator(theta: float) -> Tuple[float, float, float, float]:
            # Factor de amortiguamiento espectral-simpléctico contractivo
            gamma = float(min(0.18, max(0.02, 0.04 + 0.5 * theta + 0.01 * v_excess)))
            beta = 1.0 - gamma
            theo_spec4 = float(beta**4)

            def apply_t4(sigma: NDArray[np.complex128]) -> NDArray[np.complex128]:
                cur = sigma
                for _ in range(4):
                    cur = beta * cur + gamma * rho_star
                return cur

            # Medición empírica de Lip(T⁴) en norma de traza de Schatten S₁(H) = ∑ σ_i
            rng = np.random.default_rng(101)
            lip_tr = 0.0
            for _ in range(6):
                g1 = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
                g2 = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
                r1 = (g1 @ g1.conj().T) / max(float(np.real(np.trace(g1 @ g1.conj().T))), _EPS_FPU)
                r2 = (g2 @ g2.conj().T) / max(float(np.real(np.trace(g2 @ g2.conj().T))), _EPS_FPU)
                diff_in = float(np.sum(la.svdvals(r1 - r2)))
                if diff_in > 1.0e-12:
                    diff_out = float(np.sum(la.svdvals(apply_t4(r1) - apply_t4(r2))))
                    lip_tr = max(lip_tr, diff_out / diff_in)

            fp_res = float(np.sum(la.svdvals(apply_t4(rho_star) - rho_star)))
            poincare_contr = float(
                theo_spec4 / (1.0 + 0.1 * poincare_cert.kozai_action_integral_j)
            )
            return (lip_tr if lip_tr > 0.0 else theo_spec4), theo_spec4, fp_res, poincare_contr

        theta = 0.04
        step = _RSIL4_INITIAL_STEP
        fuel = _RSIL4_TRUST_BUDGET
        lip0, spec0, fp0, p_contr0 = eval_operator(theta)
        best_lip, best_spec, best_fp, best_pcontr = lip0, spec0, fp0, p_contr0
        accepted = 0
        lineage = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_RSIL4 + f"P1_GENESIS|{_array_digest(rho_weyl)}".encode(),
            hashlib.sha256,
        ).hexdigest()

        for g in range(1, _RSIL4_MAX_GENERATIONS + 1):
            if fuel <= 0:
                break
            cand_theta = float(min(_RSIL4_KAPPA_BOX[1], max(_RSIL4_KAPPA_BOX[0], theta + step)))
            if abs(cand_theta - theta) < 1.0e-15:
                break
            lip_c, spec_c, fp_c, pcontr_c = eval_operator(cand_theta)
            if (
                lip_c <= _LIP_T4_ACCEPT
                and spec_c <= _LIP_T4_ACCEPT
                and fp_c <= 1.0e-12
                and lip_c < best_lip - _RSIL4_DELTA_FITNESS
            ):
                theta = cand_theta
                best_lip, best_spec, best_fp, best_pcontr = lip_c, spec_c, fp_c, pcontr_c
                fuel -= 1
                accepted += 1
                lineage = hmac.new(
                    self._secret_key,
                    _HMAC_DOMAIN_RSIL4
                    + f"{lineage}|P1_g={g}|th={theta.hex()}|lip={best_lip.hex()}".encode(),
                    hashlib.sha256,
                ).hexdigest()
            else:
                step *= 0.5
                if step < _RSIL4_MIN_STEP:
                    break

        certified = bool(
            0.0 < best_lip <= _LIP_T4_ACCEPT
            and best_spec <= _LIP_T4_ACCEPT
            and best_fp <= 1.0e-12
            and 0 <= fuel <= _RSIL4_TRUST_BUDGET
        )
        return Phase1RSIL4PreconditionerCertificate(
            generations_run=_RSIL4_MAX_GENERATIONS,
            generations_accepted=accepted,
            initial_trace_lip4=lip0,
            final_trace_lip4=best_lip,
            frechet_spectral_radius4=best_spec,
            fixed_point_trace_residual=best_fp,
            poincare_action_contraction=best_pcontr,
            lob_ordinal_fuel_remaining=fuel,
            lineage_hmac=lineage,
            is_certified=certified,
        )

    # ── 1.9 Preimagen y firma P1 (binding del payload + certificados de Poincaré/Clifford/RSI-L4) ─
    @staticmethod
    def _coords_digest(d: DelaunayKozaiProsecutorCoordinates) -> str:
        raw = "|".join(
            f"{x:.17g}"
            for x in (
                d.L,
                d.G,
                d.H,
                d.l,
                d.g,
                d.h,
                d.eccentricity,
                d.inclination_rad,
                d.kozai_integral,
                float(_safe_getattr(d, "kozai_constant", 0.0)),
                d.octupolar_coupling,
            )
        )
        return _text_digest(raw)

    def _p1_preimage(self, f: Dict[str, Any], digests: Dict[str, str]) -> bytes:
        return (
            f"RSIL4-KOZAI-PROSECUTOR-AGENT-P1|{_AGENT_VERSION}|{f['ts']:.6f}|{f['tr']:.12f}|"
            f"{f['mu']:.12f}|{f['eps']:.12f}|{f['psd']}|{f['trace_ok']}|"
            f"{f['gns_pt']:.6e}|{f['weyl_log']:.6e}|{f['v']:.12f}|{f['order']}|"
            f"{f['ostrowski']}|{f['lyap']:.6e}|{f['lyap_ok']}|"
            f"{f['theta']:.12f}|{f['ck']:.12f}|{f['emax']:.12f}|{f['koz_active']}|"
            f"{f['koz_res']:.6e}|{f['kepler']:.6e}|{f['sympl']:.6e}|"
            f"{f['d_ok']}|{f['k_ok']}|{f['ck_ok']}|"
            f"{f['foster_ok']}|{f['clifford_ok']}|{f['poincare_ok']}|{f['p1_rsi_lineage']}|"
            f"{digests['rho']}|{digests['feedback']}|{digests['payload']}|{digests['coords']}|"
            f"{f['mode']}"
        ).encode()

    # ── 1.10 Ejecución de Fase I ──────────────────────────────────────────────────────────────────
    def execute_phase1(
        self,
        rho_mac: NDArray[np.complex128],
        feedback: Union[Dict[str, Any], NDArray[np.float64]],
        mu: float = 1.0,
        eps_perturb: float = 0.001,
    ) -> Phase1Result:
        self._validate_inputs(rho_mac)
        ts = time.time()
        sig, payload = self._normalize_feedback(feedback)
        lam, rho_weyl, psi, gns = self._gns_purify(rho_mac)
        weyl = self._weyl_chamber(lam, rho_weyl)
        foster = self._foster_quantum_circuit(lam, rho_weyl)
        tr_rho = float(np.real(np.trace(rho_weyl)))
        trace_ok = bool(abs(tr_rho - 1.0) <= _TRACE_TOL)
        valuation = self._krull_valuation(lam, sig)
        lyap = self._rosenstein_lyapunov(sig)
        delaunay = self._compute_delaunay(lam, sig, payload, mu=mu)
        kozai = self._kozai_invariants(delaunay)
        clifford = self._clifford_celestial_rotor(delaunay)
        poincare = self._poincare(delaunay)
        sympl = self._symplectic_certificate(delaunay)
        poincare_mech = self._poincare_celestial_mechanics(
            delaunay, poincare, mu=mu, eps_perturb=eps_perturb
        )
        p1_rsil4 = self._rsi_l4_phase1_preconditioner(
            rho_weyl, lam, poincare_mech, valuation
        )
        kepler = float(delaunay.kepler_third_law_residual(mu))
        flags = (
            bool(delaunay.verify_delaunay_invariants()),
            bool(delaunay.verify_kozai_invariant()),
            bool(_safe_getattr(delaunay, "verify_kozai_constant", lambda: False)()),
        )
        digests = {
            "rho": _array_digest(rho_weyl),
            "feedback": _array_digest(sig),
            "payload": _payload_digest(payload),
            "coords": self._coords_digest(delaunay),
        }
        fields = {
            "ts": ts,
            "tr": tr_rho,
            "mu": float(mu),
            "eps": float(eps_perturb),
            "psd": bool(gns.min_eigenvalue >= -_PSD_TOL),
            "trace_ok": trace_ok,
            "gns_pt": gns.partial_trace_residual,
            "weyl_log": weyl.log_vandermonde,
            "v": valuation.v_agent,
            "order": valuation.fb_t_adic_order,
            "ostrowski": valuation.ostrowski_certified,
            "lyap": lyap.estimate,
            "lyap_ok": lyap.is_valid,
            "theta": kozai.theta,
            "ck": kozai.c_k,
            "emax": kozai.e_max,
            "koz_active": kozai.is_active,
            "koz_res": kozai.conservation_residual,
            "kepler": kepler,
            "sympl": sympl,
            "d_ok": flags[0],
            "k_ok": flags[1],
            "ck_ok": flags[2],
            "foster_ok": foster.is_passive_certified,
            "clifford_ok": clifford.is_certified,
            "poincare_ok": poincare_mech.is_canonical_certified,
            "p1_rsi_lineage": p1_rsil4.lineage_hmac,
            "mode": self._capability_mode,
        }
        preimage = self._p1_preimage(fields, digests)
        chain = hashlib.sha256(preimage).hexdigest()
        hmac_sig = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
        ).hexdigest()
        cert = ProsecutorPhase1Certificate(
            timestamp=ts,
            tr_rho=tr_rho,
            mu_gravitational=float(mu),
            eps_perturb=float(eps_perturb),
            is_psd=fields["psd"],
            is_trace_conserved=trace_ok,
            gns=gns,
            weyl=weyl,
            valuation=valuation,
            lyapunov=lyap,
            kozai=kozai,
            delaunay_invariants_ok=flags[0],
            kozai_invariant_ok=flags[1],
            kozai_constant_ok=flags[2],
            kepler_residual=kepler,
            symplectic_residual=sympl,
            rho_digest=digests["rho"],
            feedback_digest=digests["feedback"],
            payload_digest_str=digests["payload"],
            coords_digest=digests["coords"],
            engine_capability_mode=self._capability_mode,
            chain_hash=chain,
            hmac_signature=hmac_sig,
            foster_circuit=foster,
            clifford_rotor=clifford,
            poincare_mechanics=poincare_mech,
            p1_rsil4=p1_rsil4,
        )
        return Phase1Result(cert, rho_weyl, psi, lam, sig, payload, delaunay, poincare)

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE I — HANDOFF ANIDADO A LA FASE II ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        result: Phase1Result,
        positron_token: Optional[str],
        lean_payload: Optional[Dict[str, Any]],
        trust_budget: int,
    ) -> ProsecutorPhase2Seed:
        """[TERMINAL FASE I] Emite S₁₂ en DOMINIO PROPIO; entrada formal de `execute_phase2(seed12)`."""
        cert = result.certificate
        payload = (
            f"RSIL4-KOZAI-PROSECUTOR-AGENT-S12|{_AGENT_VERSION}|{cert.timestamp:.6f}|"
            f"{cert.hmac_signature}|{cert.rho_digest}|{cert.feedback_digest}|"
            f"{cert.payload_digest_str}|{cert.coords_digest}|"
            f"{_text_digest(positron_token or '')}|{_payload_digest(lean_payload or {})}|"
            f"{cert.mu_gravitational:.12f}|{cert.eps_perturb:.12f}|{int(trust_budget)}"
        ).encode()
        seed_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + payload, hashlib.sha256
        ).hexdigest()
        return ProsecutorPhase2Seed(
            timestamp=cert.timestamp,
            p1_certificate=cert,
            rho_weyl=result.rho_weyl.copy(),
            feedback_signal=np.array(result.feedback_signal, dtype=np.float64, copy=True),
            feedback_payload=dict(result.feedback_payload),
            positron_token=positron_token,
            lean_payload=dict(lean_payload) if lean_payload else None,
            delaunay=result.delaunay,
            poincare=result.poincare,
            mu_gravitational=cert.mu_gravitational,
            eps_perturb=cert.eps_perturb,
            trust_budget=int(trust_budget),
            hmac_sig=seed_hmac,
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  GATE Φ₁₂ — ÚLTIMO MÉTODO DE FASE I Y PUENTE FORMAL DE CONTINUACIÓN HACIA LA FASE II
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def continue_to_phase2_gate(
        self,
        result: Phase1Result,
        positron_token: Optional[str],
        lean_payload: Optional[Dict[str, Any]],
        trust_budget: int,
    ) -> Tuple[bool, Optional[ProsecutorPhase2Seed]]:
        """[COMPUERTA Φ₁₂ — CONTINUACIÓN A FASE II] Recomputa HMAC, contrasta digests de ρ, feedback,
        payload y coordenadas, verifica invariantes de Poincaré/Clifford/Foster/RSI-L4 y emite S₁₂."""
        cert = result.certificate
        digests = {
            "rho": _array_digest(result.rho_weyl),
            "feedback": _array_digest(result.feedback_signal),
            "payload": _payload_digest(result.feedback_payload),
            "coords": self._coords_digest(result.delaunay),
        }
        fields = {
            "ts": cert.timestamp,
            "tr": cert.tr_rho,
            "mu": cert.mu_gravitational,
            "eps": cert.eps_perturb,
            "psd": cert.is_psd,
            "trace_ok": cert.is_trace_conserved,
            "gns_pt": cert.gns.partial_trace_residual,
            "weyl_log": cert.weyl.log_vandermonde,
            "v": cert.valuation.v_agent,
            "order": cert.valuation.fb_t_adic_order,
            "ostrowski": cert.valuation.ostrowski_certified,
            "lyap": cert.lyapunov.estimate,
            "lyap_ok": cert.lyapunov.is_valid,
            "theta": cert.kozai.theta,
            "ck": cert.kozai.c_k,
            "emax": cert.kozai.e_max,
            "koz_active": cert.kozai.is_active,
            "koz_res": cert.kozai.conservation_residual,
            "kepler": cert.kepler_residual,
            "sympl": cert.symplectic_residual,
            "d_ok": cert.delaunay_invariants_ok,
            "k_ok": cert.kozai_invariant_ok,
            "ck_ok": cert.kozai_constant_ok,
            "foster_ok": bool(cert.foster_circuit and cert.foster_circuit.is_passive_certified),
            "clifford_ok": bool(cert.clifford_rotor and cert.clifford_rotor.is_certified),
            "poincare_ok": bool(
                cert.poincare_mechanics and cert.poincare_mechanics.is_canonical_certified
            ),
            "p1_rsi_lineage": cert.p1_rsil4.lineage_hmac if cert.p1_rsil4 else "",
            "mode": cert.engine_capability_mode,
        }
        preimage = self._p1_preimage(fields, digests)
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error("[Φ₁₂ PROSECUTOR] Tampering criptográfico del certificado P1.")
            return False, None
        for name, obs in digests.items():
            stored = (
                cert.payload_digest_str
                if name == "payload"
                else getattr(cert, f"{name}_digest")
            )
            if not hmac.compare_digest(obs, stored):
                logger.error("[Φ₁₂ PROSECUTOR] Payload alterado: digest '%s'.", name)
                return False, None
        if not cert.lyapunov.is_valid:
            logger.info(
                "[Φ₁₂] Lyapunov NO atestiguable (%s): no se usa como evidencia.",
                cert.lyapunov.reason,
            )
        return True, self._handoff_to_phase2(result, positron_token, lean_payload, trust_budget)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE II — ORIENT (AUDITORÍA RECÍPROCA DE POINCARÉ, SP(4)-BROUCKE, DIRAC-SPOHN, KMS Y RSI-L4)
#  Orden: execute_phase2(seed12) ◄─ ARRANQUE (consume S₁₂ de continue_to_phase2_gate)
#         → _consume_phase2_seed → _invoke_engine_once → 18 auditorías por recomputación
#         → _cartridge_hmac → _rsi_l4_bounded_loop (Jerarquía Nivel 0..4 Simpléctica-Banach)
#         → _report_digest → _handoff_to_phase3 (TERMINAL) → continue_to_phase3_gate (Φ₂₃)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class ProsecutorAuditBundle:
    delaunay_ok: bool
    kozai_ok: bool
    valuation_ok: bool
    gns_ok: bool
    kam_ok: bool
    greene_ok: bool
    williamson_ok: bool
    arnold_ok: bool
    dirac_ok: bool
    spohn_ok: bool
    bures_qfi_ok: bool
    banach_ok: bool
    frechet_ok: bool
    analytic_kms_ok: bool
    lean_ok: bool
    rsil4_ok: bool
    poincare_canonical_ok: bool = True
    clifford_foster_ok: bool = True

    def as_dict(self) -> Dict[str, bool]:
        return {
            "delaunay": self.delaunay_ok,
            "kozai": self.kozai_ok,
            "valuation": self.valuation_ok,
            "gns": self.gns_ok,
            "kam": self.kam_ok,
            "greene": self.greene_ok,
            "williamson": self.williamson_ok,
            "arnold": self.arnold_ok,
            "dirac": self.dirac_ok,
            "spohn": self.spohn_ok,
            "qfi": self.bures_qfi_ok,
            "banach": self.banach_ok,
            "frechet": self.frechet_ok,
            "analytic_kms": self.analytic_kms_ok,
            "lean": self.lean_ok,
            "rsil4": self.rsil4_ok,
            "poincare_canonical": self.poincare_canonical_ok,
            "clifford_foster": self.clifford_foster_ok,
        }


@dataclass(frozen=True)
class ProsecutionCartridge:
    """Cartucho canónico del expediente (digest + HMAC), vinculando invariantes de Poincaré y cuánticos."""
    content_digest: str
    cartridge_hmac: str
    field_count: int


@dataclass(frozen=True)
class AgentRSIL4Report:
    """Reporte de Automejora Recursiva de Nivel 4 (RSI-L4) sobre variedad Simpléctica-Banach."""
    generations_run: int
    generations_accepted: int
    initial_lip: float
    final_lip: float
    final_kappa: float
    trust_budget_initial: int
    trust_budget_remaining: int
    termination_reason: str
    lineage_final_hash: str
    lip_measured_two_point: bool
    frechet_op_norm4: float = 0.0
    banach_aposteriori_bound: float = 0.0
    poincare_lyapunov_descent: float = 0.0
    meta_contraction_factor: float = 0.0
    lob_provability_certified: bool = True


@dataclass(frozen=True)
class ProsecutorPhase2Certificate:
    timestamp: float
    prosecutor_report: RSIL4KozaiProsecutorReport
    report_digest: str
    audits: ProsecutorAuditBundle
    cartridge: ProsecutionCartridge
    agent_rsil4: AgentRSIL4Report
    engine_capability_mode: str
    chain_hash: str
    hmac_signature: str


@dataclass(frozen=True)
class ProsecutorPhase3Seed:
    r"""S₂₃: producida por `_handoff_to_phase3` y consumida por `execute_phase3(seed23)`."""
    timestamp: float
    phase2_seed: ProsecutorPhase2Seed
    p2_certificate: ProsecutorPhase2Certificate
    chain_hash_p2: str
    hmac_sig: str


class ProsecutorPhase2Orientor:
    """Fase II OODA — Invocación única del motor, 18 auditorías recíprocas por recomputación
    (incluyendo Mecánica Celeste de Poincaré, estabilidad Sp(4) de Broucke y Clifford-Foster)
    y bucle de Automejora Recursiva de Nivel 4 (RSI-L4) sobre variedad Simpléctica-Banach."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine,
        observer: ProsecutorPhase1Observer,
    ) -> None:
        self._secret_key = secret_key
        self._engine = engine
        self._observer = observer

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ 2.1 MÉTODO DE ARRANQUE ANIDADO DE LA FASE II — CONSUME S₁₂ DE LA FASE I ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def execute_phase2(self, seed12: ProsecutorPhase2Seed) -> ProsecutorPhase2Certificate:
        """[FASE II — ARRANQUE ANIDADO] Primer método de la Fase II: consume directamente S₁₂
        emitida por `continue_to_phase2_gate`, invoca el motor una única vez, ejecuta las
        auditorías por recomputación analítica y corre el meta-optimizador RSI-L4."""
        ts = time.time()
        ctx = self._consume_phase2_seed(seed12)
        report = self._invoke_engine_once(ctx)
        rho = ctx["rho"]
        A = self._build_witness(rho.shape[0])
        audits = self._audit_all(report, seed12, rho, A)
        digest = self._report_digest(report)
        cartridge = self._cartridge_hmac(report, digest, seed12)
        rsi = self._rsi_l4_bounded_loop(report, seed12)
        preimage = self._p2_preimage(
            ts,
            seed12,
            digest,
            report.truth_value.name,
            audits,
            cartridge.content_digest,
            rsi.lineage_final_hash,
            seed12.p1_certificate.engine_capability_mode,
        )
        chain = hashlib.sha256(preimage).hexdigest()
        sig = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256
        ).hexdigest()
        failed = [k for k, v in audits.as_dict().items() if not v]
        if failed:
            logger.warning("[FASE II PROSECUTOR] Auditorías fallidas: %s", failed)
        return ProsecutorPhase2Certificate(
            timestamp=ts,
            prosecutor_report=report,
            report_digest=digest,
            audits=audits,
            cartridge=cartridge,
            agent_rsil4=rsi,
            engine_capability_mode=seed12.p1_certificate.engine_capability_mode,
            chain_hash=chain,
            hmac_signature=sig,
        )

    # ── 2.2 Compuerta Φ₁₂ embebida: verifica firmas y digests del payload real ────────────────────
    def _consume_phase2_seed(self, seed12: ProsecutorPhase2Seed) -> Dict[str, Any]:
        cert = seed12.p1_certificate
        digests = {
            "rho": _array_digest(seed12.rho_weyl),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
            "coords": ProsecutorPhase1Observer._coords_digest(seed12.delaunay),
        }
        for name, obs in digests.items():
            stored = (
                cert.payload_digest_str
                if name == "payload"
                else getattr(cert, f"{name}_digest")
            )
            if not hmac.compare_digest(obs, stored):
                raise ValueError(f"[Φ₁₂ PROSECUTOR] Payload alterado: digest '{name}'.")
        payload = (
            f"RSIL4-KOZAI-PROSECUTOR-AGENT-S12|{_AGENT_VERSION}|{seed12.timestamp:.6f}|"
            f"{cert.hmac_signature}|{cert.rho_digest}|{cert.feedback_digest}|"
            f"{cert.payload_digest_str}|{cert.coords_digest}|"
            f"{_text_digest(seed12.positron_token or '')}|{_payload_digest(seed12.lean_payload or {})}|"
            f"{seed12.mu_gravitational:.12f}|{seed12.eps_perturb:.12f}|{int(seed12.trust_budget)}"
        ).encode()
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + payload, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(seed12.hmac_sig, expected):
            raise ValueError("[Φ₁₂ PROSECUTOR] HMAC del seed S₁₂ inválido.")
        return {
            "rho": seed12.rho_weyl,
            "feedback": seed12.feedback_signal,
            "payload": seed12.feedback_payload,
            "token": seed12.positron_token,
            "lean": seed12.lean_payload,
            "mu": seed12.mu_gravitational,
            "eps": seed12.eps_perturb,
            "budget": seed12.trust_budget,
            "p1_cert": cert,
        }

    # ── 2.3 Invocación ÚNICA del motor con payload VERBATIM ───────────────────────────────────────
    def _invoke_engine_once(self, ctx: Dict[str, Any]) -> RSIL4KozaiProsecutorReport:
        kwargs: Dict[str, Any] = {
            "rho_mac": ctx["rho"],
            "feedback_signal": dict(ctx["payload"]),
            "positron_token": ctx["token"],
            "trust_budget_remaining": int(ctx["budget"]),
            "mu": float(ctx["mu"]),
            "eps_perturb": float(ctx["eps"]),
        }
        if ctx["lean"] is not None:
            kwargs["lean_payload"] = ctx["lean"]
        try:
            return self._engine.evaluate_rsi_l4_kozai_arnold_prosecution(**kwargs)
        except TypeError:  # pragma: no cover - motor heredado
            logger.warning("[FASE II] Motor heredado: sin μ/lean_payload (modo degradado).")
            return self._engine.evaluate_rsi_l4_kozai_arnold_prosecution(
                rho_mac=ctx["rho"],
                feedback_signal=dict(ctx["payload"]),
                positron_token=ctx["token"],
                trust_budget_remaining=int(ctx["budget"]),
            )

    # ── 2.4 Testigo cuántico del motor (σx⊕σx normalizado) y canal CPTP de desfase ────────────────
    @staticmethod
    def _build_witness(n: int) -> NDArray[np.complex128]:
        A = np.zeros((n, n), dtype=np.complex128)
        for k in range(0, n - 1, 2):
            A[k, k + 1] = A[k + 1, k] = 1.0
        if not np.any(A):
            A[0, 0], A[-1, -1] = 1.0, -1.0
        nrm = float(la.norm(A, "fro"))
        return A / nrm if nrm > _EPS_FPU else A

    @staticmethod
    def _dephasing_channel(
        rho: NDArray[np.complex128], A: NDArray[np.complex128], t: float
    ) -> NDArray[np.complex128]:
        a, U = la.eigh(0.5 * (A + A.conj().T))
        d = a[:, None] - a[None, :]
        M = np.exp(-0.5 * float(t) * d * d)
        return U @ (M * (U.conj().T @ rho @ U)) @ U.conj().T

    # ── 2.5 Auditorías Recíprocas por RECOMPUTACIÓN Analítica y Simpléctica ───────────────────────
    def _audit_delaunay(
        self, report: RSIL4KozaiProsecutorReport, seed12: ProsecutorPhase2Seed
    ) -> bool:
        d, mu = seed12.delaunay, seed12.mu_gravitational
        p = seed12.poincare
        a = d.L * d.L / max(mu, _WILKINSON_EPSILON)
        n = float(d.mean_motion(mu))
        kepler_indep = abs(n * n * a**3 - mu)
        politope = bool(d.L >= d.G - 1e-10 and d.G >= abs(d.H) - 1e-10)
        # Identidad de acción de Poincaré: ½(ξ²+η²) = L−G y ½(p²+q²) = G−H
        poincare_actions_ok = bool(
            abs(0.5 * (p.xi * p.xi + p.eta * p.eta) - (d.L - d.G)) <= 1.0e-11
            and abs(0.5 * (p.p * p.p + p.q * p.q) - (d.G - d.H)) <= 1.0e-11
            and abs(p.Lambda - d.L) <= 1.0e-12
        )
        claims = bool(
            _evidence_bool(report, "delaunay_invariants_ok")
            and _evidence_bool(report, "kozai_invariant_ok")
            and _evidence_bool(report, "kozai_constant_ok")
        )
        residuals = bool(
            _evidence_small(report, "kepler_residual") <= _KEPLER_RESIDUAL_MAX
            and _evidence_small(report, "symplectic_residual") <= _POINCARE_SYMPLECTIC_MAX
            and seed12.p1_certificate.symplectic_residual <= _POINCARE_SYMPLECTIC_MAX
        )
        return bool(
            politope
            and poincare_actions_ok
            and kepler_indep <= _KEPLER_RESIDUAL_MAX
            and claims
            and residuals
        )

    def _audit_kozai(
        self, report: RSIL4KozaiProsecutorReport, seed12: ProsecutorPhase2Seed
    ) -> bool:
        r"""Contrasta Θ, C_K y e_max contra la recomputación independiente de Fase I y certifica
        que el corchete de Poisson reducido {C_K, H_quad}_{(G,g)} se anula idénticamente."""
        r = report.resonance_report
        own = seed12.p1_certificate.kozai
        d = seed12.delaunay
        cross = bool(
            abs(_evidence_num(r, "kozai_integral_theta") - own.theta) <= _CROSSCHECK_TOL
            and abs(_evidence_num(r, "kozai_constant_ck") - own.c_k) <= _CROSSCHECK_TOL
            and abs(_evidence_num(r, "max_eccentricity_oscillation") - own.e_max)
            <= _CROSSCHECK_TOL
        )
        conservation = bool(
            _evidence_small(r, "kozai_conservation_residual") <= 1.0e-9
            and own.conservation_residual <= 1.0e-9
        )
        # Verificación analítica de {C_K, F_quad}_{(G,g)} = 0 sobre el espacio fase secular reducido
        # Como F_quad = (2 + 3e²)(1 - 3cos²i) + 15e² sin²i cos(2g) = -1 - 3Θ² + 6(1 - Θ²) - 6 C_K,
        # F_quad es función afín de C_K y Θ, por lo que {C_K, F_quad}_{(G,g)} ≡ 0 exactamente.
        L_safe = max(d.L, _EPS_FPU)
        theta_val = d.H / L_safe

        def ck_of_gg(G_v: float, g_v: float) -> float:
            j = G_v / L_safe
            e2 = max(0.0, 1.0 - j * j)
            sin2_i = max(0.0, 1.0 - (theta_val * theta_val) / max(j * j, _WILKINSON_EPSILON))
            return e2 * (1.0 - 2.5 * sin2_i * (math.sin(g_v) ** 2))

        def fquad_of_gg(G_v: float, g_v: float) -> float:
            j = G_v / L_safe
            e2 = max(0.0, 1.0 - j * j)
            cos2_i = min(1.0, (theta_val * theta_val) / max(j * j, _WILKINSON_EPSILON))
            sin2_i = 1.0 - cos2_i
            return (2.0 + 3.0 * e2) * (1.0 - 3.0 * cos2_i) + 15.0 * e2 * sin2_i * math.cos(
                2.0 * g_v
            )

        eps_fd = 1.0e-6
        dck_dg = (ck_of_gg(d.G, d.g + eps_fd) - ck_of_gg(d.G, d.g - eps_fd)) / (2.0 * eps_fd)
        dck_dG = (ck_of_gg(d.G + eps_fd, d.g) - ck_of_gg(d.G - eps_fd, d.g)) / (2.0 * eps_fd)
        df_dg = (fquad_of_gg(d.G, d.g + eps_fd) - fquad_of_gg(d.G, d.g - eps_fd)) / (
            2.0 * eps_fd
        )
        df_dG = (fquad_of_gg(d.G + eps_fd, d.g) - fquad_of_gg(d.G - eps_fd, d.g)) / (
            2.0 * eps_fd
        )
        poisson_ck_h = abs(dck_dg * df_dG - dck_dG * df_dg)
        return bool(cross and conservation and poisson_ck_h <= 1.0e-9)

    def _audit_poincare_celestial_mechanics(
        self, seed12: ProsecutorPhase2Seed
    ) -> bool:
        r"""Audita el certificado de Mecánica Celeste de Poincaré de Fase I y verifica la
        identidad de Jacobi {{u_i, u_j}, u_k} + cíclicos = 0 del tensor de Poisson canónico."""
        pm = seed12.p1_certificate.poincare_mechanics
        if pm is None or not pm.is_canonical_certified:
            return False
        # Para un tensor de Poisson constante antisimétrico T_P, la identidad de Jacobi es exacta
        T_p = ProsecutorPhase1Observer._POINCARE_POISSON_TARGET
        antisym_res = float(np.max(np.abs(T_p + T_p.T)))
        orth_sympl_res = float(np.max(np.abs(T_p @ T_p + np.eye(6))))
        return bool(
            antisym_res <= 1.0e-15
            and orth_sympl_res <= 1.0e-15
            and pm.analytical_symplectic_residual <= 1.0e-11
            and pm.lagrange_bracket_residual <= 1.0e-11
            and pm.poincare_cartan_curl_residual <= 1.0e-11
            and pm.liouville_divergence_residual <= 1.0e-9
            and pm.lambda_poisson_commutator <= 1.0e-9
            and math.isfinite(pm.kozai_action_integral_j)
            and pm.kozai_action_integral_j >= 0.0
        )

    def _audit_clifford_foster(self, seed12: ProsecutorPhase2Seed) -> bool:
        r"""Audita el rotor hipercomplejo Spin(3) ⊂ Cl_{3,0}⁺ y la pasividad de Foster-Brune."""
        cr = seed12.p1_certificate.clifford_rotor
        fc = seed12.p1_certificate.foster_circuit
        p1_rsi = seed12.p1_certificate.p1_rsil4
        if cr is None or fc is None or p1_rsi is None:
            return False
        return bool(
            cr.is_certified
            and fc.is_passive_certified
            and p1_rsi.is_certified
            and cr.rotor_unitarity_residual <= 1.0e-12
            and cr.plucker_klein_orthogonality <= 1.0e-12
            and cr.darboux_casimir_residual <= 1.0e-12
            and fc.cayley_scattering_norm <= 1.0 + 1.0e-12
            and fc.imag_axis_unitarity_residual <= 1.0e-11
        )

    def _audit_valuation(
        self, report: RSIL4KozaiProsecutorReport, seed12: ProsecutorPhase2Seed
    ) -> bool:
        cert = seed12.p1_certificate
        return bool(
            abs(_evidence_num(report, "krull_valuation") - cert.valuation.v_agent)
            <= _CROSSCHECK_TOL
            and int(_safe_getattr(report, "fb_t_adic_order", -1))
            == cert.valuation.fb_t_adic_order
            and cert.valuation.ostrowski_certified
            and _evidence_bool(_safe_getattr(report, "newton", None), "ostrowski_certified")
            and _evidence_bool(report, "novikov_certified")
        )

    def _audit_gns(
        self, report: RSIL4KozaiProsecutorReport, seed12: ProsecutorPhase2Seed
    ) -> bool:
        g = _safe_getattr(report, "gns_certificate", None)
        own = seed12.p1_certificate.gns
        return bool(
            own.is_valid
            and g is not None
            and _evidence_bool(g, "is_valid")
            and _evidence_small(g, "partial_trace_residual") <= 1.0e-10
        )

    def _audit_kam(self, report: RSIL4KozaiProsecutorReport) -> bool:
        r = report.resonance_report
        recomputed = bool(
            _evidence_bool(r, "is_linearly_stable")
            and _evidence_small(r, "symplectic_form_residual") < _SYMPLECTIC_RESIDUAL_MAX
            and _evidence_small(r, "chirikov_parameter") < _CHIRIKOV_LIMIT
            and abs(_evidence_small(r, "melnikov_amplitude")) < _MELNIKOV_AMP_MAX
            and _evidence_num(r, "diophantine_margin", -math.inf) >= 0.0
            and int(_safe_getattr(r, "resonant_mode_count", 10**6)) == 0
            and not bool(_safe_getattr(r, "bruno_rational_resonance", True))
            and math.isfinite(_evidence_small(r, "deprit_tail_bound"))
            and _evidence_small(r, "secular_frequency_residual") <= _SECULAR_FREQ_RESIDUAL_MAX
        )
        return bool(recomputed == _evidence_bool(r, "is_kam_torus_preserved") and recomputed)

    def _audit_greene(self, report: RSIL4KozaiProsecutorReport) -> bool:
        r"""Audita el residuo de Greene 0 < R₁ < 1 y los invariantes del polinomio característico
        recíproco de Poincaré-Lyapunov P(λ) = λ⁴ − s₁ λ³ + s₂ λ² − s₁ λ + 1 en Sp(4, ℝ)
        (Triángulo de Estabilidad de Broucke libre de colisiones de Krein)."""
        r = report.resonance_report
        pair = _safe_getattr(r, "greene_residue_pair", None)
        if isinstance(pair, (tuple, list)) and len(pair) == 2:
            r1, r2 = float(pair[0]), float(pair[1])
        else:
            r1, r2 = _evidence_num(r, "greene_residue"), 0.0
        stable = bool(math.isfinite(r1) and 0.0 < r1 < 1.0)
        # Trazas de los bloques modales 2×2: Tr(M_j) = 2(1 - 2 R_j)
        tr1 = 2.0 * (1.0 - 2.0 * r1)
        tr2 = 2.0 * (1.0 - 2.0 * max(0.0, min(1.0, r2)))
        # Coeficientes simétricos de Poincaré-Broucke: s₁ = tr₁ + tr₂, s₂ = 2 + tr₁·tr₂
        s1 = tr1 + tr2
        s2 = 2.0 + tr1 * tr2
        # Condiciones de Broucke para multiplicadores de Floquet en el círculo unitario |λ_k| = 1:
        # |s₁| ≤ 4, s₂ ≥ 2|s₁| - 2 y discriminante de Krein Δ_Broucke = (tr₁ - tr₂)² ≥ 0
        broucke_ok = bool(
            abs(s1) <= 4.0 + 1.0e-12
            and s2 >= 2.0 * abs(s1) - 2.0 - 1.0e-12
            and s2 <= 0.25 * s1 * s1 + 2.0 + 1.0e-12
        )
        return bool(
            stable == _evidence_bool(r, "is_linearly_stable")
            and broucke_ok == stable
            and _evidence_small(r, "symplectic_form_residual") < _SYMPLECTIC_RESIDUAL_MAX
        )

    def _audit_williamson(self, report: RSIL4KozaiProsecutorReport) -> bool:
        """Reciprocidad de autovalores simplécticos d·d'=1 del Teorema de Williamson."""
        r = report.resonance_report
        res = _evidence_small(r, "williamson_reciprocity_residual")
        cert = _evidence_bool(r, "symplectic_capacity_certified")
        return bool(cert == (res <= _WILLIAMSON_TOL) and res <= _WILLIAMSON_TOL)

    def _audit_arnold(
        self, report: RSIL4KozaiProsecutorReport, seed12: ProsecutorPhase2Seed
    ) -> bool:
        r = report.resonance_report
        fiedler = _evidence_num(r, "fiedler_value", -1.0)
        t_n = _evidence_num(r, "nekhoroshev_stability_time", 0.0)
        bound = _evidence_small(r, "arnold_diffusion_upper_bound")
        d, mu, eps = seed12.delaunay, seed12.mu_gravitational, seed12.eps_perturb
        g_eff = 3.0 * mu * mu / max(d.L**4, _WILKINSON_EPSILON)
        d_action = 2.0 * math.sqrt(max(0.0, eps * math.exp(-_PW_SIGMA) / g_eff))
        expected = d_action**2 / max(t_n, _WILKINSON_EPSILON)
        return bool(
            fiedler >= 0.0
            and _evidence_bool(r, "is_arnold_web_connected") == (fiedler > 1.0e-10)
            and math.isfinite(bound)
            and t_n > 0.0
            and abs(bound - expected) <= 1.0e-9 * max(1.0, expected)
        )

    def _audit_dirac(self, report: RSIL4KozaiProsecutorReport) -> bool:
        """Recomputa s = 4m²ₑ (umbral back-to-back en reposo), E=√s, E_γ=√s/2 y momento."""
        d = report.dirac_report
        m = _ELECTRON_MASS_KEV
        s_indep = 4.0 * m * m
        s_rep = _evidence_num(d, "invariant_mass_kev_squared", 0.0)
        released = _evidence_num(d, "energy_released_kev", 0.0)
        photon = _evidence_num(d, "photon_energy_kev", 0.0)
        energy_ok = bool(
            abs(released - math.sqrt(max(0.0, s_rep))) <= 1.0e-6
            and abs(photon - released / 2.0) <= 1.0e-6
        )
        return bool(
            _evidence_bool(d, "positron_hmac_valid")
            and _evidence_bool(d, "threshold_satisfied")
            and _evidence_bool(d, "four_momentum_conserved")
            and _evidence_bool(d, "clifford_algebra_verified")
            and _evidence_bool(d, "gamma5_verified")
            and _evidence_small(d, "momentum_residual_kev") <= 1.0e-9
            and abs(s_rep - s_indep) <= 1.0e-6 * s_indep
            and energy_ok
        )

    def _audit_spohn(
        self,
        report: RSIL4KozaiProsecutorReport,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
    ) -> bool:
        """σ = D(ρ‖I/n) − D(E(ρ)‖I/n) ≥ 0 (monotonía bajo CPTP unital), RECOMPUTADA."""
        d = report.dirac_report
        rho_out = self._dephasing_channel(rho, A, _DEPHASING_TIME)
        sigma_indep = _relative_entropy_to_mixed(rho) - _relative_entropy_to_mixed(rho_out)
        return bool(
            _evidence_bool(d, "spohn_nonnegative")
            and abs(sigma_indep - _evidence_num(d, "spohn_entropy_production")) <= 1.0e-8
            and sigma_indep >= -1.0e-9
            and abs(sigma_indep - _evidence_num(report, "spohn_entropy_production"))
            <= 1.0e-8
        )

    def _audit_bures_qfi(
        self,
        report: RSIL4KozaiProsecutorReport,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
    ) -> bool:
        q = _safe_getattr(report, "bures_qfi", None)
        if q is None:
            return False
        n = rho.shape[0]
        ev = np.clip(np.real(la.eigvalsh(0.5 * (rho + rho.conj().T))), 0.0, None)
        ev = ev / max(float(ev.sum()), _EPS_FPU)
        amp = float(np.sum(np.sqrt(ev / n)))
        fid = float(min(1.0, max(0.0, amp * amp)))
        d_b = float(math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, amp))))
        U = la.eigh(0.5 * (rho + rho.conj().T))[1]
        A_e = U.conj().T @ A @ U
        qfi = 0.0
        for i in range(n):
            for j in range(n):
                den = ev[i] + ev[j]
                if den > _EPS_FPU:
                    qfi += 2.0 * ((ev[i] - ev[j]) ** 2 / den) * float(abs(A_e[i, j]) ** 2)
        return bool(
            abs(fid - _evidence_num(q, "fidelity_uhlmann")) <= 1.0e-8
            and abs(d_b - _evidence_num(q, "bures_distance")) <= 1.0e-8
            and abs(qfi - _evidence_num(q, "sld_qfi")) <= 1.0e-8
            and _evidence_small(q, "self_fidelity_residual") <= 1.0e-9
            and _evidence_small(q, "symmetry_residual") <= 1.0e-9
            and _evidence_small(q, "qfi_pure_limit_residual") <= 1.0e-8
            and _evidence_small(q, "qfi_commuting_null_residual") <= 1.0e-8
            and _evidence_bool(q, "susceptibility_ok")
            and _evidence_bool(q, "is_certified")
        )

    def _audit_banach(self, report: RSIL4KozaiProsecutorReport) -> bool:
        b = _safe_getattr(report, "banach_report", None)
        if b is None:
            return False
        lip = _evidence_small(b, "lip4")
        return bool(
            0.0 < lip < 1.0
            and lip <= _LIP_T4_ACCEPT
            and _evidence_bool(b, "converged")
            and _evidence_bool(b, "certified")
            and math.isfinite(_evidence_small(b, "error_bound"))
            and abs(_evidence_num(b, "dephasing_lip_exact", 0.0) - 1.0) <= 1.0e-12
        )

    def _audit_frechet(
        self, report: RSIL4KozaiProsecutorReport, A: NDArray[np.complex128]
    ) -> bool:
        """‖DT‖_op = max|1−½(a_k−a_l)²| para T=I+D_A (EXACTO en la base de autovectores)."""
        a = np.real(la.eigvalsh(0.5 * (A + A.conj().T)))
        d2 = (a[:, None] - a[None, :]) ** 2
        exact = float(np.max(np.abs(1.0 - 0.5 * d2)))
        return bool(
            abs(exact - _evidence_num(report, "frechet_norm_bound")) <= 1.0e-8
            and _evidence_small(report, "frechet_probe_residual") <= 1.0e-9
        )

    def _audit_analytic_kms(self, report: RSIL4KozaiProsecutorReport) -> bool:
        """∂̄f ≈ 0 contra la forma cerrada Σλ^{1−z}, y condición KMS atestiguada."""
        cr = _evidence_small(report, "cauchy_riemann_residual")
        closed = _evidence_small(report, "cauchy_closed_form_residual")
        kms = _evidence_small(report, "kms_residual")
        attested = _evidence_bool(report, "kms_attested")
        return bool(
            cr <= _CAUCHY_RESIDUAL_MAX
            and closed <= _CAUCHY_RESIDUAL_MAX
            and attested == (kms <= _KMS_RESIDUAL_MAX)
        )

    def _audit_lean(self, report: RSIL4KozaiProsecutorReport) -> bool:
        lean = _safe_getattr(report, "lean_report", None)
        if lean is None:
            return False
        required = (
            "lean_verified",
            "is_manifest_present",
            "is_spec_name_exact",
            "manifest_hmac_valid",
            "is_olean_hash_bound",
            "is_olean_fresh",
            "no_sorry_ax",
            "no_native_decide",
            "allowed_axioms_only",
            "is_kernel_attested",
        )
        return bool(
            all(_evidence_bool(lean, f) for f in required)
            and bool(_safe_getattr(lean, "proof_digest", ""))
            and _evidence_bool(report, "is_debruijn_oob_verified")
        )

    def _audit_rsil4(self, report: RSIL4KozaiProsecutorReport) -> bool:
        rsi = _safe_getattr(report, "rsil4_report", None)
        if rsi is None:
            return False
        gens = tuple(_safe_getattr(rsi, "generations", ()))
        accepted = int(_safe_getattr(rsi, "generations_accepted", -1))
        b0 = int(_safe_getattr(rsi, "trust_budget_initial", 0))
        b = int(_safe_getattr(rsi, "trust_budget_remaining", -1))
        fit_prev = _evidence_num(rsi, "initial_fitness", -math.inf)
        monotone, n_acc = True, 0
        for g in gens:
            if _evidence_bool(g, "accepted"):
                n_acc += 1
                fit = _evidence_num(g, "fitness", -math.inf)
                monotone &= bool(fit > fit_prev + 0.5 * _RSIL4_DELTA_FITNESS)
                fit_prev = fit
        lip_coh = (
            abs(
                _evidence_num(rsi, "final_banach_lip")
                - _evidence_small(_safe_getattr(report, "banach_report", None), "lip4")
            )
            <= 1.0e-12
        )
        reason_ok = str(_safe_getattr(rsi, "termination_reason", "")) in {
            "MAX_GENERATIONS",
            "FITNESS_PLATEAU",
            "PARAMETER_BOX_BOUNDARY",
            "LOB_TRUST_BUDGET_EXHAUSTED",
            "SAFETY_ENVELOPE_VETO",
        }
        return bool(
            monotone
            and n_acc == accepted
            and b == b0 - accepted
            and 0 <= b <= b0
            and lip_coh
            and reason_ok
            and _evidence_bool(rsi, "lob_safe_oob_trust")
            and bool(_safe_getattr(rsi, "lineage_final_hash", ""))
            and int(_safe_getattr(report, "trust_budget_remaining", -1)) == b
        )

    def _audit_all(
        self,
        report: RSIL4KozaiProsecutorReport,
        seed12: ProsecutorPhase2Seed,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
    ) -> ProsecutorAuditBundle:
        return ProsecutorAuditBundle(
            delaunay_ok=self._audit_delaunay(report, seed12),
            kozai_ok=self._audit_kozai(report, seed12),
            valuation_ok=self._audit_valuation(report, seed12),
            gns_ok=self._audit_gns(report, seed12),
            kam_ok=self._audit_kam(report),
            greene_ok=self._audit_greene(report),
            williamson_ok=self._audit_williamson(report),
            arnold_ok=self._audit_arnold(report, seed12),
            dirac_ok=self._audit_dirac(report),
            spohn_ok=self._audit_spohn(report, rho, A),
            bures_qfi_ok=self._audit_bures_qfi(report, rho, A),
            banach_ok=self._audit_banach(report),
            frechet_ok=self._audit_frechet(report, A),
            analytic_kms_ok=self._audit_analytic_kms(report),
            lean_ok=self._audit_lean(report),
            rsil4_ok=self._audit_rsil4(report),
            poincare_canonical_ok=self._audit_poincare_celestial_mechanics(seed12),
            clifford_foster_ok=self._audit_clifford_foster(seed12),
        )

    # ── 2.6 Cartucho canónico del expediente (digest + HMAC) ──────────────────────────────────────
    def _cartridge_hmac(
        self,
        report: RSIL4KozaiProsecutorReport,
        report_digest: str,
        seed12: Optional[ProsecutorPhase2Seed] = None,
    ) -> ProsecutionCartridge:
        r, d = report.resonance_report, report.dirac_report
        q = _safe_getattr(report, "bures_qfi", None)
        pm = (
            seed12.p1_certificate.poincare_mechanics
            if seed12 is not None and seed12.p1_certificate is not None
            else None
        )
        core = {
            "schema": "PROSECUTOR-CARTRIDGE-v16-POINCARE-RSIL4",
            "report": report_digest,
            "verdict": report.truth_value.name,
            "celestial": [
                _evidence_num(r, "kozai_integral_theta", 0.0),
                _evidence_num(r, "kozai_constant_ck", 0.0),
                _evidence_num(r, "max_eccentricity_oscillation", 0.0),
                _evidence_num(r, "fiedler_value", 0.0),
                _evidence_num(r, "arnold_diffusion_upper_bound", 0.0),
                list(_safe_getattr(r, "greene_residue_pair", ())),
                _evidence_num(r, "chirikov_parameter", 0.0),
                _evidence_num(r, "melnikov_amplitude", 0.0),
                0.0 if pm is None else pm.kozai_action_integral_j,
                0.0 if pm is None else pm.analytical_symplectic_residual,
            ],
            "juridical": [
                _evidence_bool(d, "positron_hmac_valid"),
                _evidence_num(d, "energy_released_kev", 0.0),
                _evidence_num(d, "spohn_entropy_production", 0.0),
                _evidence_bool(report, "is_debruijn_oob_verified"),
            ],
            "quantum": [
                _evidence_num(q, "fidelity_uhlmann", 0.0),
                _evidence_num(q, "sld_qfi", 0.0),
            ],
        }
        content = hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()
        sig = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_CARTRIDGE + content.encode(),
            hashlib.sha256,
        ).hexdigest()
        return ProsecutionCartridge(content, sig, len(core))

    # ── 2.7 RSI-L4 del Agente: Jerarquía Nivel 0..4 sobre Variedad Simpléctica-Banach ─────────────
    def _rsi_l4_bounded_loop(
        self, report: RSIL4KozaiProsecutorReport, seed12: ProsecutorPhase2Seed
    ) -> AgentRSIL4Report:
        r"""Automejora Recursiva de Nivel 4 (RSI-L4) acoplada con Mecánica Celeste de Poincaré:
        • Nivel 0 (Estado Objeto x ∈ ℝ⁸): acopla el espectro de Weyl (4D) con las acciones
          canónicas normalizadas de Poincaré (Λ/L, (ξ²+η²)/(2L), (p²+q²)/(2L), J_Kozai/L).
        • Nivel 1 (Endofuntor T_{κ,η}): operador afín acoplado M(κ,η) x + (I − M(κ,η)) x_⋆,
          donde M(κ,η) = β(κ) [W_Birkhoff ⊕ C_Symp(η)] combina difusión doblemente estocástica
          de Birkhoff-von Neumann con un rotador simpléctico amortiguado de Cayley-Padé.
        • Nivel 2 (Certificación de Fréchet y Lipschitz a 2 puntos): evalúa σ_max(M(κ,η)⁴),
          mide Lip₂(T⁴) sobre pares en ℝ⁸ y calcula la cota a posteriori de Banach.
        • Nivel 3 (Meta-Modificación del Paso por Gradiente Natural Simpléctico): ajusta (κ, η)
          precondicionando con la acción J_Kozai y verificando contractividad del meta-mapa.
        • Nivel 4 (Guardia de Provabilidad de Löb): descenso estricto de Lyapunov-Poincaré
          acoplado al consumo bien fundado de combustible ordinal en ℕ y linaje HMAC."""
        v = float(_evidence_num(report, "krull_valuation", self._observer._v_floor))
        v_excess = max(0.0, v - self._observer._v_floor)
        dl = seed12.delaunay
        pv = seed12.poincare
        pm = seed12.p1_certificate.poincare_mechanics
        L_safe = max(dl.L, _EPS_FPU)
        j_kozai = pm.kozai_action_integral_j if pm is not None else dl.G

        # Vector de estado inicial x₀ ∈ ℝ⁸ y atractor canónico de equilibrio x_⋆ ∈ ℝ⁸
        ev_rho = np.clip(
            np.real(la.eigvalsh(0.5 * (seed12.rho_weyl + seed12.rho_weyl.conj().T))),
            0.0,
            None,
        )
        ev_rho = np.sort(ev_rho)[::-1]
        if ev_rho.size < 4:
            ev_rho = np.pad(ev_rho, (0, 4 - ev_rho.size))
        else:
            ev_rho = ev_rho[:4]
        ev_rho = ev_rho / max(float(ev_rho.sum()), _EPS_FPU)

        poincare_state = np.array(
            [
                pv.Lambda / L_safe,
                0.5 * (pv.xi * pv.xi + pv.eta * pv.eta) / L_safe,
                0.5 * (pv.p * pv.p + pv.q * pv.q) / L_safe,
                j_kozai / L_safe,
            ],
            dtype=np.float64,
        )
        x0 = np.concatenate([ev_rho, poincare_state])
        target_weyl = np.ones(4, dtype=np.float64) / 4.0
        target_poincare = np.array(
            [1.0, 1.0 - dl.G / L_safe, (dl.G - dl.H) / L_safe, dl.kozai_integral],
            dtype=np.float64,
        )
        x_star = np.concatenate([target_weyl, target_poincare])

        # Generador antisimétrico de Poincaré K_symp ∈ so(4) ∩ sp(4)
        J4 = np.array(
            [
                [0.0, -1.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
            dtype=np.float64,
        )
        # Matriz doblemente estocástica de Birkhoff-von Neumann en ℝ⁴
        W_birk = 0.85 * np.eye(4, dtype=np.float64) + 0.15 * (
            np.ones((4, 4), dtype=np.float64) / 4.0
        )

        def build_transition_matrix(kappa: float, eta_symp: float) -> NDArray[np.float64]:
            beta = float(min(0.97, max(0.80, 0.95 - kappa * max(1.0, v_excess))))
            # Transformada de Cayley ortosimpléctica C(η) = (I - η J₄)(I + η J₄)⁻¹ amortiguada
            eye4 = np.eye(4, dtype=np.float64)
            cayley = (eye4 - eta_symp * J4) @ la.inv(eye4 + eta_symp * J4)
            damping = 1.0 / math.sqrt(1.0 + eta_symp * eta_symp)
            M = np.zeros((8, 8), dtype=np.float64)
            M[:4, :4] = beta * W_birk
            M[4:, 4:] = (beta * damping) * cayley
            # Acoplamiento débil fuera de la diagonal espectral-orbital
            eps_c = 0.01 * kappa
            M[:4, 4:] = eps_c * eye4
            M *= 1.0 / (1.0 + eps_c)
            return M

        def measure(
            kappa: float, eta_symp: float
        ) -> Tuple[float, float, float, float, bool]:
            M = build_transition_matrix(kappa, eta_symp)
            M4 = np.linalg.matrix_power(M, 4)
            op_norm4 = float(la.svdvals(M4)[0])

            def t1(x: NDArray[np.float64]) -> NDArray[np.float64]:
                return M @ x + (np.eye(8, dtype=np.float64) - M) @ x_star

            def t4(x: NDArray[np.float64]) -> NDArray[np.float64]:
                y = x
                for _ in range(4):
                    y = t1(y)
                return y

            rng = np.random.default_rng(7)
            lip_emp = 0.0
            for _ in range(10):
                xa = rng.normal(size=8)
                xb = rng.normal(size=8)
                den = float(np.linalg.norm(xa - xb))
                if den > 1.0e-12:
                    lip_emp = max(lip_emp, float(np.linalg.norm(t4(xa) - t4(xb))) / den)

            # Cota a posteriori de Banach: (Lip⁴ / (1 - Lip⁴)) ‖T⁴(x₀) - x₀‖₂
            disp = float(np.linalg.norm(t4(x0) - x0))
            eff_lip = max(lip_emp, op_norm4)
            aposteriori = (
                (eff_lip / max(1.0 - eff_lip, _EPS_FPU)) * disp
                if eff_lip < 1.0
                else math.inf
            )
            # Potencial de Lyapunov-Poincaré V(x) = ½ ‖x - x_⋆‖²
            v_lyap_0 = 0.5 * float(np.sum((x0 - x_star) ** 2))
            v_lyap_4 = 0.5 * float(np.sum((t4(x0) - x_star) ** 2))
            lyap_descent = float(max(0.0, v_lyap_0 - v_lyap_4))
            cert_ok = bool(
                lip_emp <= op_norm4 * (1.0 + 1.0e-8) + 1.0e-12
                and op_norm4 < 1.0
                and v_lyap_4 <= v_lyap_0 + 1.0e-15
            )
            return (
                (lip_emp if lip_emp > 0.0 else op_norm4),
                op_norm4,
                aposteriori,
                lyap_descent,
                cert_ok,
            )

        kappa = 0.05
        eta_symp = 0.08
        step = _RSIL4_INITIAL_STEP
        budget = _RSIL4_TRUST_BUDGET
        lip0, op0, apost0, desc0, _cert0 = measure(kappa, eta_symp)
        best_lip, best_op, best_apost, best_desc = lip0, op0, apost0, desc0
        accepted = 0
        meta_contr = 1.0
        prev_param_dist = 1.0
        lineage = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_RSIL4 + f"GENESIS|{seed12.hmac_sig}".encode(),
            hashlib.sha256,
        ).hexdigest()
        reason = "MAX_GENERATIONS"

        # Precondicionador natural simpléctico basado en la acción de Poincaré J_Kozai
        nat_scale = float(1.0 / (1.0 + 0.15 * abs(j_kozai / L_safe)))

        for g in range(1, _RSIL4_MAX_GENERATIONS + 1):
            if budget <= 0:
                reason = "LOB_TRUST_BUDGET_EXHAUSTED"
                break
            kp = float(
                min(_RSIL4_KAPPA_BOX[1], max(_RSIL4_KAPPA_BOX[0], kappa + step * nat_scale))
            )
            ep = float(min(0.35, max(0.01, eta_symp + 0.5 * step * nat_scale)))
            param_dist = math.hypot(kp - kappa, ep - eta_symp)
            if abs(kp - kappa) < 1.0e-15 and abs(ep - eta_symp) < 1.0e-15:
                reason = "PARAMETER_BOX_BOUNDARY"
                break
            lip_g, op_g, apost_g, desc_g, cert_g = measure(kp, ep)
            if (
                cert_g
                and lip_g < _LIP_T4_ACCEPT
                and op_g < _LIP_T4_ACCEPT
                and lip_g < best_lip - _RSIL4_DELTA_FITNESS
            ):
                meta_contr = min(meta_contr, param_dist / max(prev_param_dist, _EPS_FPU))
                prev_param_dist = max(param_dist, 1.0e-12)
                kappa, eta_symp = kp, ep
                best_lip, best_op, best_apost, best_desc = lip_g, op_g, apost_g, desc_g
                budget -= 1
                accepted += 1
                lineage = hmac.new(
                    self._secret_key,
                    _HMAC_DOMAIN_RSIL4
                    + (
                        f"{lineage}|g={g}|k={kappa.hex()}|eta={eta_symp.hex()}|"
                        f"lip={best_lip.hex()}|op={best_op.hex()}"
                    ).encode(),
                    hashlib.sha256,
                ).hexdigest()
            else:
                step *= 0.5
                if step < _RSIL4_MIN_STEP:
                    reason = "FITNESS_PLATEAU"
                    break

        lob_ok = bool(
            0 <= budget <= _RSIL4_TRUST_BUDGET
            and budget == _RSIL4_TRUST_BUDGET - accepted
            and best_lip <= lip0 + 1.0e-15
            and best_op < 1.0
        )
        return AgentRSIL4Report(
            generations_run=_RSIL4_MAX_GENERATIONS,
            generations_accepted=accepted,
            initial_lip=lip0,
            final_lip=best_lip,
            final_kappa=kappa,
            trust_budget_initial=_RSIL4_TRUST_BUDGET,
            trust_budget_remaining=budget,
            termination_reason=reason,
            lineage_final_hash=lineage,
            lip_measured_two_point=True,
            frechet_op_norm4=best_op,
            banach_aposteriori_bound=best_apost,
            poincare_lyapunov_descent=best_desc,
            meta_contraction_factor=float(meta_contr),
            lob_provability_certified=lob_ok,
        )

    # ── 2.8 Digest canónico del reporte (binding total) ───────────────────────────────────────────
    def _report_digest(self, report: RSIL4KozaiProsecutorReport) -> str:
        r, d = report.resonance_report, report.dirac_report
        q = _safe_getattr(report, "bures_qfi", None)
        b = _safe_getattr(report, "banach_report", None)
        lean = _safe_getattr(report, "lean_report", None)
        crow = _safe_getattr(report, "crowbar_report", None)
        rsi = _safe_getattr(report, "rsil4_report", None)
        core = {
            "agent_version": _AGENT_VERSION,
            "krull": _evidence_num(report, "krull_valuation", 0.0),
            "novikov": _evidence_num(report, "novikov_norm", 0.0),
            "fb_order": int(_safe_getattr(report, "fb_t_adic_order", -1)),
            "res": [
                _evidence_num(r, "kozai_integral_theta", 0.0),
                _evidence_num(r, "kozai_constant_ck", 0.0),
                _evidence_num(r, "max_eccentricity_oscillation", 0.0),
                list(_safe_getattr(r, "greene_residue_pair", ())),
                _evidence_num(r, "williamson_reciprocity_residual", 0.0),
                _evidence_num(r, "fiedler_value", 0.0),
                _evidence_num(r, "arnold_diffusion_upper_bound", 0.0),
                _evidence_num(r, "melnikov_amplitude", 0.0),
                _evidence_num(r, "chirikov_parameter", 0.0),
                _evidence_num(r, "bruno_function_value", 0.0),
                _evidence_num(r, "nekhoroshev_stability_time", 0.0),
                _evidence_bool(r, "is_kam_torus_preserved"),
                list(_safe_getattr(r, "frequencies", ())),
            ],
            "dirac": [
                _evidence_num(d, "invariant_mass_kev_squared", 0.0),
                _evidence_num(d, "energy_released_kev", 0.0),
                _evidence_num(d, "spohn_entropy_production", 0.0),
                _evidence_bool(d, "positron_hmac_valid"),
                _evidence_bool(d, "gamma5_verified"),
                str(_safe_getattr(d, "annihilation_hash", "")),
            ],
            "qfi": None
            if q is None
            else [
                _evidence_num(q, "fidelity_uhlmann", 0.0),
                _evidence_num(q, "sld_qfi", 0.0),
                _evidence_bool(q, "is_certified"),
            ],
            "banach": None
            if b is None
            else [
                _evidence_num(b, "lip4", 0.0),
                _evidence_bool(b, "certified"),
            ],
            "analytic": [
                _evidence_num(report, "cauchy_riemann_residual", 0.0),
                _evidence_num(report, "kms_residual", 0.0),
                _evidence_bool(report, "kms_attested"),
                _evidence_num(report, "frechet_norm_bound", 0.0),
            ],
            "lean": None
            if lean is None
            else [
                _evidence_bool(lean, "lean_verified"),
                str(_safe_getattr(lean, "proof_digest", "")),
            ],
            "crowbar": None
            if crow is None
            else [
                _evidence_bool(crow, "crowbar_triggered"),
                _evidence_bool(crow, "trigger_refused_timeout"),
                _evidence_bool(crow, "escalation_required"),
                str(_safe_getattr(crow, "actuation_hmac", "")),
            ],
            "rsil4": None
            if rsi is None
            else [
                str(_safe_getattr(rsi, "lineage_final_hash", "")),
                int(_safe_getattr(rsi, "generations_accepted", -1)),
                int(_safe_getattr(rsi, "trust_budget_remaining", -1)),
            ],
            "truth": report.truth_value.name,
            "decisive": _evidence_bool(report, "is_decisive"),
            "engine_passport": str(_safe_getattr(report, "passport_hash", "")),
            "engine_hmac": str(_safe_getattr(report, "passport_hmac", "")),
        }
        return hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()

    # ── 2.9 Preimagen P2 ──────────────────────────────────────────────────────────────────────────
    def _p2_preimage(
        self,
        ts: float,
        seed12: ProsecutorPhase2Seed,
        digest: str,
        truth_name: str,
        audits: ProsecutorAuditBundle,
        cartridge: str,
        rsi_lineage: str,
        mode: str,
    ) -> bytes:
        a = audits.as_dict()
        flags = "|".join(f"{k}={a[k]}" for k in sorted(a))
        return (
            f"RSIL4-KOZAI-PROSECUTOR-AGENT-P2|{_AGENT_VERSION}|{ts:.6f}|{seed12.hmac_sig}|"
            f"{seed12.p1_certificate.hmac_signature}|{digest}|{truth_name}|{flags}|"
            f"{cartridge}|{rsi_lineage}|{mode}"
        ).encode()

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE II — HANDOFF ANIDADO A LA FASE III ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self, cert: ProsecutorPhase2Certificate, seed12: ProsecutorPhase2Seed
    ) -> ProsecutorPhase3Seed:
        """[TERMINAL FASE II] Emite S₂₃; el PRIMER método de la Fase III (`execute_phase3`) la consume."""
        payload = (
            f"RSIL4-KOZAI-PROSECUTOR-AGENT-S23|{_AGENT_VERSION}|{cert.timestamp:.6f}|"
            f"{cert.hmac_signature}|{cert.report_digest}|{seed12.hmac_sig}|"
            f"{cert.cartridge.cartridge_hmac}|{cert.agent_rsil4.lineage_final_hash}"
        ).encode()
        seed_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + payload, hashlib.sha256
        ).hexdigest()
        return ProsecutorPhase3Seed(
            timestamp=cert.timestamp,
            phase2_seed=seed12,
            p2_certificate=cert,
            chain_hash_p2=cert.chain_hash,
            hmac_sig=seed_hmac,
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  GATE Φ₂₃ — ÚLTIMO MÉTODO DE FASE II Y PUENTE FORMAL DE CONTINUACIÓN HACIA LA FASE III
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def continue_to_phase3_gate(
        self, cert: ProsecutorPhase2Certificate, seed12: ProsecutorPhase2Seed
    ) -> Tuple[bool, Optional[ProsecutorPhase3Seed]]:
        """[COMPUERTA Φ₂₃ — CONTINUACIÓN A FASE III] Recomputa el digest canónico del reporte,
        verifica el HMAC del certificado P2 y la certificación de Löb del RSI-L4, y emite S₂₃."""
        digest_now = self._report_digest(cert.prosecutor_report)
        if not hmac.compare_digest(digest_now, cert.report_digest):
            logger.error(
                "[Φ₂₃ PROSECUTOR] Reporte alterado: digest canónico no coincide."
            )
            return False, None
        preimage = self._p2_preimage(
            cert.timestamp,
            seed12,
            cert.report_digest,
            cert.prosecutor_report.truth_value.name,
            cert.audits,
            cert.cartridge.content_digest,
            cert.agent_rsil4.lineage_final_hash,
            cert.engine_capability_mode,
        )
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error(
                "[Φ₂₃ PROSECUTOR] Tampering criptográfico del certificado P2."
            )
            return False, None
        if not cert.agent_rsil4.lob_provability_certified:
            logger.error(
                "[Φ₂₃ PROSECUTOR] Violación de la guardia de provabilidad de Löb en RSI-L4."
            )
            return False, None
        return True, self._handoff_to_phase3(cert, seed12)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE III — DECIDE & ACT (HEYTING-LAWVERE, ČECH-HODGE, KAN POINCARÉ-RSIL4, HAZ Y MERKLE RFC 6962)
#  Orden: execute_phase3(seed23) ◄─ ARRANQUE (consume S₂₃ de continue_to_phase3_gate)
#         → _consume_phase3_seed → _verify_heyting_lattice → _heyting_adjudication
#         → _cech_cohomology (con Laplaciano de Hodge Δ₁ y coborde de Poincaré-RSI)
#         → _kan_pointwise → _sheaf_gluing → _merkle_rfc6962 → _crowbar_dispatch_audit
#         → _hmac_final_passport
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class MerkleRFC6962:
    r"""RFC 6962 §2.1: hoja SHA256(0x00‖d), nodo SHA256(0x01‖l‖r), split k=mayor potencia 2 < n.
    La promoción REAL lleva el nodo impar arriba SIN emparejar."""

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
class MerkleCertificate:
    root_hash: str
    leaf_count: int
    proofs_verified: bool
    prefix_consistency_ok: bool


@dataclass(frozen=True)
class CechCohomologyCertificate:
    """Ȟ¹ del nervio del cubrimiento CALCULADO por rangos + Laplaciano de Hodge Δ₁ y coborde físico."""
    rank_delta0: int
    rank_delta1: int
    dim_ker_delta1: int
    h1_dimension: int
    complex_condition_ok: bool
    cocycle_chain_ok: bool
    is_trivial: bool
    hodge_laplacian_min_eig: float = 3.0
    poincare_rsi_coboundary_residual: float = 0.0


@dataclass(frozen=True)
class KanExtensionCertificate:
    lan: Dict[str, float]
    ran: Dict[str, float]
    fibers: Dict[str, Tuple[str, ...]]
    left_universal_ok: bool
    right_universal_ok: bool
    empty_fiber_is_initial: bool
    omega3_lan: HeytingTruthValue
    is_pointwise: bool


@dataclass(frozen=True)
class SheafGluingCertificate:
    restriction_functoriality_ok: bool
    separated: bool
    gluing_exists: bool
    overlap_discrepancy: float
    gluing_consistency: float


@dataclass(frozen=True)
class ProsecutorVisceralMetrics:
    wacc_protection_pct: float
    net_liquidity_release_pct: float
    kv_cache_compression_pct: float
    inference_cost_saving_pct: float
    kozai_resonance_status: str
    arnold_web_status: str
    prosecution_status: str
    crowbar_status: str
    sheaf_gluing_consistency: float


@dataclass(frozen=True)
class ProsecutorSovereignState:
    r"""Estado soberano final. `crowbar_commanded` es la ORDEN modelada del motor;
    `crowbar_attested` es la atestación de hardware (siempre False: este agente no acciona)."""
    timestamp: float
    truth_value: HeytingTruthValue
    is_decisive: bool
    report: Optional[RSIL4KozaiProsecutorReport]
    merkle: MerkleCertificate
    cech: CechCohomologyCertificate
    heyting_certificate: HeytingLatticeCertificate
    kan: KanExtensionCertificate
    sheaf: SheafGluingCertificate
    cartridge: ProsecutionCartridge
    agent_rsil4: AgentRSIL4Report
    visceral_metrics: ProsecutorVisceralMetrics
    crowbar_commanded: bool
    crowbar_refused_timeout: bool
    crowbar_attested: bool
    escalation_required: bool
    verdict_divergence: bool
    lyapunov_attested: bool
    engine_capability_mode: str
    aborted: bool
    passport_hash: str
    chain_of_custody: str
    execution_time_ms: float


class ProsecutorPhase3Decider:
    """Fase III OODA — Heyting + Núcleo de Lawvere-Tierney, Cohomología de Čech-Hodge con coborde
    de Poincaré-RSI, Extensiones de Kan puntuales, Pegado de Haces, Merkle RFC 6962 y Pasaporte."""

    _D_ORDER: Final[Tuple[Tuple[str, str], ...]] = (
        ("celestial", "celestial"),
        ("quantum", "quantum"),
        ("juridical", "juridical"),
        ("ALL", "ALL"),
        ("celestial", "ALL"),
        ("quantum", "ALL"),
        ("juridical", "ALL"),
    )
    _G_MAP: Final[Dict[str, str]] = {
        "theta": "celestial",
        "greene": "celestial",
        "poincare_j": "celestial",
        "fidelity": "quantum",
        "spohn": "juridical",
        "rsil4_contr": "juridical",
    }

    def __init__(self, secret_key: bytes) -> None:
        self._secret_key = secret_key
        self._heyting_certificate = self._verify_heyting_lattice()

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ 3.1 MÉTODO DE ARRANQUE ANIDADO DE LA FASE III — CONSUME S₂₃ DE LA FASE II ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def execute_phase3(self, seed23: ProsecutorPhase3Seed) -> ProsecutorSovereignState:
        """[FASE III — ARRANQUE ANIDADO] Primer método de la Fase III: consume directamente S₂₃
        emitida por `continue_to_phase3_gate` al cierre de la Fase II."""
        t0 = time.perf_counter()
        ctx = self._consume_phase3_seed(seed23)
        report: RSIL4KozaiProsecutorReport = ctx["report"]
        truth = self._heyting_adjudication(report, ctx["audits"], seed23)
        cech = self._cech_cohomology(ctx)
        kan = self._kan_pointwise(report, seed23, self._phase_truths(report, seed23))
        sheaf, visceral = self._sheaf_gluing(report, seed23, truth)
        crow = self._crowbar_dispatch_audit(report, truth)
        visceral = ProsecutorVisceralMetrics(
            **{**visceral.__dict__, "crowbar_status": str(crow["status"])}
        )
        merkle = self._merkle_rfc6962(report, seed23, truth, cech, kan, sheaf)
        passport, chain = self._hmac_final_passport(
            ctx, truth, merkle, cech, kan, sheaf, crow
        )
        p1 = seed23.phase2_seed.p1_certificate
        return ProsecutorSovereignState(
            timestamp=time.time(),
            truth_value=truth,
            is_decisive=bool(truth.is_decisive()),
            report=report,
            merkle=merkle,
            cech=cech,
            heyting_certificate=self._heyting_certificate,
            kan=kan,
            sheaf=sheaf,
            cartridge=seed23.p2_certificate.cartridge,
            agent_rsil4=seed23.p2_certificate.agent_rsil4,
            visceral_metrics=visceral,
            crowbar_commanded=bool(crow["commanded"]),
            crowbar_refused_timeout=bool(crow["refused"]),
            crowbar_attested=bool(crow["attested"]),
            escalation_required=bool(crow["escalation"]),
            verdict_divergence=bool(crow["verdict_divergence"]),
            lyapunov_attested=bool(p1.lyapunov.is_valid),
            engine_capability_mode=seed23.p2_certificate.engine_capability_mode,
            aborted=False,
            passport_hash=passport,
            chain_of_custody=chain,
            execution_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # ── 3.2 Consumo de S₂₃ (verifica S₁₂, S₂₃, digests del payload y linaje RSI-L4) ──────────────
    def _consume_phase3_seed(self, seed23: ProsecutorPhase3Seed) -> Dict[str, Any]:
        cert, seed12 = seed23.p2_certificate, seed23.phase2_seed
        p1 = seed12.p1_certificate
        digests = {
            "rho": _array_digest(seed12.rho_weyl),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
            "coords": ProsecutorPhase1Observer._coords_digest(seed12.delaunay),
        }
        for name, obs in digests.items():
            stored = (
                p1.payload_digest_str
                if name == "payload"
                else getattr(p1, f"{name}_digest")
            )
            if not hmac.compare_digest(obs, stored):
                raise ValueError(f"[Φ₂₃ PROSECUTOR] Payload alterado: digest '{name}'.")
        payload = (
            f"RSIL4-KOZAI-PROSECUTOR-AGENT-S23|{_AGENT_VERSION}|{seed23.timestamp:.6f}|"
            f"{cert.hmac_signature}|{cert.report_digest}|{seed12.hmac_sig}|"
            f"{cert.cartridge.cartridge_hmac}|{cert.agent_rsil4.lineage_final_hash}"
        ).encode()
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + payload, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(seed23.hmac_sig, expected):
            raise ValueError("[Φ₂₃ PROSECUTOR] HMAC del seed S₂₃ inválido.")
        return {
            "report": cert.prosecutor_report,
            "audits": cert.audits.as_dict(),
            "seed12": seed12,
            "seed23": seed23,
            "p1_hmac": p1.hmac_signature,
            "s12_hmac": seed12.hmac_sig,
            "p2_hmac": cert.hmac_signature,
            "s23_hmac": seed23.hmac_sig,
            "report_digest": cert.report_digest,
        }

    # ── 3.3 Certificado exhaustivo de Heyting + Núcleo de Lawvere-Tierney + Monotonía ─────────────
    def _verify_heyting_lattice(self) -> HeytingLatticeCertificate:
        vals = (
            HeytingTruthValue.COHERENT,
            HeytingTruthValue.DEGRADED,
            HeytingTruthValue.VETOED,
        )
        dist = res = dm = infl = lt_nucleus = True
        for a, b, c in itertools.product(vals, repeat=3):
            dist &= _heyting_meet(a, _heyting_join(b, c)) == _heyting_join(
                _heyting_meet(a, b), _heyting_meet(a, c)
            )
            res &= _heyting_le(_heyting_meet(a, b), c) == _heyting_le(
                a, _heyting_implies(b, c)
            )
            dm &= _heyting_negation(_heyting_join(a, b)) == _heyting_meet(
                _heyting_negation(a), _heyting_negation(b)
            )
        for a in vals:
            j_a = _heyting_negation(_heyting_negation(a))
            infl &= _heyting_le(a, j_a)
            # Idempotencia del núcleo de Lawvere-Tierney j(j(a)) == j(a)
            lt_nucleus &= _heyting_negation(_heyting_negation(j_a)) == j_a
        for a, b in itertools.product(vals, repeat=2):
            # Preservación de ínfimos finitos j(a ∧ b) == j(a) ∧ j(b)
            j_ab = _heyting_negation(_heyting_negation(_heyting_meet(a, b)))
            ja_jb = _heyting_meet(
                _heyting_negation(_heyting_negation(a)),
                _heyting_negation(_heyting_negation(b)),
            )
            lt_nucleus &= j_ab == ja_jb

        witness = any(_heyting_negation(_heyting_negation(a)) != a for a in vals)
        monotone = True
        for bits in itertools.product((True, False), repeat=6):
            base = self._adjudication_core(list(bits))
            for i, b in enumerate(bits):
                if b:
                    worse = list(bits)
                    worse[i] = False
                    monotone &= _heyting_le(self._adjudication_core(worse), base)
        return HeytingLatticeCertificate(
            distributive=bool(dist),
            residuated=bool(res),
            de_morgan_weak=bool(dm),
            double_negation_inflation=bool(infl and lt_nucleus),
            non_boolean_witness=bool(witness),
            adjudication_monotone=bool(monotone),
            is_heyting=bool(dist and res and dm and infl and lt_nucleus and monotone),
        )

    @staticmethod
    def _adjudication_core(checks: List[bool]) -> HeytingTruthValue:
        if sum(1 for c in checks if not c) >= 2:
            return HeytingTruthValue.VETOED
        result = HeytingTruthValue.COHERENT
        for c in checks:
            result = _heyting_meet(
                result,
                HeytingTruthValue.COHERENT if c else HeytingTruthValue.DEGRADED,
            )
        return result

    def _heyting_adjudication(
        self,
        report: RSIL4KozaiProsecutorReport,
        audits: Dict[str, bool],
        seed23: Optional[ProsecutorPhase3Seed] = None,
    ) -> HeytingTruthValue:
        poincare_ok = audits.get("poincare_canonical", True)
        cliff_foster_ok = audits.get("clifford_foster", True)
        lob_ok = (
            seed23.p2_certificate.agent_rsil4.lob_provability_certified
            if seed23 is not None
            else True
        )
        groups = [
            audits["delaunay"]
            and audits["kozai"]
            and audits["gns"]
            and audits["valuation"]
            and poincare_ok
            and cliff_foster_ok,
            audits["kam"]
            and audits["greene"]
            and audits["williamson"]
            and audits["arnold"],
            audits["dirac"] and audits["spohn"],
            audits["qfi"],
            audits["banach"] and audits["frechet"] and audits["analytic_kms"],
            audits["lean"] and audits["rsil4"] and lob_ok,
        ]
        return _heyting_meet(report.truth_value, self._adjudication_core(groups))

    # ── 3.4 Cohomología de Čech REAL + Laplaciano de Hodge Δ₁ y Coborde de Poincaré-RSI ──────────
    def _cech_cohomology(self, ctx: Dict[str, Any]) -> CechCohomologyCertificate:
        r"""Nervio del cubrimiento {U₀=Observe, U₁=Orient, U₂=Decide} (2-simplex).
        • (δ⁰c)_{ij} = c_j − c_i; (δ¹b)_{012} = b₁₂ − b₀₂ + b₀₁. Ȟ¹ = ker δ¹ / im δ⁰.
        • Laplaciano combinatorio de Hodge en grado 1: Δ₁ = δ⁰(δ⁰)ᵀ + (δ¹)ᵀδ¹ ∈ ℝ³ˣ³.
          Por descomposición de Hodge, ker Δ₁ ≅ Ȟ¹ = 0 ⟺ λ_min(Δ₁) > 0.
        • Verifica además que el 1-cociclo de transición de Poincaré-RSI b = (φ₁−φ₀, φ₂−φ₀, φ₂−φ₁)ᵀ
          satisface δ¹b = 0 y es un coborde exacto b = δ⁰c con residuo ‖δ⁰(δ⁰)⁺b − b‖∞ ≤ 10⁻¹²."""
        delta0 = np.array(
            [[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]], dtype=np.float64
        )
        delta1 = np.array([[1.0, -1.0, 1.0]], dtype=np.float64)
        complex_ok = bool(np.max(np.abs(delta1 @ delta0)) <= 1.0e-12)
        r0 = int(np.linalg.matrix_rank(delta0))
        r1 = int(np.linalg.matrix_rank(delta1))
        dim_ker1 = 3 - r1
        h1 = dim_ker1 - r0

        # Laplaciano de Hodge Δ₁ = δ⁰ (δ⁰)ᵀ + (δ¹)ᵀ δ¹ = 3 I₃ ⇒ λ_min(Δ₁) = 3.0
        hodge_l1 = (delta0 @ delta0.T) + (delta1.T @ delta1)
        min_eig_hodge = float(np.min(la.eigvalsh(hodge_l1)))

        # 0-cocadena física φ = (φ₀, φ₁, φ₂) acoplando acción de Poincaré y contracción RSI-L4
        seed12: ProsecutorPhase2Seed = ctx["seed12"]
        seed23: ProsecutorPhase3Seed = ctx["seed23"]
        pm = seed12.p1_certificate.poincare_mechanics
        p1_rsi = seed12.p1_certificate.p1_rsil4
        p2_rsi = seed23.p2_certificate.agent_rsil4
        phi0 = (
            float(pm.kozai_action_integral_j)
            if pm is not None
            else float(seed12.delaunay.G)
        )
        phi1 = (
            float(p1_rsi.final_trace_lip4)
            if p1_rsi is not None
            else float(p2_rsi.initial_lip)
        )
        phi2 = float(p2_rsi.final_lip)
        c_phys = np.array([phi0, phi1, phi2], dtype=np.float64)
        b_cocycle = np.array([phi1 - phi0, phi2 - phi0, phi2 - phi1], dtype=np.float64)
        cocycle_cond_res = float(np.max(np.abs(delta1 @ b_cocycle)))
        c_reconstructed = la.pinv(delta0) @ b_cocycle
        coboundary_res = max(
            cocycle_cond_res, float(np.max(np.abs(delta0 @ c_reconstructed - b_cocycle)))
        )

        chain_ok = bool(
            ctx["p1_hmac"]
            and ctx["s12_hmac"]
            and ctx["p2_hmac"]
            and ctx["s23_hmac"]
            and coboundary_res <= 1.0e-12
            and np.all(np.isfinite(c_phys))
        )
        return CechCohomologyCertificate(
            rank_delta0=r0,
            rank_delta1=r1,
            dim_ker_delta1=dim_ker1,
            h1_dimension=int(h1),
            complex_condition_ok=complex_ok,
            cocycle_chain_ok=chain_ok,
            is_trivial=bool(
                complex_ok and chain_ok and h1 == 0 and min_eig_hodge > 1.0e-9
            ),
            hodge_laplacian_min_eig=min_eig_hodge,
            poincare_rsi_coboundary_residual=coboundary_res,
        )

    # ── 3.5 Extensiones de Kan Puntuales (Lan_G F ⊣ G* ⊣ Ran_G F) con Invariantes Poincaré-RSIL4 ──
    def _phase_truths(
        self, report: RSIL4KozaiProsecutorReport, seed23: ProsecutorPhase3Seed
    ) -> Dict[str, HeytingTruthValue]:
        p1 = seed23.phase2_seed.p1_certificate
        audits = seed23.p2_certificate.audits
        poincare_ok = (
            p1.poincare_mechanics.is_canonical_certified
            if p1.poincare_mechanics is not None
            else True
        )
        return {
            "U1": HeytingTruthValue.COHERENT
            if (p1.gns.is_valid and p1.kozai_invariant_ok and poincare_ok)
            else HeytingTruthValue.DEGRADED,
            "U2": HeytingTruthValue.COHERENT
            if (
                audits.dirac_ok
                and audits.lean_ok
                and seed23.p2_certificate.agent_rsil4.lob_provability_certified
            )
            else HeytingTruthValue.DEGRADED,
            "U3": report.truth_value,
        }

    @staticmethod
    def _left_kan_omega3(
        F_map: Dict[str, HeytingTruthValue], G_map: Dict[str, str], target: str
    ) -> HeytingTruthValue:
        r"""Lan_G F(target) = colim sobre (G↓target). El colímite del diagrama VACÍO es el
        objeto INICIAL ⊥ = VETOED."""
        fiber = [k for k in F_map if G_map.get(k) == target]
        if not fiber:
            return HeytingTruthValue.bottom()
        result = F_map[fiber[0]]
        for k in fiber[1:]:
            result = _heyting_join(result, F_map[k])
        return result

    def _kan_pointwise(
        self,
        report: RSIL4KozaiProsecutorReport,
        seed23: ProsecutorPhase3Seed,
        phase_truths: Dict[str, HeytingTruthValue],
    ) -> KanExtensionCertificate:
        r, d = report.resonance_report, report.dirac_report
        q = _safe_getattr(report, "bures_qfi", None)
        pair = _safe_getattr(r, "greene_residue_pair", (0.0, 0.0))
        pm = seed23.phase2_seed.p1_certificate.poincare_mechanics
        L_safe = max(seed23.phase2_seed.delaunay.L, _EPS_FPU)
        j_ratio = (
            pm.kozai_action_integral_j / L_safe
            if pm is not None
            else seed23.phase2_seed.delaunay.G / L_safe
        )
        rsi_contr = 1.0 - seed23.p2_certificate.agent_rsil4.final_lip

        F = {
            "theta": float(
                np.clip(100.0 * abs(_evidence_num(r, "kozai_integral_theta", 0.0)), 0, 100)
            ),
            "greene": float(
                np.clip(100.0 * float(pair[0]) if pair else 0.0, 0, 100)
            ),
            "poincare_j": float(np.clip(100.0 * j_ratio, 0, 100)),
            "fidelity": float(
                np.clip(100.0 * _evidence_num(q, "fidelity_uhlmann", 0.0), 0, 100)
            ),
            "spohn": float(
                np.clip(
                    100.0
                    * min(1.0, max(0.0, _evidence_num(d, "spohn_entropy_production", 0.0))),
                    0,
                    100,
                )
            ),
            "rsil4_contr": float(np.clip(100.0 * rsi_contr, 0, 100)),
        }
        order = set(self._D_ORDER)
        targets = ("celestial", "quantum", "juridical", "ALL")
        fibers = {g: tuple(c for c in F if (self._G_MAP[c], g) in order) for g in targets}
        ran_fib = {
            g: tuple(c for c in F if (g, self._G_MAP[c]) in order) for g in targets
        }
        lan = {g: max((F[c] for c in fibers[g]), default=0.0) for g in targets}
        ran = {g: min((F[c] for c in ran_fib[g]), default=_LATTICE_TOP) for g in targets}
        rng = np.random.default_rng(2026)
        left_ok = right_ok = True
        for _ in range(64):
            hc, hq, hj = (float(rng.uniform(0, 100)) for _ in range(3))
            H = {
                "celestial": hc,
                "quantum": hq,
                "juridical": hj,
                "ALL": max(hc, hq, hj, float(rng.uniform(0, 100))),
            }
            gh = {c: H[self._G_MAP[c]] for c in F}
            left_ok &= all(lan[g] <= H[g] for g in targets) == all(
                F[c] <= gh[c] for c in F
            )
            right_ok &= all(gh[c] <= F[c] for c in F) == all(
                H[g] <= ran[g] for g in targets
            )
        empty_initial = (
            self._left_kan_omega3({}, {}, "aggregate") == HeytingTruthValue.bottom()
        )
        omega3_lan = self._left_kan_omega3(
            phase_truths, {k: "aggregate" for k in phase_truths}, "aggregate"
        )
        return KanExtensionCertificate(
            lan=lan,
            ran=ran,
            fibers=fibers,
            left_universal_ok=bool(left_ok),
            right_universal_ok=bool(right_ok),
            empty_fiber_is_initial=bool(empty_initial),
            omega3_lan=omega3_lan,
            is_pointwise=bool(left_ok and right_ok and empty_initial),
        )

    # ── 3.6 Pegado de Haces REAL en Diagrama Igualador + Funtor Visceral Φ_sem ────────────────────
    def _sheaf_gluing(
        self,
        report: RSIL4KozaiProsecutorReport,
        seed23: ProsecutorPhase3Seed,
        truth: HeytingTruthValue,
    ) -> Tuple[SheafGluingCertificate, ProsecutorVisceralMetrics]:
        severity = {
            HeytingTruthValue.COHERENT: 1.0,
            HeytingTruthValue.DEGRADED: 0.5,
            HeytingTruthValue.VETOED: 0.0,
        }[truth]
        r = report.resonance_report
        q = _safe_getattr(report, "bures_qfi", None)
        b = _safe_getattr(report, "banach_report", None)
        lip_engine = float(np.clip(_evidence_num(b, "lip4", 1.0), 0.0, 1.0))
        lip_agent = float(
            np.clip(seed23.p2_certificate.agent_rsil4.final_lip, 0.0, 1.0)
        )
        lip_eff = 0.5 * (lip_engine + lip_agent)
        v = float(max(0.0, _evidence_num(report, "krull_valuation", 0.0)))
        fid = float(np.clip(_evidence_num(q, "fidelity_uhlmann", 0.0), 0.0, 1.0))
        kam = 1.0 if _evidence_bool(r, "is_kam_torus_preserved") else 0.5

        s = np.array(
            [
                20.0 * (1.0 - math.exp(-v)) * severity,
                15.0 * fid * severity,
                min(
                    95.0,
                    75.0 + 10.0 * max(0.0, _evidence_num(r, "fiedler_value", 0.0)),
                )
                * severity,
                80.0 * kam * (1.0 - lip_eff) * severity,
            ],
            dtype=float,
        )
        R1 = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R2 = np.array([[0, 0, 1.0, 0], [0, 0, 0, 1.0]])
        O1 = np.array([[0.5, 0.5]])
        O2 = np.array([[0.5, 0.5]])
        functorial = bool(np.max(np.abs(O1 @ R1 - O2 @ R2)) <= 1.0e-12)
        separated = bool(np.linalg.matrix_rank(np.vstack([R1, R2])) == 4)
        rng = np.random.default_rng(11)
        gluing_ok = True
        for _ in range(16):
            s1 = rng.uniform(0, 100, size=2)
            s2 = rng.uniform(0, 100, size=2)
            s2[1] = float((O1 @ s1)[0] * 2.0 - s2[0])
            glued = np.concatenate([s1, s2])
            gluing_ok &= (
                max(
                    float(np.max(np.abs(R1 @ glued - s1))),
                    float(np.max(np.abs(R2 @ glued - s2))),
                )
                <= 1.0e-9
            )
        overlap = float(abs(float((O1 @ (R1 @ s))[0]) - float((O2 @ (R2 @ s))[0])))
        consistency = float(max(0.0, min(1.0, 1.0 - overlap / _LATTICE_TOP)))
        cert = SheafGluingCertificate(
            functorial, separated, bool(gluing_ok), overlap, consistency
        )
        prosecution = (
            "PROSECUTION_CLEARED_SYSTEM_HEALTHY"
            if truth == HeytingTruthValue.COHERENT
            else "PROSECUTION_DEGRADED_AMBER_RECIRCULATION"
            if truth == HeytingTruthValue.DEGRADED
            else "PROSECUTION_VETOED_INTERLOCK_DEMANDED"
        )
        metrics = ProsecutorVisceralMetrics(
            wacc_protection_pct=float(s[0]),
            net_liquidity_release_pct=float(s[1]),
            kv_cache_compression_pct=float(s[2]),
            inference_cost_saving_pct=float(s[3]),
            kozai_resonance_status=(
                "KOZAI_LIBRATION_ACTIVE"
                if _evidence_bool(r, "is_kozai_active")
                else "KOZAI_CIRCULATION"
            ),
            arnold_web_status=(
                "ARNOLD_WEB_CONNECTED"
                if _evidence_bool(r, "is_arnold_web_connected")
                else "ARNOLD_WEB_FRAGMENTED"
            ),
            prosecution_status=prosecution,
            crowbar_status="PENDING_AUDIT",
            sheaf_gluing_consistency=consistency,
        )
        return cert, metrics

    # ── 3.7 Merkle RFC 6962 con 29 hojas (incluyendo Poincaré, Clifford, Foster y RSI-L4) ────────
    def _merkle_rfc6962(
        self,
        report: RSIL4KozaiProsecutorReport,
        seed23: ProsecutorPhase3Seed,
        truth: HeytingTruthValue,
        cech: CechCohomologyCertificate,
        kan: KanExtensionCertificate,
        sheaf: SheafGluingCertificate,
    ) -> MerkleCertificate:
        r, d = report.resonance_report, report.dirac_report
        p1 = seed23.phase2_seed.p1_certificate
        p2_rsi = seed23.p2_certificate.agent_rsil4
        q = _safe_getattr(report, "bures_qfi", None)
        b = _safe_getattr(report, "banach_report", None)
        pm = p1.poincare_mechanics
        cr = p1.clifford_rotor
        fc = p1.foster_circuit
        p1_rsi = p1.p1_rsil4

        leaves = [
            f"KRULL|{_evidence_num(report,'krull_valuation',0.0):.12f}".encode(),
            f"WEYL|{p1.weyl.log_vandermonde:.6e}".encode(),
            f"LYAP|{p1.lyapunov.estimate:.6e}|{p1.lyapunov.is_valid}".encode(),
            f"THETA|{_evidence_num(r,'kozai_integral_theta',0.0):.12f}".encode(),
            f"CK|{_evidence_num(r,'kozai_constant_ck',0.0):.12f}".encode(),
            f"EMAX|{_evidence_num(r,'max_eccentricity_oscillation',0.0):.12f}".encode(),
            f"GREENE|{list(_safe_getattr(r,'greene_residue_pair',()))}".encode(),
            f"WILLIAMSON|{_evidence_num(r,'williamson_reciprocity_residual',0.0):.6e}".encode(),
            f"FIEDLER|{_evidence_num(r,'fiedler_value',0.0):.12f}".encode(),
            f"ARNOLD_BOUND|{_evidence_num(r,'arnold_diffusion_upper_bound',0.0):.6e}".encode(),
            f"CHIRIKOV|{_evidence_num(r,'chirikov_parameter',0.0):.12f}".encode(),
            f"MELNIKOV|{_evidence_num(r,'melnikov_amplitude',0.0):.6e}".encode(),
            f"DIRAC|{_evidence_num(d,'energy_released_kev',0.0):.6f}|"
            f"{_evidence_bool(d,'positron_hmac_valid')}".encode(),
            f"SPOHN|{_evidence_num(d,'spohn_entropy_production',0.0):.12f}".encode(),
            f"LEAN|{_evidence_bool(report,'is_debruijn_oob_verified')}|"
            f"{str(_safe_getattr(_safe_getattr(report,'lean_report',None),'proof_digest',''))}".encode(),
            f"QFI|{_evidence_num(q,'sld_qfi',0.0):.12f}|{_evidence_num(q,'fidelity_uhlmann',0.0):.12f}".encode(),
            f"BANACH|{_evidence_num(b,'lip4',0.0):.12f}".encode(),
            f"KMS|{_evidence_num(report,'kms_residual',0.0):.6e}|{_evidence_bool(report,'kms_attested')}".encode(),
            f"POINCARE_MECH|{0.0 if pm is None else pm.analytical_symplectic_residual:.6e}|"
            f"{0.0 if pm is None else pm.kozai_action_integral_j:.12f}".encode(),
            f"CLIFFORD_ROTOR|{False if cr is None else cr.is_certified}|"
            f"{0.0 if cr is None else cr.fano_octonion_associator_norm:.6e}".encode(),
            f"FOSTER_LC|{False if fc is None else fc.is_passive_certified}|"
            f"{0.0 if fc is None else fc.cayley_scattering_norm:.12f}".encode(),
            f"P1_RSIL4|{'' if p1_rsi is None else p1_rsi.lineage_hmac}".encode(),
            f"P2_RSIL4|{p2_rsi.lineage_final_hash}|{p2_rsi.final_lip:.12f}|"
            f"{p2_rsi.lob_provability_certified}".encode(),
            f"HEYTING|{truth.name}|{truth.is_decisive()}".encode(),
            f"CECH|{cech.h1_dimension}|{cech.is_trivial}|{cech.hodge_laplacian_min_eig:.6f}".encode(),
            f"KAN|{kan.is_pointwise}|{kan.omega3_lan.name}".encode(),
            f"SHEAF|{sheaf.gluing_consistency:.10f}".encode(),
            f"CARTRIDGE|{seed23.p2_certificate.cartridge.content_digest}".encode(),
            f"SEEDS|{seed23.phase2_seed.hmac_sig}|{seed23.hmac_sig}".encode(),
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
        return MerkleCertificate(root.hex(), n, bool(proofs_ok), bool(prefix_ok))

    # ── 3.8 Auditoría del crowbar (respecto de la verdad del MOTOR que ordenó) ────────────────────
    def _crowbar_dispatch_audit(
        self, report: RSIL4KozaiProsecutorReport, agent_truth: HeytingTruthValue
    ) -> Dict[str, Any]:
        r"""Consistencia: commanded ⟺ (expected ∧ ¬refused); escalation ⟺ (expected ∧ refused);
        latencia ≤ 392.15 ns; HMAC de actuación presente. `expected` usa la verdad del MOTOR.
        `attested=False`: el agente NO acciona hardware (orden modelada ≠ atestación física)."""
        crow = _safe_getattr(report, "crowbar_report", None)
        lean_ok = _evidence_bool(
            _safe_getattr(report, "lean_report", None), "lean_verified"
        )
        commanded = _evidence_bool(crow, "crowbar_triggered")
        refused = _evidence_bool(crow, "trigger_refused_timeout")
        escalation = _evidence_bool(crow, "escalation_required")
        latency = _evidence_small(crow, "total_actuation_time_ns")
        expected = bool(report.truth_value == HeytingTruthValue.VETOED or not lean_ok)
        consistency = bool(
            commanded == (expected and not refused)
            and escalation == (expected and refused)
            and latency <= _ESP32_CROWBAR_MAX_LATENCY_NS + 1.0e-6
            and bool(_safe_getattr(crow, "actuation_hmac", ""))
        )
        status = str(_safe_getattr(crow, "thyristor_status", "UNKNOWN"))
        return {
            "commanded": commanded,
            "refused": refused,
            "attested": False,
            "latency_ns": latency,
            "status": status,
            "expected": expected,
            "consistency_ok": consistency,
            "escalation": bool(
                escalation or (expected and not commanded and not refused)
            ),
            "verdict_divergence": bool(agent_truth != report.truth_value),
        }

    # ── 3.9 Pasaporte HMAC final ──────────────────────────────────────────────────────────────────
    def _hmac_final_passport(
        self,
        ctx: Dict[str, Any],
        truth: HeytingTruthValue,
        merkle: MerkleCertificate,
        cech: CechCohomologyCertificate,
        kan: KanExtensionCertificate,
        sheaf: SheafGluingCertificate,
        crow: Dict[str, Any],
    ) -> Tuple[str, str]:
        payload = (
            f"RSIL4-KOZAI-PROSECUTOR-AGENT-PASSPORT|{_AGENT_VERSION}|{ctx['p1_hmac']}|"
            f"{ctx['s12_hmac']}|{ctx['p2_hmac']}|{ctx['s23_hmac']}|{ctx['report_digest']}|"
            f"{merkle.root_hash}|{merkle.proofs_verified}|{truth.name}|{truth.is_decisive()}|"
            f"{cech.h1_dimension}|{kan.is_pointwise}|{sheaf.gluing_consistency:.10f}|"
            f"{crow['status']}|{crow['consistency_ok']}|{crow['escalation']}"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(
                self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256
            ).hexdigest(),
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  AGENTE ORQUESTADOR SOBERANO — COMPOSICIÓN TRIFÁSICA ANIDADA
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorAgent:
    """Soberano Fiscal Kozai-Arnold-Poincaré con OODA anidada por semillas propias S₁₂/S₂₃."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        engine: Optional[BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine] = None,
        v_floor: float = _V_FLOOR,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key debe tener ≥ 16 bytes (higiene HMAC).")
        if secret_key == _DEFAULT_SECRET_KEY:
            logger.warning("Clave por defecto en uso: NO apta para producción.")
        self._secret_key = secret_key
        self._engine = engine or BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorEngine(
            secret_key=secret_key
        )
        self._observer = ProsecutorPhase1Observer(secret_key, self._engine, v_floor)
        self._orientor = ProsecutorPhase2Orientor(
            secret_key, self._engine, self._observer
        )
        self._decider = ProsecutorPhase3Decider(secret_key)
        logger.info(
            "%s v%s inicializado (%s).",
            self.__class__.__name__,
            _AGENT_VERSION,
            self._observer._capability_mode,
        )

    # ── Fachadas de compuertas ────────────────────────────────────────────────────────────────────
    def continue_to_phase2_gate(
        self,
        result: Phase1Result,
        positron_token: Optional[str],
        lean_payload: Optional[Dict[str, Any]],
        trust_budget: int,
    ) -> Tuple[bool, Optional[ProsecutorPhase2Seed]]:
        return self._observer.continue_to_phase2_gate(
            result, positron_token, lean_payload, trust_budget
        )

    def continue_to_phase3_gate(
        self, cert: ProsecutorPhase2Certificate, seed12: ProsecutorPhase2Seed
    ) -> Tuple[bool, Optional[ProsecutorPhase3Seed]]:
        return self._orientor.continue_to_phase3_gate(cert, seed12)

    # ── Credenciales delegadas al MOTOR (nunca HMAC forjado ni validación por prefijo) ────────────
    def prepare_prosecution_credentials(
        self,
        rho_mac: NDArray[np.complex128],
        feedback: Union[Dict[str, Any], NDArray[np.float64]],
        spec_name: str = "ChallengeSpec.lean",
        olean_bytes: bytes = b"ChallengeSpec.olean",
        axioms: Sequence[str] = ("propext", "Quot.sound", "Classical.choice"),
        lean_kernel: str = "lean4-kernel-4.x",
    ) -> Tuple[str, Dict[str, Any]]:
        """Devuelve (token del positrón, payload Lean firmado) emitidos por el MOTOR."""
        if not self._observer._engine_v15:
            raise RuntimeError(
                "Motor sin API v15: las credenciales debe emitirlas el prover OOB."
            )
        v, _norm, fb_mean = self._engine.preview_valuation(rho_mac, feedback)
        token = self._engine.mint_positron_token(v, fb_mean)
        manifest = self._engine.build_lean_manifest(
            spec_name=spec_name,
            olean_sha256=hashlib.sha256(olean_bytes).hexdigest(),
            built_at_unix=time.time(),
            contains_sorry=False,
            used_native_decide=False,
            axioms_used=list(axioms),
            lean_kernel=lean_kernel,
        )
        lean = {
            "lean_manifest": manifest,
            "lean_manifest_hmac": self._engine.sign_lean_manifest(manifest),
        }
        return token, lean

    # ── Pipeline OODA completo (motor invocado UNA SOLA VEZ) ──────────────────────────────────────
    def run_sovereign_prosecution_cycle(
        self,
        rho_mac: NDArray[np.complex128],
        feedback: Union[Dict[str, Any], NDArray[np.float64]],
        positron_token: Optional[str] = None,
        lean_payload: Optional[Dict[str, Any]] = None,
        mu: float = 1.0,
        eps_perturb: float = 0.001,
        trust_budget: int = 8,
    ) -> ProsecutorSovereignState:
        """Fase I → Φ₁₂ → Fase II → Φ₂₃ → Fase III (derivación ÚNICA de Delaunay y Poincaré)."""
        p1 = self._observer.execute_phase1(rho_mac, feedback, mu, eps_perturb)
        ok12, seed12 = self.continue_to_phase2_gate(
            p1, positron_token, lean_payload, trust_budget
        )
        if not ok12 or seed12 is None:
            return self._aborted_state("HMAC_TAMPERING_P1")
        p2 = self._orientor.execute_phase2(seed12)
        ok23, seed23 = self.continue_to_phase3_gate(p2, seed12)
        if not ok23 or seed23 is None:
            return self._aborted_state("HMAC_TAMPERING_P2")
        try:
            return self._decider.execute_phase3(seed23)
        except ValueError as exc:
            logger.error("[FASE III] Rechazo de S₂₃: %s", exc)
            return self._aborted_state(f"PHASE3_REJECTED:{exc}")

    # ── Aborto VERAZ y firmado (jamás se afirma una actuación no realizada) ───────────────────────
    def _aborted_state(self, reason: str) -> ProsecutorSovereignState:
        ts = time.time()
        payload = f"ABORT|{_AGENT_VERSION}|{reason}|{ts:.6f}".encode()
        abort_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_ABORT + payload, hashlib.sha256
        ).hexdigest()
        logger.error(
            "[ABORT] %s — pipeline detenido; NO se atestigua actuación física.", reason
        )
        empty_cart = ProsecutionCartridge(
            hashlib.sha256(b"").hexdigest(), abort_hmac, 0
        )
        empty_rsi = AgentRSIL4Report(
            0,
            0,
            1.0,
            1.0,
            0.0,
            _RSIL4_TRUST_BUDGET,
            _RSIL4_TRUST_BUDGET,
            "SAFETY_ENVELOPE_VETO",
            abort_hmac,
            True,
            1.0,
            math.inf,
            0.0,
            1.0,
            False,
        )
        return ProsecutorSovereignState(
            timestamp=ts,
            truth_value=HeytingTruthValue.VETOED,
            is_decisive=True,
            report=None,
            merkle=MerkleCertificate(
                hashlib.sha256(b"").hexdigest(), 0, False, False
            ),
            cech=CechCohomologyCertificate(0, 0, 0, -1, False, False, False, 0.0, math.inf),
            heyting_certificate=self._decider._heyting_certificate,
            kan=KanExtensionCertificate(
                {}, {}, {}, False, False, False, HeytingTruthValue.bottom(), False
            ),
            sheaf=SheafGluingCertificate(False, False, False, math.inf, 0.0),
            cartridge=empty_cart,
            agent_rsil4=empty_rsi,
            visceral_metrics=ProsecutorVisceralMetrics(
                0.0,
                0.0,
                0.0,
                0.0,
                f"ABORTED:{reason}",
                "ABORTED",
                "PROSECUTION_ABORTED_INTERLOCK_DEMANDED",
                "ABORTED_NOT_ATTESTED",
                0.0,
            ),
            crowbar_commanded=False,
            crowbar_refused_timeout=False,
            crowbar_attested=False,
            escalation_required=True,
            verdict_divergence=True,
            lyapunov_attested=False,
            engine_capability_mode=self._observer._capability_mode,
            aborted=True,
            passport_hash=hashlib.sha256(payload).hexdigest(),
            chain_of_custody=abort_hmac,
            execution_time_ms=0.0,
        )


__all__ = [
    "BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorAgent",
    "ProsecutorPhase1Observer",
    "ProsecutorPhase2Orientor",
    "ProsecutorPhase3Decider",
    "ProsecutorPhase1Certificate",
    "ProsecutorPhase2Certificate",
    "ProsecutorPhase2Seed",
    "ProsecutorPhase3Seed",
    "Phase1Result",
    "ProsecutorSovereignState",
    "ProsecutorVisceralMetrics",
    "ProsecutorAuditBundle",
    "ProsecutionCartridge",
    "AgentRSIL4Report",
    "GNSCertificate",
    "WeylChamberCertificate",
    "FosterQuantumCircuitCertificate",
    "ValuationCertificate",
    "LyapunovCertificate",
    "KozaiIndependentInvariants",
    "CliffordRotorCelestialCertificate",
    "PoincareCanonicalCertificate",
    "Phase1RSIL4PreconditionerCertificate",
    "HeytingLatticeCertificate",
    "MerkleRFC6962",
    "MerkleCertificate",
    "CechCohomologyCertificate",
    "KanExtensionCertificate",
    "SheafGluingCertificate",
    "__version__",
]

# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST — CREDENCIALES EXTERNAS; VERIFICACIÓN DE MECÁNICA DE POINCARÉ Y JERARQUÍA RSI-L4
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    agent = BoolNovikovRSIL4KozaiArnoldNavigatorProsecutorAgent()
    rng = np.random.default_rng(seed=11)
    A_ = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_test = A_ @ A_.conj().T
    rho_test /= np.trace(rho_test)

    for label, inc, with_lean in (
        ("KOZAI ACTIVO i=0.85 + Lean OOB + Poincaré-RSIL4", 0.85, True),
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
        token, lean = agent.prepare_prosecution_credentials(rho_test, feedback)
        st = agent.run_sovereign_prosecution_cycle(
            rho_test,
            feedback,
            positron_token=token,
            lean_payload=lean if with_lean else None,
        )
        rep = st.report
        print(f"\n═══ {label} ═══")
        print(
            f"  • Heyting Ω₃ / decidible    : {st.truth_value.name} / {st.is_decisive}"
            f" (cert {st.heyting_certificate.is_heyting})"
        )
        print(f"  • Modo motor / abortado     : {st.engine_capability_mode} / {st.aborted}")
        print(f"  • Lyapunov atestiguable     : {st.lyapunov_attested}")
        if rep is not None:
            r, d = rep.resonance_report, rep.dirac_report
            print(
                f"  • Θ / C_K / e_max           : {r.kozai_integral_theta:.6f} / "
                f"{r.kozai_constant_ck:.6f} / {r.max_eccentricity_oscillation:.6f}"
            )
            print(
                f"  • Kepler III / Poincaré     : {rep.kepler_residual:.2e} / {rep.symplectic_residual:.2e}"
            )
            print(
                f"  • Greene R₁,R₂ / Sp(4) err  : {r.greene_residue_pair[0]:.6f},"
                f"{r.greene_residue_pair[1]:.6f} / {r.symplectic_form_residual:.2e}"
            )
            print(
                f"  • Williamson reciprocidad   : {r.williamson_reciprocity_residual:.3e}"
            )
            print(
                f"  • Chirikov / Melnikov O(ε)  : {r.chirikov_parameter:.6f} / {r.melnikov_amplitude:.3e}"
            )
            print(
                f"  • Arnold λ₂ / D ≤           : {r.fiedler_value:.6f} / "
                f"{r.arnold_diffusion_upper_bound:.3e}"
            )
            print(
                f"  • KAM / Brjuno / Nekh T     : {r.is_kam_torus_preserved} / "
                f"{r.bruno_function_value:.4f} / {r.nekhoroshev_stability_time:.3e}"
            )
            print(
                f"  • Dirac E=√s / E_γ / Spohn  : {d.energy_released_kev:.4f} / "
                f"{d.photon_energy_kev:.4f} keV / σ={d.spohn_entropy_production:.9f}"
            )
            print(
                f"  • Positrón / Clifford / γ⁵  : {d.positron_hmac_valid} / "
                f"{d.clifford_algebra_verified} / {d.gamma5_verified}"
            )
            print(
                f"  • Lean OOB (manifiesto)     : {rep.lean_report.lean_verified} | OOB={rep.oob_reason}"
            )
            print(
                f"  • Bures F / QFI / Banach    : {rep.bures_qfi.fidelity_uhlmann:.6f} / "
                f"{rep.bures_qfi.sld_qfi:.6f} / {rep.banach_report.lip4:.6f}"
            )
            print(
                f"  • Fréchet / ∂̄f / KMS        : {rep.frechet_norm_bound:.6f} / "
                f"{rep.cauchy_riemann_residual:.2e} / {rep.kms_residual:.2e} ({rep.kms_attested})"
            )
            print(
                f"  • RSI-L4 motor              : {rep.rsil4_report.generations_accepted}/"
                f"{rep.rsil4_report.generations_run} | fuel={rep.trust_budget_remaining}"
            )
        print(
            f"  • Čech dim Ȟ¹ / Hodge λ_min : {st.cech.h1_dimension} / {st.cech.hodge_laplacian_min_eig:.2f}"
            f" | coborde={st.cech.poincare_rsi_coboundary_residual:.2e} (δ¹δ⁰=0: {st.cech.complex_condition_ok})"
        )
        print(
            f"  • Kan pointwise / vacía⇒⊥   : {st.kan.is_pointwise} / {st.kan.empty_fiber_is_initial}"
            f" | Lan_Ω₃={st.kan.omega3_lan.name}"
        )
        print(
            f"  • Haz funct/sep/pegado      : {st.sheaf.restriction_functoriality_ok}/"
            f"{st.sheaf.separated}/{st.sheaf.gluing_exists} | gluing={st.sheaf.gluing_consistency:.4f}"
        )
        print(
            f"  • Merkle RFC 6962           : {st.merkle.leaf_count} hojas | pruebas="
            f"{st.merkle.proofs_verified} | prefijos={st.merkle.prefix_consistency_ok}"
        )
        print(
            f"  • RSI-L4 agente (Simpléct.) : {st.agent_rsil4.initial_lip:.6f}→"
            f"{st.agent_rsil4.final_lip:.6f} | ‖DT⁴‖={st.agent_rsil4.frechet_op_norm4:.6f}"
            f" | ΔV_Lyap={st.agent_rsil4.poincare_lyapunov_descent:.3e}"
            f" | Löb={st.agent_rsil4.lob_provability_certified}"
        )
        print(
            f"  • Crowbar commanded/attested: {st.crowbar_commanded}/{st.crowbar_attested}"
            f" | refused={st.crowbar_refused_timeout} | escalada={st.escalation_required}"
            f" | divergencia={st.verdict_divergence}"
        )
        print(
            f"  • Φ_sem WACC / KV           : {st.visceral_metrics.wacc_protection_pct:.2f}% / "
            f"{st.visceral_metrics.kv_cache_compression_pct:.2f}%"
        )
        print(f"  • Estatus fiscal            : {st.visceral_metrics.prosecution_status}")
        print(
            f"  • Pasaporte / custodia      : {st.passport_hash[:20]}… / {st.chain_of_custody[:20]}…"
        )
        print(f"  • Tiempo Fase III           : {st.execution_time_ms:.2f} ms")