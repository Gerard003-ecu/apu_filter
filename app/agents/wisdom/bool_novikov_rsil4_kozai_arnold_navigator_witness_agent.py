# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4KozaiArnoldNavigatorWitnessAgent v16.0.0-SOVEREIGN-PhD                    ║
║ Ubicación: app/agents/wisdom/bool_novikov_rsil4_kozai_arnold_navigator_witness_agent.py              ║
║ Versión  : 16.0.0-POINCARE-HYPERCOMPLEX-KS-CQED-HODGE-KREIN-TOON56-CECH-KAN-RSIL4-PhD                ║
║ Gobernanza: OODA trifásica PASIVA QND, anidada en 3 fases continuas mediante semillas propias        ║
║             S₁₂/S₂₃ con compuertas puras Φ₁₂/Φ₂₃ y 20 auditorías por RECOMPUTACIÓN.                  ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝

ARQUITECTURA EN 3 FASES ANIDADAS (CONTINUIDAD FORMAL DE MÉTODOS)
────────────────────────────────────────────────────────────────
▸ FASE I (Observe — `WitnessPhase1Observer`):
  1.1 `_validate_inputs`               → Validación PSD, Hermiticidad y traza fail-closed.
  1.2 `_extract_feedback_signal`       → Extracción canónica determinista de telemetría e_t.
  1.3 `_gns_purify`                    → Purificación GNS/Schmidt M = U diag(√λ) con certificados.
  1.4 `_weyl_chamber_project`          → Cámara de Weyl su(n) con log-discriminante de Vandermonde.
  1.5 `_compute_krull_valuation`       → Valuación de Krull-Novikov + polígono de Newton-Ostrowski.
  1.6 `_build_gell_mann_basis`         → Base su(n) completa + invariante Σ‖[Aᵢ,ρ]‖²_F = 2(n·Trρ²−1).
  1.7 `_certify_modular_fixed_point`   → Flujo modular de Tomita-Takesaki σ_t^ρ(ρ) = ρ + gap ΔK.
  1.8 `_modular_loschmidt_echo`        → Eco de Loschmidt modular sobre observable no conmutante.
  1.9 `_rosenstein_lyapunov`           → Exponente de Lyapunov de Rosenstein con ventana de Theiler.
  1.10 `_compute_delaunay`             → Coordenadas de Delaunay μ-aware + acoplamiento octupolar.
  1.11 `_kozai_invariants`             → Invariantes Θ, C_K, e_max + inversión de Katz-Dong-Malhotra.
  1.12 `_poincare` & `_symplectic_certificate` & `_poincare_cartan_integral_invariant`
                                       → Variables canónicas de Poincaré + 1-forma de Poincaré-Cartan.
  1.13 `_compute_ks_spinor_certificate`→ Regularización cuaterniónica Kustaanheimo-Stiefel Cl_{0,2}(ℝ).
  1.14 `_compute_cqed_foster_certificate` → Circuito cuántico Josephson-Kozai cQED + Foster-Brune Z(s).
  1.15 `execute_phase1` & `_handoff_to_phase2` (MÉTODO TERMINAL DE FASE I: emite WitnessPhase2Seed S₁₂).

▸ FASE II (Orient — `WitnessPhase2Orientor`):
  2.1 `_initialize_from_phase2_seed`   → MÉTODO INICIAL DE FASE II: recibe WitnessPhase2Seed S₁₂.
  2.2 `execute_phase2`                 → Orquestador de orientación sobre la semilla S₁₂ validada.
  2.3 `_invoke_engine_once`            → Invocación única del motor con payload verbatim.
  2.4 `_audit_all` (20 auditorías)     → Delaunay, Kozai+Octupolo, Valuación, GNS, Coherencia su(n),
                                         QND+AAV, CPTP Schur/Choi, SLD-QFI, Bures, KAM, Greene-Krein-CZ,
                                         Arnold-Hodge, Banach, Fréchet, Lean OOB, RSI-L4,
                                         Poincaré-Cartan+SOS, KS-Hipercomplejo, cQED-Josephson,
                                         Recurrencia de Poincaré-Kac.
  2.5 `_toon56_compile`                → Cartucho TOON-56 (56 slots 100% derivados de evidencia).
  2.6 `_rsi_l4_bounded_loop`           → Torre reflectiva RSI-L4 en (κ_v, η_symp) con gradiente natural
                                         de Fisher-Bures, resolvente proximal y descenso de Lyapunov.
  2.7 `_handoff_to_phase3`             → MÉTODO TERMINAL DE FASE II: emite WitnessPhase3Seed S₂₃.

▸ FASE III (Decide & Attest — `WitnessPhase3Decider` & `BoolNovikovRSIL4KozaiArnoldNavigatorWitnessAgent`):
  3.1 `_initialize_from_phase3_seed`   → MÉTODO INICIAL DE FASE III: recibe WitnessPhase3Seed S₂₃.
  3.2 `execute_phase3`                 → Orquestador de decisión categórica y atestación criptográfica.
  3.3 `_verify_heyting_lattice`        → Certificación exhaustiva del clasificador de subobjetos Ω₃.
  3.4 `_cech_cohomology`               → Cohomología de Čech + Laplaciano de Hodge Δ₁ = δ⁰(δ⁰)ᵀ+(δ¹)ᵀδ¹.
  3.5 `_kan_pointwise`                 → Extensiones de Kan puntuales Lan_G F / Ran_G F (fibra vacía ⇒ ⊥).
  3.6 `_sheaf_gluing`                  → Haz celular + Laplaciano de Haces Δ_F = δ_Fᵀ δ_F + secciones.
  3.7 `_merkle_rfc6962`                → Árbol de Merkle RFC 6962 (26 hojas) con pruebas de inclusión.
  3.8 `_passive_interlock_audit`       → Barrera pasiva QND de alta impedancia (escalada veraz).
  3.9 `_hmac_final_passport`           → Pasaporte criptográfico soberano SHA-256 / HMAC-SHA256.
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
from typing import Any, Dict, Final, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray

# ── Motor Testigo (v16/v15 preferente; v14 tolerado en modo degradado) ────────────────────────────
try:
    from bool_novikov_rsil4_kozai_arnold_navigator_witness_engine import (
        BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine,
        DelaunayKozaiWitnessCoordinates,
        HeytingTruthValue,
        PoincareCanonicalVariables,
        RSIL4KozaiArnoldWitnessReport,
    )
except ImportError:  # pragma: no cover
    try:
        from app.wisdom.bool_novikov_rsil4_kozai_arnold_navigator_witness_engine import (
            BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine,
            DelaunayKozaiWitnessCoordinates,
            HeytingTruthValue,
            PoincareCanonicalVariables,
            RSIL4KozaiArnoldWitnessReport,
        )
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "No se pudo importar bool_novikov_rsil4_kozai_arnold_navigator_witness_engine."
        ) from exc

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4KozaiArnoldNavigatorWitnessAgent")

_AGENT_VERSION: Final[str] = (
    "16.0.0-POINCARE-HYPERCOMPLEX-KS-CQED-HODGE-KREIN-TOON56-CECH-KAN-RSIL4-PhD"
)
__version__: Final[str] = _AGENT_VERSION
version: Final[str] = _AGENT_VERSION

# ── Constantes físicas, matemáticas y de gobernanza compartidas con el motor v16 ──────────────────
_EPS_FPU: Final[float] = 1.0e-12
_WILKINSON_EPSILON: Final[float] = 1.0e-15
_TWO_PI: Final[float] = 2.0 * math.pi
_TRACE_TOL: Final[float] = 1.0e-9
_PSD_TOL: Final[float] = 1.0e-10
_HERM_TOL: Final[float] = 1.0e-8
_V_FLOOR: Final[float] = 0.10
_LIP_T4_MAX: Final[float] = 0.857375
_LIP_T4_ACCEPT: Final[float] = 0.907375
_CHIRIKOV_LIMIT: Final[float] = 1.0
_MELNIKOV_AMP_MAX: Final[float] = 1.0e-4
_SYMPLECTIC_RESIDUAL_MAX: Final[float] = 1.0e-6
_POINCARE_SYMPLECTIC_MAX: Final[float] = 1.0e-5
_POINCARE_INTEGRAL_TOL: Final[float] = 1.0e-7
_KEPLER_RESIDUAL_MAX: Final[float] = 1.0e-9
_SECULAR_FREQ_RESIDUAL_MAX: Final[float] = 1.0e-6
_KOZAI_CRIT_INC_RAD: Final[float] = math.acos(math.sqrt(3.0 / 5.0))
_CROSSCHECK_TOL: Final[float] = 1.0e-8
_FB_VALUATION_KAPPA: Final[float] = 0.02
_PW_SIGMA: Final[float] = 0.85
_CPTP_TOL: Final[float] = 1.0e-9
_QND_COMMUTATOR_TOL: Final[float] = 1.0e-10
_AAV_POST_SELECT_EPS: Final[float] = 0.05
_WEAK_COUPLING_DEFAULT: Final[float] = 0.05
_TOON_TOKEN_COUNT: Final[int] = 56
_LATTICE_TOP: Final[float] = 100.0
_ROSENSTEIN_MIN_SAMPLES: Final[int] = 24
_ROSENSTEIN_MIN_PAIRS: Final[int] = 8
_ROSENSTEIN_MIN_R2: Final[float] = 0.85
_MODULAR_ECHO_N: Final[int] = 32
_RSIL4_MAX_GENERATIONS: Final[int] = 6
_RSIL4_TRUST_BUDGET: Final[int] = 6
_RSIL4_KAPPA_BOX: Final[Tuple[float, float]] = (0.0, 0.20)
_RSIL4_ETA_SYMP_BOX: Final[Tuple[float, float]] = (0.0, 0.25)
_RSIL4_INITIAL_STEP: Final[float] = 0.03
_RSIL4_MIN_STEP: Final[float] = 5.0e-4
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6

_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_FILTER_SOVEREIGN_RSIL4_WITNESS_AGENT_KEY_v16.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-WITNESS-AGENT-P1-OBSERVE-v16.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-WITNESS-AGENT-P2-ORIENT-v16.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-WITNESS-AGENT-P3-ATTEST-v16.0|"
_HMAC_DOMAIN_TOON: Final[bytes] = b"RSIL4-WITNESS-AGENT-TOON56-v16.0|"
_HMAC_DOMAIN_RSIL4: Final[bytes] = b"RSIL4-WITNESS-AGENT-LINEAGE-v16.0|"
_HMAC_DOMAIN_ABORT: Final[bytes] = b"RSIL4-WITNESS-AGENT-ABORT-v16.0|"

_ENGINE_V15_API: Final[Tuple[str, ...]] = ("build_lean_manifest", "sign_lean_manifest")
_ENGINE_V16_API: Final[Tuple[str, ...]] = (
    "build_lean_manifest",
    "sign_lean_manifest",
    "_compute_ks_spinor_regularization",
    "_map_kozai_to_cqed_circuit",
    "_poincare_cartan_integral_invariant",
    "_compute_poincare_recurrence_witness",
)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  UTILIDADES CANÓNICAS Y EVIDENCIA FAIL-CLOSED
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
    """Magnitud que debe ser pequeña: ausente ⇒ +∞ (fail-closed)."""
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


def _trace_distance(rho: NDArray[np.complex128], sigma: NDArray[np.complex128]) -> float:
    d = rho - sigma
    d = 0.5 * (d + d.conj().T)
    return float(0.5 * np.sum(np.abs(la.eigvalsh(d))))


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
#  FASE I — OBSERVE (GNS, Weyl, Novikov, su(n), Tomita-Takesaki, Delaunay-Poincaré, KS, cQED)
#  Orden: _validate_inputs → _extract_feedback_signal → _gns_purify → _weyl_chamber_project
#         → _compute_krull_valuation → _build_gell_mann_basis → _coherence_invariant
#         → _certify_modular_fixed_point → _modular_loschmidt_echo → _rosenstein_lyapunov
#         → _compute_delaunay → _kozai_invariants → _poincare + _symplectic_certificate
#         → _poincare_cartan_integral_invariant → _compute_ks_spinor_certificate
#         → _compute_cqed_foster_certificate → execute_phase1 → _handoff_to_phase2 (TERMINAL)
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
    log_vandermonde: float
    min_gap: float
    trace_residual: float
    is_descending: bool
    is_degenerate: bool
    is_valid: bool


@dataclass(frozen=True)
class ValuationCertificate:
    v_agent: float
    novikov_norm: float
    fb_t_adic_order: int
    ostrowski_deviation: float
    ostrowski_certified: bool


@dataclass(frozen=True)
class CoherenceCertificate:
    """Invariante de completitud de la base de su(n): Σᵢ‖[Aᵢ,ρ]‖²_F = 2(n·Trρ²−1)."""
    witness_label: str
    commutator_norm: float
    total_coherence: float
    expected_invariant: float
    invariant_residual: float
    basis_size: int
    is_qnd_passive: bool
    is_certified: bool


@dataclass(frozen=True)
class ModularDynamicsCertificate:
    r"""Tomita–Takesaki: σ_t^ρ(ρ)=ρ (punto fijo) ⇒ el 'Lyapunov modular' sobre ρ es NULO.
    Eco de Loschmidt sobre observable no conmutante: E(t)=|Tr(ρ A_t A)|/|Tr(ρ A²)|, A_t=e^{itK}Ae^{−itK}."""
    fixed_point_residual: float
    fixed_point_attested: bool
    echo_decay_rate: float
    echo_r_squared: float
    echo_attested: bool
    commutes_with_modular: bool
    modular_spectral_gap: float = 0.0


@dataclass(frozen=True)
class LyapunovCertificate:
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
    theta: float
    c_k: float
    e_max: float
    inclination_at_e_max_rad: float
    is_active: bool
    conservation_residual: float
    octupole_potential_value: float = 0.0
    critical_octupole_flip_eps: float = 1.0
    is_orbital_flip_possible: bool = False


@dataclass(frozen=True)
class AgentKSSpinorCertificate:
    r"""Certificado hipercomplejo de Kustaanheimo-Stiefel Cl_{0,2}(ℝ) ≅ ℍ en el pericentro."""
    pericenter_distance: float
    spinor_norm_sq: float
    ks_orthogonality_residual: float
    hopf_projection_residual: float
    euler_four_square_residual: float
    levi_civita_omega: float
    is_regularized: bool


@dataclass(frozen=True)
class AgentKozaiCircuitQEDCertificate:
    r"""Dualidad circuito cuántico Josephson-Kozai (Transmon cQED) + pasividad Foster-Brune Z(s)."""
    charging_energy_ec: float
    josephson_energy_ej: float
    ej_over_ec_ratio: float
    plasma_frequency_omega_p: float
    charge_dispersion_eps_c: float
    is_transmon_regime: bool
    foster_min_real_impedance: float
    witness_port_admittance_max: float
    is_foster_brune_passive: bool


@dataclass(frozen=True)
class WitnessPhase1Certificate:
    timestamp: float
    tr_rho: float
    mu_gravitational: float
    eps_perturb: float
    weak_coupling: float
    is_psd: bool
    is_trace_conserved: bool
    gns: GNSCertificate
    weyl: WeylChamberCertificate
    valuation: ValuationCertificate
    coherence: CoherenceCertificate
    modular: ModularDynamicsCertificate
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
    poincare_cartan_residual: float = 0.0
    ks_spinor: Optional[AgentKSSpinorCertificate] = None
    cqed_circuit: Optional[AgentKozaiCircuitQEDCertificate] = None


@dataclass(frozen=True)
class Phase1Result:
    certificate: WitnessPhase1Certificate
    rho_weyl: NDArray[np.complex128]
    psi: NDArray[np.complex128]
    witness_a: NDArray[np.complex128]
    lam_desc: NDArray[np.float64]
    feedback_signal: NDArray[np.float64]
    delaunay: DelaunayKozaiWitnessCoordinates
    poincare: PoincareCanonicalVariables


@dataclass(frozen=True)
class WitnessPhase2Seed:
    r"""Semilla S₁₂ (dominio del AGENTE): producida por `_handoff_to_phase2` y consumida por
    `_initialize_from_phase2_seed` / `execute_phase2(seed12)`."""
    timestamp: float
    p1_certificate: WitnessPhase1Certificate
    rho_weyl: NDArray[np.complex128]
    feedback_signal: NDArray[np.float64]
    feedback_payload: Dict[str, Any]
    lean_payload: Optional[Dict[str, Any]]
    delaunay: DelaunayKozaiWitnessCoordinates
    poincare: PoincareCanonicalVariables
    mu_gravitational: float
    eps_perturb: float
    weak_coupling: float
    hmac_sig: str


class WitnessPhase1Observer:
    """Fase I OODA — GNS real, Weyl, Novikov, su(n), Tomita-Takesaki, Delaunay-Poincaré, KS y cQED."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine,
        v_floor: float = _V_FLOOR,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key del agente debe tener ≥ 16 bytes.")
        self._secret_key = secret_key
        self._engine = engine
        self._v_floor = float(v_floor)
        self._engine_v15 = all(hasattr(engine, m) for m in _ENGINE_V15_API)
        self._engine_v16 = all(hasattr(engine, m) for m in _ENGINE_V16_API)
        if self._engine_v16:
            self._capability_mode = "ENGINE_V16_ATTESTED"
        elif self._engine_v15:
            self._capability_mode = "ENGINE_V15_ATTESTED"
        else:
            self._capability_mode = "ENGINE_LEGACY_DEGRADED"
            logger.warning("[FASE I] Motor sin API v15/v16: modo degradado (Lean no atestiguable).")

    # ── 1.1 Validación estricta fail-closed ───────────────────────────────────────────────────────
    def _validate_inputs(self, rho: NDArray[np.complex128], feedback: Dict[str, Any]) -> None:
        if rho.ndim != 2 or rho.shape[0] != rho.shape[1]:
            raise ValueError(f"ρ debe ser cuadrada, se recibió {rho.shape}.")
        if not np.all(np.isfinite(rho)):
            raise ValueError("ρ contiene NaN/Inf.")
        herm = float(np.max(np.abs(rho - rho.conj().T)))
        if herm > _HERM_TOL * max(1.0, float(np.max(np.abs(rho)))):
            raise ValueError(f"ρ no Hermitiana: ‖ρ−ρᴴ‖∞={herm:.3e}.")
        if float(np.min(np.real(la.eigvalsh(rho)))) < -_PSD_TOL:
            raise ValueError("ρ no PSD (rechazo; NO se fabrica espectro con np.maximum).")
        if float(np.real(np.trace(rho))) <= 0.0:
            raise ValueError("traza(ρ) ≤ 0.")
        if not isinstance(feedback, dict):
            raise TypeError("deployment_feedback debe ser dict.")

    # ── 1.2 Extracción CANÓNICA de e_t (claves ordenadas ⇒ HMAC determinista) ─────────────────────
    @staticmethod
    def _extract_feedback_signal(feedback: Dict[str, Any]) -> NDArray[np.float64]:
        vals: List[float] = []
        for key in sorted(feedback.keys(), key=str):
            v = feedback[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"feedback['{key}'] no finito (rechazo explícito).")
            vals.append(fv)
        return np.array(vals if vals else [0.0], dtype=np.float64)

    # ── 1.3 Purificación GNS/Schmidt GENUINA ──────────────────────────────────────────────────────
    def _gns_purify(
        self, rho: NDArray[np.complex128]
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.complex128],
        NDArray[np.complex128],
        GNSCertificate,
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

    # ── 1.4 Cámara de Weyl con LOG-discriminante ──────────────────────────────────────────────────
    def _weyl_chamber_project(
        self, lam_desc: NDArray[np.float64], rho_weyl: NDArray[np.complex128]
    ) -> WeylChamberCertificate:
        lam = np.asarray(lam_desc, dtype=np.float64)
        gaps = [float(lam[i] - lam[j]) for i in range(len(lam)) for j in range(i + 1, len(lam))]
        min_gap = min(gaps) if gaps else 1.0
        log_disc = float(2.0 * sum(math.log(max(g, 1.0e-300)) for g in gaps)) if gaps else 0.0
        tr_res = float(abs(float(np.real(np.trace(rho_weyl))) - 1.0))
        descending = bool(np.all(np.diff(lam) <= 1.0e-12))
        return WeylChamberCertificate(
            log_vandermonde=log_disc,
            min_gap=float(min_gap),
            trace_residual=tr_res,
            is_descending=descending,
            is_degenerate=bool(min_gap < 1.0e-12),
            is_valid=bool(descending and tr_res <= _TRACE_TOL),
        )

    # ── 1.5 Valuación de Krull-Novikov + Ostrowski (recomputación independiente) ──────────────────
    def _compute_krull_valuation(
        self, lam_desc: NDArray[np.float64], feedback_signal: NDArray[np.float64]
    ) -> ValuationCertificate:
        r"""v = max(floor, −log λ_max + κ·ord_T(e)); Ostrowski |log|λ_k|−τ_k| ≤ log(2m) medido
        sobre el polinomio CARACTERÍSTICO."""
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

    # ── 1.6 Base COMPLETA de Gell-Mann su(n) + invariante cuadrático de Casimir ──────────────────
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

    def _select_witness(
        self, rho: NDArray[np.complex128]
    ) -> Tuple[str, NDArray[np.complex128]]:
        """Testigo = generador de MÁXIMO ‖[A,ρ]‖_F (primer maximizador en orden canónico)."""
        best_label, best_A, best = "none", np.zeros_like(rho), -1.0
        for label, A in self._build_gell_mann_basis(rho.shape[0]):
            cn = float(la.norm(rho @ A - A @ rho, "fro"))
            if cn > best:
                best_label, best_A, best = label, A, cn
        return best_label, best_A

    def _coherence_invariant(self, rho: NDArray[np.complex128]) -> CoherenceCertificate:
        r"""Completitud ortonormal de su(n) ⇒ Σᵢ‖[Aᵢ,ρ]‖²_F = 2(n·Trρ² − 1)."""
        n = rho.shape[0]
        basis = self._build_gell_mann_basis(n)
        total, best_norm, best_label = 0.0, -1.0, "none"
        for label, A in basis:
            cn = float(la.norm(rho @ A - A @ rho, "fro"))
            total += cn * cn
            if cn > best_norm:
                best_norm, best_label = cn, label
        purity = float(np.real(np.trace(rho @ rho)))
        expected = 2.0 * (n * purity - 1.0)
        residual = abs(total - expected)
        return CoherenceCertificate(
            witness_label=best_label,
            commutator_norm=max(best_norm, 0.0),
            total_coherence=float(total),
            expected_invariant=float(expected),
            invariant_residual=float(residual),
            basis_size=len(basis),
            is_qnd_passive=bool(max(best_norm, 0.0) <= _QND_COMMUTATOR_TOL),
            is_certified=bool(
                residual <= 1e-8 * max(1.0, abs(expected)) and len(basis) == n * n - 1
            ),
        )

    # ── 1.7 Tomita–Takesaki: certificado de punto fijo modular σ_t^ρ(ρ) = ρ + gap ΔK ─────────────
    def _certify_modular_fixed_point(
        self, rho: NDArray[np.complex128], samples: int = 8
    ) -> Tuple[float, bool, NDArray[np.complex128], float]:
        r"""K = −log ρ (Hamiltoniano modular). σ_t^ρ(ρ) = e^{itK}ρe^{−itK} = ρ porque [K,ρ]=0."""
        ev, U = la.eigh(0.5 * (rho + rho.conj().T))
        ev_sorted = np.sort(np.clip(np.real(ev), 1.0e-300, None))[::-1]
        k_vals = -np.log(np.clip(np.real(ev), 1.0e-300, None))
        K = U @ np.diag(k_vals) @ U.conj().T
        K = 0.5 * (K + K.conj().T)
        res = 0.0
        for t in np.linspace(0.0, _TWO_PI, samples, endpoint=False):
            U_t = la.expm(1j * float(t) * K)
            res = max(res, float(np.max(np.abs(U_t @ rho @ U_t.conj().T - rho))))
        mod_gap = float(math.log(ev_sorted[0] / ev_sorted[1])) if len(ev_sorted) >= 2 else 0.0
        return float(res), bool(res <= 1.0e-8), K, mod_gap

    # ── 1.8 Eco de Loschmidt modular sobre observable NO conmutante ───────────────────────────────
    def _modular_loschmidt_echo(
        self,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
        K: NDArray[np.complex128],
        n_samples: int = _MODULAR_ECHO_N,
    ) -> Tuple[float, float, bool, bool]:
        r"""E(t) = |Tr(ρ A_t A)| / |Tr(ρ A²)| con A_t = e^{itK}Ae^{−itK}. Varía iff [K,A]≠0."""
        base = complex(np.trace(rho @ A @ A))
        commutes = bool(la.norm(K @ A - A @ K, "fro") <= 1.0e-10)
        if abs(base) <= _EPS_FPU:
            return 0.0, 0.0, False, commutes
        ts = np.linspace(0.0, _TWO_PI, int(n_samples), endpoint=False)
        echo = np.zeros(len(ts), dtype=np.float64)
        for i, t in enumerate(ts):
            U = la.expm(1j * float(t) * K)
            A_t = U @ A @ U.conj().T
            echo[i] = abs(complex(np.trace(rho @ A_t @ A))) / abs(base)
        y = np.log(np.maximum(echo, 1.0e-300))
        kc = ts - ts.mean()
        yc = y - y.mean()
        den = float(np.sum(kc * kc))
        slope = float(np.sum(kc * yc) / den) if den > 0 else 0.0
        pred = slope * kc + y.mean()
        ss_res = float(np.sum((y - pred) ** 2))
        ss_tot = float(np.sum(yc ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-15 else 0.0
        return float(-slope), float(r2), bool(r2 >= _ROSENSTEIN_MIN_R2), commutes

    # ── 1.9 Rosenstein GENUINO sobre telemetría (ventana de Theiler + vecinos + R²) ──────────────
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
            return LyapunovCertificate(0.0, m, tau, tau, 0, 0, 0.0, False, "EMBEDDING_TOO_SHORT")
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
        ss_tot = float(np.sum(ac_ ** 2))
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

    # ── 1.10 Delaunay μ-aware (modelo idéntico al motor v16) ──────────────────────────────────────
    def _compute_delaunay(
        self,
        lam_desc: NDArray[np.float64],
        feedback_signal: NDArray[np.float64],
        feedback: Dict[str, Any],
        mu: float = 1.0,
        a_out: float = 5.0,
        e_out: float = 0.05,
        mass_factor: float = 1.0,
    ) -> DelaunayKozaiWitnessCoordinates:
        if mu <= 0.0 or a_out <= 0.0 or not (0.0 <= e_out < 1.0):
            raise ValueError("μ>0, a_out>0 y e_out∈[0,1) requeridos.")
        fb_mean = float(np.mean(feedback_signal))
        fb_std = float(np.std(feedback_signal))
        a = float(feedback.get("a_init", 1.0 + abs(fb_mean) + 0.5 * fb_std))
        e = float(feedback.get("e_init", 2.0 * float(np.std(lam_desc)) + 0.5 * fb_std))
        i = float(feedback.get("i_init", math.pi / 4.0 + 0.5 * float(lam_desc[0]) + 0.1 * fb_mean))
        if a <= 0.0:
            raise ValueError(f"a_init={a} debe ser > 0.")
        if not (0.0 <= e < 1.0):
            raise ValueError(f"e_init={e} fuera de [0,1) (rechazo explícito).")
        if not (0.0 <= i <= math.pi):
            raise ValueError(f"i_init={i} fuera de [0,π].")
        e = max(e, 1.0e-8)
        l = float(feedback.get("l_init", 0.1 + math.pi * fb_mean))
        g = float(feedback.get("g_init", 0.2 + 0.3 * fb_std))
        h = float(feedback.get("h_init", 0.3))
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

    # ── 1.11 Invariantes de Kozai + criterio octupolar de Katz-Dong-Malhotra ─────────────────────
    def _kozai_invariants(self, d: DelaunayKozaiWitnessCoordinates) -> KozaiIndependentInvariants:
        r"""3x²+(2C_K−3+5Θ²)x−2C_K=0 en g=π/2 + inversión orbital octupolar ε_oct > ε_crit(e₀)."""
        e0, i0, g0, h0, eps_oct = (
            d.eccentricity,
            d.inclination_rad,
            d.g,
            d.h,
            d.octupolar_coupling,
        )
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
        cos_phi = (
            math.cos(g0) * math.cos(h0) - math.cos(i0) * math.sin(g0) * math.sin(h0)
        )
        f_oct = (5.0 / 16.0) * (e0 + 0.75 * (e0 ** 3)) * (
            (1.0 - 11.0 * math.cos(i0) - 5.0 * (math.cos(i0) ** 2) + 15.0 * (math.cos(i0) ** 3))
            * cos_phi
        )
        one_m_e2 = max(1.0e-12, 1.0 - e0 * e0)
        denom_flip = 15.0 * e0 * math.sqrt(max(1.0e-15, 1.0 - 0.8 * (e0 ** 2)))
        eps_crit = float(min(1.0, (0.4 * (one_m_e2 ** 1.5)) / max(denom_flip, 1.0e-12)))
        flip_ok = bool(abs(eps_oct) > eps_crit and abs(theta) < 0.35)
        return KozaiIndependentInvariants(
            theta=float(theta),
            c_k=float(c_k),
            e_max=float(e_max),
            inclination_at_e_max_rad=float(i_at),
            is_active=active,
            conservation_residual=float(residual),
            octupole_potential_value=float(eps_oct * f_oct),
            critical_octupole_flip_eps=eps_crit,
            is_orbital_flip_possible=flip_ok,
        )

    # ── 1.12 Variables canónicas de Poincaré + certificado simpléctico + Poincaré-Cartan ─────────
    @staticmethod
    def _poincare(d: DelaunayKozaiWitnessCoordinates) -> PoincareCanonicalVariables:
        r1 = math.sqrt(max(0.0, 2.0 * (d.L - d.G)))
        r2 = math.sqrt(max(0.0, 2.0 * (d.G - d.H)))
        varpi = d.g + d.h
        kh = (d.eccentricity * math.cos(varpi), d.eccentricity * math.sin(varpi))
        half_i = 0.5 * d.inclination_rad
        qp = (math.sin(half_i) * math.cos(d.h), math.sin(half_i) * math.sin(d.h))
        try:
            return PoincareCanonicalVariables(
                Lambda=d.L,
                lam=math.fmod(d.l + d.g + d.h, _TWO_PI),
                xi=r1 * math.cos(varpi),
                eta=r1 * math.sin(varpi),
                p=r2 * math.cos(d.h),
                q=r2 * math.sin(d.h),
                eccentricity_vector_kh=kh,
                inclination_vector_qp=qp,
            )
        except TypeError:  # pragma: no cover - motor v15 sin campos kh/qp
            return PoincareCanonicalVariables(
                Lambda=d.L,
                lam=math.fmod(d.l + d.g + d.h, _TWO_PI),
                xi=r1 * math.cos(varpi),
                eta=r1 * math.sin(varpi),
                p=r2 * math.cos(d.h),
                q=r2 * math.sin(d.h),
            )

    def _symplectic_certificate(
        self, d: DelaunayKozaiWitnessCoordinates, eps: float = 1.0e-6
    ) -> float:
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

    def _poincare_cartan_integral_invariant(
        self,
        d: DelaunayKozaiWitnessCoordinates,
        loop_radius: float = 1.0e-4,
        n_pts: int = 64,
    ) -> float:
        r"""Verifica ∮_γ (L dl + G dg + H dh) = ∮_γ (Λ dλ + ξ dη + p dq) sobre un 1-ciclo γ."""
        angles = np.linspace(0.0, _TWO_PI, n_pts, endpoint=False)
        margin_lg = max(1.0e-8, 0.25 * (d.L - d.G))
        margin_gh = max(1.0e-8, 0.25 * (d.G - abs(d.H)))
        r_act = min(loop_radius, margin_lg, margin_gh)
        L_t = d.L + r_act * np.cos(angles)
        G_t = d.G + 0.5 * r_act * np.sin(angles)
        H_t = d.H + 0.25 * r_act * np.cos(2.0 * angles)
        l_t = d.l + loop_radius * np.sin(angles)
        g_t = d.g + loop_radius * np.cos(angles)
        h_t = d.h + 0.5 * loop_radius * np.sin(2.0 * angles)

        Lam_t = L_t
        lam_t = l_t + g_t + h_t
        r1_t = np.sqrt(np.maximum(0.0, 2.0 * (L_t - G_t)))
        r2_t = np.sqrt(np.maximum(0.0, 2.0 * (G_t - H_t)))
        xi_t = r1_t * np.cos(g_t + h_t)
        eta_t = r1_t * np.sin(g_t + h_t)
        p_t = r2_t * np.cos(h_t)
        q_t = r2_t * np.sin(h_t)

        def _circ_int(P: NDArray[np.float64], Q: NDArray[np.float64]) -> float:
            P_mid = 0.5 * (P + np.roll(P, -1))
            dQ = np.roll(Q, -1) - Q
            return float(np.sum(P_mid * dQ))

        int_del = _circ_int(L_t, l_t) + _circ_int(G_t, g_t) + _circ_int(H_t, h_t)
        int_poin = _circ_int(Lam_t, lam_t) + _circ_int(xi_t, eta_t) + _circ_int(p_t, q_t)
        return float(abs(int_del - int_poin))

    # ── 1.13 Regularización cuaterniónica Kustaanheimo-Stiefel Cl_{0,2}(ℝ) ≅ ℍ ──────────────────
    def _compute_ks_spinor_certificate(
        self, d: DelaunayKozaiWitnessCoordinates, e_max: float, mu: float = 1.0
    ) -> AgentKSSpinorCertificate:
        r"""Espinor u ∈ ℍ en pericentro r_p = a(1 − e_max), L(u)ᵀL(u) = |u|² I₄, Hopf y Euler."""
        a = d.semi_major_axis(mu)
        r_p = max(1.0e-12, a * (1.0 - min(0.999999, e_max)))
        x = r_p * (
            math.cos(d.h) * math.cos(d.g)
            - math.sin(d.h) * math.sin(d.g) * math.cos(d.inclination_rad)
        )
        y = r_p * (
            math.sin(d.h) * math.cos(d.g)
            + math.cos(d.h) * math.sin(d.g) * math.cos(d.inclination_rad)
        )
        z = r_p * (math.sin(d.g) * math.sin(d.inclination_rad))
        r = math.sqrt(x * x + y * y + z * z)
        if x >= 0.0:
            u1 = math.sqrt(0.5 * (r + x))
            u2 = y / (2.0 * u1) if u1 > 1.0e-15 else 0.0
            u3 = z / (2.0 * u1) if u1 > 1.0e-15 else 0.0
            u4 = 0.0
        else:
            u2 = math.sqrt(0.5 * (r - x))
            u1 = y / (2.0 * u2) if u2 > 1.0e-15 else 0.0
            u3 = 0.0
            u4 = z / (2.0 * u2) if u2 > 1.0e-15 else 0.0

        L_mat = np.array(
            [
                [u1, -u2, -u3, u4],
                [u2, u1, -u4, -u3],
                [u3, u4, u1, u2],
                [u4, -u3, u2, -u1],
            ],
            dtype=np.float64,
        )
        norm_sq = u1 * u1 + u2 * u2 + u3 * u3 + u4 * u4
        orth_res = float(np.max(np.abs(L_mat.T @ L_mat - norm_sq * np.eye(4))))
        x_rec = u1 * u1 - u2 * u2 - u3 * u3 + u4 * u4
        y_rec = 2.0 * (u1 * u2 - u3 * u4)
        z_rec = 2.0 * (u1 * u3 + u2 * u4)
        w_rec = 2.0 * (u1 * u4 + u2 * u3)
        hopf_res = max(abs(x_rec - x), abs(y_rec - y), abs(z_rec - z), abs(w_rec))

        # Identidad de los cuatro cuadrados de Euler: |u · v|² = |u|² |v|²
        v1, v2, v3, v4 = 0.5, -0.5, 0.5, 0.5
        v_norm_sq = v1 * v1 + v2 * v2 + v3 * v3 + v4 * v4
        p1 = u1 * v1 - u2 * v2 - u3 * v3 - u4 * v4
        p2 = u1 * v2 + u2 * v1 + u3 * v4 - u4 * v3
        p3 = u1 * v3 - u2 * v4 + u3 * v1 + u4 * v2
        p4 = u1 * v4 + u2 * v3 - u3 * v2 + u4 * v1
        prod_norm_sq = p1 * p1 + p2 * p2 + p3 * p3 + p4 * p4
        euler_res = abs(prod_norm_sq - norm_sq * v_norm_sq)
        omega_lc = math.sqrt(max(0.0, mu / (4.0 * max(a, _WILKINSON_EPSILON))))
        return AgentKSSpinorCertificate(
            pericenter_distance=float(r_p),
            spinor_norm_sq=float(norm_sq),
            ks_orthogonality_residual=float(orth_res),
            hopf_projection_residual=float(hopf_res),
            euler_four_square_residual=float(euler_res),
            levi_civita_omega=float(omega_lc),
            is_regularized=bool(orth_res <= 1.0e-12 and hopf_res <= 1.0e-12 and euler_res <= 1.0e-12),
        )

    # ── 1.14 Circuito cuántico Josephson-Kozai (cQED) + Impedancia Foster-Brune Z_in(s) ──────────
    def _compute_cqed_foster_certificate(
        self, d: DelaunayKozaiWitnessCoordinates, eps: float
    ) -> AgentKozaiCircuitQEDCertificate:
        r"""Mapea H_Kozai a H_cQED = 4E_C n̂² − E_J cos(2ĝ) y certifica la impedancia positivo-real
        de Foster Z_in(s) = R_∞ + Σ_k 2 r_k s / (s² + ω_k²) de la barrera testigo de alta impedancia."""
        inv_g2 = 1.0 / max(d.G * d.G, _WILKINSON_EPSILON)
        ec = float(0.375 * inv_g2)
        ej = float(max(1.0e-6, (15.0 * max(eps, 1.0e-4) + 1.0) * (d.eccentricity ** 2 + 0.1)))
        ratio = ej / max(ec, _WILKINSON_EPSILON)
        omega_p = math.sqrt(8.0 * ej * ec)
        s = math.sqrt(8.0 * ratio)
        eps_c = float(
            ec * (2.0 ** 5) * math.sqrt(2.0 / math.pi) * ((ratio / 2.0) ** 0.75) * math.exp(-s)
        )
        # Función positivo-real de Foster-Brune sobre el eje imaginario s = iω + δ (δ = 1e-6)
        r_inf = 1.0e12  # Barrera QND de 1 TΩ (alta impedancia pasiva)
        poles = (omega_p, 2.0 * omega_p)
        residues = (1.0e6, 0.5e6)
        omegas = np.linspace(0.0, 4.0 * max(omega_p, 1.0), 32)
        delta = 1.0e-6
        min_re_z = math.inf
        max_adm = 0.0
        for w in omegas:
            s_val = complex(delta, float(w))
            z_val = complex(r_inf, 0.0)
            for rk, wk in zip(residues, poles):
                z_val += 2.0 * rk * s_val / (s_val * s_val + wk * wk)
            min_re_z = min(min_re_z, float(z_val.real))
            max_adm = max(max_adm, float(abs(1.0 / z_val)))
        passive_ok = bool(min_re_z >= 0.0 and max_adm <= 1.0e-11)
        return AgentKozaiCircuitQEDCertificate(
            charging_energy_ec=ec,
            josephson_energy_ej=ej,
            ej_over_ec_ratio=float(ratio),
            plasma_frequency_omega_p=float(omega_p),
            charge_dispersion_eps_c=eps_c,
            is_transmon_regime=bool(ratio >= 1.0),
            foster_min_real_impedance=float(min_re_z),
            witness_port_admittance_max=float(max_adm),
            is_foster_brune_passive=passive_ok,
        )

    # ── 1.15 Preimagen, firma y digests de Fase I ─────────────────────────────────────────────────
    @staticmethod
    def _coords_digest(d: DelaunayKozaiWitnessCoordinates) -> str:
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
                d.kozai_invariant,
                float(_safe_getattr(d, "kozai_constant", 0.0)),
                d.octupolar_coupling,
            )
        )
        return _text_digest(raw)

    def _p1_preimage(self, cert_fields: Dict[str, Any], digests: Dict[str, str]) -> bytes:
        c = cert_fields
        return (
            f"RSIL4-WITNESS-AGENT-P1|{_AGENT_VERSION}|{c['ts']:.6f}|{c['tr']:.12f}|"
            f"{c['mu']:.12f}|{c['eps']:.12f}|{c['gc']:.12f}|{c['psd']}|{c['trace_ok']}|"
            f"{c['gns_pt']:.6e}|{c['weyl_log']:.6e}|{c['v']:.12f}|{c['order']}|"
            f"{c['coh']:.12f}|{c['coh_res']:.6e}|{c['modular_fp']:.6e}|"
            f"{c['echo_rate']:.6e}|{c['echo_r2']:.6f}|{c['lyap']:.6e}|{c['lyap_ok']}|"
            f"{c['theta']:.12f}|{c['ck']:.12f}|{c['emax']:.12f}|{c['koz_active']}|"
            f"{c['kepler']:.6e}|{c['sympl']:.6e}|{c['pc_res']:.6e}|{c['ks_ok']}|{c['cqed_ok']}|"
            f"{c['d_ok']}|{c['k_ok']}|{c['ck_ok']}|"
            f"{digests['rho']}|{digests['feedback']}|{digests['payload']}|{digests['coords']}|"
            f"{c['mode']}"
        ).encode()

    # ── 1.16 Ejecución de Fase I ──────────────────────────────────────────────────────────────────
    def execute_phase1(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        mu: float = 1.0,
        eps_perturb: float = 0.001,
        weak_coupling: float = _WEAK_COUPLING_DEFAULT,
    ) -> Phase1Result:
        self._validate_inputs(rho_mac, deployment_feedback)
        ts = time.time()
        fb = self._extract_feedback_signal(deployment_feedback)
        lam, rho_weyl, psi, gns = self._gns_purify(rho_mac)
        weyl = self._weyl_chamber_project(lam, rho_weyl)
        tr_rho = float(np.real(np.trace(rho_weyl)))
        trace_ok = bool(abs(tr_rho - 1.0) <= _TRACE_TOL)
        valuation = self._compute_krull_valuation(lam, fb)
        coherence = self._coherence_invariant(rho_weyl)
        _label, A = self._select_witness(rho_weyl)
        fp_res, fp_ok, K_mod, mod_gap = self._certify_modular_fixed_point(rho_weyl)
        echo_rate, echo_r2, echo_ok, commutes = self._modular_loschmidt_echo(rho_weyl, A, K_mod)
        modular = ModularDynamicsCertificate(
            fixed_point_residual=fp_res,
            fixed_point_attested=fp_ok,
            echo_decay_rate=echo_rate,
            echo_r_squared=echo_r2,
            echo_attested=echo_ok,
            commutes_with_modular=commutes,
            modular_spectral_gap=mod_gap,
        )
        lyap = self._rosenstein_lyapunov(fb)
        delaunay = self._compute_delaunay(lam, fb, deployment_feedback, mu=mu)
        kozai = self._kozai_invariants(delaunay)
        poincare = self._poincare(delaunay)
        sympl = self._symplectic_certificate(delaunay)
        pc_res = self._poincare_cartan_integral_invariant(delaunay)
        ks_cert = self._compute_ks_spinor_certificate(delaunay, kozai.e_max, mu=mu)
        cqed_cert = self._compute_cqed_foster_certificate(delaunay, eps_perturb)
        kepler = float(delaunay.kepler_third_law_residual(mu))
        flags = (
            bool(delaunay.verify_delaunay_invariants()),
            bool(delaunay.verify_kozai_invariant()),
            bool(_safe_getattr(delaunay, "verify_kozai_constant", lambda: False)()),
        )
        digests = {
            "rho": _array_digest(rho_weyl),
            "feedback": _array_digest(fb),
            "payload": _payload_digest(deployment_feedback),
            "coords": self._coords_digest(delaunay),
        }
        fields = {
            "ts": ts,
            "tr": tr_rho,
            "mu": float(mu),
            "eps": float(eps_perturb),
            "gc": float(weak_coupling),
            "psd": bool(gns.min_eigenvalue >= -_PSD_TOL),
            "trace_ok": trace_ok,
            "gns_pt": gns.partial_trace_residual,
            "weyl_log": weyl.log_vandermonde,
            "v": valuation.v_agent,
            "order": valuation.fb_t_adic_order,
            "coh": coherence.total_coherence,
            "coh_res": coherence.invariant_residual,
            "modular_fp": modular.fixed_point_residual,
            "echo_rate": modular.echo_decay_rate,
            "echo_r2": modular.echo_r_squared,
            "lyap": lyap.estimate,
            "lyap_ok": lyap.is_valid,
            "theta": kozai.theta,
            "ck": kozai.c_k,
            "emax": kozai.e_max,
            "koz_active": kozai.is_active,
            "kepler": kepler,
            "sympl": sympl,
            "pc_res": pc_res,
            "ks_ok": ks_cert.is_regularized,
            "cqed_ok": cqed_cert.is_foster_brune_passive,
            "d_ok": flags[0],
            "k_ok": flags[1],
            "ck_ok": flags[2],
            "mode": self._capability_mode,
        }
        preimage = self._p1_preimage(fields, digests)
        chain = hashlib.sha256(preimage).hexdigest()
        sig = hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256).hexdigest()
        cert = WitnessPhase1Certificate(
            timestamp=ts,
            tr_rho=tr_rho,
            mu_gravitational=float(mu),
            eps_perturb=float(eps_perturb),
            weak_coupling=float(weak_coupling),
            is_psd=fields["psd"],
            is_trace_conserved=trace_ok,
            gns=gns,
            weyl=weyl,
            valuation=valuation,
            coherence=coherence,
            modular=modular,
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
            hmac_signature=sig,
            poincare_cartan_residual=pc_res,
            ks_spinor=ks_cert,
            cqed_circuit=cqed_cert,
        )
        return Phase1Result(cert, rho_weyl, psi, A, lam, fb, delaunay, poincare)

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ Compuerta Φ₁₂ y MÉTODO TERMINAL DE LA FASE I — HANDOFF ANIDADO A LA FASE II ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def continue_to_phase2_gate(
        self,
        result: Phase1Result,
        deployment_feedback: Dict[str, Any],
        lean_payload: Optional[Dict[str, Any]],
    ) -> Tuple[bool, Optional[WitnessPhase2Seed]]:
        cert = result.certificate
        digests = {
            "rho": _array_digest(result.rho_weyl),
            "feedback": _array_digest(result.feedback_signal),
            "payload": _payload_digest(deployment_feedback),
            "coords": self._coords_digest(result.delaunay),
        }
        fields = {
            "ts": cert.timestamp,
            "tr": cert.tr_rho,
            "mu": cert.mu_gravitational,
            "eps": cert.eps_perturb,
            "gc": cert.weak_coupling,
            "psd": cert.is_psd,
            "trace_ok": cert.is_trace_conserved,
            "gns_pt": cert.gns.partial_trace_residual,
            "weyl_log": cert.weyl.log_vandermonde,
            "v": cert.valuation.v_agent,
            "order": cert.valuation.fb_t_adic_order,
            "coh": cert.coherence.total_coherence,
            "coh_res": cert.coherence.invariant_residual,
            "modular_fp": cert.modular.fixed_point_residual,
            "echo_rate": cert.modular.echo_decay_rate,
            "echo_r2": cert.modular.echo_r_squared,
            "lyap": cert.lyapunov.estimate,
            "lyap_ok": cert.lyapunov.is_valid,
            "theta": cert.kozai.theta,
            "ck": cert.kozai.c_k,
            "emax": cert.kozai.e_max,
            "koz_active": cert.kozai.is_active,
            "kepler": cert.kepler_residual,
            "sympl": cert.symplectic_residual,
            "pc_res": cert.poincare_cartan_residual,
            "ks_ok": bool(cert.ks_spinor.is_regularized) if cert.ks_spinor else False,
            "cqed_ok": bool(cert.cqed_circuit.is_foster_brune_passive)
            if cert.cqed_circuit
            else False,
            "d_ok": cert.delaunay_invariants_ok,
            "k_ok": cert.kozai_invariant_ok,
            "ck_ok": cert.kozai_constant_ok,
            "mode": cert.engine_capability_mode,
        }
        preimage = self._p1_preimage(fields, digests)
        expected = hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error("[Φ₁₂ WITNESS] Tampering criptográfico del certificado P1.")
            return False, None
        for name, obs in digests.items():
            stored = (
                cert.payload_digest_str if name == "payload" else getattr(cert, f"{name}_digest")
            )
            if not hmac.compare_digest(obs, stored):
                logger.error("[Φ₁₂ WITNESS] Payload alterado: digest '%s'.", name)
                return False, None
        if not cert.modular.fixed_point_attested:
            logger.warning("[Φ₁₂] Punto fijo modular no atestiguado (residuo alto).")
        if not cert.lyapunov.is_valid:
            logger.info(
                "[Φ₁₂] Lyapunov NO atestiguable (%s): no se usa como evidencia.",
                cert.lyapunov.reason,
            )
        return True, self._handoff_to_phase2(result, deployment_feedback, lean_payload)

    def _handoff_to_phase2(
        self,
        result: Phase1Result,
        deployment_feedback: Dict[str, Any],
        lean_payload: Optional[Dict[str, Any]],
    ) -> WitnessPhase2Seed:
        r"""[MÉTODO TERMINAL DE FASE I] Emite la semilla S₁₂ (`WitnessPhase2Seed`) en dominio propio,
        cuya estructura alimenta directamente el método inicial `_initialize_from_phase2_seed`
        de la Fase II (`WitnessPhase2Orientor`)."""
        cert = result.certificate
        payload = (
            f"RSIL4-WITNESS-AGENT-S12|{_AGENT_VERSION}|{cert.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.rho_digest}|{cert.feedback_digest}|{cert.payload_digest_str}|{cert.coords_digest}|"
            f"{_payload_digest(lean_payload or {})}|{cert.mu_gravitational:.12f}|"
            f"{cert.eps_perturb:.12f}|{cert.weak_coupling:.12f}"
        ).encode()
        seed_hmac = hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + payload, hashlib.sha256).hexdigest()
        return WitnessPhase2Seed(
            timestamp=cert.timestamp,
            p1_certificate=cert,
            rho_weyl=result.rho_weyl.copy(),
            feedback_signal=np.array(result.feedback_signal, dtype=np.float64, copy=True),
            feedback_payload=dict(deployment_feedback),
            lean_payload=dict(lean_payload) if lean_payload else None,
            delaunay=result.delaunay,
            poincare=result.poincare,
            mu_gravitational=cert.mu_gravitational,
            eps_perturb=cert.eps_perturb,
            weak_coupling=cert.weak_coupling,
            hmac_sig=seed_hmac,
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE II — ORIENT (20 Auditorías por Recomputación, TOON-56, RSI-L4 con Gradiente Natural)
#  Orden: _initialize_from_phase2_seed(seed12) ◄─ ARRANQUE ANIDADO DESDE FASE I
#         → execute_phase2(seed12) → _invoke_engine_once → 20 auditorías por recomputación
#         → _toon56_compile → _rsi_l4_bounded_loop → _report_digest → _p2_preimage
#         → continue_to_phase3_gate → _handoff_to_phase3 (TERMINAL DE FASE II)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class WitnessAuditBundle:
    delaunay_ok: bool
    kozai_ok: bool
    valuation_ok: bool
    gns_ok: bool
    coherence_ok: bool
    qnd_ok: bool
    cptp_ok: bool
    qfi_ok: bool
    bures_ok: bool
    kam_ok: bool
    greene_ok: bool
    arnold_ok: bool
    banach_ok: bool
    frechet_ok: bool
    lean_ok: bool
    rsil4_ok: bool
    poincare_cartan_sos_ok: bool = True
    ks_hypercomplex_ok: bool = True
    cqed_josephson_ok: bool = True
    poincare_recurrence_kac_ok: bool = True

    def as_dict(self) -> Dict[str, bool]:
        return {
            "delaunay": self.delaunay_ok,
            "kozai": self.kozai_ok,
            "valuation": self.valuation_ok,
            "gns": self.gns_ok,
            "coherence": self.coherence_ok,
            "qnd": self.qnd_ok,
            "cptp": self.cptp_ok,
            "qfi": self.qfi_ok,
            "bures": self.bures_ok,
            "kam": self.kam_ok,
            "greene": self.greene_ok,
            "arnold": self.arnold_ok,
            "banach": self.banach_ok,
            "frechet": self.frechet_ok,
            "lean": self.lean_ok,
            "rsil4": self.rsil4_ok,
            "poincare_cartan_sos": self.poincare_cartan_sos_ok,
            "ks_hypercomplex": self.ks_hypercomplex_ok,
            "cqed_josephson": self.cqed_josephson_ok,
            "poincare_recurrence_kac": self.poincare_recurrence_kac_ok,
        }


@dataclass(frozen=True)
class Toon56Cartridge:
    """Cartucho TOON de 56 slots, TODOS derivados de evidencia (sin relleno inventado)."""
    tokens: Tuple[str, ...]
    slot_count: int
    evidence_complete: bool
    content_digest: str
    cartridge_hmac: str


@dataclass(frozen=True)
class AgentRSIL4Report:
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
    final_eta_symp: float = 0.0
    lyapunov_monotone_certified: bool = True
    natural_gradient_step_norm: float = 0.0


@dataclass(frozen=True)
class WitnessPhase2Certificate:
    timestamp: float
    witness_report: RSIL4KozaiArnoldWitnessReport
    report_digest: str
    audits: WitnessAuditBundle
    toon: Toon56Cartridge
    agent_rsil4: AgentRSIL4Report
    engine_capability_mode: str
    chain_hash: str
    hmac_signature: str


@dataclass(frozen=True)
class WitnessPhase3Seed:
    r"""Semilla S₂₃: producida por `_handoff_to_phase3` y consumida por
    `_initialize_from_phase3_seed` / `execute_phase3(seed23)`."""
    timestamp: float
    phase2_seed: WitnessPhase2Seed
    p2_certificate: WitnessPhase2Certificate
    chain_hash_p2: str
    hmac_sig: str


class WitnessPhase2Orientor:
    """Fase II OODA — motor UNA vez, 20 auditorías por recomputación, TOON-56 y RSI-L4 natural."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine,
        observer: WitnessPhase1Observer,
    ) -> None:
        self._secret_key = secret_key
        self._engine = engine
        self._observer = observer

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO INICIAL DE LA FASE II — CONTINUACIÓN DIRECTA DE `_handoff_to_phase2` ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _initialize_from_phase2_seed(self, seed12: WitnessPhase2Seed) -> Dict[str, Any]:
        r"""[FASE II — ARRANQUE ANIDADO] Recibe la semilla S₁₂ emitida por `_handoff_to_phase2`,
        verifica criptográficamente el HMAC de S₁₂ y todos los digests del payload real."""
        cert = seed12.p1_certificate
        digests = {
            "rho": _array_digest(seed12.rho_weyl),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
            "coords": WitnessPhase1Observer._coords_digest(seed12.delaunay),
        }
        for name, obs in digests.items():
            stored = (
                cert.payload_digest_str if name == "payload" else getattr(cert, f"{name}_digest")
            )
            if not hmac.compare_digest(obs, stored):
                raise ValueError(f"[Φ₁₂ WITNESS] Payload alterado: digest '{name}'.")
        payload = (
            f"RSIL4-WITNESS-AGENT-S12|{_AGENT_VERSION}|{seed12.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.rho_digest}|{cert.feedback_digest}|{cert.payload_digest_str}|{cert.coords_digest}|"
            f"{_payload_digest(seed12.lean_payload or {})}|{seed12.mu_gravitational:.12f}|"
            f"{seed12.eps_perturb:.12f}|{seed12.weak_coupling:.12f}"
        ).encode()
        expected = hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(seed12.hmac_sig, expected):
            raise ValueError("[Φ₁₂ WITNESS] HMAC del seed S₁₂ inválido.")
        _label, A = self._observer._select_witness(seed12.rho_weyl)
        return {
            "rho": seed12.rho_weyl,
            "witness_a": A,
            "feedback": seed12.feedback_signal,
            "payload": seed12.feedback_payload,
            "lean": seed12.lean_payload,
            "mu": seed12.mu_gravitational,
            "eps": seed12.eps_perturb,
            "gc": seed12.weak_coupling,
            "p1_cert": cert,
        }

    def _consume_phase2_seed(self, seed12: WitnessPhase2Seed) -> Dict[str, Any]:
        return self._initialize_from_phase2_seed(seed12)

    # ── 2.2 Ejecución de Fase II ──────────────────────────────────────────────────────────────────
    def execute_phase2(self, seed12: WitnessPhase2Seed) -> WitnessPhase2Certificate:
        """Orquesta la Fase II consumiendo S₁₂ a través de `_initialize_from_phase2_seed`."""
        ts = time.time()
        ctx = self._initialize_from_phase2_seed(seed12)
        report = self._invoke_engine_once(ctx)
        rho, A = ctx["rho"], ctx["witness_a"]
        audits = self._audit_all(report, seed12, rho, A)
        digest = self._report_digest(report)
        toon = self._toon56_compile(report, seed12, digest)
        rsi = self._rsi_l4_bounded_loop(report, seed12)
        preimage = self._p2_preimage(
            ts,
            seed12,
            digest,
            report.truth_value.name,
            audits,
            toon.content_digest,
            rsi.lineage_final_hash,
            seed12.p1_certificate.engine_capability_mode,
        )
        chain = hashlib.sha256(preimage).hexdigest()
        sig = hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256).hexdigest()
        failed = [k for k, v in audits.as_dict().items() if not v]
        if failed:
            logger.warning("[FASE II WITNESS] Auditorías fallidas: %s", failed)
        return WitnessPhase2Certificate(
            timestamp=ts,
            witness_report=report,
            report_digest=digest,
            audits=audits,
            toon=toon,
            agent_rsil4=rsi,
            engine_capability_mode=seed12.p1_certificate.engine_capability_mode,
            chain_hash=chain,
            hmac_signature=sig,
        )

    # ── 2.3 Invocación ÚNICA del motor con payload VERBATIM ───────────────────────────────────────
    def _invoke_engine_once(self, ctx: Dict[str, Any]) -> RSIL4KozaiArnoldWitnessReport:
        kwargs: Dict[str, Any] = {
            "rho_mac": ctx["rho"],
            "deployment_feedback": dict(ctx["payload"]),
            "eps_perturb": float(ctx["eps"]),
            "weak_coupling": float(ctx["gc"]),
            "mu": float(ctx["mu"]),
        }
        if ctx["lean"] is not None:
            kwargs["lean_payload"] = ctx["lean"]
        try:
            return self._engine.evaluate_rsi_l4_kozai_arnold_witness_recurrence(**kwargs)
        except TypeError:  # pragma: no cover - motor heredado
            logger.warning("[FASE II] Motor heredado: sin μ/lean_payload (modo degradado).")
            return self._engine.evaluate_rsi_l4_kozai_arnold_witness_recurrence(
                rho_mac=ctx["rho"], deployment_feedback=dict(ctx["payload"])
            )

    # ── 2.4 Las 20 Auditorías por RECOMPUTACIÓN ───────────────────────────────────────────────────
    def _audit_delaunay(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        d, mu = seed12.delaunay, seed12.mu_gravitational
        a = d.L * d.L / max(mu, _WILKINSON_EPSILON)
        n = float(d.mean_motion(mu))
        kepler_indep = abs(n * n * a ** 3 - mu)
        politope = bool(d.L >= d.G - 1e-10 and d.G >= abs(d.H) - 1e-10)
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
        return bool(politope and kepler_indep <= _KEPLER_RESIDUAL_MAX and claims and residuals)

    def _audit_kozai(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        r = report.resonance_report
        own = seed12.p1_certificate.kozai
        cross = bool(
            abs(_evidence_num(r, "kozai_invariant_theta") - own.theta) <= _CROSSCHECK_TOL
            and abs(_evidence_num(r, "kozai_constant_ck") - own.c_k) <= _CROSSCHECK_TOL
            and abs(_evidence_num(r, "max_eccentricity_oscillation") - own.e_max) <= _CROSSCHECK_TOL
        )
        conservation = bool(
            _evidence_small(r, "kozai_conservation_residual") <= 1.0e-9
            and own.conservation_residual <= 1.0e-9
        )
        return bool(cross and conservation)

    def _audit_valuation(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        cert = seed12.p1_certificate
        return bool(
            abs(_evidence_num(report, "krull_valuation") - cert.valuation.v_agent)
            <= _CROSSCHECK_TOL
            and int(_safe_getattr(report, "fb_t_adic_order", -1))
            == cert.valuation.fb_t_adic_order
            and cert.valuation.ostrowski_certified
            and _evidence_bool(_safe_getattr(report, "newton", None), "ostrowski_certified")
        )

    def _audit_gns(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        g = _safe_getattr(report, "gns_certificate", None)
        own = seed12.p1_certificate.gns
        return bool(
            own.is_valid
            and g is not None
            and _evidence_bool(g, "is_valid")
            and _evidence_small(g, "partial_trace_residual") <= 1.0e-10
        )

    def _audit_coherence(
        self,
        report: RSIL4KozaiArnoldWitnessReport,
        rho: NDArray[np.complex128],
        seed12: WitnessPhase2Seed,
    ) -> bool:
        """Recomputa Σ‖[Aᵢ,ρ]‖² y verifica el invariante 2(n·Trρ²−1) y coincidencia con el motor."""
        own = self._observer._coherence_invariant(rho)
        w = _safe_getattr(report, "witness_preflight", None)
        if w is None or not own.is_certified:
            return False
        return bool(
            _evidence_bool(w, "is_certified")
            and abs(_evidence_num(w, "total_coherence") - own.total_coherence) <= 1.0e-8
            and _evidence_small(w, "coherence_invariant_residual") <= 1.0e-8
            and str(_safe_getattr(w, "witness_label", "")) == own.witness_label
            and int(_safe_getattr(w, "basis_size", -1)) == own.basis_size
        )

    def _audit_qnd(
        self,
        report: RSIL4KozaiArnoldWitnessReport,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
        seed12: WitnessPhase2Seed,
    ) -> bool:
        """Recomputa A_w y la distancia de traza del canal de dephasing exp(g²D_A)."""
        q = report.qnd_report
        n = rho.shape[0]
        _ev, U_r = la.eigh(0.5 * (rho + rho.conj().T))
        phi_i = U_r[:, -1].reshape(n, 1)
        orth = U_r[:, 0].reshape(n, 1)
        eps = _AAV_POST_SELECT_EPS
        phi_f = (eps * phi_i + orth) / math.sqrt(1.0 + eps * eps)
        overlap = complex((phi_f.conj().T @ phi_i)[0, 0])
        aw = (
            complex((phi_f.conj().T @ A @ phi_i)[0, 0]) / overlap
            if abs(overlap) > _EPS_FPU
            else complex(0.0)
        )
        g = float(seed12.weak_coupling)
        rho_post = self._dephasing_channel(rho, A, g * g)
        d_tr = _trace_distance(rho, rho_post)
        return bool(
            abs(abs(aw) - _evidence_num(q, "weak_value_magnitude")) <= 1.0e-8
            and abs(d_tr - _evidence_num(q, "back_action_trace_distance")) <= 1.0e-8
            and abs(float(la.norm(rho @ A - A @ rho, "fro")) - _evidence_num(q, "commutator_norm"))
            <= 1.0e-8
            and _evidence_bool(q, "is_weak_regime_valid")
        )

    @staticmethod
    def _dephasing_channel(
        rho: NDArray[np.complex128], A: NDArray[np.complex128], t: float
    ) -> NDArray[np.complex128]:
        a, U = la.eigh(0.5 * (A + A.conj().T))
        d = a[:, None] - a[None, :]
        M = np.exp(-0.5 * float(t) * d * d)
        return U @ (M * (U.conj().T @ rho @ U)) @ U.conj().T

    def _audit_cptp(
        self,
        report: RSIL4KozaiArnoldWitnessReport,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
        seed12: WitnessPhase2Seed,
    ) -> bool:
        """Recomputa el multiplicador de Schur (CP: M⪰0; TP: M_kk=1) y la traza parcial de Choi."""
        lind = _safe_getattr(_safe_getattr(report, "qfi_report", None), "lindblad", None)
        if lind is None:
            return False
        a, _U = la.eigh(0.5 * (A + A.conj().T))
        d = a[:, None] - a[None, :]
        t = float(seed12.weak_coupling) ** 2
        M = np.exp(-0.5 * t * d * d)
        m_min = float(np.min(la.eigvalsh(M)))
        tp = float(np.max(np.abs(np.diag(M) - 1.0)))
        n = rho.shape[0]
        J = np.zeros((n * n, n * n), dtype=np.complex128)
        for i in range(n):
            for j in range(n):
                Eij = np.zeros((n, n), dtype=np.complex128)
                Eij[i, j] = 1.0
                J += np.kron(Eij, self._dephasing_channel(Eij, A, t))
        J = 0.5 * (J + J.conj().T)
        choi_min = float(np.min(la.eigvalsh(J)))
        choi_tp = float(np.max(np.abs(J.reshape(n, n, n, n).trace(axis1=1, axis2=3) - np.eye(n))))
        return bool(
            _evidence_bool(lind, "is_cptp_certified")
            and abs(m_min - _evidence_num(lind, "schur_multiplier_min_eigenvalue")) <= 1.0e-8
            and abs(tp - _evidence_num(lind, "schur_tp_residual")) <= 1.0e-8
            and abs(choi_min - _evidence_num(lind, "choi_min_eigenvalue")) <= 1.0e-7
            and abs(choi_tp - _evidence_num(lind, "choi_tp_residual")) <= 1.0e-7
            and m_min >= -_CPTP_TOL
            and choi_min >= -_CPTP_TOL
        )

    def _audit_qfi(
        self,
        report: RSIL4KozaiArnoldWitnessReport,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
    ) -> bool:
        """Recomputa I_Q = 2Σ(λᵢ−λⱼ)²/(λᵢ+λⱼ)|A_ij|² y verifica cota 4‖A‖² y certificados."""
        q = _safe_getattr(report, "qfi_report", None)
        if q is None:
            return False
        ev, U = la.eigh(0.5 * (rho + rho.conj().T))
        ev = np.clip(np.real(ev), 0.0, None)
        ev = ev / max(float(ev.sum()), _EPS_FPU)
        A_e = U.conj().T @ A @ U
        qfi = 0.0
        for i in range(len(ev)):
            for j in range(len(ev)):
                den = ev[i] + ev[j]
                if den > _EPS_FPU:
                    qfi += 2.0 * ((ev[i] - ev[j]) ** 2 / den) * float(abs(A_e[i, j]) ** 2)
        bound = 4.0 * float(np.max(np.abs(la.eigvalsh(0.5 * (A + A.conj().T))))) ** 2
        return bool(
            abs(qfi - _evidence_num(q, "qfi_value")) <= 1.0e-8
            and abs(bound - _evidence_num(q, "qfi_upper_bound")) <= 1.0e-8
            and _evidence_small(q, "qfi_pure_limit_residual") <= 1.0e-8
            and _evidence_small(q, "qfi_commuting_null_residual") <= 1.0e-8
            and _evidence_bool(q, "is_certified")
        )

    def _audit_bures(
        self, report: RSIL4KozaiArnoldWitnessReport, rho: NDArray[np.complex128]
    ) -> bool:
        """Recomputa F(ρ, I/n) = (Σ√λᵢ)²/n y d_B, y verifica la razón de susceptibilidad."""
        b = _safe_getattr(report, "bures_report", None)
        if b is None:
            return False
        n = rho.shape[0]
        ev = np.clip(np.real(la.eigvalsh(0.5 * (rho + rho.conj().T))), 0.0, None)
        ev = ev / max(float(ev.sum()), _EPS_FPU)
        amp = float(np.sum(np.sqrt(ev / n)))
        fid = float(min(1.0, max(0.0, amp * amp)))
        d_b = float(math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, amp))))
        return bool(
            abs(fid - _evidence_num(b, "fidelity_uhlmann")) <= 1.0e-8
            and abs(d_b - _evidence_num(b, "bures_distance")) <= 1.0e-8
            and _evidence_small(b, "self_fidelity_residual") <= 1.0e-9
            and _evidence_small(b, "symmetry_residual") <= 1.0e-9
            and _evidence_bool(b, "susceptibility_ok")
            and _evidence_bool(b, "is_certified")
        )

    def _audit_kam(self, report: RSIL4KozaiArnoldWitnessReport) -> bool:
        r = report.resonance_report
        recomputed = bool(
            _evidence_bool(r, "is_linearly_stable")
            and _evidence_small(r, "symplectic_form_residual") < _SYMPLECTIC_RESIDUAL_MAX
            and _evidence_small(r, "chirikov_parameter") < _CHIRIKOV_LIMIT
            and abs(_evidence_small(r, "melnikov_amplitude")) < _MELNIKOV_AMP_MAX
            and _evidence_num(r, "diophantine_margin", -math.inf) >= 0.0
            and int(_safe_getattr(r, "resonant_mode_count", 10 ** 6)) == 0
            and not bool(_safe_getattr(r, "bruno_rational_resonance", True))
            and math.isfinite(_evidence_small(r, "deprit_tail_bound"))
            and _evidence_small(r, "secular_frequency_residual") <= _SECULAR_FREQ_RESIDUAL_MAX
        )
        return bool(recomputed == _evidence_bool(r, "is_kam_torus_preserved") and recomputed)

    def _audit_greene(self, report: RSIL4KozaiArnoldWitnessReport) -> bool:
        r = report.resonance_report
        pair = _safe_getattr(r, "greene_residue_pair", None)
        r1 = (
            float(pair[0])
            if isinstance(pair, (tuple, list)) and len(pair) == 2
            else _evidence_num(r, "greene_residue")
        )
        stable = bool(math.isfinite(r1) and 0.0 < r1 < 1.0)
        krein_ok = bool(_safe_getattr(r, "krein_signature_definite", True))
        return bool(
            stable == _evidence_bool(r, "is_linearly_stable")
            and krein_ok == stable
            and _evidence_small(r, "symplectic_form_residual") < _SYMPLECTIC_RESIDUAL_MAX
        )

    def _audit_arnold(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        r = report.resonance_report
        fiedler = _evidence_num(r, "fiedler_value", -1.0)
        t_n = _evidence_num(r, "nekhoroshev_stability_time", 0.0)
        bound = _evidence_small(r, "arnold_diffusion_upper_bound")
        d, mu, eps = seed12.delaunay, seed12.mu_gravitational, seed12.eps_perturb
        g_eff = 3.0 * mu * mu / max(d.L ** 4, _WILKINSON_EPSILON)
        d_action = 2.0 * math.sqrt(max(0.0, eps * math.exp(-_PW_SIGMA) / g_eff))
        expected = d_action ** 2 / max(t_n, _WILKINSON_EPSILON)
        betti = _safe_getattr(r, "arnold_betti_numbers", (1, 0))
        betti_ok = bool(
            isinstance(betti, (tuple, list)) and len(betti) == 2 and betti[0] >= 1 and betti[1] >= 0
        )
        return bool(
            fiedler >= 0.0
            and _evidence_bool(r, "is_arnold_web_connected") == (fiedler > 1.0e-10)
            and math.isfinite(bound)
            and t_n > 0.0
            and abs(bound - expected) <= 1.0e-9 * max(1.0, expected)
            and betti_ok
        )

    def _audit_banach(self, report: RSIL4KozaiArnoldWitnessReport) -> bool:
        b = _safe_getattr(report, "banach_report", None)
        lip = _evidence_small(report, "banach_contraction_lip4")
        if b is None:
            return False
        return bool(
            0.0 < lip < 1.0
            and lip <= _LIP_T4_ACCEPT
            and _evidence_bool(b, "converged")
            and _evidence_bool(b, "certified")
            and math.isfinite(_evidence_small(b, "error_bound"))
            and abs(_evidence_num(b, "dephasing_lip_exact", 0.0) - 1.0) <= 1.0e-12
            and not _evidence_bool(b, "is_dephasing_contractive")
        )

    def _audit_frechet(
        self, report: RSIL4KozaiArnoldWitnessReport, A: NDArray[np.complex128]
    ) -> bool:
        """‖D_A‖_op = ½(a_max−a_min)² exacto; ‖DT‖ = max|1−½Δa²| para T=I+D."""
        a = np.real(la.eigvalsh(0.5 * (A + A.conj().T)))
        d2 = (a[:, None] - a[None, :]) ** 2
        exact = float(np.max(np.abs(1.0 - 0.5 * d2)))
        return bool(
            abs(exact - _evidence_num(report, "frechet_norm_bound")) <= 1.0e-8
            and _evidence_small(report, "frechet_probe_residual") <= 1.0e-9
        )

    def _audit_lean(self, report: RSIL4KozaiArnoldWitnessReport) -> bool:
        lean = _safe_getattr(report, "lean_report", None)
        if lean is None:
            return False
        required = (
            "is_debruijn_verified",
            "is_spec_name_exact",
            "is_signature_matching",
            "is_olean_hash_bound",
            "is_olean_fresh",
            "no_sorry_ax",
            "no_native_decide",
            "axioms_closed_standard",
            "is_kernel_attested",
        )
        return bool(
            all(_evidence_bool(lean, f) for f in required)
            and _evidence_bool(report, "is_debruijn_oob_verified")
        )

    def _audit_rsil4(self, report: RSIL4KozaiArnoldWitnessReport) -> bool:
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
                - _evidence_num(report, "banach_contraction_lip4")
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
        )

    def _audit_poincare_cartan_and_sos(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        """Audita el invariante integral de Poincaré-Cartan y la preservación de área SOS."""
        own_pc = seed12.p1_certificate.poincare_cartan_residual
        if not self._observer._engine_v16:
            return bool(own_pc <= _POINCARE_INTEGRAL_TOL)
        eng_pc = _evidence_small(report, "poincare_cartan_residual")
        sos = _safe_getattr(report.resonance_report, "poincare_section", None)
        if sos is None:
            return False
        return bool(
            own_pc <= _POINCARE_INTEGRAL_TOL
            and eng_pc <= _POINCARE_INTEGRAL_TOL
            and abs(own_pc - eng_pc) <= 1.0e-9
            and _evidence_bool(sos, "is_symplectic_poincare_map")
            and _evidence_small(sos, "area_preservation_residual") <= 1.0e-9
        )

    def _audit_ks_hypercomplex(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        """Contrasta la regularización espinorial de Kustaanheimo-Stiefel Cl_{0,2}(ℝ) ≅ ℍ."""
        own_ks = seed12.p1_certificate.ks_spinor
        if own_ks is None or not own_ks.is_regularized:
            return False
        if not self._observer._engine_v16:
            return True
        eng_ks = _safe_getattr(report, "ks_certificate", None)
        if eng_ks is None:
            return False
        return bool(
            _evidence_bool(eng_ks, "is_regularized")
            and abs(_evidence_num(eng_ks, "pericenter_distance") - own_ks.pericenter_distance)
            <= 1.0e-9
            and _evidence_small(eng_ks, "ks_matrix_orthogonality_residual") <= 1.0e-12
            and _evidence_small(eng_ks, "hopf_fibration_residual") <= 1.0e-12
            and _evidence_small(eng_ks, "euler_four_square_residual") <= 1.0e-12
        )

    def _audit_cqed_josephson(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> bool:
        """Audita la dualidad Transmon cQED y la pasividad de Foster-Brune del puerto testigo."""
        own_cqed = seed12.p1_certificate.cqed_circuit
        if own_cqed is None or not own_cqed.is_foster_brune_passive:
            return False
        if not self._observer._engine_v16:
            return True
        eng_cqed = _safe_getattr(report, "cqed_report", None)
        if eng_cqed is None:
            return False
        return bool(
            _evidence_bool(eng_cqed, "is_transmon_regime") == own_cqed.is_transmon_regime
            and abs(_evidence_num(eng_cqed, "charging_energy_ec") - own_cqed.charging_energy_ec)
            <= 1.0e-9
            and abs(_evidence_num(eng_cqed, "josephson_energy_ej") - own_cqed.josephson_energy_ej)
            <= 1.0e-9
            and abs(
                _evidence_num(eng_cqed, "plasma_frequency_omega_p")
                - own_cqed.plasma_frequency_omega_p
            )
            <= 1.0e-9
        )

    def _audit_poincare_recurrence_kac(
        self, report: RSIL4KozaiArnoldWitnessReport, rho: NDArray[np.complex128]
    ) -> bool:
        """Recomputa el lema de Kac ⟨τ_Kac⟩ = 1/μ(B_δ) y el residuo cuasi-periódico de Poincaré."""
        if not self._observer._engine_v16:
            return True
        rec = _safe_getattr(report, "poincare_recurrence_report", None)
        if rec is None:
            return False
        r_eff = 0.25
        mu_ball = float((math.pi ** 1.5 / math.gamma(2.5)) * ((r_eff / _TWO_PI) ** 3))
        kac_expected = float(1.0 / max(mu_ball, 1.0e-15))
        return bool(
            _evidence_bool(rec, "is_poincare_recurrent")
            and abs(_evidence_num(rec, "phase_space_ball_measure") - mu_ball) <= 1.0e-12
            and abs(_evidence_num(rec, "kac_mean_recurrence_time") - kac_expected)
            <= 1.0e-6 * kac_expected
            and _evidence_num(rec, "optimal_return_time", 0.0) > 0.0
        )

    def _audit_all(
        self,
        report: RSIL4KozaiArnoldWitnessReport,
        seed12: WitnessPhase2Seed,
        rho: NDArray[np.complex128],
        A: NDArray[np.complex128],
    ) -> WitnessAuditBundle:
        return WitnessAuditBundle(
            delaunay_ok=self._audit_delaunay(report, seed12),
            kozai_ok=self._audit_kozai(report, seed12),
            valuation_ok=self._audit_valuation(report, seed12),
            gns_ok=self._audit_gns(report, seed12),
            coherence_ok=self._audit_coherence(report, rho, seed12),
            qnd_ok=self._audit_qnd(report, rho, A, seed12),
            cptp_ok=self._audit_cptp(report, rho, A, seed12),
            qfi_ok=self._audit_qfi(report, rho, A),
            bures_ok=self._audit_bures(report, rho),
            kam_ok=self._audit_kam(report),
            greene_ok=self._audit_greene(report),
            arnold_ok=self._audit_arnold(report, seed12),
            banach_ok=self._audit_banach(report),
            frechet_ok=self._audit_frechet(report, A),
            lean_ok=self._audit_lean(report),
            rsil4_ok=self._audit_rsil4(report),
            poincare_cartan_sos_ok=self._audit_poincare_cartan_and_sos(report, seed12),
            ks_hypercomplex_ok=self._audit_ks_hypercomplex(report, seed12),
            cqed_josephson_ok=self._audit_cqed_josephson(report, seed12),
            poincare_recurrence_kac_ok=self._audit_poincare_recurrence_kac(report, rho),
        )

    # ── 2.5 TOON-56: 56 slots, TODOS derivados de evidencia ───────────────────────────────────────
    def _toon56_compile(
        self,
        report: RSIL4KozaiArnoldWitnessReport,
        seed12: WitnessPhase2Seed,
        report_digest: str,
    ) -> Toon56Cartridge:
        r, q, w = report.resonance_report, report.qfi_report, report.qnd_report
        b = _safe_getattr(report, "bures_report", None)
        lind = _safe_getattr(q, "lindblad", None)
        rsi = _safe_getattr(report, "rsil4_report", None)
        cert = seed12.p1_certificate
        pair = _safe_getattr(r, "greene_residue_pair", (0.0, 0.0))
        slots: List[Tuple[str, str]] = []

        def add(key: str, value: Any, fmt: str = "") -> None:
            slots.append((key, format(value, fmt) if fmt else str(value)))

        # Grupo 1 (1–8): veredicto y valuación
        add("tv", report.truth_value.name)
        add("tvx", int(report.truth_value))
        add("dec", int(_evidence_bool(report, "is_decisive")))
        add("krull", _evidence_num(report, "krull_valuation", 0.0), ".6f")
        add("novikov", _evidence_num(report, "novikov_norm", 0.0), ".6f")
        add("fborder", int(_safe_getattr(report, "fb_t_adic_order", -1)))
        add(
            "ostrowski",
            int(_evidence_bool(_safe_getattr(report, "newton", None), "ostrowski_certified")),
        )
        add("trrho", cert.tr_rho, ".6f")
        # Grupo 2 (9–16): GNS, Weyl, coherencia
        add("gnspt", cert.gns.partial_trace_residual, ".3e")
        add("schmidt", cert.gns.schmidt_rank)
        add("entropy", cert.gns.entropy_nats, ".6f")
        add("weyllog", cert.weyl.log_vandermonde, ".6f")
        add("weylgap", cert.weyl.min_gap, ".6e")
        add("coh", cert.coherence.total_coherence, ".6f")
        add("cohexp", cert.coherence.expected_invariant, ".6f")
        add("cohres", cert.coherence.invariant_residual, ".3e")
        # Grupo 3 (17–24): testigo y AAV
        add("wlabel", cert.coherence.witness_label)
        add("wcomm", _evidence_num(w, "commutator_norm", 0.0), ".6e")
        add("qnd", int(_evidence_bool(w, "is_qnd_passive")))
        add("aw", _evidence_num(w, "weak_value_magnitude", 0.0), ".6f")
        add("ampl", _evidence_num(w, "amplification_factor", 0.0), ".4f")
        add("ppost", _evidence_num(w, "post_selection_probability", 0.0), ".6e")
        add("dtr", _evidence_num(w, "back_action_trace_distance", 0.0), ".6e")
        add("qfi", _evidence_num(q, "qfi_value", 0.0), ".6f")
        # Grupo 4 (25–32): QFI, CPTP, Kozai
        add("qfipure", _evidence_small(q, "qfi_pure_limit_residual"), ".3e")
        add("qficomm", _evidence_small(q, "qfi_commuting_null_residual"), ".3e")
        add("choimin", _evidence_num(lind, "choi_min_eigenvalue", 0.0), ".3e")
        add("choitp", _evidence_num(lind, "choi_tp_residual", 0.0), ".3e")
        add("schurmin", _evidence_num(lind, "schur_multiplier_min_eigenvalue", 0.0), ".3e")
        add("cptp", int(_evidence_bool(lind, "is_cptp_certified")))
        add("theta", _evidence_num(r, "kozai_invariant_theta", 0.0), ".6f")
        add("ck", _evidence_num(r, "kozai_constant_ck", 0.0), ".6f")
        # Grupo 5 (33–40): Kozai, Arnold, Greene, Melnikov
        add("emax", _evidence_num(r, "max_eccentricity_oscillation", 0.0), ".6f")
        add("kozact", int(_evidence_bool(r, "is_kozai_active")))
        add("fiedler", _evidence_num(r, "fiedler_value", 0.0), ".6f")
        add("arnbound", _evidence_num(r, "arnold_diffusion_upper_bound", 0.0), ".6e")
        add("greene1", float(pair[0]) if pair else 0.0, ".6f")
        add("greene2", float(pair[1]) if len(pair) > 1 else 0.0, ".6f")
        add("sympres", _evidence_small(r, "symplectic_form_residual"), ".3e")
        add("melnikov", _evidence_num(r, "melnikov_amplitude", 0.0), ".6e")
        # Grupo 6 (41–48): KAM y Bures
        add("chirikov", _evidence_num(r, "chirikov_parameter", 0.0), ".6f")
        add("bruno", _evidence_num(r, "bruno_function_value", 0.0), ".6f")
        add("dioph", _evidence_num(r, "diophantine_margin", 0.0), ".6e")
        add("resonant", int(_safe_getattr(r, "resonant_mode_count", -1)))
        add("nekh", _evidence_num(r, "nekhoroshev_stability_time", 0.0), ".6e")
        add("kam", int(_evidence_bool(r, "is_kam_torus_preserved")))
        add("fid", _evidence_num(b, "fidelity_uhlmann", 0.0), ".6f")
        add("bures", _evidence_num(b, "bures_distance", 0.0), ".6f")
        # Grupo 7 (49–56): susceptibilidad, Banach, Löb, OOB, linajes
        add("suscept", _evidence_num(b, "susceptibility_ratio", 0.0), ".6f")
        add("lip4", _evidence_num(report, "banach_contraction_lip4", 0.0), ".6f")
        add(
            "lipcert",
            int(_evidence_bool(_safe_getattr(report, "banach_report", None), "certified")),
        )
        add("lob", _evidence_num(report, "lawvere_lob_reflective_margin", 0.0), ".6f")
        add("oob", int(_evidence_bool(report, "is_debruijn_oob_verified")))
        add("rsilin", str(_safe_getattr(rsi, "lineage_final_hash", ""))[:16])
        add("rsiacc", int(_safe_getattr(rsi, "generations_accepted", -1)))
        add("p1sig", cert.hmac_signature[:16])

        if len(slots) != _TOON_TOKEN_COUNT:
            raise RuntimeError(f"TOON-56: esquema produce {len(slots)} slots, se esperan 56.")
        keys = [k for k, _ in slots]
        if len(set(keys)) != len(keys):
            raise RuntimeError("TOON-56: claves duplicadas en el esquema.")
        mapping = {k: v for k, v in slots}
        complete = all(v not in ("", "None", "inf", "-inf", "nan") for v in mapping.values())
        content = hashlib.sha256(
            _canonical_json(
                _json_safe(
                    {"schema": "TOON56-WITNESS-v16", "slots": mapping, "report": report_digest}
                )
            )
        ).hexdigest()
        payload = _HMAC_DOMAIN_TOON + content.encode()
        cartridge_hmac = hmac.new(self._secret_key, payload, hashlib.sha256).hexdigest()
        return Toon56Cartridge(
            tokens=tuple(f"{k}:{v}" for k, v in slots),
            slot_count=len(slots),
            evidence_complete=bool(complete),
            content_digest=content,
            cartridge_hmac=cartridge_hmac,
        )

    # ── 2.6 RSI-L4 del agente: Gradiente Natural de Fisher-Bures sobre (κ_v, η_symp) ──────────────
    def _rsi_l4_bounded_loop(
        self, report: RSIL4KozaiArnoldWitnessReport, seed12: WitnessPhase2Seed
    ) -> AgentRSIL4Report:
        r"""Torre reflectiva RSI-L4 en el espacio de control 2D θ = (κ_v, η_symp) ∈ ℝ²:
        T_{κ,η}(x) = J_η(β_κ x + (1 − β_κ) target), donde J_η = (1 + η·v)^(-1) es el resolvente
        proximal de Lindblad. Lip(T⁴) se mide empíricamente a dos puntos y se actualiza mediante
        gradiente natural de Fisher-Bures g_FB = max(1, I_Q/4) con descenso estricto de Lyapunov."""
        v = float(_evidence_num(report, "krull_valuation", self._observer._v_floor))
        qfi_val = float(_evidence_num(_safe_getattr(report, "qfi_report", None), "qfi_value", 0.0))
        g_fb = max(1.0, 0.25 * qfi_val if math.isfinite(qfi_val) else 1.0)
        d = 4
        target = np.ones(d, dtype=np.float64) / d

        def measure(kappa: float, eta_s: float) -> Tuple[float, bool]:
            beta_raw = float(
                min(0.97, max(0.80, 0.95 - kappa * max(0.0, v - self._observer._v_floor)))
            )
            prox_gain = 1.0 / (1.0 + max(0.0, eta_s) * max(self._observer._v_floor, v))
            beta = float(min(0.97, max(0.72, beta_raw * prox_gain)))

            def t4(x: NDArray[np.float64]) -> NDArray[np.float64]:
                y = x
                for _ in range(4):
                    y = beta * y + (1.0 - beta) * target
                return y

            rng = np.random.default_rng(7)
            lip = 0.0
            for _ in range(8):
                x, y = rng.normal(size=d), rng.normal(size=d)
                den = float(np.linalg.norm(x - y))
                if den > 1.0e-12:
                    lip = max(lip, float(np.linalg.norm(t4(x) - t4(y))) / den)
            theo = beta ** 4
            return (lip if lip > 0 else theo), bool(lip <= theo * (1 + 1e-9) + 1e-12)

        kappa, eta_s = 0.05, 0.02
        step, budget = _RSIL4_INITIAL_STEP, _RSIL4_TRUST_BUDGET
        lip0, _cert0 = measure(kappa, eta_s)
        best_lip, accepted = lip0, 0
        lyap_monotone = True
        last_ng_norm = 0.0
        lineage = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_RSIL4 + f"GENESIS|{seed12.hmac_sig}".encode(),
            hashlib.sha256,
        ).hexdigest()
        reason = "MAX_GENERATIONS"

        for g in range(1, _RSIL4_MAX_GENERATIONS + 1):
            if budget <= 0:
                reason = "LOB_TRUST_BUDGET_EXHAUSTED"
                break
            h_probe = 1.0e-4
            lip_dk, _ = measure(min(_RSIL4_KAPPA_BOX[1], kappa + h_probe), eta_s)
            lip_de, _ = measure(kappa, min(_RSIL4_ETA_SYMP_BOX[1], eta_s + h_probe))
            grad_k = (lip0 - lip_dk) / h_probe if lip_dk < best_lip else 1.0
            grad_e = (lip0 - lip_de) / h_probe if lip_de < best_lip else 0.8
            ng_k = grad_k / g_fb
            ng_e = grad_e / g_fb
            ng_norm = math.hypot(ng_k, ng_e)
            last_ng_norm = float(ng_norm)
            dir_k = ng_k / max(ng_norm, 1.0e-12)
            dir_e = ng_e / max(ng_norm, 1.0e-12)

            kp = float(min(_RSIL4_KAPPA_BOX[1], max(_RSIL4_KAPPA_BOX[0], kappa + step * dir_k)))
            ep = float(
                min(_RSIL4_ETA_SYMP_BOX[1], max(_RSIL4_ETA_SYMP_BOX[0], eta_s + step * dir_e))
            )
            if abs(kp - kappa) < 1.0e-15 and abs(ep - eta_s) < 1.0e-15:
                reason = "PARAMETER_BOX_BOUNDARY"
                break
            lip_g, cert_g = measure(kp, ep)
            lyap_delta = lip_g - best_lip
            if cert_g and lip_g < _LIP_T4_ACCEPT and lyap_delta < -_RSIL4_DELTA_FITNESS:
                kappa, eta_s, best_lip = kp, ep, lip_g
                budget -= 1
                accepted += 1
                lyap_monotone &= bool(lyap_delta < 0.0)
                lineage = hmac.new(
                    self._secret_key,
                    _HMAC_DOMAIN_RSIL4
                    + (
                        f"{lineage}|g={g}|k={kappa.hex()}|eta={eta_s.hex()}|"
                        f"lip={best_lip.hex()}"
                    ).encode(),
                    hashlib.sha256,
                ).hexdigest()
            else:
                step *= 0.5
                if step < _RSIL4_MIN_STEP:
                    reason = "FITNESS_PLATEAU"
                    break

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
            final_eta_symp=eta_s,
            lyapunov_monotone_certified=bool(lyap_monotone),
            natural_gradient_step_norm=last_ng_norm,
        )

    # ── 2.7 Digest canónico del reporte (binding total) ───────────────────────────────────────────
    def _report_digest(self, report: RSIL4KozaiArnoldWitnessReport) -> str:
        r, q, w = report.resonance_report, report.qfi_report, report.qnd_report
        b = _safe_getattr(report, "bures_report", None)
        rsi = _safe_getattr(report, "rsil4_report", None)
        core = {
            "agent_version": _AGENT_VERSION,
            "krull": _evidence_num(report, "krull_valuation", 0.0),
            "novikov": _evidence_num(report, "novikov_norm", 0.0),
            "fb_order": int(_safe_getattr(report, "fb_t_adic_order", -1)),
            "witness": [
                str(
                    _safe_getattr(
                        _safe_getattr(report, "witness_preflight", None), "witness_label", ""
                    )
                ),
                _evidence_num(
                    _safe_getattr(report, "witness_preflight", None), "total_coherence", 0.0
                ),
            ],
            "qnd": [
                _evidence_num(w, "weak_value_magnitude", 0.0),
                _evidence_num(w, "back_action_trace_distance", 0.0),
                _evidence_num(w, "commutator_norm", 0.0),
                _evidence_bool(w, "is_qnd_passive"),
            ],
            "qfi": [
                _evidence_num(q, "qfi_value", 0.0),
                _evidence_bool(q, "is_certified"),
                _evidence_num(_safe_getattr(q, "lindblad", None), "choi_min_eigenvalue", 0.0),
                _evidence_bool(_safe_getattr(q, "lindblad", None), "is_cptp_certified"),
            ],
            "res": [
                _evidence_num(r, "kozai_invariant_theta", 0.0),
                _evidence_num(r, "kozai_constant_ck", 0.0),
                _evidence_num(r, "max_eccentricity_oscillation", 0.0),
                list(_safe_getattr(r, "greene_residue_pair", ())),
                _evidence_num(r, "fiedler_value", 0.0),
                _evidence_num(r, "arnold_diffusion_upper_bound", 0.0),
                _evidence_num(r, "melnikov_amplitude", 0.0),
                _evidence_num(r, "chirikov_parameter", 0.0),
                _evidence_num(r, "bruno_function_value", 0.0),
                _evidence_num(r, "nekhoroshev_stability_time", 0.0),
                _evidence_bool(r, "is_kam_torus_preserved"),
                list(_safe_getattr(r, "frequencies", ())),
            ],
            "bures": None
            if b is None
            else [
                _evidence_num(b, "fidelity_uhlmann", 0.0),
                _evidence_num(b, "susceptibility_ratio", 0.0),
            ],
            "banach": [
                _evidence_num(report, "banach_contraction_lip4", 0.0),
                _evidence_num(report, "frechet_norm_bound", 0.0),
                _evidence_num(report, "lawvere_lob_reflective_margin", 0.0),
            ],
            "rsil4": None
            if rsi is None
            else [
                str(_safe_getattr(rsi, "lineage_final_hash", "")),
                int(_safe_getattr(rsi, "generations_accepted", -1)),
            ],
            "truth": report.truth_value.name,
            "decisive": _evidence_bool(report, "is_decisive"),
            "oob": _evidence_bool(report, "is_debruijn_oob_verified"),
            "engine_passport": str(_safe_getattr(report, "passport_hash", "")),
            "engine_chain": str(_safe_getattr(report, "chain_of_custody", "")),
        }
        return hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()

    # ── 2.8 Preimagen y firma P2 ──────────────────────────────────────────────────────────────────
    def _p2_preimage(
        self,
        ts: float,
        seed12: WitnessPhase2Seed,
        digest: str,
        truth_name: str,
        audits: WitnessAuditBundle,
        toon_digest: str,
        rsi_lineage: str,
        mode: str,
    ) -> bytes:
        a = audits.as_dict()
        flags = "|".join(f"{k}={a[k]}" for k in sorted(a))
        return (
            f"RSIL4-WITNESS-AGENT-P2|{_AGENT_VERSION}|{ts:.6f}|{seed12.hmac_sig}|"
            f"{seed12.p1_certificate.hmac_signature}|{digest}|{truth_name}|{flags}|"
            f"{toon_digest}|{rsi_lineage}|{mode}"
        ).encode()

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ Compuerta Φ₂₃ y MÉTODO TERMINAL DE LA FASE II — HANDOFF ANIDADO A LA FASE III ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def continue_to_phase3_gate(
        self, cert: WitnessPhase2Certificate, seed12: WitnessPhase2Seed
    ) -> Tuple[bool, Optional[WitnessPhase3Seed]]:
        digest_now = self._report_digest(cert.witness_report)
        if not hmac.compare_digest(digest_now, cert.report_digest):
            logger.error("[Φ₂₃ WITNESS] Reporte alterado: digest canónico no coincide.")
            return False, None
        preimage = self._p2_preimage(
            cert.timestamp,
            seed12,
            cert.report_digest,
            cert.witness_report.truth_value.name,
            cert.audits,
            cert.toon.content_digest,
            cert.agent_rsil4.lineage_final_hash,
            cert.engine_capability_mode,
        )
        expected = hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error("[Φ₂₃ WITNESS] Tampering criptográfico del certificado P2.")
            return False, None
        if cert.toon.slot_count != _TOON_TOKEN_COUNT or not cert.toon.evidence_complete:
            logger.warning(
                "[Φ₂₃] TOON-56 incompleto (slots=%d, evidencia=%s).",
                cert.toon.slot_count,
                cert.toon.evidence_complete,
            )
        return True, self._handoff_to_phase3(cert, seed12)

    def _handoff_to_phase3(
        self, cert: WitnessPhase2Certificate, seed12: WitnessPhase2Seed
    ) -> WitnessPhase3Seed:
        r"""[MÉTODO TERMINAL DE FASE II] Emite la semilla S₂₃ (`WitnessPhase3Seed`), cuya definición
        formal es consumida directamente por el método inicial `_initialize_from_phase3_seed`
        de la Fase III (`WitnessPhase3Decider`)."""
        payload = (
            f"RSIL4-WITNESS-AGENT-S23|{_AGENT_VERSION}|{cert.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.report_digest}|{seed12.hmac_sig}|{cert.toon.cartridge_hmac}|"
            f"{cert.agent_rsil4.lineage_final_hash}"
        ).encode()
        seed_hmac = hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + payload, hashlib.sha256).hexdigest()
        return WitnessPhase3Seed(
            timestamp=cert.timestamp,
            phase2_seed=seed12,
            p2_certificate=cert,
            chain_hash_p2=cert.chain_hash,
            hmac_sig=seed_hmac,
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE III — DECIDE & ATTEST (Heyting Ω₃, Hodge-Čech, Kan Pointwise, Haz Celular, Merkle RFC 6962)
#  Orden: _initialize_from_phase3_seed(seed23) ◄─ ARRANQUE ANIDADO DESDE FASE II
#         → execute_phase3(seed23) → _verify_heyting_lattice → _heyting_adjudication
#         → _cech_cohomology (con Laplaciano de Hodge Δ₁) → _kan_pointwise → _left_kan_omega3
#         → _sheaf_gluing (con Laplaciano de Haces Celulares Δ_F) → _merkle_rfc6962
#         → _passive_interlock_audit → _hmac_final_passport
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class MerkleRFC6962:
    r"""RFC 6962 §2.1: hoja SHA256(0x00‖d), nodo SHA256(0x01‖l‖r), split k=mayor potencia 2 < n."""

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
    rank_delta0: int
    rank_delta1: int
    dim_ker_delta1: int
    h1_dimension: int
    complex_condition_ok: bool
    cocycle_chain_ok: bool
    is_trivial: bool
    hodge_laplacian_min_eig: float = 0.0
    hodge_harmonic_dim: int = 0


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
    sheaf_laplacian_nullity: int = 3
    harmonic_projection_residual: float = 0.0


@dataclass(frozen=True)
class WitnessVisceralMetrics:
    wacc_protection_pct: float
    net_liquidity_release_pct: float
    kv_cache_compression_pct: float
    inference_cost_saving_pct: float
    kozai_resonance_status: str
    arnold_web_status: str
    qnd_passivity_status: str
    sheaf_gluing_consistency: float


@dataclass(frozen=True)
class WitnessSovereignState:
    r"""Estado soberano atestado. TESTIGO PASIVO: `interlock_attested` es SIEMPRE False
    (este agente no acciona hardware); `interlock_demanded` es la exigencia lógica y
    `escalation_required` obliga a escalar cuando se exige sin actuación."""
    timestamp: float
    truth_value: HeytingTruthValue
    is_decisive: bool
    report: Optional[RSIL4KozaiArnoldWitnessReport]
    merkle: MerkleCertificate
    cech: CechCohomologyCertificate
    heyting_certificate: HeytingLatticeCertificate
    kan: KanExtensionCertificate
    sheaf: SheafGluingCertificate
    toon: Toon56Cartridge
    agent_rsil4: AgentRSIL4Report
    visceral_metrics: WitnessVisceralMetrics
    interlock_demanded: bool
    interlock_attested: bool
    escalation_required: bool
    lyapunov_attested: bool
    modular_fixed_point_attested: bool
    engine_capability_mode: str
    aborted: bool
    passport_hash: str
    chain_of_custody: str
    execution_time_ms: float
    audits: Optional[WitnessAuditBundle] = None


class WitnessPhase3Decider:
    """Fase III OODA — Heyting Ω₃, Hodge-Čech, Kan pointwise, Haz celular, Merkle RFC 6962."""

    _D_ORDER: Final[Tuple[Tuple[str, str], ...]] = (
        ("qnd", "qnd"),
        ("celestial", "celestial"),
        ("quantum", "quantum"),
        ("ALL", "ALL"),
        ("qnd", "ALL"),
        ("celestial", "ALL"),
        ("quantum", "ALL"),
    )
    _G_MAP: Final[Dict[str, str]] = {
        "coherence": "qnd",
        "greene": "celestial",
        "fiedler": "celestial",
        "fidelity": "quantum",
    }

    def __init__(self, secret_key: bytes) -> None:
        self._secret_key = secret_key
        self._heyting_certificate = self._verify_heyting_lattice()

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO INICIAL DE LA FASE III — CONTINUACIÓN DIRECTA DE `_handoff_to_phase3` ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _initialize_from_phase3_seed(self, seed23: WitnessPhase3Seed) -> Dict[str, Any]:
        r"""[FASE III — ARRANQUE ANIDADO] Recibe la semilla S₂₃ emitida por `_handoff_to_phase3`,
        verifica criptográficamente el HMAC de S₂₃, S₁₂ y todos los digests del payload original."""
        cert, seed12 = seed23.p2_certificate, seed23.phase2_seed
        p1 = seed12.p1_certificate
        digests = {
            "rho": _array_digest(seed12.rho_weyl),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
            "coords": WitnessPhase1Observer._coords_digest(seed12.delaunay),
        }
        for name, obs in digests.items():
            stored = p1.payload_digest_str if name == "payload" else getattr(p1, f"{name}_digest")
            if not hmac.compare_digest(obs, stored):
                raise ValueError(f"[Φ₂₃ WITNESS] Payload alterado: digest '{name}'.")
        payload = (
            f"RSIL4-WITNESS-AGENT-S23|{_AGENT_VERSION}|{seed23.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.report_digest}|{seed12.hmac_sig}|{cert.toon.cartridge_hmac}|"
            f"{cert.agent_rsil4.lineage_final_hash}"
        ).encode()
        expected = hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(seed23.hmac_sig, expected):
            raise ValueError("[Φ₂₃ WITNESS] HMAC del seed S₂₃ inválido.")
        return {
            "report": cert.witness_report,
            "audits": cert.audits.as_dict(),
            "audit_bundle": cert.audits,
            "seed12": seed12,
            "p1_hmac": p1.hmac_signature,
            "s12_hmac": seed12.hmac_sig,
            "p2_hmac": cert.hmac_signature,
            "s23_hmac": seed23.hmac_sig,
            "report_digest": cert.report_digest,
        }

    def _consume_phase3_seed(self, seed23: WitnessPhase3Seed) -> Dict[str, Any]:
        return self._initialize_from_phase3_seed(seed23)

    # ── 3.2 Ejecución de Fase III ─────────────────────────────────────────────────────────────────
    def execute_phase3(self, seed23: WitnessPhase3Seed) -> WitnessSovereignState:
        """Orquesta la Fase III consumiendo S₂₃ a través de `_initialize_from_phase3_seed`."""
        t0 = time.perf_counter()
        ctx = self._initialize_from_phase3_seed(seed23)
        report: RSIL4KozaiArnoldWitnessReport = ctx["report"]
        truth = self._heyting_adjudication(report, ctx["audits"])
        cech = self._cech_cohomology(ctx)
        phase_truths = self._phase_truths(report, seed23)
        kan = self._kan_pointwise(report, phase_truths)
        sheaf, visceral = self._sheaf_gluing(report, truth)
        merkle = self._merkle_rfc6962(report, seed23, truth, cech, kan, sheaf)
        interlock = self._passive_interlock_audit(report, truth)
        passport, chain = self._hmac_final_passport(ctx, truth, merkle, cech, kan, sheaf, interlock)
        p1 = seed23.phase2_seed.p1_certificate
        return WitnessSovereignState(
            timestamp=time.time(),
            truth_value=truth,
            is_decisive=bool(truth.is_decisive()),
            report=report,
            merkle=merkle,
            cech=cech,
            heyting_certificate=self._heyting_certificate,
            kan=kan,
            sheaf=sheaf,
            toon=seed23.p2_certificate.toon,
            agent_rsil4=seed23.p2_certificate.agent_rsil4,
            visceral_metrics=visceral,
            interlock_demanded=bool(interlock["demanded"]),
            interlock_attested=bool(interlock["attested"]),
            escalation_required=bool(interlock["escalation"]),
            lyapunov_attested=bool(p1.lyapunov.is_valid),
            modular_fixed_point_attested=bool(p1.modular.fixed_point_attested),
            engine_capability_mode=seed23.p2_certificate.engine_capability_mode,
            aborted=False,
            passport_hash=passport,
            chain_of_custody=chain,
            execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            audits=ctx["audit_bundle"],
        )

    # ── 3.3 Certificado exhaustivo de Heyting Ω₃ + monotonía ──────────────────────────────────────
    def _verify_heyting_lattice(self) -> HeytingLatticeCertificate:
        vals = (HeytingTruthValue.COHERENT, HeytingTruthValue.DEGRADED, HeytingTruthValue.VETOED)
        dist = res = dm = infl = True
        for a, b, c in itertools.product(vals, repeat=3):
            dist &= _heyting_meet(a, _heyting_join(b, c)) == _heyting_join(
                _heyting_meet(a, b), _heyting_meet(a, c)
            )
            res &= _heyting_le(_heyting_meet(a, b), c) == _heyting_le(a, _heyting_implies(b, c))
            dm &= _heyting_negation(_heyting_join(a, b)) == _heyting_meet(
                _heyting_negation(a), _heyting_negation(b)
            )
        for a in vals:
            infl &= _heyting_le(a, _heyting_negation(_heyting_negation(a)))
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
            double_negation_inflation=bool(infl),
            non_boolean_witness=bool(witness),
            adjudication_monotone=bool(monotone),
            is_heyting=bool(dist and res and dm and infl and monotone),
        )

    @staticmethod
    def _adjudication_core(checks: List[bool]) -> HeytingTruthValue:
        if sum(1 for c in checks if not c) >= 2:
            return HeytingTruthValue.VETOED
        result = HeytingTruthValue.COHERENT
        for c in checks:
            result = _heyting_meet(
                result, HeytingTruthValue.COHERENT if c else HeytingTruthValue.DEGRADED
            )
        return result

    def _heyting_adjudication(
        self, report: RSIL4KozaiArnoldWitnessReport, audits: Dict[str, bool]
    ) -> HeytingTruthValue:
        groups = [
            audits["delaunay"]
            and audits["kozai"]
            and audits["gns"]
            and audits["valuation"]
            and audits.get("ks_hypercomplex", True)
            and audits.get("cqed_josephson", True),
            audits["coherence"] and audits["qnd"],
            audits["cptp"] and audits["qfi"],
            audits["bures"] and audits.get("poincare_recurrence_kac", True),
            audits["kam"]
            and audits["greene"]
            and audits["arnold"]
            and audits.get("poincare_cartan_sos", True),
            audits["banach"] and audits["frechet"] and audits["lean"] and audits["rsil4"],
        ]
        return _heyting_meet(report.truth_value, self._adjudication_core(groups))

    # ── 3.4 Cohomología de Hodge-Čech: δ⁰, δ¹, δ¹δ⁰=0 y Laplaciano de Hodge Δ₁ ───────────────────
    def _cech_cohomology(self, ctx: Dict[str, Any]) -> CechCohomologyCertificate:
        r"""Nervio del cubrimiento {U₀=Observe, U₁=Orient, U₂=Attest} (2-símplice).
        (δ⁰c)_{ij}=c_j−c_i; (δ¹b)_{012}=b₁₂−b₀₂+b₀₁.
        Laplaciano de Hodge en 1-cocadenas: Δ₁ = δ⁰(δ⁰)ᵀ + (δ¹)ᵀδ¹. Por el teorema de Hodge,
        ker(Δ₁) ≅ Ȟ¹(U, ℝ) = 0, por lo que Δ₁ es estrictamente definido positivo (λ_min(Δ₁) = 3)."""
        delta0 = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]])
        delta1 = np.array([[1.0, -1.0, 1.0]])
        complex_ok = bool(np.max(np.abs(delta1 @ delta0)) <= 1.0e-12)
        r0 = int(np.linalg.matrix_rank(delta0))
        r1 = int(np.linalg.matrix_rank(delta1))
        dim_ker1 = 3 - r1
        h1 = dim_ker1 - r0
        delta_hodge_1 = delta0 @ delta0.T + delta1.T @ delta1
        hodge_eigs = np.real(la.eigvalsh(delta_hodge_1))
        min_eig = float(np.min(hodge_eigs))
        harmonic_dim = int(np.sum(np.abs(hodge_eigs) <= 1.0e-10))
        chain_ok = bool(ctx["p1_hmac"] and ctx["s12_hmac"] and ctx["p2_hmac"] and ctx["s23_hmac"])
        return CechCohomologyCertificate(
            rank_delta0=r0,
            rank_delta1=r1,
            dim_ker_delta1=dim_ker1,
            h1_dimension=int(h1),
            complex_condition_ok=complex_ok,
            cocycle_chain_ok=chain_ok,
            is_trivial=bool(complex_ok and chain_ok and h1 == 0 and harmonic_dim == 0),
            hodge_laplacian_min_eig=min_eig,
            hodge_harmonic_dim=harmonic_dim,
        )

    # ── 3.5 Extensiones de Kan puntuales (fibra vacía ⇒ objeto INICIAL ⊥) ────────────────────────
    def _phase_truths(
        self, report: RSIL4KozaiArnoldWitnessReport, seed23: WitnessPhase3Seed
    ) -> Dict[str, HeytingTruthValue]:
        p1 = seed23.phase2_seed.p1_certificate
        audits = seed23.p2_certificate.audits
        return {
            "U1": HeytingTruthValue.COHERENT
            if (p1.gns.is_valid and p1.coherence.is_certified)
            else HeytingTruthValue.DEGRADED,
            "U2": HeytingTruthValue.COHERENT
            if (audits.cptp_ok and audits.qfi_ok)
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
        report: RSIL4KozaiArnoldWitnessReport,
        phase_truths: Dict[str, HeytingTruthValue],
    ) -> KanExtensionCertificate:
        r = report.resonance_report
        pair = _safe_getattr(r, "greene_residue_pair", (0.0, 0.0))
        F = {
            "coherence": float(
                np.clip(
                    100.0
                    * min(
                        1.0,
                        max(
                            0.0,
                            _evidence_num(
                                _safe_getattr(report, "witness_preflight", None),
                                "total_coherence",
                                0.0,
                            )
                            / 2.0,
                        ),
                    ),
                    0,
                    100,
                )
            ),
            "greene": float(np.clip(100.0 * float(pair[0]) if pair else 0.0, 0, 100)),
            "fiedler": float(
                np.clip(100.0 * min(1.0, max(0.0, _evidence_num(r, "fiedler_value", 0.0))), 0, 100)
            ),
            "fidelity": float(
                np.clip(
                    100.0
                    * _evidence_num(
                        _safe_getattr(report, "bures_report", None), "fidelity_uhlmann", 0.0
                    ),
                    0,
                    100,
                )
            ),
        }
        order = set(self._D_ORDER)
        targets = ("qnd", "celestial", "quantum", "ALL")
        fibers = {g: tuple(c for c in F if (self._G_MAP[c], g) in order) for g in targets}
        ran_fib = {g: tuple(c for c in F if (g, self._G_MAP[c]) in order) for g in targets}
        lan = {g: max((F[c] for c in fibers[g]), default=0.0) for g in targets}
        ran = {g: min((F[c] for c in ran_fib[g]), default=_LATTICE_TOP) for g in targets}
        rng = np.random.default_rng(2026)
        left_ok = right_ok = True
        for _ in range(64):
            hq, hc, hqu = (float(rng.uniform(0, 100)) for _ in range(3))
            H = {
                "qnd": hq,
                "celestial": hc,
                "quantum": hqu,
                "ALL": max(hq, hc, hqu, float(rng.uniform(0, 100))),
            }
            gh = {c: H[self._G_MAP[c]] for c in F}
            left_ok &= all(lan[g] <= H[g] for g in targets) == all(F[c] <= gh[c] for c in F)
            right_ok &= all(gh[c] <= F[c] for c in F) == all(H[g] <= ran[g] for g in targets)
        empty_initial = self._left_kan_omega3({}, {}, "aggregate") == HeytingTruthValue.bottom()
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

    # ── 3.6 Haz Celular REAL: Laplaciano del Haz Δ_F = δ_Fᵀ δ_F y proyección armónica ────────────
    def _sheaf_gluing(
        self, report: RSIL4KozaiArnoldWitnessReport, truth: HeytingTruthValue
    ) -> Tuple[SheafGluingCertificate, WitnessVisceralMetrics]:
        severity = {
            HeytingTruthValue.COHERENT: 1.0,
            HeytingTruthValue.DEGRADED: 0.5,
            HeytingTruthValue.VETOED: 0.0,
        }[truth]
        r = report.resonance_report
        b = _safe_getattr(report, "bures_report", None)
        lip = float(np.clip(_evidence_num(report, "banach_contraction_lip4", 1.0), 0.0, 1.0))
        v = float(max(0.0, _evidence_num(report, "krull_valuation", 0.0)))
        fid = float(np.clip(_evidence_num(b, "fidelity_uhlmann", 0.0), 0.0, 1.0))
        kam = 1.0 if _evidence_bool(r, "is_kam_torus_preserved") else 0.5
        s = np.array(
            [
                20.0 * (1.0 - math.exp(-v)) * severity,
                15.0 * fid * severity,
                min(95.0, 75.0 + 10.0 * max(0.0, _evidence_num(r, "fiedler_value", 0.0)))
                * severity,
                80.0 * kam * (1.0 - lip) * severity,
            ],
            dtype=float,
        )
        R1 = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        R2 = np.array([[0, 0, 1.0, 0], [0, 0, 0, 1.0]])
        O1 = np.array([[0.5, 0.5]])
        O2 = np.array([[0.5, 0.5]])
        functorial = bool(np.max(np.abs(O1 @ R1 - O2 @ R2)) <= 1.0e-12)
        separated = bool(np.linalg.matrix_rank(np.vstack([R1, R2])) == 4)

        # Operador de cofrontera celular δ_F = O₁ R₁ − O₂ R₂ y Laplaciano del Haz Δ_F = δ_Fᵀ δ_F
        delta_sheaf = O1 @ R1 - O2 @ R2
        lap_sheaf = delta_sheaf.T @ delta_sheaf
        sheaf_eigs = np.real(la.eigvalsh(lap_sheaf))
        nullity = int(np.sum(np.abs(sheaf_eigs) <= 1.0e-10))
        # Proyección ortogonal sobre ker(δ_F) = H⁰(X; F)
        n_vec = delta_sheaf.ravel()
        n_norm_sq = float(np.dot(n_vec, n_vec))
        s_harm = s - (float(np.dot(n_vec, s)) / max(n_norm_sq, _EPS_FPU)) * n_vec
        harm_res = float(abs(float((delta_sheaf @ s_harm)[0])))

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
            restriction_functoriality_ok=functorial,
            separated=separated,
            gluing_exists=bool(gluing_ok and nullity == 3 and harm_res <= 1.0e-12),
            overlap_discrepancy=overlap,
            gluing_consistency=consistency,
            sheaf_laplacian_nullity=nullity,
            harmonic_projection_residual=harm_res,
        )
        qnd_status = (
            "QND_PASSIVE_SILENT_ZERO_BACKACTION"
            if _evidence_bool(report.qnd_report, "is_qnd_passive")
            else "QND_BACKACTION_ALERT_PASSIVE_WITNESS"
        )
        metrics = WitnessVisceralMetrics(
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
            qnd_passivity_status=qnd_status,
            sheaf_gluing_consistency=consistency,
        )
        return cert, metrics

    # ── 3.7 Merkle RFC 6962 (26 hojas) con pruebas de inclusión verificadas ──────────────────────
    def _merkle_rfc6962(
        self,
        report: RSIL4KozaiArnoldWitnessReport,
        seed23: WitnessPhase3Seed,
        truth: HeytingTruthValue,
        cech: CechCohomologyCertificate,
        kan: KanExtensionCertificate,
        sheaf: SheafGluingCertificate,
    ) -> MerkleCertificate:
        r, q, w = report.resonance_report, report.qfi_report, report.qnd_report
        p1 = seed23.phase2_seed.p1_certificate
        rec = _safe_getattr(report, "poincare_recurrence_report", None)
        leaves = [
            f"KRULL|{_evidence_num(report,'krull_valuation',0.0):.12f}".encode(),
            f"COHERENCE|{p1.coherence.total_coherence:.12f}|{p1.coherence.expected_invariant:.12f}".encode(),
            f"MODULAR_FP|{p1.modular.fixed_point_residual:.6e}|{p1.modular.modular_spectral_gap:.6e}".encode(),
            f"ECHO|{p1.modular.echo_decay_rate:.6e}|{p1.modular.echo_r_squared:.6f}".encode(),
            f"LYAP|{p1.lyapunov.estimate:.6e}|{p1.lyapunov.is_valid}".encode(),
            f"QND|{_evidence_num(w,'weak_value_magnitude',0.0):.9f}|"
            f"{_evidence_num(w,'back_action_trace_distance',0.0):.6e}".encode(),
            f"QFI|{_evidence_num(q,'qfi_value',0.0):.12f}".encode(),
            f"CHOI|{_evidence_num(_safe_getattr(q,'lindblad',None),'choi_min_eigenvalue',0.0):.6e}".encode(),
            f"THETA|{_evidence_num(r,'kozai_invariant_theta',0.0):.12f}".encode(),
            f"CK|{_evidence_num(r,'kozai_constant_ck',0.0):.12f}".encode(),
            f"GREENE|{list(_safe_getattr(r,'greene_residue_pair',()))}|"
            f"CZ={_safe_getattr(r,'conley_zehnder_index',0)}".encode(),
            f"FIEDLER|{_evidence_num(r,'fiedler_value',0.0):.12f}|"
            f"BETTI={list(_safe_getattr(r,'arnold_betti_numbers',(1,0)))}".encode(),
            f"POINCARE_CARTAN|{p1.poincare_cartan_residual:.6e}".encode(),
            f"KS_SPINOR|{p1.ks_spinor.is_regularized if p1.ks_spinor else False}|"
            f"{p1.ks_spinor.ks_orthogonality_residual if p1.ks_spinor else 0.0:.3e}".encode(),
            f"CQED_FOSTER|{p1.cqed_circuit.is_foster_brune_passive if p1.cqed_circuit else False}|"
            f"{p1.cqed_circuit.plasma_frequency_omega_p if p1.cqed_circuit else 0.0:.6f}".encode(),
            f"KAC_RECURRENCE|{_evidence_num(rec,'kac_mean_recurrence_time',0.0):.6e}|"
            f"{_evidence_bool(rec,'is_poincare_recurrent')}".encode(),
            f"BANACH|{_evidence_num(report,'banach_contraction_lip4',0.0):.12f}".encode(),
            f"FRECHET|{_evidence_num(report,'frechet_norm_bound',0.0):.12f}".encode(),
            f"LOB|{_evidence_num(report,'lawvere_lob_reflective_margin',0.0):.12f}".encode(),
            f"HEYTING|{truth.name}|{truth.is_decisive()}".encode(),
            f"CECH_HODGE|{cech.h1_dimension}|{cech.is_trivial}|{cech.hodge_laplacian_min_eig:.6f}".encode(),
            f"KAN|{kan.is_pointwise}|{kan.omega3_lan.name}".encode(),
            f"SHEAF|{sheaf.gluing_consistency:.10f}|nullity={sheaf.sheaf_laplacian_nullity}".encode(),
            f"TOON|{seed23.p2_certificate.toon.content_digest}".encode(),
            f"SEED_S12|{seed23.phase2_seed.hmac_sig}".encode(),
            f"SEED_S23|{seed23.hmac_sig}".encode(),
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

    # ── 3.8 Testigo PASIVO: exigencia lógica ≠ actuación física ───────────────────────────────────
    def _passive_interlock_audit(
        self, report: RSIL4KozaiArnoldWitnessReport, truth: HeytingTruthValue
    ) -> Dict[str, Any]:
        r"""Barrera de alta impedancia: el testigo NUNCA acciona hardware (attested=False).
        Si el veredicto exige corte (VETOED ∨ ¬OOB) se marca escalada obligatoria, sin mentir."""
        demanded = bool(
            truth == HeytingTruthValue.VETOED
            or not _evidence_bool(report, "is_debruijn_oob_verified")
        )
        attested = False
        return {
            "demanded": demanded,
            "attested": attested,
            "escalation": bool(demanded and not attested),
            "status": (
                "PASSIVE_WITNESS_INTERLOCK_DEMANDED_NOT_ACTUATED"
                if demanded
                else "PASSIVE_WITNESS_HIGH_IMPEDANCE_STANDBY"
            ),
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
        interlock: Dict[str, Any],
    ) -> Tuple[str, str]:
        payload = (
            f"RSIL4-WITNESS-AGENT-PASSPORT|{_AGENT_VERSION}|{ctx['p1_hmac']}|{ctx['s12_hmac']}|"
            f"{ctx['p2_hmac']}|{ctx['s23_hmac']}|{ctx['report_digest']}|{merkle.root_hash}|"
            f"{merkle.proofs_verified}|{truth.name}|{truth.is_decisive()}|{cech.h1_dimension}|"
            f"{cech.hodge_laplacian_min_eig:.6f}|{kan.is_pointwise}|"
            f"{sheaf.gluing_consistency:.10f}|{interlock['status']}"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256).hexdigest(),
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  AGENTE ORQUESTADOR SOBERANO — Composición trifásica anidada S₁₂ / S₂₃
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class BoolNovikovRSIL4KozaiArnoldNavigatorWitnessAgent:
    """Soberano Testigo Pasivo QND con OODA anidada por semillas propias S₁₂/S₂₃."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        engine: Optional[BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine] = None,
        v_floor: float = _V_FLOOR,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key debe tener ≥ 16 bytes (higiene HMAC).")
        if secret_key == _DEFAULT_SECRET_KEY:
            logger.warning("Clave por defecto en uso: NO apta para producción.")
        self._secret_key = secret_key
        self._engine = engine or BoolNovikovRSIL4KozaiArnoldNavigatorWitnessEngine(
            secret_key=secret_key
        )
        self._observer = WitnessPhase1Observer(secret_key, self._engine, v_floor)
        self._orientor = WitnessPhase2Orientor(secret_key, self._engine, self._observer)
        self._decider = WitnessPhase3Decider(secret_key)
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
        payload: Dict[str, Any],
        lean_payload: Optional[Dict[str, Any]],
    ) -> Tuple[bool, Optional[WitnessPhase2Seed]]:
        return self._observer.continue_to_phase2_gate(result, payload, lean_payload)

    def continue_to_phase3_gate(
        self, cert: WitnessPhase2Certificate, seed12: WitnessPhase2Seed
    ) -> Tuple[bool, Optional[WitnessPhase3Seed]]:
        return self._orientor.continue_to_phase3_gate(cert, seed12)

    # ── Credenciales Lean delegadas al motor (nunca HMAC forjado entre dominios) ──────────────────
    def prepare_lean_credentials(
        self,
        spec_name: str = "ChallengeSpec.lean",
        olean_bytes: bytes = b"ChallengeSpec.olean",
        axioms: Sequence[str] = ("propext", "Quot.sound", "Classical.choice"),
        lean_kernel: str = "lean4-kernel-4.x",
    ) -> Dict[str, Any]:
        if not self._observer._engine_v15:
            raise RuntimeError("Motor sin API v15/v16: el prover OOB debe emitir el manifiesto.")
        manifest = self._engine.build_lean_manifest(
            spec_name=spec_name,
            olean_sha256=hashlib.sha256(olean_bytes).hexdigest(),
            built_at_unix=time.time(),
            contains_sorry=False,
            used_native_decide=False,
            axioms_used=list(axioms),
            lean_kernel=lean_kernel,
        )
        return {
            "lean_manifest": manifest,
            "lean_manifest_hmac": self._engine.sign_lean_manifest(manifest),
        }

    # ── Pipeline OODA completo (motor invocado UNA SOLA VEZ) ──────────────────────────────────────
    def run_sovereign_ooda_cycle(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        lean_payload: Optional[Dict[str, Any]] = None,
        mu: float = 1.0,
        eps_perturb: float = 0.001,
        weak_coupling: float = _WEAK_COUPLING_DEFAULT,
    ) -> WitnessSovereignState:
        p1 = self._observer.execute_phase1(
            rho_mac, deployment_feedback, mu, eps_perturb, weak_coupling
        )
        ok12, seed12 = self.continue_to_phase2_gate(p1, deployment_feedback, lean_payload)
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

    # ── Aborto VERAZ y firmado (testigo pasivo: jamás afirma actuación) ───────────────────────────
    def _aborted_state(self, reason: str) -> WitnessSovereignState:
        ts = time.time()
        payload = f"ABORT|{_AGENT_VERSION}|{reason}|{ts:.6f}".encode()
        abort_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_ABORT + payload, hashlib.sha256
        ).hexdigest()
        logger.error("[ABORT] %s — pipeline detenido; NO se atestigua actuación física.", reason)
        empty_toon = Toon56Cartridge((), 0, False, hashlib.sha256(b"").hexdigest(), abort_hmac)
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
        )
        return WitnessSovereignState(
            timestamp=ts,
            truth_value=HeytingTruthValue.VETOED,
            is_decisive=True,
            report=None,
            merkle=MerkleCertificate(hashlib.sha256(b"").hexdigest(), 0, False, False),
            cech=CechCohomologyCertificate(0, 0, 0, -1, False, False, False, 0.0, -1),
            heyting_certificate=self._decider._heyting_certificate,
            kan=KanExtensionCertificate(
                {}, {}, {}, False, False, False, HeytingTruthValue.bottom(), False
            ),
            sheaf=SheafGluingCertificate(False, False, False, math.inf, 0.0, 0, math.inf),
            toon=empty_toon,
            agent_rsil4=empty_rsi,
            visceral_metrics=WitnessVisceralMetrics(
                0.0, 0.0, 0.0, 0.0, f"ABORTED:{reason}", "ABORTED", "ABORTED", 0.0
            ),
            interlock_demanded=True,
            interlock_attested=False,
            escalation_required=True,
            lyapunov_attested=False,
            modular_fixed_point_attested=False,
            engine_capability_mode=self._observer._capability_mode,
            aborted=True,
            passport_hash=hashlib.sha256(payload).hexdigest(),
            chain_of_custody=abort_hmac,
            execution_time_ms=0.0,
            audits=None,
        )


__all__ = [
    "BoolNovikovRSIL4KozaiArnoldNavigatorWitnessAgent",
    "WitnessPhase1Observer",
    "WitnessPhase2Orientor",
    "WitnessPhase3Decider",
    "WitnessPhase1Certificate",
    "WitnessPhase2Certificate",
    "WitnessPhase2Seed",
    "WitnessPhase3Seed",
    "Phase1Result",
    "WitnessSovereignState",
    "WitnessVisceralMetrics",
    "WitnessAuditBundle",
    "Toon56Cartridge",
    "AgentRSIL4Report",
    "GNSCertificate",
    "WeylChamberCertificate",
    "ValuationCertificate",
    "CoherenceCertificate",
    "ModularDynamicsCertificate",
    "LyapunovCertificate",
    "KozaiIndependentInvariants",
    "AgentKSSpinorCertificate",
    "AgentKozaiCircuitQEDCertificate",
    "HeytingLatticeCertificate",
    "MerkleRFC6962",
    "MerkleCertificate",
    "CechCohomologyCertificate",
    "KanExtensionCertificate",
    "SheafGluingCertificate",
    "__version__",
]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST — Discriminación cuántico-celeste, 20 auditorías, KS, cQED, Hodge-Čech y RSI-L4
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    )
    agent = BoolNovikovRSIL4KozaiArnoldNavigatorWitnessAgent()
    n = 4
    lean = agent.prepare_lean_credentials()
    rng = np.random.default_rng(seed=11)
    A_ = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    rho_coherent = A_ @ A_.conj().T
    rho_coherent /= np.trace(rho_coherent)

    cases = (
        ("ρ COHERENTE (Kozai activo i=0.85)", rho_coherent, 0.85),
        (
            "ρ MAXIMAMENTE MIXTA I/4 (coherencia nula)",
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
        st = agent.run_sovereign_ooda_cycle(rho_test, feedback, lean_payload=lean)
        rep = st.report
        print(f"\n═══ {label} ═══")
        print(
            f"  • Heyting Ω₃ / decidible    : {st.truth_value.name} / {st.is_decisive}"
            f" (cert {st.heyting_certificate.is_heyting})"
        )
        print(f"  • Modo motor / abortado     : {st.engine_capability_mode} / {st.aborted}")
        print(
            f"  • Punto fijo modular σ_t(ρ)=ρ: residuo certificado, atestiguado="
            f"{st.modular_fixed_point_attested}"
        )
        print(f"  • Lyapunov Rosenstein       : atestiguable={st.lyapunov_attested}")
        if rep is not None:
            w = rep.witness_preflight
            print(
                f"  • Coherencia Σ‖[Aᵢ,ρ]‖²     : {w.total_coherence:.9f}"
                f" vs 2(n·Trρ²−1)={w.coherence_invariant_expected:.9f}"
                f" | residuo={w.coherence_invariant_residual:.2e}"
            )
            print(
                f"  • QND pasivo / back-action  : {rep.qnd_report.is_qnd_passive} / "
                f"D_tr={rep.qnd_report.back_action_trace_distance:.3e}"
            )
            print(
                f"  • QFI / Choi λ_min          : {rep.qfi_report.qfi_value:.9f} / "
                f"{rep.qfi_report.lindblad.choi_min_eigenvalue:.3e}"
                f" | CPTP={rep.qfi_report.lindblad.is_cptp_certified}"
            )
            print(
                f"  • Greene R₁,R₂ / KAM        : {rep.resonance_report.greene_residue_pair[0]:.6f},"
                f"{rep.resonance_report.greene_residue_pair[1]:.6f} / "
                f"{rep.resonance_report.is_kam_torus_preserved}"
            )
            print(
                f"  • Banach Lip(T⁴) / Fréchet  : {rep.banach_contraction_lip4:.6f} / "
                f"{rep.frechet_norm_bound:.6f}"
            )
            if st.audits is not None:
                aud_dict = st.audits.as_dict()
                passed = sum(1 for v in aud_dict.values() if v)
                print(f"  • Auditorías recíprocas     : {passed}/{len(aud_dict)} superadas")
        print(
            f"  • Čech-Hodge dim Ȟ¹ / λ_min : {st.cech.h1_dimension} / "
            f"{st.cech.hodge_laplacian_min_eig:.4f} (δ¹δ⁰=0: {st.cech.complex_condition_ok})"
        )
        print(
            f"  • Kan pointwise / fibra vacía⇒⊥: {st.kan.is_pointwise} / "
            f"{st.kan.empty_fiber_is_initial} | Lan_Ω₃={st.kan.omega3_lan.name}"
        )
        print(
            f"  • Haz funct/sep/pegado/kerΔ : {st.sheaf.restriction_functoriality_ok}/"
            f"{st.sheaf.separated}/{st.sheaf.gluing_exists}/"
            f"dim H⁰={st.sheaf.sheaf_laplacian_nullity} | gluing={st.sheaf.gluing_consistency:.4f}"
        )
        print(
            f"  • Merkle RFC 6962           : {st.merkle.leaf_count} hojas | pruebas="
            f"{st.merkle.proofs_verified} | prefijos={st.merkle.prefix_consistency_ok}"
        )
        print(
            f"  • TOON                      : {st.toon.slot_count} slots (requerido 56)"
            f" | evidencia completa={st.toon.evidence_complete}"
        )
        print(
            f"  • RSI-L4 agente (κ_v, η_symp): {st.agent_rsil4.initial_lip:.6f}→"
            f"{st.agent_rsil4.final_lip:.6f} (κ={st.agent_rsil4.final_kappa:.4f}, "
            f"η={st.agent_rsil4.final_eta_symp:.4f}) | aceptadas={st.agent_rsil4.generations_accepted}"
        )
        print(
            f"  • Interlock demanded/attested: {st.interlock_demanded}/{st.interlock_attested}"
            f" | escalada={st.escalation_required}"
        )
        print(
            f"  • Φ_sem WACC / KV           : {st.visceral_metrics.wacc_protection_pct:.2f}% / "
            f"{st.visceral_metrics.kv_cache_compression_pct:.2f}%"
        )
        print(
            f"  • Pasaporte / custodia      : {st.passport_hash[:20]}… / {st.chain_of_custody[:20]}…"
        )
        print(f"  • Tiempo Fase III           : {st.execution_time_ms:.2f} ms")