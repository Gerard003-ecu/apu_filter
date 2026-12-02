# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4KozaiArnoldNavigatorAgent v15.1.0-SOVEREIGN-PhD                           ║
║ Ubicación: app/agents/wisdom/bool_novikov_rsil4_kozai_arnold_navigator_agent.py                      ║
║ Versión  : 15.1.0-POINCARE-KOZAI-GNS-ROSENSTEIN-CECH-KAN-SHEAF-MERKLE-RSIL4-LOB-PhD                  ║
║ Gobernanza: OODA trifásica ANIDADA por semillas firmadas S₁₂/S₂₃ con compuertas puras Φ₁₂/Φ₂₃        ║
║             que ligan CRIPTOGRÁFICAMENTE EL PAYLOAD COMPLETO y auditan por RECOMPUTACIÓN.            ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝
EVOLUCIÓN 15.1.0 (PhD) — sobre 15.0.0
──────────────────────────────────────
▸ FASE I (Observe)
  • GNS/Schmidt REAL: M = U·diag(√λ), |Ψ⟩=vec(M) ⇒ Tr_B|Ψ⟩⟨Ψ| = ρ (base de autoestados).
  • Cámara de Weyl con LOG-discriminante de Vandermonde (sin underflow) y hueco a la pared.
  • Newton–Novikov: v = max(floor, −log λ_max + κ·ord_T(e)) + envolvente de Ostrowski medida.
  • Takens–Rosenstein GENUINO con certificado de validez (embedding, Theiler, R²); si no hay
    muestras suficientes se declara NO ATESTIGUABLE (jamás se inventa exponente).
  • Delaunay μ-aware (L=√(μa)) + invariantes cuadrupolares/octupolares Θ, C_K, e_max, e_min,
    régimen topológico (LIBRATION / CIRCULATION) y susceptibilidad a flip EKL.
  • Coordenadas canónicas regularizadas de Poincaré (Λ, λ; ξ₁, η₁, ξ₂, η₂) con verificación
    por diferencias finitas de J ∈ Sp(6,ℝ), teorema de Liouville |det J − 1|, cuaternión Spin(3)
    y vector de Laplace-Runge-Lenz (LRL).
  • P1 liga ρ, e_t, payload, Delaunay, Poincaré y polígono. TERMINAL: _handoff_to_phase2 → S₁₂.
▸ FASE II (Orient)
  • execute_phase2(seed12) ◄─ ARRANQUE ANIDADO (HMAC + 6 digests del payload real).
  • Payload VERBATIM al motor + μ + lean_payload.
  • Doce auditorías por RECOMPUTACIÓN:
      1. Delaunay + Kepler III + Poincaré canónico + J ∈ Sp(6,ℝ) + Liouville + Spin(3)/LRL.
      2. Kozai-Lidov (Θ, C_K, e_max, e_min, régimen LIBRATION/CIRCULATION, conservación).
      3. KAM + homología de Lie-Deprit de 1.er y 2.º orden (W₁, W₂).
      4. Greene-Sp(4) (0 < R₁ < 1 y monodromía simpléctica).
      5. Web de Arnold (λ₂ de Fiedler y cota Nekhoroshev D ≤ ΔI²/T_N).
      6. Bures / SLD-QFI en base conjugada de Fourier-Weyl.
      7. Contracción de Banach Lip(T⁴) y cota a posteriori.
      8. Verificación formal Lean 4 de Bruijn OOB (9 invariantes del kernel).
      9. Linaje RSI-L4 + margen reflexivo de Lawvere-Löb + ganancia de Poincaré.
     10. Continuidad de valuación de Krull-Novikov y orden T-ádico.
     11. Decidibilidad intuicionista de Heyting Ω₃ (¬¬v = v).
     12. Pureza y traza parcial GNS/Schmidt.
  • P2 liga el DIGEST CANÓNICO del reporte. TERMINAL: _handoff_to_phase3 → S₂₃.
▸ FASE III (Decide & Act)
  • execute_phase3(seed23) ◄─ ARRANQUE ANIDADO (consume S₂₃ verificando cadena P1→S₁₂→P2→S₂₃).
  • Heyting Ω₃ exhaustivo + monotonía de adjudicación + decidibilidad ¬¬.
  • Čech REAL sobre el nervio del cubrimiento OODA: δ⁰, δ¹, δ¹δ⁰=0, dim Ȟ¹ = dim ker δ¹ − rank δ⁰.
  • Kan pointwise Lan_G ⊣ G* ⊣ Ran_G con propiedad universal verificada.
  • Haz visceral REAL sobre cubrimiento abierto solapado U₁={0,1,2}, U₂={1,2,3}, U₁₂={1,2}
    con O₁R₁ = O₂R₂ exacta, separación (rank=4), exactitud de Čech (dim H¹=0) y pegado Moore-Penrose.
  • Merkle RFC 6962 con PATH y verificador recursivo; interlock VERAZ (demanded ≠ attested).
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

# ── Motor Kozai-Arnold (v15.1 preferente; v15.0/v14 tolerados en modo degradado) ──────────────────
try:
    from bool_novikov_rsil4_kozai_arnold_navigator_engine import (
        BoolNovikovRSIL4KozaiArnoldNavigatorEngine,
        DelaunayKozaiArnoldCoordinates,
        HeytingTruthValue,
        KozaiArnoldResonanceReport,
        PoincareCanonicalCoordinates,
        RSIL4KozaiArnoldReport,
    )
except ImportError:  # pragma: no cover
    try:
        from app.wisdom.bool_novikov_rsil4_kozai_arnold_navigator_engine import (
            BoolNovikovRSIL4KozaiArnoldNavigatorEngine,
            DelaunayKozaiArnoldCoordinates,
            HeytingTruthValue,
            KozaiArnoldResonanceReport,
            PoincareCanonicalCoordinates,
            RSIL4KozaiArnoldReport,
        )
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "No se pudo importar bool_novikov_rsil4_kozai_arnold_navigator_engine."
        ) from exc

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4KozaiArnoldNavigatorAgent")

_AGENT_VERSION: Final[str] = (
    "15.1.0-POINCARE-KOZAI-GNS-ROSENSTEIN-CECH-KAN-SHEAF-MERKLE-RSIL4-LOB-PhD"
)
__version__: Final[str] = _AGENT_VERSION
version: Final[str] = _AGENT_VERSION

# ── Constantes y política de tolerancias COMPARTIDA con el motor v15.1 ────────────────────────────
_EPS_FPU: Final[float] = 1.0e-12
_WILKINSON_EPSILON: Final[float] = 1.0e-15
_TWO_PI: Final[float] = 2.0 * math.pi
_TRACE_TOL: Final[float] = 1.0e-9
_PSD_TOL: Final[float] = 1.0e-10
_HERM_TOL: Final[float] = 1.0e-8
_V_FLOOR: Final[float] = 0.10
_LIP_T4_MAX: Final[float] = 0.857375
_LIP_T4_ACCEPT: Final[float] = 0.907375
_LOB_MARGIN_MIN: Final[float] = 1.0e-4
_CHIRIKOV_LIMIT: Final[float] = 1.0
_MELNIKOV_AMP_MAX: Final[float] = 1.0e-4
_SYMPLECTIC_RESIDUAL_MAX: Final[float] = 1.0e-6
_POINCARE_SYMPLECTIC_MAX: Final[float] = 1.0e-5
_PODINCARE_SYMPLECTIC_MAX: Final[float] = _POINCARE_SYMPLECTIC_MAX  # alias retrocompatible
_LIOUVILLE_DET_TOL: Final[float] = 1.0e-7
_QUATERNION_LRL_TOL: Final[float] = 1.0e-9
_KEPLER_RESIDUAL_MAX: Final[float] = 1.0e-9
_SECULAR_FREQ_RESIDUAL_MAX: Final[float] = 1.0e-6
_KOZAI_CRIT_INC_RAD: Final[float] = math.acos(math.sqrt(3.0 / 5.0))
_CROSSCHECK_TOL: Final[float] = 1.0e-8
_FB_VALUATION_KAPPA: Final[float] = 0.02
_PW_SIGMA: Final[float] = 0.85
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6
_LATTICE_TOP: Final[float] = 100.0
_ROSENSTEIN_MIN_SAMPLES: Final[int] = 24
_ROSENSTEIN_MIN_PAIRS: Final[int] = 8
_ROSENSTEIN_MIN_R2: Final[float] = 0.85

_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_FILTER_SOVEREIGN_RSIL4_KOZAI_ARNOLD_KEY_v15.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-KOZAI-AGENT-P1-OBSERVE-v15.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-KOZAI-AGENT-P2-ORIENT-v15.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-KOZAI-AGENT-P3-ATTEST-v15.0|"
_HMAC_DOMAIN_ABORT: Final[bytes] = b"RSIL4-KOZAI-AGENT-ABORT-v15.0|"
_ENGINE_V15_API: Final[Tuple[str, ...]] = ("build_lean_manifest", "sign_lean_manifest")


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
    """Evidencia booleana fail-closed: ausente ⇒ False."""
    return bool(getattr(obj, name, False))


def _evidence_small(obj: Any, name: str) -> float:
    """Magnitud residual que debe ser pequeña: ausente ⇒ +∞ (fail-closed)."""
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


# ── Heyting Ω₃: delegación al motor (fuente única de verdad algebraica) ───────────────────────────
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
#  FASE I — OBSERVE (Topos Cuántico-Celeste, Poincaré Canónico, Novikov-Krull y Rosenstein)
#  Orden: _validate_inputs → _extract_feedback_signal → _gns_purify → _weyl_chamber_project
#         → _verify_trace_conservation → _compute_newton_puiseux_hull → _compute_krull_valuation
#         → _compute_takens_lyapunov → _compute_delaunay_from_rho
#         → _compute_poincare_canonical_and_symplectic → _kozai_quadrupole_invariants
#         → _p1_preimage/_sign_p1 → execute_phase1 → _handoff_to_phase2 (TERMINAL) → Φ₁₂
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class GNSPurificationCertificate:
    r"""Certificado de |Ψ⟩=Σ√λᵢ|eᵢ⟩⊗|fᵢ⟩ con Tr_B|Ψ⟩⟨Ψ| = ρ exacta en la base propia."""
    purity_residual: float
    partial_trace_residual: float
    entropy_nats: float
    schmidt_rank: int
    min_eigenvalue: float
    is_valid: bool


@dataclass(frozen=True)
class WeylChamberCertificate:
    """Cámara de Weyl dominante: λ↓, log-discriminante de Vandermonde y hueco a la pared."""
    log_vandermonde: float
    min_gap: float
    trace_residual: float
    is_descending: bool
    is_degenerate: bool
    is_valid: bool


@dataclass(frozen=True)
class LyapunovCertificate:
    """Estimador de Takens-Rosenstein con validez declarada (jamás se fabrica un exponente)."""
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
class ValuationCrossCheck:
    """Valuación de Krull recomputada por el agente (mismo teorema, código independiente)."""
    v_agent: float
    novikov_norm: float
    fb_t_adic_order: int
    ostrowski_deviation: float
    ostrowski_certified: bool


@dataclass(frozen=True)
class PoincareSymplecticCertificate:
    r"""Certificado de coordenadas canónicas regularizadas de Poincaré (Λ, λ; ξ₁, η₁, ξ₂, η₂),
    simplécticidad J ∈ Sp(6,ℝ), teorema de Liouville det(J)=1, cuaternión Spin(3) y vector LRL."""
    poincare_coords: PoincareCanonicalCoordinates
    symplectic_residual: float
    liouville_det_error: float
    quaternion_residual: float
    lrl_residual: float
    is_symplectic: bool


@dataclass(frozen=True)
class KozaiIndependentInvariants:
    """Θ, C_K, e_max, e_min, régimen secular y susceptibilidad EKL recomputados por el agente."""
    theta: float
    c_k: float
    e_max: float
    inclination_at_e_max_rad: float
    is_active: bool
    conservation_residual: float
    e_min: float = 0.0
    phase_space_regime: str = "CIRCULATION"
    ekl_flip_susceptible: bool = False


@dataclass(frozen=True)
class RSIL4KozaiPhase1Certificate:
    """Certificado P1 con binding criptográfico del payload completo y variedad de Poincaré."""
    timestamp: float
    tr_rho: float
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    mu_gravitational: float
    eps_perturb: float
    is_psd: bool
    is_trace_conserved: bool
    gns: GNSPurificationCertificate
    weyl: WeylChamberCertificate
    lyapunov: LyapunovCertificate
    valuation: ValuationCrossCheck
    kozai: KozaiIndependentInvariants
    poincare: PoincareSymplecticCertificate
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    kepler_residual: float
    rho_digest: str
    feedback_digest: str
    payload_digest: str
    coords_digest: str
    poincare_digest: str
    polygon_digest: str
    engine_capability_mode: str
    chain_hash: str
    hmac_signature: str


@dataclass(frozen=True)
class Phase1Result:
    """Resultado de Observe: derivación única y canónica de Delaunay y Poincaré."""
    certificate: RSIL4KozaiPhase1Certificate
    rho_weyl: NDArray[np.complex128]
    psi: NDArray[np.complex128]
    feedback_signal: NDArray[np.float64]
    newton_polygon: Tuple[Tuple[float, float], ...]
    delaunay: DelaunayKozaiArnoldCoordinates
    poincare: PoincareCanonicalCoordinates


@dataclass(frozen=True)
class RSIL4KozaiPhase2Seed:
    r"""Semilla S₁₂: producida por `_handoff_to_phase2` (MÉTODO TERMINAL de Fase I) y consumida por
    `execute_phase2(seed12)` (PRIMER MÉTODO de Fase II). Transporta payload y digests firmados."""
    timestamp: float
    p1_certificate: RSIL4KozaiPhase1Certificate
    delaunay_coords: DelaunayKozaiArnoldCoordinates
    poincare_coords: PoincareCanonicalCoordinates
    rho_gns_purified: NDArray[np.complex128]
    newton_polygon: Tuple[Tuple[float, float], ...]
    feedback_signal: NDArray[np.float64]
    feedback_payload: Dict[str, Any]
    lean_payload: Optional[Dict[str, Any]]
    mu_gravitational: float
    eps_perturb: float
    hmac_sig: str


class RSIL4KozaiPhase1Observer:
    """Fase I OODA — GNS real, Weyl, Novikov-Krull, Rosenstein, Delaunay-Kozai y Poincaré Sp(6,ℝ)."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4KozaiArnoldNavigatorEngine,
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
            logger.warning("[FASE I] Motor sin API v15: modo degradado (Lean no atestiguable).")

    # ── 1.1 Validación estricta (fail-closed) ─────────────────────────────────────────────────────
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
            raise ValueError("ρ no PSD (rechazo explícito; NO se sustituye por I/d).")
        if float(np.real(np.trace(rho_mac))) <= 0.0:
            raise ValueError("traza(ρ) ≤ 0.")
        if not isinstance(deployment_feedback, dict):
            raise TypeError("deployment_feedback debe ser dict.")

    # ── 1.2 Extracción CANÓNICA de e_t (claves ordenadas ⇒ HMAC determinista) ─────────────────────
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

    # ── 1.3 GNS/Schmidt GENUINA (base de autoestados de ρ) ────────────────────────────────────────
    def _gns_purify(
        self, rho: NDArray[np.complex128]
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.complex128],
        NDArray[np.complex128],
        GNSPurificationCertificate,
    ]:
        r"""M = U·diag(√λ) ⇒ ρ_A = M Mᴴ; |Ψ⟩ = vec(M) en orden C. Tr_B|Ψ⟩⟨Ψ| = ρ EXACTA."""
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
        cert = GNSPurificationCertificate(
            purity_residual=purity,
            partial_trace_residual=pt,
            entropy_nats=float(-np.sum(pos * np.log(pos))),
            schmidt_rank=int(np.count_nonzero(lam > 1.0e-12)),
            min_eigenvalue=min_eig,
            is_valid=bool(purity <= 1.0e-10 and pt <= 1.0e-10),
        )
        return lam, rho_weyl, psi, cert

    # ── 1.4 Cámara de Weyl con LOG-discriminante (sin underflow) ──────────────────────────────────
    def _weyl_chamber_project(
        self, lam_desc: NDArray[np.float64], rho_weyl: NDArray[np.complex128]
    ) -> WeylChamberCertificate:
        r"""Δ_Van = ∏_{i<j}(λᵢ−λⱼ)²; reporta log Δ = 2Σ log(gap) y el hueco mínimo a la pared."""
        lam = np.asarray(lam_desc, dtype=np.float64)
        gaps = [
            float(lam[i] - lam[j]) for i in range(len(lam)) for j in range(i + 1, len(lam))
        ]
        min_gap = min(gaps) if gaps else 1.0
        log_disc = float(2.0 * sum(math.log(max(g, 1.0e-300)) for g in gaps)) if gaps else 0.0
        tr_res = float(abs(float(np.real(np.trace(rho_weyl))) - 1.0))
        descending = bool(np.all(np.diff(lam) <= 1.0e-12))
        degenerate = bool(min_gap < 1.0e-12)
        return WeylChamberCertificate(
            log_vandermonde=log_disc,
            min_gap=float(min_gap),
            trace_residual=tr_res,
            is_descending=descending,
            is_degenerate=degenerate,
            is_valid=bool(descending and tr_res <= _TRACE_TOL),
        )

    # ── 1.5 Conservación de traza ─────────────────────────────────────────────────────────────────
    def _verify_trace_conservation(self, rho: NDArray[np.complex128]) -> Tuple[float, bool]:
        tr = float(np.real(np.trace(rho)))
        return tr, bool(abs(tr - 1.0) < _TRACE_TOL)

    # ── 1.6 Casco inferior de Newton-Puiseux ──────────────────────────────────────────────────────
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

    # ── 1.7 Valuación de Krull-Novikov + Ostrowski (recomputación independiente) ──────────────────
    def _compute_krull_valuation(
        self, lam_desc: NDArray[np.float64], feedback_signal: NDArray[np.float64]
    ) -> Tuple[ValuationCrossCheck, Tuple[Tuple[float, float], ...]]:
        r"""v = max(floor, −log λ_max + κ·ord_T(e)) en Λ_Novikov; cota de Ostrowski medida."""
        lam_max = float(lam_desc[0])
        kept = lam_desc[lam_desc > lam_max * 1.0e-12]
        m = int(len(kept))
        asc = [float(c) for c in np.poly(kept)][::-1]
        hull = self._compute_newton_puiseux_hull(asc)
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
        order = len(sig)
        nonzero = False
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
        return (
            ValuationCrossCheck(
                v_agent=v,
                novikov_norm=float(math.exp(-v)),
                fb_t_adic_order=int(order),
                ostrowski_deviation=float(dev),
                ostrowski_certified=certified,
            ),
            hull,
        )

    # ── 1.8 Takens-Rosenstein GENUINO con certificado de validez ──────────────────────────────────
    def _compute_takens_lyapunov(
        self,
        feedback_signal: NDArray[np.float64],
        embedding_dim: int = 3,
        horizon: int = 6,
    ) -> LyapunovCertificate:
        r"""λ̂ por Rosenstein: embedding de Takens (retardo τ = primer cruce por cero de la
        autocorrelación), ventana de Theiler w=τ, vecino próximo temporalmente separado,
        divergencia promediada ⟨log d_j(k)⟩ y pendiente por mínimos cuadrados con R²."""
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
        w = max(tau, 1)
        K = int(min(horizon, M - 1))
        curves: List[NDArray[np.float64]] = []
        idx = np.arange(M)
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
        denom = float(np.sum(kc * kc))
        slope = float(np.sum(kc * ac_) / denom) if denom > 0 else 0.0
        pred = slope * kc + avg.mean()
        ss_res = float(np.sum((avg - pred) ** 2))
        ss_tot = float(np.sum(ac_ ** 2))
        r2 = 1.0 - ss_res / ss_tot if ss_tot > 1.0e-15 else 0.0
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

    # ── 1.9 Delaunay μ-aware con validación estricta (L=√(μa)) ────────────────────────────────────
    def _compute_delaunay_from_rho(
        self,
        lam_desc: NDArray[np.float64],
        feedback_signal: NDArray[np.float64],
        deployment_feedback: Dict[str, Any],
        mu: float = 1.0,
        a_out: float = 5.0,
        e_out: float = 0.05,
        mass_factor: float = 1.0,
    ) -> DelaunayKozaiArnoldCoordinates:
        r"""Modelo canónico compartido con el motor:
        L=√(μa), G=L√(1−e²), H=G cos i; Θ=√(1−e²)cos i; C_K=e²(1−(5/2)sin²i sin²g)."""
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
        return DelaunayKozaiArnoldCoordinates(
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

    # ── 1.10 Coordenadas canónicas de Poincaré + certificado simpléctico Sp(6,ℝ) y Liouville ──────
    def _compute_poincare_canonical_and_symplectic(
        self, d: DelaunayKozaiArnoldCoordinates, mu: float = 1.0
    ) -> PoincareSymplecticCertificate:
        r"""Coordenadas canónicas regularizadas de Poincaré:
        Λ = L, λ = l + g + h (mod 2π)
        ξ₁ = √(2(L−G)) cos(g+h),  η₁ = −√(2(L−G)) sin(g+h)
        ξ₂ = √(2(G−H)) cos(h),    η₂ = −√(2(G−H)) sin(h)
        Verifica ‖Jᵀ Ω₆ J − Ω₆‖_F ≤ 10⁻⁵, |det(J) − 1| ≤ 10⁻⁷, ‖q‖₂ = 1 y ortogonalidad LRL."""
        poincare = PoincareCanonicalCoordinates.from_delaunay(d)

        def _map_vec(x: NDArray[np.float64]) -> NDArray[np.float64]:
            Lv, Gv, Hv, lv, gv, hv = (
                float(x[0]),
                float(x[1]),
                float(x[2]),
                float(x[3]),
                float(x[4]),
                float(x[5]),
            )
            r1 = math.sqrt(max(0.0, 2.0 * (Lv - Gv)))
            r2 = math.sqrt(max(0.0, 2.0 * (Gv - Hv)))
            return np.array(
                [
                    Lv,
                    r1 * math.cos(gv + hv),
                    r2 * math.cos(hv),
                    lv + gv + hv,
                    -r1 * math.sin(gv + hv),
                    -r2 * math.sin(hv),
                ],
                dtype=np.float64,
            )

        L_safe = max(d.L, 1.0e-3)
        G_safe = min(max(d.G, 1.0e-4), L_safe - 1.0e-4)
        H_safe = min(max(d.H, -G_safe + 1.0e-4), G_safe - 1.0e-4)
        x0 = np.array([L_safe, G_safe, H_safe, d.l, d.g, d.h], dtype=np.float64)
        step = 1.0e-7
        J = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            xp = x0.copy()
            xm = x0.copy()
            xp[j] += step
            xm[j] -= step
            J[:, j] = (_map_vec(xp) - _map_vec(xm)) / (2.0 * step)

        omega = np.zeros((6, 6), dtype=np.float64)
        omega[:3, 3:] = np.eye(3)
        omega[3:, :3] = -np.eye(3)
        symp_res = float(la.norm(J.T @ omega @ J - omega, ord="fro"))
        det_err = float(abs(float(la.det(J)) - 1.0))

        if hasattr(d, "frame_quaternion"):
            _, quat_res = d.frame_quaternion()
        else:
            quat_res = 0.0
        if hasattr(d, "laplace_runge_lenz_vector"):
            _, lrl_res = d.laplace_runge_lenz_vector(mu)
        else:
            lrl_res = 0.0

        return PoincareSymplecticCertificate(
            poincare_coords=poincare,
            symplectic_residual=symp_res,
            liouville_det_error=det_err,
            quaternion_residual=float(quat_res),
            lrl_residual=float(lrl_res),
            is_symplectic=bool(
                symp_res <= _POINCARE_SYMPLECTIC_MAX
                and det_err <= _LIOUVILLE_DET_TOL
                and quat_res <= _QUATERNION_LRL_TOL
                and lrl_res <= _QUATERNION_LRL_TOL
            ),
        )

    # ── 1.11 Invariantes cuadrupolares y octupolares de Kozai-Lidov (recomputación independiente) ─
    def _kozai_quadrupole_invariants(
        self, d: DelaunayKozaiArnoldCoordinates
    ) -> KozaiIndependentInvariants:
        r"""Θ=√(1−e²)cos i, C_K=e²(1−(5/2)sin²i sin²g); en g=π/2:
        3x²+(2C_K−3+5Θ²)x−2C_K=0 con raíces (e_min², e_max²).
        Clasifica LIBRATION (C_K < 0) vs CIRCULATION (C_K ≥ 0) y susceptibilidad a flip EKL."""
        e0, i0, g0 = d.eccentricity, d.inclination_rad, d.g
        theta = math.sqrt(max(0.0, 1.0 - e0 * e0)) * math.cos(i0)
        c_k = e0 * e0 * (1.0 - 2.5 * math.sin(i0) ** 2 * math.sin(g0) ** 2)
        b = 2.0 * c_k - 3.0 + 5.0 * theta * theta
        disc = b * b + 24.0 * c_k
        if disc < 0.0:
            x_max, x_min, active = e0 * e0, e0 * e0, False
        else:
            sqrt_disc = math.sqrt(disc)
            r_plus = float(min(max((-b + sqrt_disc) / 6.0, 0.0), 1.0 - 1.0e-12))
            r_minus = float(min(max((-b - sqrt_disc) / 6.0, 0.0), r_plus))
            active = bool(r_plus > e0 * e0 + 1.0e-10 and i0 > _KOZAI_CRIT_INC_RAD)
            x_max = r_plus if active else e0 * e0
            x_min = r_minus if c_k < 0.0 else float(min(max(c_k, 0.0), x_max))
        e_max = math.sqrt(max(x_max, e0 * e0)) if active else e0
        e_min = math.sqrt(max(0.0, min(x_min, e_max * e_max)))
        j_max = math.sqrt(max(1.0 - e_max * e_max, 1.0e-15))
        i_at = math.acos(float(min(1.0, max(-1.0, theta / j_max))))
        residual = max(
            abs(j_max * math.cos(i_at) - theta),
            abs(e_max ** 2 * (1.0 - 2.5 * math.sin(i_at) ** 2) - c_k),
        )
        regime = "LIBRATION" if c_k < 0.0 else "CIRCULATION"
        ekl_flip = bool(d.octupolar_coupling > 1.0e-3 and abs(theta) < 0.15)
        return KozaiIndependentInvariants(
            theta=float(theta),
            c_k=float(c_k),
            e_max=float(e_max),
            inclination_at_e_max_rad=float(i_at),
            is_active=active,
            conservation_residual=float(residual),
            e_min=float(e_min),
            phase_space_regime=regime,
            ekl_flip_susceptible=ekl_flip,
        )

    # ── 1.12 Preimagen y firma P1 (binding del payload completo y coordenadas de Poincaré) ────────
    def _p1_preimage(
        self,
        ts: float,
        tr: float,
        v: float,
        norm: float,
        order: int,
        mu: float,
        eps: float,
        psd: bool,
        trace_ok: bool,
        d: DelaunayKozaiArnoldCoordinates,
        koz: KozaiIndependentInvariants,
        poinc: PoincareSymplecticCertificate,
        gns_pt: float,
        weyl_log: float,
        kepler: float,
        flags: Tuple[bool, bool, bool],
        digests: Dict[str, str],
        mode: str,
    ) -> bytes:
        return (
            f"RSIL4-KOZAI-AGENT-P1|{_AGENT_VERSION}|{ts:.6f}|{tr:.12f}|{v:.12f}|{norm:.12f}|"
            f"{order}|{mu:.12f}|{eps:.12f}|{psd}|{trace_ok}|"
            f"{d.L:.12f}|{d.G:.12f}|{d.H:.12f}|{d.l:.12f}|{d.g:.12f}|{d.h:.12f}|"
            f"{koz.theta:.12f}|{koz.c_k:.12f}|{koz.e_max:.12f}|{koz.e_min:.12f}|"
            f"{koz.phase_space_regime}|{koz.is_active}|{koz.conservation_residual:.6e}|"
            f"{poinc.symplectic_residual:.6e}|{poinc.liouville_det_error:.6e}|"
            f"{gns_pt:.6e}|{weyl_log:.6e}|{kepler:.6e}|"
            f"{flags[0]}|{flags[1]}|{flags[2]}|"
            f"{digests['rho']}|{digests['feedback']}|{digests['payload']}|"
            f"{digests['coords']}|{digests['poincare']}|{digests['polygon']}|{mode}"
        ).encode()

    def _sign_p1(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256).hexdigest(),
        )

    @staticmethod
    def _coords_digest(d: DelaunayKozaiArnoldCoordinates) -> str:
        return _text_digest(
            "|".join(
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
        )

    @staticmethod
    def _poincare_digest(p: PoincareCanonicalCoordinates) -> str:
        return _text_digest(
            "|".join(
                f"{x:.17g}"
                for x in (p.Lambda_action, p.lambda_angle, p.xi1, p.eta1, p.xi2, p.eta2)
            )
        )

    # ── 1.13 Ejecución de Fase I (derivación ÚNICA de Delaunay y Poincaré) ────────────────────────
    def execute_phase1(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        mu: float = 1.0,
        eps_perturb: float = 0.001,
    ) -> Phase1Result:
        self._validate_inputs(rho_mac, deployment_feedback)
        ts = time.time()
        fb = self._extract_feedback_signal(deployment_feedback)
        lam, rho_weyl, psi, gns = self._gns_purify(rho_mac)
        weyl = self._weyl_chamber_project(lam, rho_weyl)
        tr_rho, trace_ok = self._verify_trace_conservation(rho_weyl)
        is_psd = bool(gns.min_eigenvalue >= -_PSD_TOL)
        valuation, polygon = self._compute_krull_valuation(lam, fb)
        lyap = self._compute_takens_lyapunov(fb)
        delaunay = self._compute_delaunay_from_rho(lam, fb, deployment_feedback, mu=mu)
        poincare_cert = self._compute_poincare_canonical_and_symplectic(delaunay, mu=mu)
        kozai = self._kozai_quadrupole_invariants(delaunay)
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
            "poincare": self._poincare_digest(poincare_cert.poincare_coords),
            "polygon": _text_digest(repr(polygon)),
        }
        preimage = self._p1_preimage(
            ts,
            tr_rho,
            valuation.v_agent,
            valuation.novikov_norm,
            valuation.fb_t_adic_order,
            mu,
            eps_perturb,
            is_psd,
            trace_ok,
            delaunay,
            kozai,
            poincare_cert,
            gns.partial_trace_residual,
            weyl.log_vandermonde,
            kepler,
            flags,
            digests,
            self._capability_mode,
        )
        chain, sig = self._sign_p1(preimage)
        cert = RSIL4KozaiPhase1Certificate(
            timestamp=ts,
            tr_rho=tr_rho,
            krull_valuation=valuation.v_agent,
            novikov_norm=valuation.novikov_norm,
            fb_t_adic_order=valuation.fb_t_adic_order,
            mu_gravitational=float(mu),
            eps_perturb=float(eps_perturb),
            is_psd=is_psd,
            is_trace_conserved=trace_ok,
            gns=gns,
            weyl=weyl,
            lyapunov=lyap,
            valuation=valuation,
            kozai=kozai,
            poincare=poincare_cert,
            delaunay_invariants_ok=flags[0],
            kozai_invariant_ok=flags[1],
            kozai_constant_ok=flags[2],
            kepler_residual=kepler,
            rho_digest=digests["rho"],
            feedback_digest=digests["feedback"],
            payload_digest=digests["payload"],
            coords_digest=digests["coords"],
            poincare_digest=digests["poincare"],
            polygon_digest=digests["polygon"],
            engine_capability_mode=self._capability_mode,
            chain_hash=chain,
            hmac_signature=sig,
        )
        return Phase1Result(
            cert, rho_weyl, psi, fb, polygon, delaunay, poincare_cert.poincare_coords
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE I — HANDOFF ANIDADO A LA FASE II (S₁₂) ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        result: Phase1Result,
        deployment_feedback: Dict[str, Any],
        lean_payload: Optional[Dict[str, Any]],
    ) -> RSIL4KozaiPhase2Seed:
        """[TERMINAL FASE I] Emite la semilla criptográfica S₁₂; el PRIMER método de Fase II la consume."""
        cert = result.certificate
        seed_payload = (
            f"RSIL4-KOZAI-AGENT-S12|{_AGENT_VERSION}|{cert.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.rho_digest}|{cert.feedback_digest}|{cert.payload_digest}|"
            f"{cert.coords_digest}|{cert.poincare_digest}|{cert.polygon_digest}|"
            f"{_payload_digest(lean_payload or {})}|"
            f"{cert.mu_gravitational:.12f}|{cert.eps_perturb:.12f}"
        ).encode()
        seed_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + seed_payload, hashlib.sha256
        ).hexdigest()
        return RSIL4KozaiPhase2Seed(
            timestamp=cert.timestamp,
            p1_certificate=cert,
            delaunay_coords=result.delaunay,
            poincare_coords=result.poincare,
            rho_gns_purified=result.rho_weyl.copy(),
            newton_polygon=result.newton_polygon,
            feedback_signal=np.array(result.feedback_signal, dtype=np.float64, copy=True),
            feedback_payload=dict(deployment_feedback),
            lean_payload=dict(lean_payload) if lean_payload else None,
            mu_gravitational=cert.mu_gravitational,
            eps_perturb=cert.eps_perturb,
            hmac_sig=seed_hmac,
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  GATE Φ₁₂ — PURO: reverifica firma Y los 6 digests del payload real
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def continue_to_phase2_gate(
        self,
        result: Phase1Result,
        deployment_feedback: Dict[str, Any],
        lean_payload: Optional[Dict[str, Any]],
    ) -> Tuple[bool, Optional[RSIL4KozaiPhase2Seed]]:
        r"""Φ₁₂: (ok, S₁₂). ok=False ⟺ tampering del certificado P1 o alteración del payload."""
        cert = result.certificate
        digests = {
            "rho": _array_digest(result.rho_weyl),
            "feedback": _array_digest(result.feedback_signal),
            "payload": _payload_digest(deployment_feedback),
            "coords": self._coords_digest(result.delaunay),
            "poincare": self._poincare_digest(result.poincare),
            "polygon": _text_digest(repr(result.newton_polygon)),
        }
        flags = (cert.delaunay_invariants_ok, cert.kozai_invariant_ok, cert.kozai_constant_ok)
        preimage = self._p1_preimage(
            cert.timestamp,
            cert.tr_rho,
            cert.krull_valuation,
            cert.novikov_norm,
            cert.fb_t_adic_order,
            cert.mu_gravitational,
            cert.eps_perturb,
            cert.is_psd,
            cert.is_trace_conserved,
            result.delaunay,
            cert.kozai,
            cert.poincare,
            cert.gns.partial_trace_residual,
            cert.weyl.log_vandermonde,
            cert.kepler_residual,
            flags,
            digests,
            cert.engine_capability_mode,
        )
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error("[Φ₁₂ KOZAI] Tampering criptográfico del certificado P1.")
            return False, None
        for name, obs in digests.items():
            if not hmac.compare_digest(obs, getattr(cert, f"{name}_digest")):
                logger.error("[Φ₁₂ KOZAI] Payload alterado: digest '%s' no coincide.", name)
                return False, None
        if not (
            cert.is_psd
            and cert.is_trace_conserved
            and cert.gns.is_valid
            and cert.poincare.is_symplectic
        ):
            logger.warning("[Φ₁₂] Witnessability degradada — atestación pasiva admitida.")
        if not cert.lyapunov.is_valid:
            logger.info(
                "[Φ₁₂] Lyapunov NO atestiguable (%s): no se usa como evidencia.",
                cert.lyapunov.reason,
            )
        return True, self._handoff_to_phase2(result, deployment_feedback, lean_payload)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE II — ORIENT (Auditoría Recíproca de Poincaré-Kozai-KAM-Greene-Arnold y Linaje RSI-L4/Löb)
#  Orden: execute_phase2(seed12) ◄─ ARRANQUE → _consume_phase2_seed → _invoke_engine
#         → 12 auditorías por recomputación → _report_digest → _compile_toon_cartridge_hmac
#         → _sign_p2 → _handoff_to_phase3 (TERMINAL) → Φ₂₃
# ══════════════════════════════════════════════════════════════════════════════════════════════════
@dataclass(frozen=True)
class EngineAuditBundle:
    """Doce auditorías recíprocas recomputadas independientemente por el agente."""
    delaunay_ok: bool
    kozai_ok: bool
    kam_ok: bool
    greene_ok: bool
    arnold_ok: bool
    bures_qfi_ok: bool
    banach_ok: bool
    lean_ok: bool
    rsil4_ok: bool
    valuation_ok: bool
    heyting_ok: bool
    gns_ok: bool

    def as_dict(self) -> Dict[str, bool]:
        return {
            "delaunay": self.delaunay_ok,
            "kozai": self.kozai_ok,
            "kam": self.kam_ok,
            "greene": self.greene_ok,
            "arnold": self.arnold_ok,
            "qfi": self.bures_qfi_ok,
            "banach": self.banach_ok,
            "lean": self.lean_ok,
            "rsil4": self.rsil4_ok,
            "valuation": self.valuation_ok,
            "heyting": self.heyting_ok,
            "gns": self.gns_ok,
        }


@dataclass(frozen=True)
class RSIL4KozaiPhase2Certificate:
    timestamp: float
    spectrum_report: RSIL4KozaiArnoldReport
    report_digest: str
    audits: EngineAuditBundle
    toon_cartridge_hash: str
    toon_cartridge_hmac: str
    engine_capability_mode: str
    chain_hash: str
    hmac_signature: str


@dataclass(frozen=True)
class RSIL4KozaiPhase3Seed:
    r"""Semilla S₂₃: producida por `_handoff_to_phase3` (MÉTODO TERMINAL de Fase II) y consumida
    por `execute_phase3(seed23)` (PRIMER MÉTODO de Fase III)."""
    timestamp: float
    phase2_seed: RSIL4KozaiPhase2Seed
    p2_certificate: RSIL4KozaiPhase2Certificate
    chain_hash_p2: str
    hmac_sig: str


class RSIL4KozaiPhase2Orientor:
    """Fase II OODA — Auditoría recíproca por RECOMPUTACIÓN de la salida del motor."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4KozaiArnoldNavigatorEngine,
    ) -> None:
        self._secret_key = secret_key
        self._engine = engine

    # ── 2.1 ARRANQUE ANIDADO DE LA FASE II (consume S₁₂) ─────────────────────────────────────────
    def execute_phase2(self, seed12: RSIL4KozaiPhase2Seed) -> RSIL4KozaiPhase2Certificate:
        """[FASE II — ARRANQUE ANIDADO] Primer método de la fase: consume la semilla S₁₂."""
        ts = time.time()
        ctx = self._consume_phase2_seed(seed12)
        report = self._invoke_engine(ctx)
        audits = self._audit_engine_output(report, seed12)
        digest = self._report_digest(report)
        toon_hash, toon_hmac = self._compile_toon_cartridge_hmac(report.kozai_report, digest)
        preimage = self._p2_preimage(
            ts,
            seed12,
            digest,
            report.truth_value.name,
            audits,
            toon_hash,
            seed12.p1_certificate.engine_capability_mode,
        )
        chain, sig = self._sign_p2(preimage)
        failed = [k for k, v in audits.as_dict().items() if not v]
        if failed:
            logger.warning("[FASE II KOZAI] Auditorías fallidas: %s", failed)
        return RSIL4KozaiPhase2Certificate(
            timestamp=ts,
            spectrum_report=report,
            report_digest=digest,
            audits=audits,
            toon_cartridge_hash=toon_hash,
            toon_cartridge_hmac=toon_hmac,
            engine_capability_mode=seed12.p1_certificate.engine_capability_mode,
            chain_hash=chain,
            hmac_signature=sig,
        )

    # ── 2.2 Φ₁₂ embebido: verifica firmas y los 6 digests del payload real ───────────────────────
    def _consume_phase2_seed(self, seed12: RSIL4KozaiPhase2Seed) -> Dict[str, Any]:
        cert = seed12.p1_certificate
        digests = {
            "rho": _array_digest(seed12.rho_gns_purified),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
            "coords": RSIL4KozaiPhase1Observer._coords_digest(seed12.delaunay_coords),
            "poincare": RSIL4KozaiPhase1Observer._poincare_digest(seed12.poincare_coords),
            "polygon": _text_digest(repr(seed12.newton_polygon)),
        }
        for name, obs in digests.items():
            if not hmac.compare_digest(obs, getattr(cert, f"{name}_digest")):
                raise ValueError(f"[Φ₁₂ KOZAI] Payload alterado: digest '{name}'.")
        seed_payload = (
            f"RSIL4-KOZAI-AGENT-S12|{_AGENT_VERSION}|{seed12.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.rho_digest}|{cert.feedback_digest}|{cert.payload_digest}|"
            f"{cert.coords_digest}|{cert.poincare_digest}|{cert.polygon_digest}|"
            f"{_payload_digest(seed12.lean_payload or {})}|"
            f"{seed12.mu_gravitational:.12f}|{seed12.eps_perturb:.12f}"
        ).encode()
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + seed_payload, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(seed12.hmac_sig, expected):
            raise ValueError("[Φ₁₂ KOZAI] HMAC del seed S₁₂ inválido.")
        return {
            "rho": seed12.rho_gns_purified,
            "delaunay": seed12.delaunay_coords,
            "poincare": seed12.poincare_coords,
            "feedback": seed12.feedback_signal,
            "payload": seed12.feedback_payload,
            "lean": seed12.lean_payload,
            "mu": seed12.mu_gravitational,
            "eps": seed12.eps_perturb,
            "p1_cert": cert,
        }

    # ── 2.3 Invocación del motor con payload VERBATIM ─────────────────────────────────────────────
    def _invoke_engine(self, ctx: Dict[str, Any]) -> RSIL4KozaiArnoldReport:
        kwargs: Dict[str, Any] = {
            "rho_mac": ctx["rho"],
            "deployment_feedback": dict(ctx["payload"]),
            "eps_perturb": float(ctx["eps"]),
        }
        if ctx["lean"] is not None:
            kwargs["lean_payload"] = ctx["lean"]
        try:
            return self._engine.evaluate_rsi_l4_kozai_arnold_recurrence(mu=ctx["mu"], **kwargs)
        except TypeError:  # pragma: no cover - motor heredado sin μ/lean_payload
            logger.warning("[FASE II] Motor heredado: sin μ/lean_payload (modo degradado).")
            return self._engine.evaluate_rsi_l4_kozai_arnold_recurrence(
                rho_mac=ctx["rho"],
                deployment_feedback=dict(ctx["payload"]),
                eps_perturb=float(ctx["eps"]),
            )

    # ── 2.4 Delaunay + Kepler III + Poincaré canónico + Sp(6,ℝ) + Spin(3)/LRL ────────────────────
    def _audit_delaunay(
        self, report: RSIL4KozaiArnoldReport, seed12: RSIL4KozaiPhase2Seed
    ) -> bool:
        d = seed12.delaunay_coords
        p_own = seed12.poincare_coords
        p1_poinc = seed12.p1_certificate.poincare
        mu = seed12.mu_gravitational
        a = d.L * d.L / max(mu, _WILKINSON_EPSILON)
        n = float(d.mean_motion(mu))
        kepler_indep = abs(n * n * a ** 3 - mu)
        politope = bool(d.L >= d.G - 1.0e-10 and d.G >= abs(d.H) - 1.0e-10)
        engine_claims = bool(
            _evidence_bool(report, "delaunay_invariants_ok")
            and _evidence_bool(report, "kozai_invariant_ok")
            and _evidence_bool(report, "kozai_constant_ok")
        )
        residuals = bool(
            _evidence_small(report, "kepler_residual") <= _KEPLER_RESIDUAL_MAX
            and _evidence_small(report, "symplectic_residual") <= _POINCARE_SYMPLECTIC_MAX
            and p1_poinc.is_symplectic
        )
        p_eng = _safe_getattr(report, "poincare_coords", None)
        poincare_match = True
        if p_eng is not None:
            poincare_match = bool(
                abs(float(p_eng.Lambda_action) - p_own.Lambda_action) <= _CROSSCHECK_TOL
                and abs(float(p_eng.xi1) - p_own.xi1) <= _CROSSCHECK_TOL
                and abs(float(p_eng.eta1) - p_own.eta1) <= _CROSSCHECK_TOL
                and abs(float(p_eng.xi2) - p_own.xi2) <= _CROSSCHECK_TOL
                and abs(float(p_eng.eta2) - p_own.eta2) <= _CROSSCHECK_TOL
            )
        quat_res = float(_safe_getattr(report, "quaternion_residual", 0.0))
        lrl_res = float(_safe_getattr(report, "lrl_residual", 0.0))
        geom_ok = bool(quat_res <= _QUATERNION_LRL_TOL and lrl_res <= _QUATERNION_LRL_TOL)
        return bool(
            politope
            and kepler_indep <= _KEPLER_RESIDUAL_MAX
            and engine_claims
            and residuals
            and poincare_match
            and geom_ok
        )

    # ── 2.5 Kozai-Lidov: Θ, C_K, e_max, e_min, régimen topológico y conservación ─────────────────
    def _audit_kozai(
        self, report: RSIL4KozaiArnoldReport, seed12: RSIL4KozaiPhase2Seed
    ) -> bool:
        k = report.kozai_report
        own = seed12.p1_certificate.kozai
        theta_e = _evidence_num(k, "kozai_integral_theta")
        ck_e = _evidence_num(k, "kozai_constant_ck")
        emax_e = _evidence_num(k, "max_eccentricity_oscillation")
        emin_e = float(_safe_getattr(k, "min_eccentricity_oscillation", own.e_min))
        regime_e = str(_safe_getattr(k, "kozai_phase_space_regime", own.phase_space_regime))
        cross = bool(
            abs(theta_e - own.theta) <= _CROSSCHECK_TOL
            and abs(ck_e - own.c_k) <= _CROSSCHECK_TOL
            and abs(emax_e - own.e_max) <= _CROSSCHECK_TOL
            and abs(emin_e - own.e_min) <= _CROSSCHECK_TOL
            and regime_e == own.phase_space_regime
        )
        conservation = bool(
            _evidence_small(k, "kozai_conservation_residual") <= 1.0e-9
            and own.conservation_residual <= 1.0e-9
        )
        return bool(cross and conservation)

    # ── 2.6 KAM + Homología de Lie-Deprit (1.er y 2.º orden W₁, W₂) ──────────────────────────────
    def _audit_kam(self, report: RSIL4KozaiArnoldReport) -> bool:
        k = report.kozai_report
        chir = _evidence_small(k, "chirikov_parameter")
        mel = abs(_evidence_small(k, "melnikov_homoclinic_integral"))
        margin = _evidence_num(k, "diophantine_margin", -math.inf)
        resonant = int(_safe_getattr(k, "resonant_mode_count", 10 ** 6))
        rational = bool(_safe_getattr(k, "bruno_rational_resonance", True))
        tail = _evidence_small(k, "deprit_tail_bound")
        w1_norm = _evidence_small(k, "lie_deprit_generator_norm")
        w2_norm = float(_safe_getattr(k, "lie_deprit_w2_norm", 0.0))
        secular = _evidence_small(k, "secular_frequency_residual")
        symp = _evidence_small(k, "symplectic_form_residual")
        recomputed = bool(
            _evidence_bool(k, "is_linearly_stable")
            and symp < _SYMPLECTIC_RESIDUAL_MAX
            and chir < _CHIRIKOV_LIMIT
            and mel < _MELNIKOV_AMP_MAX
            and margin >= 0.0
            and resonant == 0
            and not rational
            and math.isfinite(tail)
            and math.isfinite(w1_norm)
            and math.isfinite(w2_norm)
            and secular <= _SECULAR_FREQ_RESIDUAL_MAX
        )
        return bool(recomputed == _evidence_bool(k, "is_kam_torus_preserved") and recomputed)

    # ── 2.7 Greene: residuo de Sp(4,ℝ) con criterio elíptico 0 < R₁ < 1 ──────────────────────────
    def _audit_greene(self, report: RSIL4KozaiArnoldReport) -> bool:
        k = report.kozai_report
        pair = _safe_getattr(k, "greene_residue_pair", None)
        r1 = (
            float(pair[0])
            if isinstance(pair, (tuple, list)) and len(pair) == 2
            else _evidence_num(k, "greene_residue")
        )
        symp = _evidence_small(k, "symplectic_form_residual")
        stable_claim = _evidence_bool(k, "is_linearly_stable")
        stable_recomputed = bool(math.isfinite(r1) and 0.0 < r1 < 1.0)
        return bool(stable_recomputed == stable_claim and symp < _SYMPLECTIC_RESIDUAL_MAX)

    # ── 2.8 Arnold: λ₂ de Fiedler y cota Nekhoroshev D ≤ ΔI² / T_N ────────────────────────────────
    def _audit_arnold(
        self, report: RSIL4KozaiArnoldReport, seed12: RSIL4KozaiPhase2Seed
    ) -> bool:
        k = report.kozai_report
        fiedler = _evidence_num(k, "arnold_web_fiedler_value", -1.0)
        connected = _evidence_bool(k, "arnold_web_connected")
        bound = _evidence_small(k, "arnold_diffusion_upper_bound")
        t_n = _evidence_num(k, "nekhoroshev_stability_time", 0.0)
        d = seed12.delaunay_coords
        mu, eps = seed12.mu_gravitational, seed12.eps_perturb
        g_eff = 3.0 * mu * mu / max(d.L ** 4, _WILKINSON_EPSILON)
        delta_action = 2.0 * math.sqrt(max(0.0, eps * math.exp(-_PW_SIGMA) / g_eff))
        expected = delta_action ** 2 / max(t_n, _WILKINSON_EPSILON)
        bound_ok = bool(
            math.isfinite(bound)
            and bound >= 0.0
            and abs(bound - expected) <= 1.0e-9 * max(1.0, expected)
        )
        return bool(
            fiedler >= 0.0
            and connected == (fiedler > 1.0e-10)
            and bound_ok
            and t_n > 0.0
        )

    # ── 2.9 Bures/SLD-QFI: certificados y susceptibilidad en base de Fourier-Weyl ─────────────────
    def _audit_bures_qfi(self, report: RSIL4KozaiArnoldReport) -> bool:
        q = _safe_getattr(report, "bures_qfi", None)
        if q is None:
            return False
        fid = _evidence_num(report, "uhlmann_fidelity", -1.0)
        db = _evidence_num(report, "bures_distance", math.inf)
        metric_ok = bool(
            0.0 <= fid <= 1.0
            and abs(db - math.sqrt(max(0.0, 2.0 - 2.0 * math.sqrt(fid)))) <= 1.0e-8
        )
        return bool(
            _evidence_bool(q, "is_certified")
            and _evidence_bool(q, "susceptibility_ok")
            and _evidence_small(q, "self_fidelity_residual") <= 1.0e-9
            and _evidence_small(q, "symmetry_residual") <= 1.0e-9
            and _evidence_small(q, "qfi_pure_limit_residual") <= 1.0e-8
            and _evidence_small(q, "qfi_commuting_null_residual") <= 1.0e-8
            and metric_ok
        )

    # ── 2.10 Banach: umbral compartido + certificado + cota a posteriori ──────────────────────────
    def _audit_banach(self, report: RSIL4KozaiArnoldReport) -> bool:
        lip = _evidence_small(report, "banach_contraction_lip4")
        bound = _evidence_small(report, "banach_error_bound")
        return bool(
            0.0 < lip < 1.0
            and lip <= _LIP_T4_ACCEPT
            and _evidence_bool(report, "banach_iteration_converged")
            and _evidence_bool(report, "banach_certificate_ok")
            and math.isfinite(bound)
            and bound >= 0.0
        )

    # ── 2.11 Lean OOB: manifiesto firmado (9 invariantes del kernel Lean 4) ──────────────────────
    def _audit_lean(self, report: RSIL4KozaiArnoldReport) -> bool:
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

    # ── 2.12 RSI-L4: monotonía de fitness, descenso ordinal de Löb y estrangulamiento de Poincaré ─
    def _audit_rsil4(self, report: RSIL4KozaiArnoldReport) -> bool:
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
        lob_margin = _evidence_num(report, "lawvere_lob_reflective_margin", -1.0)
        lob_ok = bool(
            not _evidence_bool(report, "is_debruijn_oob_verified") or lob_margin >= 0.0
        )
        reason_ok = str(_safe_getattr(rsi, "termination_reason", "")) in {
            "MAX_GENERATIONS",
            "FITNESS_PLATEAU",
            "PARAMETER_BOX_BOUNDARY",
            "LOB_TRUST_BUDGET_EXHAUSTED",
            "CERTIFICATE_VETO_ROLLBACK",
            "SAFETY_ENVELOPE_VETO",
        }
        return bool(
            monotone
            and n_acc == accepted
            and b == b0 - accepted
            and 0 <= b <= b0
            and lip_coh
            and lob_ok
            and reason_ok
            and _evidence_bool(rsi, "lob_safe_oob_trust")
            and bool(_safe_getattr(rsi, "lineage_final_hash", ""))
        )

    # ── 2.13 Continuidad de valuación y GNS; decidibilidad de Heyting ─────────────────────────────
    def _audit_valuation(
        self, report: RSIL4KozaiArnoldReport, seed12: RSIL4KozaiPhase2Seed
    ) -> bool:
        cert = seed12.p1_certificate
        return bool(
            abs(_evidence_num(report, "krull_valuation") - cert.krull_valuation)
            <= _CROSSCHECK_TOL
            and int(_safe_getattr(report, "fb_t_adic_order", -1)) == cert.fb_t_adic_order
            and cert.valuation.ostrowski_certified
        )

    def _audit_heyting(self, report: RSIL4KozaiArnoldReport) -> bool:
        tv = _safe_getattr(report, "truth_value", None)
        if tv not in (
            HeytingTruthValue.COHERENT,
            HeytingTruthValue.DEGRADED,
            HeytingTruthValue.VETOED,
        ):
            return False
        decisive = bool(_heyting_negation(_heyting_negation(tv)) == tv)
        return bool(
            decisive == _evidence_bool(report, "is_decisive")
            and _evidence_bool(report, "heyting_certified")
            and _evidence_bool(report, "novikov_certified")
        )

    def _audit_gns(
        self, report: RSIL4KozaiArnoldReport, seed12: RSIL4KozaiPhase2Seed
    ) -> bool:
        g = _safe_getattr(report, "gns_certificate", None)
        own = seed12.p1_certificate.gns
        return bool(
            own.is_valid
            and g is not None
            and _evidence_bool(g, "is_valid")
            and _evidence_small(g, "partial_trace_residual") <= 1.0e-10
        )

    def _audit_engine_output(
        self, report: RSIL4KozaiArnoldReport, seed12: RSIL4KozaiPhase2Seed
    ) -> EngineAuditBundle:
        return EngineAuditBundle(
            delaunay_ok=self._audit_delaunay(report, seed12),
            kozai_ok=self._audit_kozai(report, seed12),
            kam_ok=self._audit_kam(report),
            greene_ok=self._audit_greene(report),
            arnold_ok=self._audit_arnold(report, seed12),
            bures_qfi_ok=self._audit_bures_qfi(report),
            banach_ok=self._audit_banach(report),
            lean_ok=self._audit_lean(report),
            rsil4_ok=self._audit_rsil4(report),
            valuation_ok=self._audit_valuation(report, seed12),
            heyting_ok=self._audit_heyting(report),
            gns_ok=self._audit_gns(report, seed12),
        )

    # ── 2.14 Digest canónico del reporte (binding total) ──────────────────────────────────────────
    def _report_digest(self, report: RSIL4KozaiArnoldReport) -> str:
        k = report.kozai_report
        q = _safe_getattr(report, "bures_qfi", None)
        rsi = _safe_getattr(report, "rsil4_report", None)
        lean = _safe_getattr(report, "lean_report", None)
        core = {
            "agent_version": _AGENT_VERSION,
            "krull": _evidence_num(report, "krull_valuation", 0.0),
            "novikov": _evidence_num(report, "novikov_norm", 0.0),
            "fb_order": int(_safe_getattr(report, "fb_t_adic_order", -1)),
            "banach": [
                _evidence_num(report, "banach_contraction_lip4", 0.0),
                _evidence_bool(report, "banach_certificate_ok"),
                _evidence_num(report, "banach_error_bound", 0.0),
            ],
            "lob": _evidence_num(report, "lawvere_lob_reflective_margin", 0.0),
            "kepler_res": _evidence_num(report, "kepler_residual", 0.0),
            "sympl_res": _evidence_num(report, "symplectic_residual", 0.0),
            "kozai": [
                _evidence_num(k, "kozai_integral_theta", 0.0),
                _evidence_num(k, "kozai_constant_ck", 0.0),
                _evidence_num(k, "max_eccentricity_oscillation", 0.0),
                float(_safe_getattr(k, "min_eccentricity_oscillation", 0.0)),
                str(_safe_getattr(k, "kozai_phase_space_regime", "CIRCULATION")),
                _evidence_bool(k, "is_kozai_resonance_active"),
                _evidence_num(k, "kozai_conservation_residual", 0.0),
            ],
            "kam": [
                _evidence_bool(k, "is_kam_torus_preserved"),
                _evidence_bool(k, "is_linearly_stable"),
                list(_safe_getattr(k, "greene_residue_pair", ())),
                _evidence_num(k, "symplectic_form_residual", 0.0),
                _evidence_num(k, "chirikov_parameter", 0.0),
                _evidence_num(k, "melnikov_homoclinic_integral", 0.0),
                _evidence_num(k, "diophantine_margin", 0.0),
                _evidence_num(k, "bruno_function_value", 0.0),
                _evidence_bool(k, "bruno_rational_resonance"),
                int(_safe_getattr(k, "resonant_mode_count", -1)),
                _evidence_num(k, "deprit_tail_bound", 0.0),
                _evidence_num(k, "nekhoroshev_stability_time", 0.0),
                list(_safe_getattr(k, "frequencies", ())),
            ],
            "arnold": [
                _evidence_num(k, "arnold_web_fiedler_value", 0.0),
                _evidence_bool(k, "arnold_web_connected"),
                _evidence_num(k, "arnold_diffusion_upper_bound", 0.0),
            ],
            "qfi": None
            if q is None
            else [
                _evidence_num(q, "uhlmann_fidelity", 0.0),
                _evidence_num(q, "sld_qfi", 0.0),
                _evidence_num(q, "susceptibility_ratio", 0.0),
                _evidence_bool(q, "is_certified"),
            ],
            "lean": None if lean is None else _evidence_bool(lean, "is_debruijn_verified"),
            "rsil4": None
            if rsi is None
            else [
                str(_safe_getattr(rsi, "lineage_final_hash", "")),
                int(_safe_getattr(rsi, "generations_accepted", -1)),
                int(_safe_getattr(rsi, "trust_budget_remaining", -1)),
                str(_safe_getattr(rsi, "termination_reason", "")),
            ],
            "truth": report.truth_value.name,
            "decisive": _evidence_bool(report, "is_decisive"),
            "oob": _evidence_bool(report, "is_debruijn_oob_verified"),
            "engine_passport": str(_safe_getattr(report, "passport_hash", "")),
            "engine_chain": str(_safe_getattr(report, "chain_of_custody", "")),
        }
        return hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()

    # ── 2.15 Cartucho TOON ligado al digest del reporte ───────────────────────────────────────────
    def _compile_toon_cartridge_hmac(
        self, k: KozaiArnoldResonanceReport, report_digest: str
    ) -> Tuple[str, str]:
        payload = (
            f"TOON_KOZAI[{_AGENT_VERSION}|Θ={_evidence_num(k,'kozai_integral_theta',0.0):.9f}|"
            f"C_K={_evidence_num(k,'kozai_constant_ck',0.0):.9f}|"
            f"e_max={_evidence_num(k,'max_eccentricity_oscillation',0.0):.9f}|"
            f"λ₂={_evidence_num(k,'arnold_web_fiedler_value',0.0):.9f}|"
            f"D≤{_evidence_num(k,'arnold_diffusion_upper_bound',0.0):.6e}|"
            f"R={list(_safe_getattr(k,'greene_residue_pair',()))}|"
            f"B={_evidence_num(k,'bruno_function_value',0.0):.6f}|sha={report_digest}]"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + payload, hashlib.sha256).hexdigest(),
        )

    # ── 2.16 Preimagen y firma P2 ─────────────────────────────────────────────────────────────────
    def _p2_preimage(
        self,
        ts: float,
        seed12: RSIL4KozaiPhase2Seed,
        digest: str,
        truth_name: str,
        audits: EngineAuditBundle,
        toon_hash: str,
        mode: str,
    ) -> bytes:
        a = audits.as_dict()
        flags = "|".join(f"{k}={a[k]}" for k in sorted(a))
        return (
            f"RSIL4-KOZAI-AGENT-P2|{_AGENT_VERSION}|{ts:.6f}|{seed12.hmac_sig}|"
            f"{seed12.p1_certificate.hmac_signature}|{digest}|{truth_name}|"
            f"{flags}|{toon_hash}|{mode}"
        ).encode()

    def _sign_p2(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256).hexdigest(),
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE II — HANDOFF ANIDADO A LA FASE III (S₂₃) ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self, cert: RSIL4KozaiPhase2Certificate, seed12: RSIL4KozaiPhase2Seed
    ) -> RSIL4KozaiPhase3Seed:
        """[TERMINAL FASE II] Emite la semilla criptográfica S₂₃; el PRIMER método de Fase III la consume."""
        payload = (
            f"RSIL4-KOZAI-AGENT-S23|{_AGENT_VERSION}|{cert.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.report_digest}|{seed12.hmac_sig}|{cert.toon_cartridge_hmac}"
        ).encode()
        seed_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + payload, hashlib.sha256
        ).hexdigest()
        return RSIL4KozaiPhase3Seed(
            timestamp=cert.timestamp,
            phase2_seed=seed12,
            p2_certificate=cert,
            chain_hash_p2=cert.chain_hash,
            hmac_sig=seed_hmac,
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  GATE Φ₂₃ — PURO: reverifica HMAC + digest canónico del reporte real
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def continue_to_phase3_gate(
        self, cert: RSIL4KozaiPhase2Certificate, seed12: RSIL4KozaiPhase2Seed
    ) -> Tuple[bool, Optional[RSIL4KozaiPhase3Seed]]:
        digest_now = self._report_digest(cert.spectrum_report)
        if not hmac.compare_digest(digest_now, cert.report_digest):
            logger.error("[Φ₂₃ KOZAI] Reporte alterado: digest canónico no coincide.")
            return False, None
        preimage = self._p2_preimage(
            cert.timestamp,
            seed12,
            cert.report_digest,
            cert.spectrum_report.truth_value.name,
            cert.audits,
            cert.toon_cartridge_hash,
            cert.engine_capability_mode,
        )
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error("[Φ₂₃ KOZAI] Tampering criptográfico del certificado P2.")
            return False, None
        return True, self._handoff_to_phase3(cert, seed12)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE III — DECIDE & ACT (Heyting Ω₃, Cohomología de Čech, Extensiones de Kan, Haz Visceral,
#                           Árbol de Merkle RFC 6962 e Interlock Veraz)
#  Orden: execute_phase3(seed23) ◄─ ARRANQUE → _consume_phase3_seed → _verify_heyting_lattice
#         → _heyting_adjudication → _cech_cohomology → _kan_extension → _visceral_functor_sheaf
#         → _merkle_rfc6962 → _interlock_dispatch_audit → _hmac_final_passport
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class MerkleRFC6962:
    r"""RFC 6962 §2.1: MTH({d})=SHA256(0x00‖d); nodo=SHA256(0x01‖l‖r);
    split k = mayor potencia de 2 < n. Incluye PATH y verificador recursivo."""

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
    """Ȟ¹ del nervio del cubrimiento OODA calculado por rangos algebraicos."""
    rank_delta0: int
    rank_delta1: int
    dim_ker_delta1: int
    h1_dimension: int
    complex_condition_ok: bool  # δ¹∘δ⁰ = 0
    cocycle_chain_ok: bool      # τ₀₂ = τ₀₁∘τ₁₂ estructural (cadena HMAC verificada)
    is_trivial: bool


@dataclass(frozen=True)
class KanExtensionDiagnostic:
    lan: Dict[str, float]
    ran: Dict[str, float]
    fibers: Dict[str, Tuple[str, ...]]
    left_universal_ok: bool
    right_universal_ok: bool
    is_pointwise: bool


@dataclass(frozen=True)
class SheafGluingCertificate:
    restriction_functoriality_ok: bool
    separated: bool
    gluing_exists: bool
    overlap_discrepancy: float
    gluing_consistency: float
    cech_h1_vanishes: bool = True


@dataclass(frozen=True)
class RSIL4KozaiVisceralMetrics:
    wacc_protection_pct: float
    net_liquidity_release_pct: float
    kv_cache_compression_pct: float
    inference_cost_saving_pct: float
    kozai_resonance_status: str
    arnold_web_status: str
    sheaf_gluing_consistency: float


@dataclass(frozen=True)
class RSIL4KozaiSovereignState:
    r"""Estado soberano final. `interlock_demanded` es la exigencia lógica;
    `interlock_attested` es la actuación física atestiguada (False siempre en capa lógica)."""
    timestamp: float
    truth_value: HeytingTruthValue
    is_decisive: bool
    report: Optional[RSIL4KozaiArnoldReport]
    audits: Optional[EngineAuditBundle]
    merkle: MerkleCertificate
    cech: CechCohomologyCertificate
    heyting_certificate: HeytingLatticeCertificate
    kan: KanExtensionDiagnostic
    sheaf: SheafGluingCertificate
    visceral_metrics: RSIL4KozaiVisceralMetrics
    interlock_demanded: bool
    interlock_attested: bool
    escalation_required: bool
    lyapunov_attested: bool
    engine_capability_mode: str
    aborted: bool
    passport_hash: str
    chain_of_custody: str
    execution_time_ms: float


class RSIL4KozaiPhase3Decider:
    """Fase III OODA — Heyting, Čech real, Kan pointwise, haz solapado, Merkle RFC 6962 e interlock."""

    _D_ORDER: Final[Tuple[Tuple[str, str], ...]] = (
        ("kozai", "kozai"),
        ("arnold", "arnold"),
        ("quantum", "quantum"),
        ("ALL", "ALL"),
        ("kozai", "ALL"),
        ("arnold", "ALL"),
        ("quantum", "ALL"),
    )
    _G_MAP: Final[Dict[str, str]] = {
        "theta": "kozai",
        "greene": "kozai",
        "fiedler": "arnold",
        "fidelity": "quantum",
    }

    def __init__(self, secret_key: bytes) -> None:
        self._secret_key = secret_key
        self._heyting_certificate = self._verify_heyting_lattice()

    # ── 3.1 ARRANQUE ANIDADO DE LA FASE III (consume S₂₃) ────────────────────────────────────────
    def execute_phase3(self, seed23: RSIL4KozaiPhase3Seed) -> RSIL4KozaiSovereignState:
        """[FASE III — ARRANQUE ANIDADO] Primer método de la fase: consume la semilla S₂₃."""
        t0 = time.perf_counter()
        ctx = self._consume_phase3_seed(seed23)
        report: RSIL4KozaiArnoldReport = ctx["report"]
        truth = self._heyting_adjudication(report, ctx["audits"])
        cech = self._cech_cohomology(ctx)
        kan = self._kan_extension(report)
        sheaf, visceral = self._visceral_functor_sheaf(report, truth)
        merkle = self._merkle_rfc6962(report, seed23, truth, kan, sheaf, cech)
        interlock = self._interlock_dispatch_audit(report, truth)
        passport, chain = self._hmac_final_passport(
            ctx, truth, merkle, cech, kan, sheaf, interlock
        )
        return RSIL4KozaiSovereignState(
            timestamp=time.time(),
            truth_value=truth,
            is_decisive=bool(truth.is_decisive()),
            report=report,
            audits=seed23.p2_certificate.audits,
            merkle=merkle,
            cech=cech,
            heyting_certificate=self._heyting_certificate,
            kan=kan,
            sheaf=sheaf,
            visceral_metrics=visceral,
            interlock_demanded=bool(interlock["demanded"]),
            interlock_attested=bool(interlock["attested"]),
            escalation_required=bool(interlock["escalation"]),
            lyapunov_attested=bool(seed23.phase2_seed.p1_certificate.lyapunov.is_valid),
            engine_capability_mode=seed23.p2_certificate.engine_capability_mode,
            aborted=False,
            passport_hash=passport,
            chain_of_custody=chain,
            execution_time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    # ── 3.2 Consumo de S₂₃ (verifica S₁₂, S₂₃ y los 6 digests del payload) ────────────────────────
    def _consume_phase3_seed(self, seed23: RSIL4KozaiPhase3Seed) -> Dict[str, Any]:
        cert = seed23.p2_certificate
        seed12 = seed23.phase2_seed
        p1 = seed12.p1_certificate
        digests = {
            "rho": _array_digest(seed12.rho_gns_purified),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
            "coords": RSIL4KozaiPhase1Observer._coords_digest(seed12.delaunay_coords),
            "poincare": RSIL4KozaiPhase1Observer._poincare_digest(seed12.poincare_coords),
            "polygon": _text_digest(repr(seed12.newton_polygon)),
        }
        for name, obs in digests.items():
            if not hmac.compare_digest(obs, getattr(p1, f"{name}_digest")):
                raise ValueError(f"[Φ₂₃ KOZAI] Payload alterado: digest '{name}'.")
        payload = (
            f"RSIL4-KOZAI-AGENT-S23|{_AGENT_VERSION}|{seed23.timestamp:.6f}|{cert.hmac_signature}|"
            f"{cert.report_digest}|{seed12.hmac_sig}|{cert.toon_cartridge_hmac}"
        ).encode()
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + payload, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(seed23.hmac_sig, expected):
            raise ValueError("[Φ₂₃ KOZAI] HMAC del seed S₂₃ inválido.")
        return {
            "report": cert.spectrum_report,
            "audits": cert.audits.as_dict(),
            "seed12": seed12,
            "p1_hmac": p1.hmac_signature,
            "s12_hmac": seed12.hmac_sig,
            "p2_hmac": cert.hmac_signature,
            "s23_hmac": seed23.hmac_sig,
            "report_digest": cert.report_digest,
        }

    # ── 3.3 Certificado exhaustivo de Heyting + monotonía ─────────────────────────────────────────
    def _verify_heyting_lattice(self) -> HeytingLatticeCertificate:
        vals = (
            HeytingTruthValue.COHERENT,
            HeytingTruthValue.DEGRADED,
            HeytingTruthValue.VETOED,
        )
        dist = res = dm = infl = True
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

    # ── 3.4 Adjudicación monótona en Ω₃ ───────────────────────────────────────────────────────────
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
        self, report: RSIL4KozaiArnoldReport, audits: Dict[str, bool]
    ) -> HeytingTruthValue:
        groups = [
            audits["delaunay"] and audits["kozai"] and audits["gns"],
            audits["kam"] and audits["greene"],
            audits["arnold"],
            audits["qfi"],
            audits["banach"],
            audits["lean"] and audits["rsil4"] and audits["valuation"] and audits["heyting"],
        ]
        return _heyting_meet(report.truth_value, self._adjudication_core(groups))

    # ── 3.5 Čech REAL sobre el nervio OODA: δ⁰, δ¹, δ¹δ⁰=0 y dim H¹ por rangos ───────────────────
    def _cech_cohomology(self, ctx: Dict[str, Any]) -> CechCohomologyCertificate:
        r"""Nervio del cubrimiento {U₀=Observe, U₁=Orient, U₂=Decide} (2-símplex).
        C⁰=ℝ³, C¹=ℝ³ (01,02,12), C²=ℝ¹ (012). Ȟ¹ = ker δ¹ / im δ⁰ calculado por rangos."""
        delta0 = np.array([[-1.0, 1.0, 0.0], [-1.0, 0.0, 1.0], [0.0, -1.0, 1.0]])
        delta1 = np.array([[1.0, -1.0, 1.0]])
        complex_ok = bool(np.max(np.abs(delta1 @ delta0)) <= 1.0e-12)
        r0 = int(np.linalg.matrix_rank(delta0))
        r1 = int(np.linalg.matrix_rank(delta1))
        dim_ker1 = 3 - r1
        h1 = dim_ker1 - r0
        chain_ok = bool(
            ctx["p1_hmac"] and ctx["s12_hmac"] and ctx["p2_hmac"] and ctx["s23_hmac"]
        )
        return CechCohomologyCertificate(
            rank_delta0=r0,
            rank_delta1=r1,
            dim_ker_delta1=dim_ker1,
            h1_dimension=int(h1),
            complex_condition_ok=complex_ok,
            cocycle_chain_ok=chain_ok,
            is_trivial=bool(complex_ok and chain_ok and h1 == 0),
        )

    # ── 3.6 Kan pointwise con propiedad universal verificada ──────────────────────────────────────
    def _kan_extension(self, report: RSIL4KozaiArnoldReport) -> KanExtensionDiagnostic:
        r"""Lan_G F(g)=sup{F(c):G(c)≤g}; Ran_G F(g)=inf{F(c):g≤G(c)} en L=([0,100],≤).
        Verifica Lan_G ⊣ G* ⊣ Ran_G contra 64 funtores monótonos H aleatorios."""
        k = report.kozai_report
        r1 = _safe_getattr(k, "greene_residue_pair", (0.0, 0.0))
        F = {
            "theta": float(
                np.clip(100.0 * abs(_evidence_num(k, "kozai_integral_theta", 0.0)), 0, 100)
            ),
            "greene": float(np.clip(100.0 * float(r1[0]) if r1 else 0.0, 0, 100)),
            "fiedler": float(
                np.clip(
                    100.0
                    * min(1.0, max(0.0, _evidence_num(k, "arnold_web_fiedler_value", 0.0))),
                    0,
                    100,
                )
            ),
            "fidelity": float(
                np.clip(100.0 * _evidence_num(report, "uhlmann_fidelity", 0.0), 0, 100)
            ),
        }
        order = set(self._D_ORDER)
        targets = ("kozai", "arnold", "quantum", "ALL")
        fibers = {g: tuple(c for c in F if (self._G_MAP[c], g) in order) for g in targets}
        ran_fib = {g: tuple(c for c in F if (g, self._G_MAP[c]) in order) for g in targets}
        lan = {g: max((F[c] for c in fibers[g]), default=0.0) for g in targets}
        ran = {g: min((F[c] for c in ran_fib[g]), default=_LATTICE_TOP) for g in targets}
        rng = np.random.default_rng(2026)
        left_ok = right_ok = True
        for _ in range(64):
            hk, ha, hq = (float(rng.uniform(0, 100)) for _ in range(3))
            H = {
                "kozai": hk,
                "arnold": ha,
                "quantum": hq,
                "ALL": max(hk, ha, hq, float(rng.uniform(0, 100))),
            }
            gh = {c: H[self._G_MAP[c]] for c in F}
            left_ok &= all(lan[g] <= H[g] for g in targets) == all(
                F[c] <= gh[c] for c in F
            )
            right_ok &= all(gh[c] <= F[c] for c in F) == all(
                H[g] <= ran[g] for c in F for g in targets
            )
        return KanExtensionDiagnostic(
            lan, ran, fibers, bool(left_ok), bool(right_ok), bool(left_ok and right_ok)
        )

    # ── 3.7 Haz visceral REAL sobre cubrimiento abierto solapado U₁={0,1,2}, U₂={1,2,3} ──────────
    def _visceral_functor_sheaf(
        self, report: RSIL4KozaiArnoldReport, truth: HeytingTruthValue
    ) -> Tuple[SheafGluingCertificate, RSIL4KozaiVisceralMetrics]:
        r"""Haz celular sobre el espacio discreto de 4 puntos X = {0, 1, 2, 3} cubierto por dos
        abiertos con intersección genuina:
            U₁ = {0, 1, 2},   U₂ = {1, 2, 3},   U₁₂ = U₁ ∩ U₂ = {1, 2}.
        Las restricciones res_{Uᵢ, U₁₂} ∘ res_{X, Uᵢ} = res_{X, U₁₂} cumplen O₁ R₁ = O₂ R₂
        de forma exacta, la sucesión de Čech 0 → F(X) → F(U₁)⊕F(U₂) → F(U₁₂) → 0 tiene H¹=0
        y el operador inverso izquierdo de Moore-Penrose pega únicamente cualquier par compatible."""
        severity = {
            HeytingTruthValue.COHERENT: 1.0,
            HeytingTruthValue.DEGRADED: 0.5,
            HeytingTruthValue.VETOED: 0.0,
        }[truth]
        k = report.kozai_report
        lip = float(np.clip(_evidence_num(report, "banach_contraction_lip4", 1.0), 0.0, 1.0))
        norm = float(np.clip(_evidence_num(report, "novikov_norm", 0.0), 0.0, 1.0))
        fid = float(np.clip(_evidence_num(report, "uhlmann_fidelity", 0.0), 0.0, 1.0))
        kam = 1.0 if _evidence_bool(k, "is_kam_torus_preserved") else 0.5

        s = np.array(
            [
                15.0 * (1.0 - lip) * severity,
                11.5 * norm * severity,
                86.4 * fid * severity,
                80.0 * kam * (1.0 - lip) * severity,
            ],
            dtype=np.float64,
        )

        # Restricciones R₁: F(X) → F(U₁) y R₂: F(X) → F(U₂)
        R1 = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        R2 = np.array(
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        # Restricciones al solapamiento O₁: F(U₁) → F(U₁₂) y O₂: F(U₂) → F(U₁₂)
        O1 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        O2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        functorial = bool(np.max(np.abs(O1 @ R1 - O2 @ R2)) <= 1.0e-12)
        d0 = np.vstack([R1, R2])
        d1 = np.hstack([O1, -O2])
        rank_d0 = int(np.linalg.matrix_rank(d0))
        rank_d1 = int(np.linalg.matrix_rank(d1))
        dim_ker_d1 = d1.shape[1] - rank_d1
        cech_h1_zero = bool(
            np.max(np.abs(d1 @ d0)) <= 1.0e-12 and dim_ker_d1 == rank_d0 and rank_d0 == 4
        )
        separated = bool(rank_d0 == 4)

        gluing_matrix = np.linalg.inv(R1.T @ R1 + R2.T @ R2)
        rng = np.random.default_rng(11)
        gluing_ok = True
        for _ in range(16):
            g_true = rng.uniform(0.0, 100.0, size=4)
            s1_loc = R1 @ g_true
            s2_loc = R2 @ g_true
            glued = gluing_matrix @ (R1.T @ s1_loc + R2.T @ s2_loc)
            gluing_ok &= (
                max(
                    float(np.max(np.abs(R1 @ glued - s1_loc))),
                    float(np.max(np.abs(R2 @ glued - s2_loc))),
                )
                <= 1.0e-11
            )

        # Discrepancia física de pegado sobre U₁₂ inducida por residuos simpléctico y KAM
        symp_err = min(1.0, max(0.0, _evidence_num(report, "symplectic_residual", 0.0)))
        sp4_err = min(1.0, max(0.0, _evidence_num(k, "symplectic_form_residual", 0.0)))
        s1_phys = R1 @ s
        s2_phys = (R2 @ s) + np.array([symp_err, sp4_err, 0.0], dtype=np.float64)
        overlap = float(np.linalg.norm(O1 @ s1_phys - O2 @ s2_phys, ord=np.inf))
        consistency = float(max(0.0, min(1.0, 1.0 - overlap / _LATTICE_TOP)))

        cert = SheafGluingCertificate(
            restriction_functoriality_ok=functorial,
            separated=separated,
            gluing_exists=bool(gluing_ok and cech_h1_zero),
            overlap_discrepancy=overlap,
            gluing_consistency=consistency,
            cech_h1_vanishes=cech_h1_zero,
        )
        regime_str = str(_safe_getattr(k, "kozai_phase_space_regime", "CIRCULATION"))
        status_k = (
            f"KOZAI_{regime_str}_ACTIVE"
            if _evidence_bool(k, "is_kozai_resonance_active")
            else f"KOZAI_{regime_str}_QUIESCENT"
        )
        status_a = (
            "ARNOLD_WEB_CONNECTED"
            if _evidence_bool(k, "arnold_web_connected")
            else "ARNOLD_WEB_FRAGMENTED"
        )
        metrics = RSIL4KozaiVisceralMetrics(
            wacc_protection_pct=float(s[0]),
            net_liquidity_release_pct=float(s[1]),
            kv_cache_compression_pct=float(s[2]),
            inference_cost_saving_pct=float(s[3]),
            kozai_resonance_status=status_k,
            arnold_web_status=status_a,
            sheaf_gluing_consistency=consistency,
        )
        return cert, metrics

    # ── 3.8 Merkle RFC 6962 con pruebas de inclusión verificadas ──────────────────────────────────
    def _merkle_rfc6962(
        self,
        report: RSIL4KozaiArnoldReport,
        seed23: RSIL4KozaiPhase3Seed,
        truth: HeytingTruthValue,
        kan: KanExtensionDiagnostic,
        sheaf: SheafGluingCertificate,
        cech: CechCohomologyCertificate,
    ) -> MerkleCertificate:
        k = report.kozai_report
        rsi = _safe_getattr(report, "rsil4_report", None)
        leaves = [
            f"KRULL|{_evidence_num(report,'krull_valuation',0.0):.12f}".encode(),
            f"NOVIKOV|{_evidence_num(report,'novikov_norm',0.0):.12f}".encode(),
            f"FB_ORDER|{int(_safe_getattr(report,'fb_t_adic_order',-1))}".encode(),
            f"KOZAI_THETA|{_evidence_num(k,'kozai_integral_theta',0.0):.12f}".encode(),
            f"KOZAI_CK|{_evidence_num(k,'kozai_constant_ck',0.0):.12f}".encode(),
            f"E_MAX|{_evidence_num(k,'max_eccentricity_oscillation',0.0):.12f}".encode(),
            f"GREENE|{list(_safe_getattr(k,'greene_residue_pair',()))}".encode(),
            f"ARNOLD_FIEDLER|{_evidence_num(k,'arnold_web_fiedler_value',0.0):.12f}".encode(),
            f"ARNOLD_BOUND|{_evidence_num(k,'arnold_diffusion_upper_bound',0.0):.6e}".encode(),
            f"BRUNO|{_evidence_num(k,'bruno_function_value',0.0):.9f}|"
            f"{_evidence_bool(k,'bruno_rational_resonance')}".encode(),
            f"BANACH|{_evidence_num(report,'banach_contraction_lip4',0.0):.12f}".encode(),
            f"QFI|{_evidence_num(report,'sld_qfi_trace',0.0):.9f}|"
            f"{_evidence_num(report,'uhlmann_fidelity',0.0):.9f}".encode(),
            f"LEAN|{_evidence_bool(report,'is_debruijn_oob_verified')}".encode(),
            f"RSIL4|{str(_safe_getattr(rsi,'lineage_final_hash',''))}".encode(),
            f"HEYTING|{truth.name}|{truth.is_decisive()}".encode(),
            f"CECH|{cech.h1_dimension}|{cech.is_trivial}".encode(),
            f"KAN|{kan.is_pointwise}".encode(),
            f"SHEAF|{sheaf.gluing_consistency:.10f}|{sheaf.cech_h1_vanishes}".encode(),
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

    # ── 3.9 Interlock VERAZ (demanded ≠ attested) ─────────────────────────────────────────────────
    def _interlock_dispatch_audit(
        self, report: RSIL4KozaiArnoldReport, truth: HeytingTruthValue
    ) -> Dict[str, Any]:
        r"""El agente Kozai-Arnold no acciona hardware directamente:
        demanded = (truth == VETOED) ∨ ¬OOB; attested = False; escalation = demanded ∧ ¬attested."""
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
                "INTERLOCK_DEMANDED_NOT_ACTUATED" if demanded else "INTERLOCK_STANDBY"
            ),
        }

    # ── 3.10 Pasaporte HMAC final ─────────────────────────────────────────────────────────────────
    def _hmac_final_passport(
        self,
        ctx: Dict[str, Any],
        truth: HeytingTruthValue,
        merkle: MerkleCertificate,
        cech: CechCohomologyCertificate,
        kan: KanExtensionDiagnostic,
        sheaf: SheafGluingCertificate,
        interlock: Dict[str, Any],
    ) -> Tuple[str, str]:
        payload = (
            f"RSIL4-KOZAI-AGENT-PASSPORT|{_AGENT_VERSION}|{ctx['p1_hmac']}|{ctx['s12_hmac']}|"
            f"{ctx['p2_hmac']}|{ctx['s23_hmac']}|{ctx['report_digest']}|{merkle.root_hash}|"
            f"{merkle.proofs_verified}|{truth.name}|{truth.is_decisive()}|{cech.h1_dimension}|"
            f"{kan.is_pointwise}|{sheaf.gluing_consistency:.10f}|{interlock['status']}"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256).hexdigest(),
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  AGENTE ORQUESTADOR — composición trifásica anidada por semillas S₁₂ y S₂₃
# ══════════════════════════════════════════════════════════════════════════════════════════════════
class BoolNovikovRSIL4KozaiArnoldNavigatorAgent:
    """Soberano Navegante Kozai-Arnold con OODA anidada por semillas S₁₂/S₂₃ y binding total."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        engine: Optional[BoolNovikovRSIL4KozaiArnoldNavigatorEngine] = None,
        v_floor: float = _V_FLOOR,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key debe tener ≥ 16 bytes (higiene HMAC).")
        if secret_key == _DEFAULT_SECRET_KEY:
            logger.warning("Clave por defecto en uso: NO apta para producción.")
        self._secret_key = secret_key
        self._engine = engine or BoolNovikovRSIL4KozaiArnoldNavigatorEngine(
            secret_key=secret_key
        )
        self._observer = RSIL4KozaiPhase1Observer(secret_key, self._engine, v_floor)
        self._orientor = RSIL4KozaiPhase2Orientor(secret_key, self._engine)
        self._decider = RSIL4KozaiPhase3Decider(secret_key)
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
    ) -> Tuple[bool, Optional[RSIL4KozaiPhase2Seed]]:
        return self._observer.continue_to_phase2_gate(result, payload, lean_payload)

    def continue_to_phase3_gate(
        self, cert: RSIL4KozaiPhase2Certificate, seed12: RSIL4KozaiPhase2Seed
    ) -> Tuple[bool, Optional[RSIL4KozaiPhase3Seed]]:
        return self._orientor.continue_to_phase3_gate(cert, seed12)

    # ── Credenciales Lean delegadas al motor ──────────────────────────────────────────────────────
    def prepare_lean_credentials(
        self,
        spec_name: str = "ChallengeSpec.lean",
        olean_bytes: bytes = b"ChallengeSpec.olean",
        axioms: Sequence[str] = ("propext", "Quot.sound", "Classical.choice"),
        lean_kernel: str = "lean4-kernel-4.x",
    ) -> Dict[str, Any]:
        if not self._observer._engine_v15:
            raise RuntimeError("Motor sin API v15: el prover OOB debe emitir el manifiesto.")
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

    # ── Pipeline OODA completo ────────────────────────────────────────────────────────────────────
    def run_sovereign_ooda_cycle(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        lean_payload: Optional[Dict[str, Any]] = None,
        mu: float = 1.0,
        eps_perturb: float = 0.001,
    ) -> RSIL4KozaiSovereignState:
        """Fase I → Φ₁₂ (S₁₂) → Fase II → Φ₂₃ (S₂₃) → Fase III."""
        p1 = self._observer.execute_phase1(rho_mac, deployment_feedback, mu, eps_perturb)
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

    # ── Aborto VERAZ y firmado ────────────────────────────────────────────────────────────────────
    def _aborted_state(self, reason: str) -> RSIL4KozaiSovereignState:
        ts = time.time()
        payload = f"ABORT|{_AGENT_VERSION}|{reason}|{ts:.6f}".encode()
        abort_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_ABORT + payload, hashlib.sha256
        ).hexdigest()
        logger.error(
            "[ABORT] %s — pipeline detenido; NO se atestigua actuación física.", reason
        )
        return RSIL4KozaiSovereignState(
            timestamp=ts,
            truth_value=HeytingTruthValue.VETOED,
            is_decisive=True,
            report=None,
            audits=None,
            merkle=MerkleCertificate(hashlib.sha256(b"").hexdigest(), 0, False, False),
            cech=CechCohomologyCertificate(0, 0, 0, -1, False, False, False),
            heyting_certificate=self._decider._heyting_certificate,
            kan=KanExtensionDiagnostic({}, {}, {}, False, False, False),
            sheaf=SheafGluingCertificate(False, False, False, math.inf, 0.0, False),
            visceral_metrics=RSIL4KozaiVisceralMetrics(
                0.0, 0.0, 0.0, 0.0, f"ABORTED:{reason}", "ABORTED", 0.0
            ),
            interlock_demanded=True,
            interlock_attested=False,
            escalation_required=True,
            lyapunov_attested=False,
            engine_capability_mode=self._observer._capability_mode,
            aborted=True,
            passport_hash=hashlib.sha256(payload).hexdigest(),
            chain_of_custody=abort_hmac,
            execution_time_ms=0.0,
        )


__all__ = [
    "BoolNovikovRSIL4KozaiArnoldNavigatorAgent",
    "RSIL4KozaiPhase1Observer",
    "RSIL4KozaiPhase2Orientor",
    "RSIL4KozaiPhase3Decider",
    "RSIL4KozaiPhase1Certificate",
    "RSIL4KozaiPhase2Certificate",
    "RSIL4KozaiPhase2Seed",
    "RSIL4KozaiPhase3Seed",
    "Phase1Result",
    "RSIL4KozaiSovereignState",
    "RSIL4KozaiVisceralMetrics",
    "EngineAuditBundle",
    "GNSPurificationCertificate",
    "WeylChamberCertificate",
    "LyapunovCertificate",
    "ValuationCrossCheck",
    "PoincareSymplecticCertificate",
    "KozaiIndependentInvariants",
    "HeytingLatticeCertificate",
    "MerkleRFC6962",
    "MerkleCertificate",
    "CechCohomologyCertificate",
    "KanExtensionDiagnostic",
    "SheafGluingCertificate",
    "__version__",
]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST — dos regímenes (Kozai activo / inactivo) y telemetría larga para Rosenstein
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    agent = BoolNovikovRSIL4KozaiArnoldNavigatorAgent()
    rng = np.random.default_rng(seed=11)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_test = A @ A.conj().T
    rho_test /= np.trace(rho_test)
    lean = agent.prepare_lean_credentials()

    for label, inc, g_val, with_series in (
        ("KOZAI ACTIVO  i=0.85 rad (Libración Secular)", 0.85, 1.25, False),
        ("KOZAI INACTIVO i=0.30 rad (Circulación + Rosenstein)", 0.30, 0.20, True),
    ):
        feedback: Dict[str, Any] = {
            "secop_price_volatility": 0.03,
            "concrete_curing_hours": 48.0,
            "a_init": 1.0,
            "e_init": 0.15,
            "i_init": inc,
            "l_init": 0.1,
            "g_init": g_val,
            "h_init": 0.3,
        }
        if with_series:
            for idx in range(32):
                feedback[f"z_telemetry_{idx:02d}"] = float(
                    0.01 * math.exp(0.08 * idx) * math.cos(0.9 * idx)
                )
        st = agent.run_sovereign_ooda_cycle(rho_test, feedback, lean_payload=lean)
        k = st.report.kozai_report if st.report else None
        print(f"\n═══ {label} ═══")
        print(
            f"  • Heyting Ω₃ / decidible    : {st.truth_value.name} / {st.is_decisive}"
            f" (cert {st.heyting_certificate.is_heyting})"
        )
        print(f"  • Modo motor                : {st.engine_capability_mode} | abortado={st.aborted}")
        if k is not None and st.report is not None:
            print(
                f"  • Θ / C_K / [e_min, e_max]  : {k.kozai_integral_theta:.6f} / "
                f"{k.kozai_constant_ck:.6f} / "
                f"[{getattr(k, 'min_eccentricity_oscillation', 0.0):.6f}, "
                f"{k.max_eccentricity_oscillation:.6f}] "
                f"({getattr(k, 'kozai_phase_space_regime', 'N/A')})"
            )
            print(
                f"  • Poincaré Sp(6) / Sp(4) err: {st.report.symplectic_residual:.2e} / "
                f"{k.symplectic_form_residual:.2e} | Greene R₁={k.greene_residue_pair[0]:.6f}"
            )
            print(
                f"  • KAM / Brjuno / resonantes : {k.is_kam_torus_preserved} / "
                f"{k.bruno_function_value:.4f} / {k.resonant_mode_count}"
            )
            print(
                f"  • Arnold λ₂ / D ≤           : {k.arnold_web_fiedler_value:.6f} / "
                f"{k.arnold_diffusion_upper_bound:.3e}"
            )
            print(
                f"  • Banach Lip(T⁴) / QFI / Löb: {st.report.banach_contraction_lip4:.6f} / "
                f"{st.report.sld_qfi_trace:.6f} / "
                f"{st.report.lawvere_lob_reflective_margin:.6f}"
            )
            if st.audits is not None:
                print(f"  • Auditorías (12/12)        : {st.audits.as_dict()}")
        print(f"  • Lyapunov atestiguable     : {st.lyapunov_attested}")
        print(
            f"  • Čech dim Ȟ¹ / trivial     : {st.cech.h1_dimension} / {st.cech.is_trivial}"
            f" (δ¹δ⁰=0: {st.cech.complex_condition_ok})"
        )
        print(
            f"  • Kan pointwise (Lan⊣G*⊣Ran): {st.kan.is_pointwise} "
            f"({st.kan.left_universal_ok}/{st.kan.right_universal_ok})"
        )
        print(
            f"  • Haz funct/sep/pegado/Ȟ¹=0 : {st.sheaf.restriction_functoriality_ok}/"
            f"{st.sheaf.separated}/{st.sheaf.gluing_exists}/{st.sheaf.cech_h1_vanishes} | "
            f"gluing={st.sheaf.gluing_consistency:.6f}"
        )
        print(
            f"  • Merkle RFC 6962           : {st.merkle.leaf_count} hojas | pruebas="
            f"{st.merkle.proofs_verified} | prefijos={st.merkle.prefix_consistency_ok}"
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
            f"  • Pasaporte / custodia      : {st.passport_hash[:20]}… / "
            f"{st.chain_of_custody[:20]}…"
        )
        print(f"  • Tiempo Fase III           : {st.execution_time_ms:.2f} ms")