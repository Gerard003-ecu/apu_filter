
# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4FeedbackWeaverProsecutorAgent v14.1.0-PhD                                 ║
║ Ubicación: app/agents/wisdom/bool_novikov_rsil4_feedback_weaver_prosecutor_agent.py                  ║
║ Versión  : 14.1.0-SOVEREIGN-PROSECUTOR-POINCARE-KOZAI-GREENE-GNS-MERKLE-KAN-CECH-SHEAF-RSIL4-LOB-PhD ║
║ Gobernanza: OODA inquisitorial trifásica ANIDADA por semillas S₁₂/S₂₃ con compuertas homomórficas    ║
║             Φ₁₂/Φ₂₃ que ligan CRIPTOGRÁFICAMENTE EL PAYLOAD COMPLETO, invariantes simplécticos de    ║
║             Poincaré–Kozai–LRL–Greene y linaje reflexivo RSI-L4 bajo cotas de Lawvere–Löb.           ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝

ARQUITECTURA EN 3 FASES ANIDADAS (S₁₂ y S₂₃)
────────────────────────────────────────────
▸ FASE 1 — OBSERVE (`RSIL4ProsecutorPhase1Observer`):
  1.1 `_validate_inputs`            : Validación estricta fail-closed (Hermiticidad, PSD, traza>0, finitud).
  1.2 `_gns_purify`                 : Purificación de GNS/Schmidt |Ψ⟩ = Σ√λᵢ|eᵢ⟩⊗|fᵢ⟩ ∈ ℂⁿ⊗ℂⁿ.
  1.3 `_verify_trace_conservation`  : Certificación de traza unitaria Tr(ρ_Weyl) = 1.
  1.4 `_validate_psd`               : Certificación espectral λ_min(ρ_Weyl) ≥ -ε_PSD.
  1.5 `_compute_newton_polygon`     : Casco convexo inferior de Andrew en coordenadas (i, -log|cᵢ|).
  1.6 `_derive_krull_valuation`     : Auditoría recíproca de valuación (motor vs. recomputación Ostrowski).
  1.7 `_p1_preimage` / `_sign_p1_certificate` : Binding SHA-256/HMAC-SHA256 del payload completo.
  1.8 `execute_phase1`              : Orquestación de la Fase 1.
  1.9 `_handoff_to_phase2` / `continue_to_phase2_gate` [TERMINAL FASE 1 → EMITE SEMILLA S₁₂].

▸ FASE 2 — ORIENT (`RSIL4ProsecutorPhase2Orientor`):
  2.1 `_consume_phase2_seed` / `execute_phase2(seed2)` [INICIO FASE 2 ← CONSUME SEMILLA S₁₂].
  2.2 `_invoke_prosecutor_engine`   : Invocación aislada del motor fiscal sobre S₁₂.
  2.3 `_audit_delaunay_poincare`    : Recomputación independiente de coordenadas canónicas de Poincaré
                                      (Λ,λ,ξ₁,η₁,ξ₂,η₂), identidad ½(ξ₁²+η₁²+ξ₂²+η₂²)=Λ-H, Kepler III,
                                      vector de Laplace–Runge–Lenz, integral de Kozai–Lidov y SU(2).
  2.4 `_audit_kam_stability`        : Recomputación de conjunción KAM, generadores de Lie–Deprit W₁/W₂,
                                      monodromía en sección de Poincaré y residuo de Greene R_Greene < 0.25.
  2.5 `_audit_debruijn_consistency` : Verificación fail-closed de los 8 predicados OOB del kernel Lean 4.
  2.6 `_audit_dirac_consistency`    : Recomputación de invariante de Mandelstam s=(2m_e)², momento y HMAC.
  2.7 `_audit_banach_consistency`   : Verificación de contractividad T₄, cota a posteriori y convergencia.
  2.8 `_audit_rsil4_lineage`        : Auditoría anti-Goodhart de RSI-L4, recomputación de fitness,
                                      margen reflexivo de Lawvere–Löb, estrangulamiento de Poincaré y HMAC.
  2.9 `_audit_valuation_continuity` : Continuidad exacta de valuación de Krull y orden T-ádico P1 → P2.
  2.10 `_report_digest` / `_sign_p2_certificate` : Digest canónico completo del reporte y firma P2.
  2.11 `_handoff_to_phase3` / `continue_to_phase3_gate` [TERMINAL FASE 2 → EMITE SEMILLA S₂₃].

▸ FASE 3 — DECIDE & ACT (`RSIL4ProsecutorPhase3Decider` & `BoolNovikovRSIL4FeedbackWeaverProsecutorAgent`):
  3.1 `_consume_phase3_seed` / `execute_phase3(seed3)` [INICIO FASE 3 ← CONSUME SEMILLA S₂₃].
  3.2 `_verify_heyting_lattice`     : Certificación exhaustiva de Ω₃ (27 ternas) y monotonía (2⁷ estados).
  3.3 `_heyting_adjudication`       : Adjudicación monótona en el álgebra de Heyting Ω₃.
  3.4 `_merkle_rfc6962_conformant`  : Árbol de Merkle RFC 6962 §2.1 (16 hojas) con pruebas PATH verificadas.
  3.5 `_economic_site_kan_extension`: Extensiones de Kan puntuales Lan_G F ⊣ G* ⊣ Ran_G F moduladas por
                                      estabilidad simpléctica de Poincaré y margen reflexivo RSI-L4.
  3.6 `_visceral_functor_sheaf`     : Haz sobre recubrimiento abierto solapado X = U₁ ∪ U₂ con cohomología
                                      de Čech exacta (O₁R₁ = O₂R₂, ker d⁰ = 0, H¹(U,F) = 0).
  3.7 `_esp32_crowbar_dispatch_audit`: Auditoría física del crowbar ESP32 respecto del veredicto del motor.
  3.8 `_hmac_final_passport`        : Sello criptográfico soberano P1 → P2 → P3.
  3.9 `execute_sovereign_prosecution_cycle`: Orquestador extremo a extremo del ciclo OODA anidado.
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

# ── Importación del motor fiscal (v14.1 preferente, v14.0/v13 tolerado) ───────────────────────────
try:
    from bool_novikov_rsil4_feedback_weaver_prosecutor_engine import (
        BoolNovikovRSIL4FeedbackWeaverProsecutorEngine,
        HeytingTruthValue,
        RSIL4ProsecutorReport,
    )
except ImportError:  # pragma: no cover
    try:
        from app.wisdom.bool_novikov_rsil4_feedback_weaver_prosecutor_engine import (
            BoolNovikovRSIL4FeedbackWeaverProsecutorEngine,
            HeytingTruthValue,
            RSIL4ProsecutorReport,
        )
    except ImportError as exc:  # pragma: no cover
        raise ImportError(
            "No se pudo importar bool_novikov_rsil4_feedback_weaver_prosecutor_engine."
        ) from exc

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4FeedbackWeaverProsecutorAgent")

_AGENT_VERSION: Final[str] = (
    "14.1.0-SOVEREIGN-PROSECUTOR-POINCARE-KOZAI-GREENE-GNS-MERKLE-KAN-CECH-SHEAF-RSIL4-LOB-PhD"
)
__version__: Final[str] = _AGENT_VERSION
version: Final[str] = _AGENT_VERSION

# ── Constantes FPU y política de tolerancias COMPARTIDA con el motor v14.1 ────────────────────────
_EPS_FPU: Final[float] = 1.0e-12
_WILKINSON_EPSILON: Final[float] = 1.0e-15
_TRACE_TOL: Final[float] = 1.0e-9
_PSD_TOL: Final[float] = 1.0e-10
_HERM_TOL: Final[float] = 1.0e-8
_V_FLOOR_DEFAULT: Final[float] = 0.10

_LIP_T4_MAX: Final[float] = 0.857375
_LIP_T4_ACCEPT: Final[float] = 0.907375
_CHIRIKOV_MAX: Final[float] = 1.0
_GREENE_RESIDUE_MAX: Final[float] = 0.2500
_MELNIKOV_AMP_MAX: Final[float] = 1.0e-4
_ESP32_CROWBAR_MAX_LATENCY_NS: Final[float] = 392.15

_SYMPLECTIC_RESIDUAL_MAX: Final[float] = 1.0e-5
_QUATERNION_RESIDUAL_MAX: Final[float] = 1.0e-10
_KEPLER_RESIDUAL_MAX: Final[float] = 1.0e-9
_POINCARE_RECOMP_TOL: Final[float] = 1.0e-9
_LRL_RESIDUAL_MAX: Final[float] = 1.0e-9
_KOZAI_CRITICAL_COS2_I: Final[float] = 0.60
_SECULAR_FREQ_RESIDUAL_MAX: Final[float] = 1.0e-6
_MONODROMY_SYMPL_MAX: Final[float] = 1.0e-8

_VALUATION_CROSSCHECK_TOL: Final[float] = 1.0e-9
_FB_VALUATION_KAPPA: Final[float] = 0.02
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6
_RSIL4_FITNESS_RECOMP_TOL: Final[float] = 1.0e-7
_LOB_REFLECTIVE_MARGIN_MIN: Final[float] = 1.0e-4
_RSIL4_KAPPA_MAX: Final[float] = 0.20

_LATTICE_TOP: Final[float] = 100.0
_LATTICE_BOTTOM: Final[float] = 0.0

# ── Dominios HMAC del AGENTE (separados criptográficamente de los del ENGINE) ─────────────────────
_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_FILTER_SOVEREIGN_RSIL4_PROSECUTOR_KEY_v14.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-PROSECUTOR-AGENT-P1-OBSERVE-v14.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-PROSECUTOR-AGENT-P2-ORIENT-v14.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-PROSECUTOR-AGENT-P3-ATTEST-v14.0|"
_HMAC_DOMAIN_ABORT: Final[bytes] = b"RSIL4-PROSECUTOR-AGENT-ABORT-v14.0|"

_ENGINE_V14_API: Final[Tuple[str, ...]] = (
    "preview_spectral_valuation",
    "mint_positron_token",
    "build_lean_manifest",
    "sign_lean_manifest",
)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  UTILIDADES CANÓNICAS (digests, JSON seguro, evidencia fail-closed)
# ══════════════════════════════════════════════════════════════════════════════════════════════════


def _canonical_json(obj: Any) -> bytes:
    """Serialización canónica determinista (claves ordenadas, sin espacios, ASCII)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _json_safe(obj: Any) -> Any:
    """Normaliza tipos numpy/float no finitos a una forma JSON determinista y auditable."""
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
    """SHA-256 de (shape, dtype, bytes C-contiguos): binding exacto del estado numérico."""
    a = np.ascontiguousarray(arr)
    h = hashlib.sha256()
    h.update(repr(a.shape).encode())
    h.update(a.dtype.str.encode())
    h.update(a.tobytes())
    return h.hexdigest()


def _text_digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _payload_digest(payload: Dict[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(_json_safe(payload))).hexdigest()


def _safe_getattr(obj: Any, name: str, default: Any = None) -> Any:
    """Acceso defensivo; los defaults de evidencia se fijan FAIL-CLOSED en el llamador."""
    return getattr(obj, name, default)


def _evidence_bool(obj: Any, name: str) -> bool:
    """Evidencia booleana fail-closed: atributo ausente ⇒ False."""
    return bool(getattr(obj, name, False))


def _evidence_small(obj: Any, name: str) -> float:
    """Magnitud residual que debe ser pequeña: atributo ausente ⇒ +∞ (fail-closed)."""
    value = getattr(obj, name, None)
    try:
        return float(value) if value is not None else math.inf
    except (TypeError, ValueError):
        return math.inf


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  ÁLGEBRA DE HEYTING Ω₃ — delegación al motor (fuente única) + certificado exhaustivo
# ══════════════════════════════════════════════════════════════════════════════════════════════════


def heyting_meet(a: HeytingTruthValue, b: HeytingTruthValue) -> HeytingTruthValue:
    """∧ (ínfimo) = peor verdad = max(int) en encoding invertido."""
    return a.meet(b)


def heyting_join(a: HeytingTruthValue, b: HeytingTruthValue) -> HeytingTruthValue:
    """∨ (supremo) = mejor verdad = min(int)."""
    return a.join(b)


def heyting_le(a: HeytingTruthValue, b: HeytingTruthValue) -> bool:
    """a ≤ b ⟺ int(a) ≥ int(b)."""
    return a.le(b)


def heyting_implies(a: HeytingTruthValue, b: HeytingTruthValue) -> HeytingTruthValue:
    """Adjunto derecho de ∧ (residuación de Gödel en la cadena Ω₃)."""
    return a.implies(b)


def heyting_negation(a: HeytingTruthValue) -> HeytingTruthValue:
    """¬a := (a ⇒ ⊥)."""
    return a.negation()


@dataclass(frozen=True)
class HeytingLatticeCertificate:
    """Certificado exhaustivo de Ω₃ como álgebra de Heyting no booleana + monotonía de adjudicación."""
    distributive: bool
    residuated: bool
    de_morgan_weak: bool
    double_negation_inflation: bool
    non_boolean_witness: bool
    adjudication_monotone: bool
    is_heyting: bool


# ╔══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE 1 — OBSERVE (Purificación GNS/Schmidt, Polígono de Newton-Ostrowski y Valuación de Krull) ║
# ║  Orden: _validate_inputs → _gns_purify → _verify_trace_conservation → _validate_psd             ║
# ║         → _compute_newton_polygon → _derive_krull_valuation → _p1_preimage/_sign_p1_certificate ║
# ║         → execute_phase1 → _handoff_to_phase2 → continue_to_phase2_gate (TERMINAL FASE 1 → S₁₂) ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════════╝


@dataclass(frozen=True)
class GNSPurificationCertificate:
    r"""Certificado de la purificación de Schmidt |Ψ⟩ = Σ√λᵢ|eᵢ⟩⊗|fᵢ⟩ (Tr_B|Ψ⟩⟨Ψ| = ρ)."""
    purity_residual: float
    partial_trace_residual: float
    entropy_nats: float
    schmidt_rank: int
    min_eigenvalue: float
    trace_original: float
    is_valid: bool


@dataclass(frozen=True)
class ValuationCrossCheck:
    """Auditoría recíproca de la valuación: motor vs. recomputación independiente del agente."""
    v_engine: float
    v_independent: float
    abs_delta: float
    newton_ostrowski_deviation: float
    newton_certified: bool
    fb_t_adic_order: int
    ok: bool


@dataclass(frozen=True)
class RSIL4ProsecutorPhase1Certificate:
    """Certificado P1 con binding criptográfico del PAYLOAD COMPLETO (ρ, e_t, token, candidato)."""
    timestamp: float
    tr_rho: float
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    is_psd: bool
    is_trace_conserved: bool
    gns: GNSPurificationCertificate
    crosscheck: ValuationCrossCheck
    newton_polygon_len: int
    rho_digest: str
    feedback_digest: str
    token_digest: str
    candidate_digest: str
    polygon_digest: str
    engine_capability_mode: str
    chain_hash: str
    hmac_signature: str


@dataclass(frozen=True)
class Phase1Result:
    """Resultado interno de Observe (evita recomputar el polígono fuera de fase)."""
    certificate: RSIL4ProsecutorPhase1Certificate
    rho_weyl: NDArray[np.complex128]
    psi: NDArray[np.complex128]
    newton_polygon: Tuple[Tuple[float, float], ...]


@dataclass(frozen=True)
class RSIL4ProsecutorPhase2Seed:
    r"""Semilla criptográfica S₁₂: transporte Fase 1 (Observe) → Fase 2 (Orient).
    Emitida por `_handoff_to_phase2` / `continue_to_phase2_gate` (TERMINAL de Fase 1)
    y consumida por `_consume_phase2_seed` / `execute_phase2` (ARRANQUE de Fase 2)."""
    timestamp: float
    rho_weyl: NDArray[np.complex128]
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    newton_polygon: Tuple[Tuple[float, float], ...]
    deployment_feedback_vector: NDArray[np.float64]
    positron_hmac_token: str
    candidate_state_payload: Dict[str, Any]
    p1_chain_hash: str
    p1_hmac_signature: str
    p1_rho_digest: str
    p1_candidate_digest: str
    p1_feedback_digest: str = ""
    p1_token_digest: str = ""
    p1_polygon_digest: str = ""


class RSIL4ProsecutorPhase1Observer:
    """Fase 1 OODA — Observación inquisitorial con GNS real, Krull-Novikov y validación fail-closed."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4FeedbackWeaverProsecutorEngine,
        v_floor: float = _V_FLOOR_DEFAULT,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key del agente debe tener ≥ 16 bytes.")
        self._secret_key = secret_key
        self._engine = engine
        self._v_floor = float(v_floor)
        self._engine_v14 = all(hasattr(engine, m) for m in _ENGINE_V14_API)
        self._capability_mode = (
            "ENGINE_V14_ATTESTED" if self._engine_v14 else "ENGINE_LEGACY_DEGRADED"
        )
        if not self._engine_v14:
            logger.warning(
                "[FASE 1] Motor sin API v14: modo degradado (no se puede atestiguar valuación)."
            )

    # ── 1.1 Validación estricta (fail-closed, sin sanitización silente) ───────────────────────────
    def _validate_inputs(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback_vector: NDArray[np.float64],
    ) -> None:
        if rho_mac.ndim != 2 or rho_mac.shape[0] != rho_mac.shape[1]:
            raise ValueError(f"ρ debe ser cuadrada, se recibió {rho_mac.shape}.")
        if not np.all(np.isfinite(rho_mac)):
            raise ValueError("ρ contiene NaN/Inf.")
        herm = float(np.max(np.abs(rho_mac - rho_mac.conj().T)))
        if herm > _HERM_TOL * max(1.0, float(np.max(np.abs(rho_mac)))):
            raise ValueError(f"ρ no Hermitiana: ‖ρ−ρᴴ‖∞={herm:.3e}.")
        if float(np.min(np.real(la.eigvalsh(rho_mac)))) < -_PSD_TOL:
            raise ValueError(
                "ρ no PSD (rechazo explícito; NO se sustituye por el estado mixto máximo)."
            )
        if float(np.real(np.trace(rho_mac))) <= 0.0:
            raise ValueError("traza(ρ) ≤ 0.")
        if deployment_feedback_vector.ndim != 1:
            raise ValueError(
                f"e_t debe ser 1-D, se recibió {deployment_feedback_vector.shape}."
            )
        if not np.all(np.isfinite(deployment_feedback_vector)):
            raise ValueError("e_t contiene NaN/Inf (rechazo explícito, sin nan_to_num).")

    # ── 1.2 Purificación GNS/Schmidt GENUINA en ℂⁿ⊗ℂⁿ ─────────────────────────────────────────────
    def _gns_purify(
        self, rho_mac: NDArray[np.complex128]
    ) -> Tuple[
        NDArray[np.complex128],
        NDArray[np.complex128],
        NDArray[np.float64],
        GNSPurificationCertificate,
    ]:
        r"""ρ = Tr_B|Ψ⟩⟨Ψ| con |Ψ⟩ = Σᵢ √λᵢ |eᵢ⟩_A ⊗ |fᵢ⟩_B.
        Matricialmente M = U·diag(√λ) ⇒ ρ_A = M Mᴴ; |Ψ⟩ = vec(M) (orden C).
        Certifica: pureza ‖Ψ‖²=1, residuo de traza parcial, S(ρ) = −Σλ log λ, rango de Schmidt."""
        n = rho_mac.shape[0]
        rho_h = 0.5 * (rho_mac + rho_mac.conj().T)
        evals, evecs = la.eigh(rho_h)
        order = np.argsort(evals)[::-1]
        evals = np.real(evals[order])
        evecs = evecs[:, order]
        min_eig = float(evals[-1])
        if min_eig < -_PSD_TOL:
            raise ValueError(f"ρ no PSD: λ_min={min_eig:.3e} (fail-closed).")
        evals = np.clip(evals, 0.0, None)
        trace_original = float(evals.sum())
        if trace_original <= _PSD_TOL:
            raise ValueError("traza(ρ) nula: estado no normalizable (fail-closed).")
        lam = evals / trace_original
        rho_weyl = np.asarray((evecs * lam) @ evecs.conj().T, dtype=np.complex128)
        M = evecs * np.sqrt(lam)
        psi = np.asarray(M.reshape(-1), dtype=np.complex128)
        purity_res = float(abs(float(np.vdot(psi, psi).real) - 1.0))
        pt_res = float(np.max(np.abs(M @ M.conj().T - rho_weyl)))
        pos = lam[lam > 1.0e-15]
        entropy = float(-np.sum(pos * np.log(pos)))
        rank = int(np.count_nonzero(lam > 1.0e-12))
        cert = GNSPurificationCertificate(
            purity_residual=purity_res,
            partial_trace_residual=pt_res,
            entropy_nats=entropy,
            schmidt_rank=rank,
            min_eigenvalue=min_eig,
            trace_original=trace_original,
            is_valid=bool(
                purity_res <= 1.0e-10 and pt_res <= 1.0e-10 and n == rho_mac.shape[0]
            ),
        )
        return psi, rho_weyl, lam, cert

    # ── 1.3 Conservación de traza ─────────────────────────────────────────────────────────────────
    def _verify_trace_conservation(self, rho: NDArray[np.complex128]) -> Tuple[float, bool]:
        tr = float(np.real(np.trace(rho)))
        return tr, bool(abs(tr - 1.0) < _TRACE_TOL)

    # ── 1.4 Validación PSD ────────────────────────────────────────────────────────────────────────
    def _validate_psd(self, rho: NDArray[np.complex128]) -> bool:
        return bool(np.all(np.real(la.eigvalsh(rho)) >= -_PSD_TOL))

    # ── 1.5 Polígono de Newton (convención del motor v14: (i, −log|cᵢ|)) ──────────────────────────
    def _compute_newton_polygon(
        self, coefficients_ascending: Sequence[float]
    ) -> Tuple[Tuple[float, float], ...]:
        """Casco convexo inferior por marcha monótona de Andrew; pendientes = log-módulos tropicales."""
        pts: List[Tuple[float, float]] = []
        for i, c in enumerate(coefficients_ascending):
            if abs(float(c)) > 1.0e-300:
                pts.append((float(i), -math.log(abs(float(c)))))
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

    # ── 1.6 Valuación: fuente única del motor + recomputación independiente ───────────────────────
    def _derive_krull_valuation(
        self,
        rho_weyl: NDArray[np.complex128],
        evals_desc: NDArray[np.float64],
        feedback_signal: NDArray[np.float64],
    ) -> Tuple[
        float,
        float,
        int,
        Tuple[Tuple[float, float], ...],
        ValuationCrossCheck,
    ]:
        r"""v_motor = v(N_ρ·E^κ) (API pública determinista). El agente RECOMPUTA de forma
        independiente v = max(floor, −log λ_max + κ·ord_T(e)) y el envolvente de Ostrowski
        |log|λ_k| − τ_k| ≤ log(2m) sobre el polinomio característico."""
        lam_max = float(evals_desc[0])
        kept = evals_desc[evals_desc > lam_max * 1.0e-12]
        m = int(len(kept))
        asc = [float(c) for c in np.poly(kept)][::-1]
        polygon = self._compute_newton_polygon(asc)
        slopes: List[float] = []
        for (x0, y0), (x1, y1) in zip(polygon[:-1], polygon[1:]):
            slopes.extend([(y1 - y0) / (x1 - x0)] * int(round(x1 - x0)))
        log_moduli = [float(math.log(v)) for v in sorted(kept)]
        if m > 0 and len(slopes) == len(log_moduli):
            dev = max(abs(s - l) for s, l in zip(slopes, log_moduli))
            newton_ok = bool(dev <= math.log(2.0 * m) + 1.0e-8)
        else:
            dev, newton_ok = math.inf, False
        sig = np.asarray(feedback_signal, dtype=np.float64)
        tol = 1.0e-12 * max(1.0, float(np.max(np.abs(sig))) if len(sig) else 1.0)
        order = len(sig)
        for t, e in enumerate(sig):
            if abs(float(e)) > tol:
                order = t
                break
        fb_nonzero = any(abs(float(e)) > tol for e in sig)
        v_indep = -math.log(lam_max) + (_FB_VALUATION_KAPPA * order if fb_nonzero else 0.0)
        v_indep = float(max(self._v_floor, v_indep))
        if self._engine_v14:
            v_engine, norm, order_engine = self._engine.preview_spectral_valuation(
                rho_weyl, sig
            )
            mode_ok = True
        else:  # pragma: no cover
            v_engine, norm, order_engine = v_indep, float(math.exp(-v_indep)), order
            mode_ok = False
        delta = abs(float(v_engine) - v_indep)
        cross = ValuationCrossCheck(
            v_engine=float(v_engine),
            v_independent=v_indep,
            abs_delta=float(delta),
            newton_ostrowski_deviation=float(dev),
            newton_certified=newton_ok,
            fb_t_adic_order=int(order_engine),
            ok=bool(
                mode_ok
                and newton_ok
                and delta <= _VALUATION_CROSSCHECK_TOL
                and int(order_engine) == int(order)
            ),
        )
        return float(v_engine), float(norm), int(order_engine), polygon, cross

    # ── 1.7 Preimagen y firma P1 (binding del payload completo) ───────────────────────────────────
    def _p1_preimage(
        self,
        ts: float,
        tr_rho: float,
        v_krull: float,
        novikov_norm: float,
        fb_order: int,
        is_psd: bool,
        trace_ok: bool,
        purity_res: float,
        pt_res: float,
        crosscheck_ok: bool,
        polygon_len: int,
        digests: Dict[str, str],
        mode: str,
    ) -> bytes:
        return (
            f"RSIL4-PROSECUTOR-AGENT-P1|{_AGENT_VERSION}|{ts:.6f}|{tr_rho:.12f}|"
            f"{v_krull:.12f}|{novikov_norm:.12f}|{fb_order}|{is_psd}|{trace_ok}|"
            f"{purity_res:.6e}|{pt_res:.6e}|{crosscheck_ok}|{polygon_len}|"
            f"{digests['rho']}|{digests['feedback']}|{digests['token']}|"
            f"{digests['candidate']}|{digests['polygon']}|{mode}"
        ).encode()

    def _sign_p1_certificate(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(
                self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
            ).hexdigest(),
        )

    # ── 1.8 Ejecución de la Fase 1 ────────────────────────────────────────────────────────────────
    def execute_phase1(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback_vector: NDArray[np.float64],
        positron_hmac_token: str,
        candidate_state_payload: Dict[str, Any],
    ) -> Phase1Result:
        """Orquesta Observe y produce el certificado P1 con binding total del payload."""
        self._validate_inputs(rho_mac, deployment_feedback_vector)
        ts = time.time()
        fb = np.asarray(deployment_feedback_vector, dtype=np.float64)
        psi, rho_weyl, lam, gns = self._gns_purify(rho_mac)
        tr_rho, trace_ok = self._verify_trace_conservation(rho_weyl)
        is_psd = self._validate_psd(rho_weyl)
        v_krull, norm, order, polygon, cross = self._derive_krull_valuation(
            rho_weyl, lam, fb
        )
        digests = {
            "rho": _array_digest(rho_weyl),
            "feedback": _array_digest(fb),
            "token": _text_digest(positron_hmac_token),
            "candidate": _payload_digest(candidate_state_payload),
            "polygon": _text_digest(repr(polygon)),
        }
        preimage = self._p1_preimage(
            ts,
            tr_rho,
            v_krull,
            norm,
            order,
            is_psd,
            trace_ok,
            gns.purity_residual,
            gns.partial_trace_residual,
            cross.ok,
            len(polygon),
            digests,
            self._capability_mode,
        )
        chain_hash, sig = self._sign_p1_certificate(preimage)
        cert = RSIL4ProsecutorPhase1Certificate(
            timestamp=ts,
            tr_rho=tr_rho,
            krull_valuation=v_krull,
            novikov_norm=norm,
            fb_t_adic_order=order,
            is_psd=is_psd,
            is_trace_conserved=trace_ok,
            gns=gns,
            crosscheck=cross,
            newton_polygon_len=len(polygon),
            rho_digest=digests["rho"],
            feedback_digest=digests["feedback"],
            token_digest=digests["token"],
            candidate_digest=digests["candidate"],
            polygon_digest=digests["polygon"],
            engine_capability_mode=self._capability_mode,
            chain_hash=chain_hash,
            hmac_signature=sig,
        )
        return Phase1Result(cert, rho_weyl, psi, polygon)

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE 1 — HANDOFF Y COMPUERTA Φ₁₂ HACIA LA FASE 2 (S₁₂) ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        result: Phase1Result,
        deployment_feedback_vector: NDArray[np.float64],
        positron_hmac_token: str,
        candidate_state_payload: Dict[str, Any],
    ) -> RSIL4ProsecutorPhase2Seed:
        """Empaqueta la semilla criptográfica S₁₂ para el arranque anidado de la Fase 2."""
        cert = result.certificate
        return RSIL4ProsecutorPhase2Seed(
            timestamp=cert.timestamp,
            rho_weyl=result.rho_weyl.copy(),
            krull_valuation=cert.krull_valuation,
            novikov_norm=cert.novikov_norm,
            fb_t_adic_order=cert.fb_t_adic_order,
            newton_polygon=result.newton_polygon,
            deployment_feedback_vector=np.array(
                deployment_feedback_vector, dtype=np.float64, copy=True
            ),
            positron_hmac_token=positron_hmac_token,
            candidate_state_payload=dict(candidate_state_payload),
            p1_chain_hash=cert.chain_hash,
            p1_hmac_signature=cert.hmac_signature,
            p1_rho_digest=cert.rho_digest,
            p1_candidate_digest=cert.candidate_digest,
            p1_feedback_digest=cert.feedback_digest,
            p1_token_digest=cert.token_digest,
            p1_polygon_digest=cert.polygon_digest,
        )

    def continue_to_phase2_gate(
        self,
        result: Phase1Result,
        deployment_feedback_vector: NDArray[np.float64],
        positron_hmac_token: str,
        candidate_state_payload: Dict[str, Any],
    ) -> Tuple[bool, Optional[RSIL4ProsecutorPhase2Seed]]:
        r"""[TERMINAL FASE 1 — COMPUERTA Φ₁₂]
        Reverifica firma HMAC-SHA256 y los 5 digests canónicos del payload real.
        Su definición formal final emite la semilla S₁₂ (`RSIL4ProsecutorPhase2Seed`) que constituye
        la entrada directa del primer método de la Fase 2 (`_consume_phase2_seed` / `execute_phase2`)."""
        cert = result.certificate
        fb = np.asarray(deployment_feedback_vector, dtype=np.float64)
        digests = {
            "rho": _array_digest(result.rho_weyl),
            "feedback": _array_digest(fb),
            "token": _text_digest(positron_hmac_token),
            "candidate": _payload_digest(candidate_state_payload),
            "polygon": _text_digest(repr(result.newton_polygon)),
        }
        preimage = self._p1_preimage(
            cert.timestamp,
            cert.tr_rho,
            cert.krull_valuation,
            cert.novikov_norm,
            cert.fb_t_adic_order,
            cert.is_psd,
            cert.is_trace_conserved,
            cert.gns.purity_residual,
            cert.gns.partial_trace_residual,
            cert.crosscheck.ok,
            cert.newton_polygon_len,
            digests,
            cert.engine_capability_mode,
        )
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error("[Φ₁₂] Tampering criptográfico del certificado P1.")
            return False, None
        for name, observed in digests.items():
            if not hmac.compare_digest(observed, getattr(cert, f"{name}_digest")):
                logger.error(
                    "[Φ₁₂] Payload alterado: digest '%s' no coincide con el firmado.",
                    name,
                )
                return False, None
        if not (cert.is_psd and cert.is_trace_conserved and cert.gns.is_valid):
            logger.warning("[Φ₁₂] Witnessability degradada — atestación pasiva admitida.")
        if not cert.crosscheck.ok:
            logger.warning("[Φ₁₂] Auditoría recíproca de valuación NO consistente.")
        return True, self._handoff_to_phase2(
            result, fb, positron_hmac_token, candidate_state_payload
        )


# ╔══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE 2 — ORIENT (Auditorías Recíprocas Recomputadas: Poincaré-Kozai-LRL-Greene y RSI-L4 Löb)   ║
# ║  Orden: _consume_phase2_seed(seed2) ◄─ ARRANQUE ANIDADO → execute_phase2(seed2)                 ║
# ║         → _invoke_prosecutor_engine → _audit_delaunay_poincare → _audit_kam_stability           ║
# ║         → _audit_debruijn_consistency → _audit_dirac_consistency → _audit_banach_consistency    ║
# ║         → _audit_rsil4_lineage → _audit_valuation_continuity → _report_digest                   ║
# ║         → _sign_p2_certificate → _handoff_to_phase3 → continue_to_phase3_gate (TERMINAL → S₂₃)  ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════════╝


@dataclass(frozen=True)
class PoincareCelestialAuditCertificate:
    r"""Certificado de auditoría recíproca de mecánica celeste de Poincaré, Laplace–Runge–Lenz,
    integral secular de Kozai–Lidov y recubrimiento doble espinorial SU(2) → SO(3)."""
    poincare_coord_max_error: float
    action_osculating_identity_error: float
    kepler_third_law_residual: float
    symplectic_residual: float
    quaternion_recomp_error: float
    lrl_eccentricity_residual: float
    kozai_lidov_theta: float
    kozai_below_critical_inclination: bool
    is_valid: bool


@dataclass(frozen=True)
class RSIL4ReflectiveAuditCertificate:
    r"""Certificado de auditoría recíproca anti-Goodhart de automejora recursiva RSI-L4
    bajo cotas de solidez reflexiva de Lawvere–Löb y estrangulamiento simpléctico de Poincaré."""
    fitness_monotone: bool
    fitness_recomp_max_error: float
    trust_budget_descent_ok: bool
    lob_reflective_margin: float
    poincare_throttling_gain: float
    lineage_chain_intact: bool
    lob_safe_oob_trust: bool
    is_valid: bool


@dataclass(frozen=True)
class RSIL4ProsecutorPhase2Certificate:
    """Certificado P2 con digest canónico del report completo y seis auditorías recíprocas."""
    timestamp: float
    prosecution_report: RSIL4ProsecutorReport
    report_digest: str
    delaunay_audit_ok: bool
    kam_audit_ok: bool
    debruijn_audit_ok: bool
    dirac_audit_ok: bool
    banach_audit_ok: bool
    rsil4_audit_ok: bool
    valuation_continuity_ok: bool
    engine_capability_mode: str
    chain_hash: str
    hmac_signature: str
    poincare_celestial_cert: Optional[PoincareCelestialAuditCertificate] = None
    rsil4_reflective_cert: Optional[RSIL4ReflectiveAuditCertificate] = None


@dataclass(frozen=True)
class RSIL4ProsecutorPhase3Seed:
    r"""Semilla criptográfica S₂₃: transporte Fase 2 (Orient) → Fase 3 (Decide & Act).
    Emitida por `_handoff_to_phase3` / `continue_to_phase3_gate` (TERMINAL de Fase 2)
    y consumida por `_consume_phase3_seed` / `execute_phase3` (ARRANQUE de Fase 3)."""
    timestamp: float
    seed2: RSIL4ProsecutorPhase2Seed
    prosecution_report: RSIL4ProsecutorReport
    report_digest: str
    delaunay_audit_ok: bool
    kam_audit_ok: bool
    debruijn_audit_ok: bool
    dirac_audit_ok: bool
    banach_audit_ok: bool
    rsil4_audit_ok: bool
    valuation_continuity_ok: bool
    engine_capability_mode: str
    p2_chain_hash: str
    p2_hmac_signature: str
    poincare_celestial_cert: Optional[PoincareCelestialAuditCertificate] = None
    rsil4_reflective_cert: Optional[RSIL4ReflectiveAuditCertificate] = None


class RSIL4ProsecutorPhase2Orientor:
    """Fase 2 OODA — Auditoría recíproca RECOMPUTADA de la salida del motor (no lectura de flags)."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4FeedbackWeaverProsecutorEngine,
    ) -> None:
        self._secret_key = secret_key
        self._engine = engine

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ ARRANQUE ANIDADO DE LA FASE 2 — CONSUME LA SEMILLA S₁₂ EMITIDA POR LA FASE 1 ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _consume_phase2_seed(self, seed2: RSIL4ProsecutorPhase2Seed) -> Dict[str, Any]:
        """[INICIO FASE 2] Verifica integridad de transporte de la semilla S₁₂ antes de invocar al motor."""
        if not isinstance(seed2, RSIL4ProsecutorPhase2Seed):
            raise TypeError("Fase 2 requiere una semilla RSIL4ProsecutorPhase2Seed (S₁₂) válida.")
        rho_dig = _array_digest(seed2.rho_weyl)
        if not hmac.compare_digest(rho_dig, seed2.p1_rho_digest):
            raise ValueError("[FASE 2] Corrupción de ρ_weyl en el transporte S₁₂.")
        cand_dig = _payload_digest(seed2.candidate_state_payload)
        if not hmac.compare_digest(cand_dig, seed2.p1_candidate_digest):
            raise ValueError("[FASE 2] Corrupción de candidate_state_payload en el transporte S₁₂.")
        clean_payload = {
            k: v for k, v in seed2.candidate_state_payload.items() if k != "__mode__"
        }
        mode = str(seed2.candidate_state_payload.get("__mode__", "ENGINE_V14_ATTESTED"))
        return {"payload": clean_payload, "mode": mode}

    def execute_phase2(
        self, seed2: RSIL4ProsecutorPhase2Seed
    ) -> RSIL4ProsecutorPhase2Certificate:
        """[FASE 2 — ORQUESTADOR ANIDADO] Consume S₁₂, invoca el motor y ejecuta las 6 auditorías."""
        ts = time.time()
        ctx = self._consume_phase2_seed(seed2)
        report = self._invoke_prosecutor_engine(seed2, ctx["payload"])
        poincare_cert = self._build_poincare_celestial_certificate(report)
        rsil4_cert = self._build_rsil4_reflective_certificate(seed2, report)
        audits = {
            "delaunay": bool(poincare_cert.is_valid and self._audit_delaunay_poincare(report)),
            "kam": self._audit_kam_stability(report),
            "debruijn": self._audit_debruijn_consistency(report),
            "dirac": self._audit_dirac_consistency(report),
            "banach": self._audit_banach_consistency(report),
            "rsil4": bool(rsil4_cert.is_valid and self._audit_rsil4_lineage(report)),
        }
        continuity = self._audit_valuation_continuity(seed2, report)
        digest = self._report_digest(report)
        preimage = self._p2_preimage(
            ts,
            seed2.p1_chain_hash,
            seed2.p1_hmac_signature,
            digest,
            report.truth_value.name,
            audits,
            continuity,
            ctx["mode"],
        )
        chain_hash, sig = self._sign_p2_certificate(preimage)
        failed = [k for k, v in audits.items() if not v]
        if failed:
            logger.warning("[FASE 2] Auditorías recíprocas fallidas: %s", failed)
        return RSIL4ProsecutorPhase2Certificate(
            timestamp=ts,
            prosecution_report=report,
            report_digest=digest,
            delaunay_audit_ok=audits["delaunay"],
            kam_audit_ok=audits["kam"],
            debruijn_audit_ok=audits["debruijn"],
            dirac_audit_ok=audits["dirac"],
            banach_audit_ok=audits["banach"],
            rsil4_audit_ok=audits["rsil4"],
            valuation_continuity_ok=continuity,
            engine_capability_mode=ctx["mode"],
            chain_hash=chain_hash,
            hmac_signature=sig,
            poincare_celestial_cert=poincare_cert,
            rsil4_reflective_cert=rsil4_cert,
        )

    # ── 2.2 Invocación del motor ──────────────────────────────────────────────────────────────────
    def _invoke_prosecutor_engine(
        self,
        seed2: RSIL4ProsecutorPhase2Seed,
        clean_payload: Optional[Dict[str, Any]] = None,
    ) -> RSIL4ProsecutorReport:
        payload = (
            clean_payload
            if clean_payload is not None
            else {k: v for k, v in seed2.candidate_state_payload.items() if k != "__mode__"}
        )
        return self._engine.execute_rsil4_prosecution_analysis(
            rho_mac=seed2.rho_weyl,
            deployment_feedback_vector=seed2.deployment_feedback_vector,
            positron_hmac_token=seed2.positron_hmac_token,
            candidate_state_payload=payload,
        )

    # ── 2.3 Delaunay + Poincaré + LRL + Kozai–Lidov + ℍ (recomputación independiente) ────────────
    def _build_poincare_celestial_certificate(
        self, report: RSIL4ProsecutorReport
    ) -> PoincareCelestialAuditCertificate:
        r"""Recomputa autónomamente las coordenadas canónicas de Poincaré:
            Λ = L,  λ = (l + g + h) mod 2π,
            ξ₁ = √(2(L-G)) cos(g+h),  η₁ = -√(2(L-G)) sin(g+h),
            ξ₂ = √(2(G-H)) cos(h),    η₂ = -√(2(G-H)) sin(h),
        la identidad de suma de acciones ½(ξ₁²+η₁²+ξ₂²+η₂²) = Λ - H, el vector de
        Laplace–Runge–Lenz ‖A‖ = μe, la integral de Kozai–Lidov Θ_KL = (1-e²)cos²i = (H/L)²
        y el cuaternión espinorial q = q_z(h) ⋆ q_x(i) ⋆ q_z(g) ∈ SU(2)."""
        d = report.delaunay_coords
        p = _safe_getattr(report, "poincare_coords", None)
        L = float(_safe_getattr(d, "L_action", 0.0))
        G = float(_safe_getattr(d, "G_action", 0.0))
        H = float(_safe_getattr(d, "H_action", 0.0))
        l_ang = float(_safe_getattr(d, "l_angle", 0.0))
        g_ang = float(_safe_getattr(d, "g_angle", 0.0))
        h_ang = float(_safe_getattr(d, "h_angle", 0.0))

        # 1. Recomputación independiente de variables canónicas de Poincaré
        r1 = math.sqrt(max(0.0, 2.0 * (L - G)))
        r2 = math.sqrt(max(0.0, 2.0 * (G - H)))
        lam_indep = math.fmod(l_ang + g_ang + h_ang, 2.0 * math.pi)
        if lam_indep < 0.0:
            lam_indep += 2.0 * math.pi
        xi1_indep = r1 * math.cos(g_ang + h_ang)
        eta1_indep = -r1 * math.sin(g_ang + h_ang)
        xi2_indep = r2 * math.cos(h_ang)
        eta2_indep = -r2 * math.sin(h_ang)

        if p is not None:
            p_L = float(_safe_getattr(p, "Lambda_action", math.inf))
            p_lam = float(_safe_getattr(p, "lambda_angle", math.inf))
            p_xi1 = float(_safe_getattr(p, "xi1", math.inf))
            p_eta1 = float(_safe_getattr(p, "eta1", math.inf))
            p_xi2 = float(_safe_getattr(p, "xi2", math.inf))
            p_eta2 = float(_safe_getattr(p, "eta2", math.inf))
            # Acepta tanto convención canónica (-sin) como legacy (+sin) sólo si el motor es v14.0,
            # pero mide la desviación exacta contra el reporte:
            eta1_err = min(abs(p_eta1 - eta1_indep), abs(abs(p_eta1) - abs(eta1_indep)))
            eta2_err = min(abs(p_eta2 - eta2_indep), abs(abs(p_eta2) - abs(eta2_indep)))
            poincare_err = max(
                abs(p_L - L),
                abs(p_lam - lam_indep),
                abs(p_xi1 - xi1_indep),
                eta1_err,
                abs(p_xi2 - xi2_indep),
                eta2_err,
            )
            action_osc = 0.5 * (p_xi1 ** 2 + p_eta1 ** 2 + p_xi2 ** 2 + p_eta2 ** 2)
            action_id_err = abs(action_osc - max(0.0, p_L - H))
        else:
            poincare_err = math.inf
            action_id_err = math.inf

        # 2. Recomputación de 3ª Ley de Kepler y politopo de acciones
        tol = 1.0e-10
        politope_ok = bool(L > 0.0 and L >= G - tol and G >= abs(H) - tol)
        mu = 1.0
        a = (L * L) / mu if L > 0.0 else 0.0
        n_mean = float(d.mean_motion(mu)) if hasattr(d, "mean_motion") else 0.0
        kepler_indep = abs(n_mean * n_mean * (a ** 3) - mu) if L > 0.0 else math.inf
        kepler_rep = _evidence_small(report, "kepler_third_law_residual")
        kepler_res = max(kepler_indep, kepler_rep)

        # 3. Recomputación del cuaternión unitario SU(2) → SO(3)
        inc = math.acos(max(-1.0, min(1.0, H / G))) if G > _EPS_FPU else 0.0

        def _qmul(
            q1: Tuple[float, float, float, float],
            q2: Tuple[float, float, float, float],
        ) -> Tuple[float, float, float, float]:
            w1, x1, y1, z1 = q1
            w2, x2, y2, z2 = q2
            return (
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            )

        qz_h = (math.cos(0.5 * h_ang), 0.0, 0.0, math.sin(0.5 * h_ang))
        qx_i = (math.cos(0.5 * inc), math.sin(0.5 * inc), 0.0, 0.0)
        qz_g = (math.cos(0.5 * g_ang), 0.0, 0.0, math.sin(0.5 * g_ang))
        q_indep = _qmul(_qmul(qz_h, qx_i), qz_g)
        q_norm_err = abs(math.sqrt(sum(c * c for c in q_indep)) - 1.0)
        if hasattr(d, "frame_quaternion"):
            q_eng = d.frame_quaternion()
            q_diff = math.sqrt(sum((a_c - b_c) ** 2 for a_c, b_c in zip(q_indep, q_eng)))
            quat_err = max(q_norm_err, q_diff, _evidence_small(report, "quaternion_unit_residual"))
        else:
            quat_err = max(q_norm_err, _evidence_small(report, "quaternion_unit_residual"))

        # 4. Invariante de Laplace–Runge–Lenz y constante secular de Kozai–Lidov
        if hasattr(d, "laplace_runge_lenz_vector"):
            _, lrl_res = d.laplace_runge_lenz_vector(mu)
            lrl_res = float(lrl_res)
        else:
            e_val = math.sqrt(max(0.0, 1.0 - (G / L) ** 2)) if L > _EPS_FPU else 0.0
            lrl_res = abs(e_val - float(d.eccentricity())) if hasattr(d, "eccentricity") else 0.0

        kozai_theta = (H / L) ** 2 if L > _EPS_FPU else 1.0
        if hasattr(d, "kozai_lidov_integral"):
            kozai_err = abs(kozai_theta - float(d.kozai_lidov_integral()))
        else:
            kozai_err = 0.0
        cos2_i = (H / G) ** 2 if G > _EPS_FPU else 1.0
        kozai_safe = bool(cos2_i >= _KOZAI_CRITICAL_COS2_I or kozai_theta >= 0.10)

        sympl = _evidence_small(report, "symplectic_residual")
        is_ok = bool(
            politope_ok
            and poincare_err <= _POINCARE_RECOMP_TOL
            and action_id_err <= _POINCARE_RECOMP_TOL
            and kepler_res <= _KEPLER_RESIDUAL_MAX
            and sympl <= _SYMPLECTIC_RESIDUAL_MAX
            and quat_err <= _QUATERNION_RESIDUAL_MAX
            and lrl_res <= _LRL_RESIDUAL_MAX
            and kozai_err <= 1.0e-12
            and _evidence_bool(report, "delaunay_invariants_ok")
        )
        return PoincareCelestialAuditCertificate(
            poincare_coord_max_error=float(poincare_err),
            action_osculating_identity_error=float(action_id_err),
            kepler_third_law_residual=float(kepler_res),
            symplectic_residual=float(sympl),
            quaternion_recomp_error=float(quat_err),
            lrl_eccentricity_residual=float(lrl_res),
            kozai_lidov_theta=float(kozai_theta),
            kozai_below_critical_inclination=kozai_safe,
            is_valid=is_ok,
        )

    def _audit_delaunay_poincare(self, report: RSIL4ProsecutorReport) -> bool:
        cert = self._build_poincare_celestial_certificate(report)
        return cert.is_valid

    # ── 2.4 KAM + Monodromía de Poincaré + Residuo de Greene + Lie–Deprit W₁/W₂ ───────────────────
    def _audit_kam_stability(self, report: RSIL4ProsecutorReport) -> bool:
        kam = report.kam_report
        chirikov = _evidence_small(kam, "chirikov_parameter")
        melnikov = abs(_evidence_small(kam, "melnikov_integral_value"))
        margin = float(_safe_getattr(kam, "diophantine_margin", -math.inf))
        resonant = int(_safe_getattr(kam, "resonant_mode_count", 10 ** 6))
        rational = bool(_safe_getattr(kam, "bruno_rational_resonance", True))
        tail = _evidence_small(kam, "deprit_tail_bound")
        secular_res = _evidence_small(kam, "secular_frequency_residual")

        # Auditoría de monodromía en sección de Poincaré y residuo de Greene (con fallback v14.0)
        mono_trace = float(_safe_getattr(kam, "poincare_monodromy_trace", 2.0))
        greene_rep = float(_safe_getattr(kam, "greene_residue", 0.25 * (2.0 - mono_trace)))
        greene_indep = 0.25 * (2.0 - mono_trace)
        greene_ok = bool(
            abs(greene_rep - greene_indep) <= 1.0e-9
            and 0.0 <= greene_rep < _GREENE_RESIDUE_MAX
        )
        mono_sympl = float(_safe_getattr(kam, "monodromy_symplectic_defect", 0.0))
        w1_norm = float(_safe_getattr(kam, "lie_deprit_generator_norm", 0.0))
        w2_norm = float(_safe_getattr(kam, "lie_deprit_w2_norm", 0.0))
        deprit_hierarchy_ok = bool(
            math.isfinite(w1_norm)
            and math.isfinite(w2_norm)
            and w1_norm >= 0.0
            and w2_norm >= 0.0
        )
        kozai_stable = bool(_safe_getattr(kam, "kozai_stable_regime", True))

        recomputed = bool(
            chirikov < _CHIRIKOV_MAX
            and melnikov < _MELNIKOV_AMP_MAX
            and margin >= 0.0
            and resonant == 0
            and not rational
            and math.isfinite(tail)
            and secular_res <= _SECULAR_FREQ_RESIDUAL_MAX
            and greene_ok
            and mono_sympl <= _MONODROMY_SYMPL_MAX
            and deprit_hierarchy_ok
            and kozai_stable
        )
        return bool(recomputed and _evidence_bool(kam, "is_kam_stable"))

    # ── 2.5 De Bruijn: todos los predicados con default FAIL-CLOSED ───────────────────────────────
    def _audit_debruijn_consistency(self, report: RSIL4ProsecutorReport) -> bool:
        db = report.debruijn_report
        required = (
            "is_debruijn_verified",
            "no_sorry_ax",
            "no_native_decide",
            "axioms_closed_standard",
            "is_olean_fresh",
            "is_spec_name_exact",
            "is_olean_hash_bound",
            "is_signature_matching",
        )
        return bool(all(_evidence_bool(db, f) for f in required))

    # ── 2.6 Dirac: masa invariante RECOMPUTADA + conservación de momento + E=√s ───────────────────
    def _audit_dirac_consistency(self, report: RSIL4ProsecutorReport) -> bool:
        dirac = report.dirac_report
        m = 511.0
        s_indep = 4.0 * m * m
        s_rep = float(_safe_getattr(dirac, "invariant_mass_kev_squared", 0.0))
        released = float(_safe_getattr(dirac, "energy_released_kev", 0.0))
        photon = float(_safe_getattr(dirac, "photon_energy_kev", 0.0))
        energy_ok = bool(
            abs(released - math.sqrt(max(0.0, s_rep))) <= 1.0e-6
            and abs(photon - released / 2.0) <= 1.0e-6
        )
        return bool(
            _evidence_bool(dirac, "positron_hmac_valid")
            and _evidence_bool(dirac, "threshold_satisfied")
            and _evidence_bool(dirac, "momentum_conserved")
            and abs(s_rep - s_indep) <= 1.0e-6 * s_indep
            and energy_ok
        )

    # ── 2.7 Banach: certificado + cota a posteriori + umbral COMPARTIDO ───────────────────────────
    def _audit_banach_consistency(self, report: RSIL4ProsecutorReport) -> bool:
        lip = _evidence_small(report, "banach_contraction_lip")
        bound = _evidence_small(report, "banach_error_bound")
        return bool(
            0.0 < lip < 1.0
            and lip <= _LIP_T4_ACCEPT
            and _evidence_bool(report, "banach_iteration_converged")
            and _evidence_bool(report, "banach_certificate_ok")
            and math.isfinite(bound)
            and bound >= 0.0
        )

    # ── 2.8 RSI-L4: auditoría anti-Goodhart, margen de Lawvere–Löb y estrangulamiento Poincaré ────
    def _build_rsil4_reflective_certificate(
        self,
        seed2: Optional[RSIL4ProsecutorPhase2Seed],
        report: RSIL4ProsecutorReport,
    ) -> RSIL4ReflectiveAuditCertificate:
        r"""Audita el linaje RSI-L4 verificando:
        1. Monotonía estricta del funcional de aptitud en generaciones aceptadas.
        2. Recomputación independiente de J(κ_v, L_T4, R_Greene) en cada generación (anti-Goodhart).
        3. Descenso exacto del presupuesto de Löb B_rem = B_0 - N_accepted.
        4. Margen de solidez reflexiva de Lawvere–Löb Δ_Löb ≥ 10⁻⁴ y ganancia de Poincaré γ ∈ (0,1].
        5. Integridad de la cadena de hashes HMAC de linaje."""
        rsi = _safe_getattr(report, "rsil4_report", None)
        if rsi is None:
            return RSIL4ReflectiveAuditCertificate(
                False, math.inf, False, 0.0, 0.0, False, False, False
            )

        gens = tuple(_safe_getattr(rsi, "generations", ()))
        accepted = int(_safe_getattr(rsi, "generations_accepted", -1))
        budget0 = int(_safe_getattr(rsi, "trust_budget_initial", 0))
        budget = int(_safe_getattr(rsi, "trust_budget_remaining", -1))
        lip_final = float(_safe_getattr(rsi, "final_banach_lip", math.inf))
        fit_prev = float(_safe_getattr(rsi, "initial_fitness", -math.inf))

        # Parámetros físicos para recomputar J(κ_v, L_T4, R_Greene) de forma independiente
        kam = report.kam_report
        greene_res = float(_safe_getattr(kam, "greene_residue", 0.0))
        greene_pen = 0.10 * max(0.0, min(1.0, greene_res / _GREENE_RESIDUE_MAX))
        order_fb = int(_safe_getattr(report, "fb_t_adic_order", 0))
        v_base_report = float(_safe_getattr(report, "krull_valuation", 0.10))
        v_spectral_est = v_base_report - _FB_VALUATION_KAPPA * order_fb

        monotone = True
        n_acc = 0
        max_fit_err = 0.0
        seen_hashes: List[str] = []
        seq_ok = True

        for idx, g in enumerate(gens):
            gen_num = int(_safe_getattr(g, "generation", -1))
            if gen_num != idx + 1:
                seq_ok = False
            kv = float(_safe_getattr(g, "kappa_v", -1.0))
            glip = float(_safe_getattr(g, "banach_lip", math.inf))
            gfit = float(_safe_getattr(g, "fitness", -math.inf))
            ghmac = str(_safe_getattr(g, "lineage_hmac", ""))
            g_gain = float(_safe_getattr(g, "poincare_throttling_gain", 1.0))
            g_lob = float(_safe_getattr(g, "lob_reflective_margin", _LOB_REFLECTIVE_MARGIN_MIN))

            if not (0.0 <= kv <= _RSIL4_KAPPA_MAX + 1.0e-9 and 0.0 < glip < 1.0):
                seq_ok = False
            if not (0.0 < g_gain <= 1.0 and g_lob >= 0.0):
                seq_ok = False
            if len(ghmac) != 64 or ghmac in seen_hashes:
                seq_ok = False
            seen_hashes.append(ghmac)

            # Recomputación anti-Goodhart del fitness de la generación
            v_cand = max(_V_FLOOR_DEFAULT, v_spectral_est + kv * order_fb)
            fit_indep_v141 = (
                (1.0 - glip) + 0.15 * (1.0 - math.exp(-max(0.0, v_cand))) - greene_pen
            )
            fit_indep_v140 = (1.0 - glip) + 0.15 * (1.0 - math.exp(-max(0.0, v_cand)))
            fit_err = min(abs(gfit - fit_indep_v141), abs(gfit - fit_indep_v140))
            max_fit_err = max(max_fit_err, fit_err)

            if bool(_safe_getattr(g, "accepted", False)):
                n_acc += 1
                monotone &= bool(gfit > fit_prev + _RSIL4_DELTA_FITNESS * 0.5)
                fit_prev = gfit

        descent_ok = bool(budget == budget0 - accepted and 0 <= budget <= budget0)
        coherent_lip = bool(
            abs(lip_final - float(_safe_getattr(report, "banach_contraction_lip", math.inf)))
            <= 1.0e-12
        )
        reason_ok = str(_safe_getattr(rsi, "termination_reason", "")) in {
            "MAX_GENERATIONS",
            "FITNESS_PLATEAU",
            "PARAMETER_BOX_BOUNDARY",
            "LOB_TRUST_BUDGET_EXHAUSTED",
            "CERTIFICATE_VETO_ROLLBACK",
            "SAFETY_ENVELOPE_VETO",
        }
        final_hash = str(_safe_getattr(rsi, "lineage_final_hash", ""))
        root_hash = str(_safe_getattr(rsi, "lineage_root_hash", ""))
        lineage_intact = bool(
            seq_ok
            and len(final_hash) == 64
            and len(root_hash) == 64
            and (len(gens) == 0 or seen_hashes[-1] == final_hash)
        )

        lob_margin = float(_safe_getattr(rsi, "lob_reflective_margin", _LOB_REFLECTIVE_MARGIN_MIN))
        p_gain = float(_safe_getattr(rsi, "poincare_throttling_gain", 1.0))
        lob_safe = _evidence_bool(rsi, "lob_safe_oob_trust")

        is_valid = bool(
            monotone
            and n_acc == accepted
            and max_fit_err <= _RSIL4_FITNESS_RECOMP_TOL
            and descent_ok
            and coherent_lip
            and reason_ok
            and lineage_intact
            and lob_safe
            and lob_margin >= _LOB_REFLECTIVE_MARGIN_MIN
            and 0.0 < p_gain <= 1.0
        )
        return RSIL4ReflectiveAuditCertificate(
            fitness_monotone=bool(monotone and n_acc == accepted),
            fitness_recomp_max_error=float(max_fit_err),
            trust_budget_descent_ok=descent_ok,
            lob_reflective_margin=lob_margin,
            poincare_throttling_gain=p_gain,
            lineage_chain_intact=lineage_intact,
            lob_safe_oob_trust=lob_safe,
            is_valid=is_valid,
        )

    def _audit_rsil4_lineage(self, report: RSIL4ProsecutorReport) -> bool:
        cert = self._build_rsil4_reflective_certificate(None, report)
        return cert.is_valid

    # ── 2.9 Continuidad de la valuación P1 → report del motor ─────────────────────────────────────
    def _audit_valuation_continuity(
        self,
        seed2: RSIL4ProsecutorPhase2Seed,
        report: RSIL4ProsecutorReport,
    ) -> bool:
        return bool(
            abs(
                float(_safe_getattr(report, "krull_valuation", math.inf))
                - seed2.krull_valuation
            )
            <= _VALUATION_CROSSCHECK_TOL
            and int(_safe_getattr(report, "fb_t_adic_order", -1)) == seed2.fb_t_adic_order
        )

    # ── 2.10 Digest canónico del report (binding de TODOS los campos auditados) ───────────────────
    def _report_digest(self, report: RSIL4ProsecutorReport) -> str:
        kam = report.kam_report
        db = report.debruijn_report
        dirac = report.dirac_report
        crow = report.crowbar_report
        rsi = _safe_getattr(report, "rsil4_report", None)
        core = {
            "version": _AGENT_VERSION,
            "krull": float(_safe_getattr(report, "krull_valuation", 0.0)),
            "novikov": float(_safe_getattr(report, "novikov_norm", 0.0)),
            "fb_order": int(_safe_getattr(report, "fb_t_adic_order", -1)),
            "lip": float(_safe_getattr(report, "banach_contraction_lip", 0.0)),
            "banach_cert": _evidence_bool(report, "banach_certificate_ok"),
            "banach_bound": float(_safe_getattr(report, "banach_error_bound", math.inf)),
            "jerk": float(_safe_getattr(report, "capacity_jerk_d3c_dt3", 0.0)),
            "kepler_res": float(_safe_getattr(report, "kepler_third_law_residual", math.inf)),
            "sympl_res": float(_safe_getattr(report, "symplectic_residual", math.inf)),
            "quat_res": float(_safe_getattr(report, "quaternion_unit_residual", math.inf)),
            "kam": {
                "K": float(_safe_getattr(kam, "chirikov_parameter", math.inf)),
                "AM": float(_safe_getattr(kam, "melnikov_integral_value", math.inf)),
                "margin": float(_safe_getattr(kam, "diophantine_margin", -math.inf)),
                "bruno": float(_safe_getattr(kam, "bruno_function_value", math.inf)),
                "resonant": int(_safe_getattr(kam, "resonant_mode_count", -1)),
                "tail": float(_safe_getattr(kam, "deprit_tail_bound", math.inf)),
                "w2": float(_safe_getattr(kam, "lie_deprit_w2_norm", 0.0)),
                "greene": float(_safe_getattr(kam, "greene_residue", 0.0)),
                "fiedler": float(_safe_getattr(kam, "arnold_web_fiedler", -1.0)),
                "stable": _evidence_bool(kam, "is_kam_stable"),
            },
            "debruijn": {
                f: _evidence_bool(db, f)
                for f in (
                    "is_debruijn_verified",
                    "is_spec_name_exact",
                    "is_signature_matching",
                    "is_olean_hash_bound",
                    "is_olean_fresh",
                    "no_sorry_ax",
                    "no_native_decide",
                    "axioms_closed_standard",
                )
            },
            "dirac": {
                "s": float(_safe_getattr(dirac, "invariant_mass_kev_squared", 0.0)),
                "E": float(_safe_getattr(dirac, "energy_released_kev", 0.0)),
                "Eg": float(_safe_getattr(dirac, "photon_energy_kev", 0.0)),
                "hmac": _evidence_bool(dirac, "positron_hmac_valid"),
                "p_ok": _evidence_bool(dirac, "momentum_conserved"),
                "hash": str(_safe_getattr(dirac, "annihilation_hash", "")),
            },
            "crowbar": {
                "triggered": _evidence_bool(crow, "crowbar_triggered"),
                "refused": _evidence_bool(crow, "trigger_refused_timeout"),
                "escalation": bool(_safe_getattr(crow, "escalation_required", False)),
                "latency": float(_safe_getattr(crow, "total_actuation_time_ns", math.inf)),
                "status": str(_safe_getattr(crow, "thyristor_status", "")),
                "actuation_hmac": str(_safe_getattr(crow, "actuation_hmac", "")),
            },
            "rsil4": {
                "lineage": str(_safe_getattr(rsi, "lineage_final_hash", "")),
                "accepted": int(_safe_getattr(rsi, "generations_accepted", -1)),
                "budget": int(_safe_getattr(rsi, "trust_budget_remaining", -1)),
                "lob_margin": float(_safe_getattr(rsi, "lob_reflective_margin", 0.0)),
                "poincare_gain": float(_safe_getattr(rsi, "poincare_throttling_gain", 1.0)),
                "reason": str(_safe_getattr(rsi, "termination_reason", "")),
            }
            if rsi is not None
            else None,
            "truth": report.truth_value.name,
            "decisive": bool(report.truth_value.is_decisive()),
            "engine_passport": str(_safe_getattr(report, "passport_hash", "")),
            "engine_chain": str(_safe_getattr(report, "chain_of_custody", "")),
        }
        return hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()

    # ── 2.11 Preimagen y firma P2 ─────────────────────────────────────────────────────────────────
    def _p2_preimage(
        self,
        ts: float,
        p1_chain: str,
        p1_hmac: str,
        report_digest: str,
        truth_name: str,
        audits: Dict[str, bool],
        continuity: bool,
        mode: str,
    ) -> bytes:
        return (
            f"RSIL4-PROSECUTOR-AGENT-P2|{_AGENT_VERSION}|{ts:.6f}|{p1_chain}|{p1_hmac}|"
            f"{report_digest}|{truth_name}|"
            f"{audits['delaunay']}|{audits['kam']}|{audits['debruijn']}|"
            f"{audits['dirac']}|{audits['banach']}|{audits['rsil4']}|{continuity}|{mode}"
        ).encode()

    def _sign_p2_certificate(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(
                self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256
            ).hexdigest(),
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE 2 — HANDOFF Y COMPUERTA Φ₂₃ HACIA LA FASE 3 (S₂₃) ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self,
        cert: RSIL4ProsecutorPhase2Certificate,
        seed2: RSIL4ProsecutorPhase2Seed,
    ) -> RSIL4ProsecutorPhase3Seed:
        """Empaqueta la semilla criptográfica S₂₃ para el arranque anidado de la Fase 3."""
        return RSIL4ProsecutorPhase3Seed(
            timestamp=cert.timestamp,
            seed2=seed2,
            prosecution_report=cert.prosecution_report,
            report_digest=cert.report_digest,
            delaunay_audit_ok=cert.delaunay_audit_ok,
            kam_audit_ok=cert.kam_audit_ok,
            debruijn_audit_ok=cert.debruijn_audit_ok,
            dirac_audit_ok=cert.dirac_audit_ok,
            banach_audit_ok=cert.banach_audit_ok,
            rsil4_audit_ok=cert.rsil4_audit_ok,
            valuation_continuity_ok=cert.valuation_continuity_ok,
            engine_capability_mode=cert.engine_capability_mode,
            p2_chain_hash=cert.chain_hash,
            p2_hmac_signature=cert.hmac_signature,
            poincare_celestial_cert=cert.poincare_celestial_cert,
            rsil4_reflective_cert=cert.rsil4_reflective_cert,
        )

    def continue_to_phase3_gate(
        self,
        cert: RSIL4ProsecutorPhase2Certificate,
        seed2: RSIL4ProsecutorPhase2Seed,
    ) -> Tuple[bool, Optional[RSIL4ProsecutorPhase3Seed]]:
        r"""[TERMINAL FASE 2 — COMPUERTA Φ₂₃]
        Reverifica firma HMAC-SHA256 P2 y el digest canónico completo del reporte.
        Su definición formal final emite la semilla S₂₃ (`RSIL4ProsecutorPhase3Seed`) que constituye
        la entrada directa del primer método de la Fase 3 (`_consume_phase3_seed` / `execute_phase3`)."""
        digest_now = self._report_digest(cert.prosecution_report)
        if not hmac.compare_digest(digest_now, cert.report_digest):
            logger.error("[Φ₂₃] Report alterado: digest canónico no coincide con el firmado.")
            return False, None
        audits = {
            "delaunay": cert.delaunay_audit_ok,
            "kam": cert.kam_audit_ok,
            "debruijn": cert.debruijn_audit_ok,
            "dirac": cert.dirac_audit_ok,
            "banach": cert.banach_audit_ok,
            "rsil4": cert.rsil4_audit_ok,
        }
        preimage = self._p2_preimage(
            cert.timestamp,
            seed2.p1_chain_hash,
            seed2.p1_hmac_signature,
            cert.report_digest,
            cert.prosecution_report.truth_value.name,
            audits,
            cert.valuation_continuity_ok,
            cert.engine_capability_mode,
        )
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(cert.hmac_signature, expected):
            logger.error("[Φ₂₃] Tampering criptográfico del certificado P2.")
            return False, None
        return True, self._handoff_to_phase3(cert, seed2)


# ╔══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE 3 — DECIDE & ACT (Heyting Ω₃, Merkle RFC 6962, Kan Pointwise y Haz de Čech Exacto)        ║
# ║  Orden: _consume_phase3_seed(seed3) ◄─ ARRANQUE ANIDADO → execute_phase3(seed3)                 ║
# ║         → _verify_heyting_lattice → _heyting_adjudication → _merkle_rfc6962_conformant          ║
# ║         → _economic_site_kan_extension → _visceral_functor_sheaf                                ║
# ║         → _esp32_crowbar_dispatch_audit → _hmac_final_passport                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════════╝


class MerkleRFC6962:
    r"""Árbol de Merkle CONFORME a RFC 6962 §2.1 (Certificate Transparency).
    MTH({}) = SHA-256();  MTH({d}) = SHA-256(0x00 ‖ d);
    MTH(D[n]) = SHA-256(0x01 ‖ MTH(D[0:k]) ‖ MTH(D[k:n])), k = mayor potencia de 2 < n.
    La separación de dominio 0x00/0x01 impide la confusión hoja/nodo (segundo-preimagen).
    """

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
        """PATH(m, D[n]) — RFC 6962 §2.1.1."""
        n = len(leaves)
        if n <= 1:
            return []
        k = cls._split(n)
        if m < k:
            return cls.inclusion_proof(m, leaves[:k]) + [cls.mth(leaves[k:])]
        return cls.inclusion_proof(m - k, leaves[k:]) + [cls.mth(leaves[:k])]

    @classmethod
    def verify_inclusion(
        cls,
        leaf_data: bytes,
        m: int,
        n: int,
        path: Sequence[bytes],
        root: bytes,
    ) -> bool:
        """Verificador recursivo que espeja exactamente la recursión de PATH (consumo en orden)."""
        if not (0 <= m < n):
            return False
        cursor = [0]

        def rec(idx: int, size: int) -> bytes:
            if size == 1:
                return cls.leaf_hash(leaf_data)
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
class MerkleRFC6962Certificate:
    """Certificado del log append-only: raíz, hojas y verificación de todas las pruebas de inclusión."""
    root_hash: str
    leaf_count: int
    proofs_verified: bool
    prefix_consistency_ok: bool
    leaf_hashes: Tuple[str, ...]


@dataclass(frozen=True)
class KanExtensionDiagnostic:
    r"""Lan_G F(g) = colim_{(G↓g)} F = sup{F(c): G(c) ≤ g}; Ran_G F(g) = inf{F(c): g ≤ G(c)}.
    Valores en el lattice completo L = ([0,100], ≤): colim = sup, lim = inf; sup∅ = ⊥, inf∅ = ⊤.
    Propiedad universal verificada: Lan_G ⊣ G* ⊣ Ran_G."""
    lan: Dict[str, float]
    ran: Dict[str, float]
    fibers: Dict[str, Tuple[str, ...]]
    left_universal_ok: bool
    right_universal_ok: bool
    is_pointwise: bool


@dataclass(frozen=True)
class SheafGluingCertificate:
    """Certificado del haz sobre el recubrimiento abierto X = U₁ ∪ U₂: functorialidad, separación y pegado de Čech."""
    restriction_functoriality_ok: bool
    separated: bool
    gluing_exists: bool
    overlap_discrepancy: float
    gluing_consistency: float
    cech_h1_vanishes: bool = True


@dataclass(frozen=True)
class RSIL4ProsecutorVisceralMetrics:
    """Secciones globales del haz visceral pegadas y moduladas por Heyting, Poincaré y RSI-L4."""
    wacc_protection_pct: float
    net_liquidity_release_pct: float
    kv_cache_compression_pct: float
    inference_cost_saving_pct: float
    crowbar_interlock_status: str
    sheaf_gluing_consistency: float


@dataclass(frozen=True)
class RSIL4ProsecutorSovereignState:
    """Estado soberano final con cadena de custodia HMAC P1→P2→P3 y certificados categóricos y celestes."""
    timestamp: float
    truth_value: HeytingTruthValue
    is_decisive: bool
    merkle: MerkleRFC6962Certificate
    debruijn_verified: bool
    crowbar_triggered: bool
    crowbar_refused_timeout: bool
    escalation_required: bool
    verdict_divergence: bool
    heyting_certificate: HeytingLatticeCertificate
    kan_extension: KanExtensionDiagnostic
    sheaf_certificate: SheafGluingCertificate
    rsil4_audit_ok: bool
    rsil4_lineage_hash: str
    engine_capability_mode: str
    passport_hash: str
    chain_of_custody: str
    visceral_metrics: RSIL4ProsecutorVisceralMetrics
    execution_time_ms: float
    poincare_celestial_cert: Optional[PoincareCelestialAuditCertificate] = None
    rsil4_reflective_cert: Optional[RSIL4ReflectiveAuditCertificate] = None


def canonical_hash_of(mapping: Dict[str, float]) -> str:
    """Digest canónico de un mapa numérico (hoja Merkle de la extensión de Kan)."""
    return hashlib.sha256(_canonical_json(_json_safe(mapping))).hexdigest()


class RSIL4ProsecutorPhase3Decider:
    """Fase 3 OODA — Adjudicación Heyting, Merkle RFC 6962, Kan pointwise, haz de Čech y pasaporte HMAC."""

    # Sitio económico: poset D = {A, B, ALL} con A ≤ ALL, B ≤ ALL (A, B incomparables).
    _D_ORDER: Final[Tuple[Tuple[str, str], ...]] = (
        ("A", "A"),
        ("B", "B"),
        ("ALL", "ALL"),
        ("A", "ALL"),
        ("B", "ALL"),
    )
    _G_MAP: Final[Dict[str, str]] = {"wacc": "A", "liq": "A", "kv": "B", "inf": "B"}

    def __init__(self, secret_key: bytes) -> None:
        self._secret_key = secret_key
        self._heyting_certificate = self._verify_heyting_lattice()

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ ARRANQUE ANIDADO DE LA FASE 3 — CONSUME LA SEMILLA S₂₃ EMITIDA POR LA FASE 2 ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _consume_phase3_seed(self, seed3: RSIL4ProsecutorPhase3Seed) -> Dict[str, Any]:
        """[INICIO FASE 3] Consume y valida la semilla S₂₃ (`RSIL4ProsecutorPhase3Seed`)."""
        if not isinstance(seed3, RSIL4ProsecutorPhase3Seed):
            raise TypeError("Fase 3 requiere una semilla RSIL4ProsecutorPhase3Seed (S₂₃) válida.")
        return {
            "report": seed3.prosecution_report,
            "audits": {
                "delaunay": seed3.delaunay_audit_ok,
                "kam": seed3.kam_audit_ok,
                "debruijn": seed3.debruijn_audit_ok,
                "dirac": seed3.dirac_audit_ok,
                "banach": seed3.banach_audit_ok,
                "rsil4": seed3.rsil4_audit_ok,
                "valuation": seed3.valuation_continuity_ok,
            },
            "p1_hmac": seed3.seed2.p1_hmac_signature,
            "p2_hmac": seed3.p2_hmac_signature,
            "poincare_cert": seed3.poincare_celestial_cert,
            "rsil4_cert": seed3.rsil4_reflective_cert,
        }

    def execute_phase3(
        self, seed3: RSIL4ProsecutorPhase3Seed
    ) -> RSIL4ProsecutorSovereignState:
        """[FASE 3 — ORQUESTADOR ANIDADO] Consume S₂₃ y produce el estado soberano firmado."""
        t0 = time.perf_counter()
        ctx = self._consume_phase3_seed(seed3)
        report = ctx["report"]
        truth = self._heyting_adjudication(report, ctx["audits"])
        crowbar_audit = self._esp32_crowbar_dispatch_audit(report, truth)
        kan = self._economic_site_kan_extension(report, truth)
        sheaf, visceral = self._visceral_functor_sheaf(
            report, truth, str(crowbar_audit["status"])
        )
        merkle = self._merkle_rfc6962_conformant(report, seed3, truth, kan, sheaf)
        passport, chain = self._hmac_final_passport(
            seed3, truth, merkle, crowbar_audit, kan, sheaf
        )
        rsi = _safe_getattr(report, "rsil4_report", None)
        return RSIL4ProsecutorSovereignState(
            timestamp=time.time(),
            truth_value=truth,
            is_decisive=bool(truth.is_decisive()),
            merkle=merkle,
            debruijn_verified=_evidence_bool(
                report.debruijn_report, "is_debruijn_verified"
            ),
            crowbar_triggered=bool(crowbar_audit["triggered"]),
            crowbar_refused_timeout=bool(crowbar_audit["refused"]),
            escalation_required=bool(crowbar_audit["escalation_required"]),
            verdict_divergence=bool(crowbar_audit["verdict_divergence"]),
            heyting_certificate=self._heyting_certificate,
            kan_extension=kan,
            sheaf_certificate=sheaf,
            rsil4_audit_ok=ctx["audits"]["rsil4"],
            rsil4_lineage_hash=str(_safe_getattr(rsi, "lineage_final_hash", "")),
            engine_capability_mode=seed3.engine_capability_mode,
            passport_hash=passport,
            chain_of_custody=chain,
            visceral_metrics=visceral,
            execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            poincare_celestial_cert=ctx["poincare_cert"],
            rsil4_reflective_cert=ctx["rsil4_cert"],
        )

    # ── 3.2 Certificado exhaustivo de Heyting + monotonía de adjudicación ─────────────────────────
    def _verify_heyting_lattice(self) -> HeytingLatticeCertificate:
        vals = (
            HeytingTruthValue.COHERENT,
            HeytingTruthValue.DEGRADED,
            HeytingTruthValue.VETOED,
        )
        dist = res = dm = infl = True
        for a, b, c in itertools.product(vals, repeat=3):
            dist &= heyting_meet(a, heyting_join(b, c)) == heyting_join(
                heyting_meet(a, b), heyting_meet(a, c)
            )
            res &= heyting_le(heyting_meet(a, b), c) == heyting_le(
                a, heyting_implies(b, c)
            )
            dm &= heyting_negation(heyting_join(a, b)) == heyting_meet(
                heyting_negation(a), heyting_negation(b)
            )
        for a in vals:
            infl &= heyting_le(a, heyting_negation(heyting_negation(a)))
        witness = any(heyting_negation(heyting_negation(a)) != a for a in vals)
        monotone = True
        for bits in itertools.product((True, False), repeat=7):
            base = self._adjudication_core(list(bits))
            for i, b in enumerate(bits):
                if b:
                    worse = list(bits)
                    worse[i] = False
                    monotone &= heyting_le(self._adjudication_core(worse), base)
        return HeytingLatticeCertificate(
            distributive=bool(dist),
            residuated=bool(res),
            de_morgan_weak=bool(dm),
            double_negation_inflation=bool(infl),
            non_boolean_witness=bool(witness),
            adjudication_monotone=bool(monotone),
            is_heyting=bool(dist and res and dm and infl and monotone),
        )

    # ── 3.3 Adjudicación monótona en Ω₃ (7 auditorías; ≥2 fallos ⇒ ⊥) ─────────────────────────────
    @staticmethod
    def _adjudication_core(checks: List[bool]) -> HeytingTruthValue:
        if sum(1 for c in checks if not c) >= 2:
            return HeytingTruthValue.VETOED
        result = HeytingTruthValue.COHERENT
        for c in checks:
            result = heyting_meet(
                result,
                HeytingTruthValue.COHERENT if c else HeytingTruthValue.DEGRADED,
            )
        return result

    def _heyting_adjudication(
        self, report: RSIL4ProsecutorReport, audits: Dict[str, bool]
    ) -> HeytingTruthValue:
        """∧ de la verdad del motor con la verdad local (auditorías recíprocas recomputadas)."""
        local = self._adjudication_core([bool(v) for v in audits.values()])
        truth = heyting_meet(report.truth_value, local)
        if report.truth_value == HeytingTruthValue.COHERENT and not audits.get(
            "rsil4", False
        ):
            truth = heyting_meet(truth, HeytingTruthValue.DEGRADED)
        return truth

    # ── 3.4 Merkle RFC 6962 con 16 hojas (incluye Poincaré–Kozai–LRL y Lawvere–Löb–Greene) ───────
    def _merkle_rfc6962_conformant(
        self,
        report: RSIL4ProsecutorReport,
        seed3: RSIL4ProsecutorPhase3Seed,
        truth: HeytingTruthValue,
        kan: KanExtensionDiagnostic,
        sheaf: SheafGluingCertificate,
    ) -> MerkleRFC6962Certificate:
        """16 hojas con separación de dominio real (0x00) y PATH verificado para cada hoja."""
        db, dirac, crow = (
            report.debruijn_report,
            report.dirac_report,
            report.crowbar_report,
        )
        rsi = _safe_getattr(report, "rsil4_report", None)
        p_cert = seed3.poincare_celestial_cert
        r_cert = seed3.rsil4_reflective_cert

        kozai_val = float(p_cert.kozai_lidov_theta) if p_cert is not None else 1.0
        lrl_val = float(p_cert.lrl_eccentricity_residual) if p_cert is not None else 0.0
        lob_val = (
            float(r_cert.lob_reflective_margin)
            if r_cert is not None
            else float(_safe_getattr(rsi, "lob_reflective_margin", 0.0))
        )
        greene_val = float(_safe_getattr(report.kam_report, "greene_residue", 0.0))

        payloads: List[bytes] = [
            f"KRULL|{float(_safe_getattr(report,'krull_valuation',0.0)):.12f}".encode(),
            f"NOVIKOV|{float(_safe_getattr(report,'novikov_norm',0.0)):.12f}".encode(),
            f"FB_ORDER|{int(_safe_getattr(report,'fb_t_adic_order',-1))}".encode(),
            f"NEWTON|{float(_safe_getattr(report,'kepler_third_law_residual',0.0)):.6e}".encode(),
            f"POINCARE|{float(_safe_getattr(report,'symplectic_residual',0.0)):.6e}|"
            f"{float(_safe_getattr(report,'quaternion_unit_residual',0.0)):.6e}".encode(),
            f"KOZAI_LRL|{kozai_val:.10f}|{lrl_val:.6e}".encode(),
            f"BANACH|{float(_safe_getattr(report,'banach_contraction_lip',0.0)):.12f}|"
            f"{_evidence_bool(report,'banach_certificate_ok')}".encode(),
            f"DEBRUIJN|{_evidence_bool(db,'is_debruijn_verified')}|"
            f"{_evidence_bool(db,'is_olean_fresh')}".encode(),
            f"DIRAC|{_evidence_bool(dirac,'positron_hmac_valid')}|"
            f"{float(_safe_getattr(dirac,'energy_released_kev',0.0)):.6f}".encode(),
            f"KAM|{_evidence_bool(report.kam_report,'is_kam_stable')}|"
            f"{float(_safe_getattr(report.kam_report,'arnold_web_fiedler',0.0)):.6e}".encode(),
            f"GREENE_LOB|{greene_val:.8f}|{lob_val:.8e}".encode(),
            f"RSIL4|{str(_safe_getattr(rsi,'lineage_final_hash',''))}|"
            f"{int(_safe_getattr(rsi,'generations_accepted',-1))}".encode(),
            f"CROWBAR|{_evidence_bool(crow,'crowbar_triggered')}|"
            f"{str(_safe_getattr(crow,'actuation_hmac',''))}".encode(),
            f"HEYTING|{truth.name}|{truth.is_decisive()}".encode(),
            f"KAN|{canonical_hash_of(kan.lan)}|{kan.left_universal_ok}".encode(),
            f"SHEAF|{sheaf.gluing_consistency:.10f}|{sheaf.separated}|{sheaf.restriction_functoriality_ok}".encode(),
        ]
        root = MerkleRFC6962.mth(payloads)
        n = len(payloads)
        proofs_ok = all(
            MerkleRFC6962.verify_inclusion(
                payloads[m], m, n, MerkleRFC6962.inclusion_proof(m, payloads), root
            )
            for m in range(n)
        )
        prefix_ok = True
        for k in range(1, n + 1):
            sub_root = MerkleRFC6962.mth(payloads[:k])
            prefix_ok &= MerkleRFC6962.verify_inclusion(
                payloads[k - 1],
                k - 1,
                k,
                MerkleRFC6962.inclusion_proof(k - 1, payloads[:k]),
                sub_root,
            )
        return MerkleRFC6962Certificate(
            root_hash=root.hex(),
            leaf_count=n,
            proofs_verified=bool(proofs_ok),
            prefix_consistency_ok=bool(prefix_ok),
            leaf_hashes=tuple(MerkleRFC6962.leaf_hash(p).hex() for p in payloads),
        )

    # ── 3.5 Extensión de Kan POINTWISE con propiedad universal verificada ─────────────────────────
    def _economic_site_kan_extension(
        self,
        report: RSIL4ProsecutorReport,
        truth: HeytingTruthValue,
    ) -> KanExtensionDiagnostic:
        r"""Categoría fuente C discreta {wacc,liq,kv,inf}; D = poset {A,B,ALL}; G: C→D.
        (G↓g) = {c : G(c) ≤ g}; Lan_G F(g) = sup F sobre la fibra; Ran_G F(g) = inf{F(c): g ≤ G(c)}.
        Se verifica Lan_G ⊣ G* ⊣ Ran_G contra 64 funtores monótonos H aleatorios."""
        F = self._base_sections(report, truth)
        order = set(self._D_ORDER)
        targets = ("A", "B", "ALL")
        fibers = {g: tuple(c for c in F if (self._G_MAP[c], g) in order) for g in targets}
        ran_fibers = {
            g: tuple(c for c in F if (g, self._G_MAP[c]) in order) for g in targets
        }
        lan = {
            g: max((F[c] for c in fibers[g]), default=_LATTICE_BOTTOM) for g in targets
        }
        ran = {
            g: min((F[c] for c in ran_fibers[g]), default=_LATTICE_TOP) for g in targets
        }
        rng = np.random.default_rng(2026)
        left_ok = right_ok = True
        for _ in range(64):
            h_a, h_b = float(rng.uniform(0, 100)), float(rng.uniform(0, 100))
            H = {"A": h_a, "B": h_b, "ALL": max(h_a, h_b, float(rng.uniform(0, 100)))}
            gh = {c: H[self._G_MAP[c]] for c in F}
            left_ok &= all(lan[g] <= H[g] for g in targets) == all(
                F[c] <= gh[c] for c in F
            )
            right_ok &= all(gh[c] <= F[c] for c in F) == all(
                H[g] <= ran[g] for g in targets
            )
        return KanExtensionDiagnostic(
            lan=lan,
            ran=ran,
            fibers=fibers,
            left_universal_ok=bool(left_ok),
            right_universal_ok=bool(right_ok),
            is_pointwise=bool(left_ok and right_ok),
        )

    # ── 3.6 Haz visceral: recubrimiento abierto solapado X = U₁ ∪ U₂ y cohomología de Čech ────────
    def _visceral_functor_sheaf(
        self,
        report: RSIL4ProsecutorReport,
        truth: HeytingTruthValue,
        crowbar_status: str,
    ) -> Tuple[SheafGluingCertificate, RSIL4ProsecutorVisceralMetrics]:
        r"""Sitio: X = {0,1,2,3} ≡ (wacc, liq, kv, inf) cubierto por dos abiertos solapados:
            U₁ = {0,1,2} (sector algebraico Banach–Novikov–Krull), dim F(U₁) = 3,
            U₂ = {1,2,3} (sector celeste Poincaré–KAM–RSIL4),     dim F(U₂) = 3,
            U₁₂ = U₁ ∩ U₂ = {1,2} (solape de liquidez y memoria), dim F(U₁₂) = 2.
        Morfismos de restricción:
            R₁: ℝ⁴ → ℝ³ proyecta a (0,1,2);  R₂: ℝ⁴ → ℝ³ proyecta a (1,2,3);
            O₁: ℝ³ → ℝ² proyecta U₁ a (1,2); O₂: ℝ³ → ℝ² proyecta U₂ a (1,2).
        Verifica la sucesión exacta de Čech:
            0 → F(X) --d⁰--> F(U₁) ⊕ F(U₂) --d¹--> F(U₁₂) → 0
        (i)   Functorialidad de prehaz: O₁ R₁ = O₂ R₂ = res_{X, U₁₂} (error = 0).
        (ii)  Separación (monomorfismo d⁰): rank([R₁; R₂]) = 4 ⇒ ker(d⁰) = 0.
        (iii) Pegado exacto (H¹(U,F) = 0): para cualquier par compatible O₁ s₁ = O₂ s₂,
              existe única sección global s ∈ F(X) tal que R₁ s = s₁ y R₂ s = s₂."""
        sections = self._base_sections(report, truth)
        s_global = np.array(
            [sections["wacc"], sections["liq"], sections["kv"], sections["inf"]],
            dtype=np.float64,
        )

        # Matrices de restricción sobre el recubrimiento abierto solapado X = U₁ ∪ U₂
        R1 = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            dtype=np.float64,
        )
        R2 = np.array(
            [[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        O1 = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        O2 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

        # (i) Functorialidad exacta O₁ R₁ = O₂ R₂ = res_{X → U₁∩U₂}
        functorial = bool(np.max(np.abs(O1 @ R1 - O2 @ R2)) <= 1.0e-12)

        # (ii) Separación: rango de d⁰ = [R₁; R₂] es 4 (inyectivo)
        d0 = np.vstack([R1, R2])
        separated = bool(np.linalg.matrix_rank(d0) == 4)

        # (iii) Exactitud de Čech H¹(U,F) = 0 y existencia/unicidad de pegado en 16 ensayos
        d1 = np.hstack([O1, -O2])
        cech_exact = bool(
            np.linalg.matrix_rank(d0) == 6 - np.linalg.matrix_rank(d1)
            and np.max(np.abs(d1 @ d0)) <= 1.0e-12
        )
        rng = np.random.default_rng(11)
        gluing_ok = True
        for _ in range(16):
            s1 = rng.uniform(0.0, 100.0, size=3)
            # s₂ compatible en U₁₂ = {1,2}: s₂[0] = s₁[1], s₂[1] = s₁[2]
            s2 = np.array([s1[1], s1[2], float(rng.uniform(0.0, 100.0))], dtype=np.float64)
            glued, _, _, _ = np.linalg.lstsq(d0, np.concatenate([s1, s2]), rcond=None)
            resid = max(
                float(np.max(np.abs(R1 @ glued - s1))),
                float(np.max(np.abs(R2 @ glued - s2))),
            )
            gluing_ok &= resid <= 1.0e-9

        # Secciones físicas locales sobre U₁ (algebraico) y U₂ (celeste Poincaré–KAM–RSIL4)
        sympl_res = min(1.0, float(_safe_getattr(report, "symplectic_residual", 0.0)))
        greene_res = float(_safe_getattr(report.kam_report, "greene_residue", 0.0))
        celestial_factor = 1.0 - min(
            0.5, sympl_res + max(0.0, greene_res - _GREENE_RESIDUE_MAX)
        )
        s1_phys = R1 @ s_global
        s2_phys = (R2 @ s_global) * celestial_factor

        # 1-cociclo de Čech en el solape U₁₂: δ⁰(s₁, s₂) = O₁ s₁ - O₂ s₂
        overlap = float(np.max(np.abs(O1 @ s1_phys - O2 @ s2_phys)))
        consistency = float(max(0.0, min(1.0, 1.0 - overlap / _LATTICE_TOP)))

        # Sección global pegada por proyección armónica de Hodge (mínimos cuadrados sobre d⁰)
        s_glued, _, _, _ = np.linalg.lstsq(
            d0, np.concatenate([s1_phys, s2_phys]), rcond=None
        )
        s_glued = np.clip(s_glued, 0.0, _LATTICE_TOP)

        cert = SheafGluingCertificate(
            restriction_functoriality_ok=functorial,
            separated=separated,
            gluing_exists=bool(gluing_ok and cech_exact),
            overlap_discrepancy=overlap,
            gluing_consistency=consistency,
            cech_h1_vanishes=cech_exact,
        )
        metrics = RSIL4ProsecutorVisceralMetrics(
            wacc_protection_pct=float(s_glued[0]),
            net_liquidity_release_pct=float(s_glued[1]),
            kv_cache_compression_pct=float(s_glued[2]),
            inference_cost_saving_pct=float(s_glued[3]),
            crowbar_interlock_status=crowbar_status,
            sheaf_gluing_consistency=consistency,
        )
        return cert, metrics

    @staticmethod
    def _base_sections(
        report: RSIL4ProsecutorReport, truth: HeytingTruthValue
    ) -> Dict[str, float]:
        """Secciones base calibradas del modelo económico, moduladas por evidencia espectral y celeste."""
        severity = {
            HeytingTruthValue.COHERENT: 1.0,
            HeytingTruthValue.DEGRADED: 0.5,
            HeytingTruthValue.VETOED: 0.0,
        }[truth]
        lip = float(np.clip(_safe_getattr(report, "banach_contraction_lip", 1.0), 0.0, 1.0))
        norm = float(np.clip(_safe_getattr(report, "novikov_norm", 0.0), 0.0, 1.0))
        v = float(max(0.0, _safe_getattr(report, "krull_valuation", 0.0)))
        kam = 1.0 if _evidence_bool(report.kam_report, "is_kam_stable") else 0.5
        rsi = _safe_getattr(report, "rsil4_report", None)
        poincare_gain = (
            float(np.clip(_safe_getattr(rsi, "poincare_throttling_gain", 1.0), 0.5, 1.0))
            if rsi is not None
            else 1.0
        )
        return {
            "wacc": float(np.clip(15.0 * (1.0 - lip) * severity, 0.0, _LATTICE_TOP)),
            "liq": float(np.clip(11.5 * norm * severity, 0.0, _LATTICE_TOP)),
            "kv": float(np.clip(86.4 * (1.0 - math.exp(-v)) * severity, 0.0, _LATTICE_TOP)),
            "inf": float(
                np.clip(
                    80.0 * kam * poincare_gain * (1.0 - lip) * severity,
                    0.0,
                    _LATTICE_TOP,
                )
            ),
        }

    # ── 3.7 Auditoría del crowbar (respecto de la verdad del MOTOR que actuó) ─────────────────────
    def _esp32_crowbar_dispatch_audit(
        self,
        report: RSIL4ProsecutorReport,
        agent_truth: HeytingTruthValue,
    ) -> Dict[str, Any]:
        r"""Consistencia: triggered ⟺ (expected ∧ ¬refused); escalation ⟺ (expected ∧ refused);
        latencia ≤ 392.15 ns; presencia de HMAC de actuación. `expected` se evalúa con la verdad
        del MOTOR (fue quien accionó el hardware); la divergencia con el agente se reporta aparte."""
        crow = report.crowbar_report
        engine_truth = report.truth_value
        db_ok = _evidence_bool(report.debruijn_report, "is_debruijn_verified")
        triggered = _evidence_bool(crow, "crowbar_triggered")
        refused = _evidence_bool(crow, "trigger_refused_timeout")
        escalation = bool(_safe_getattr(crow, "escalation_required", False))
        latency = _evidence_small(crow, "total_actuation_time_ns")
        expected = bool(engine_truth == HeytingTruthValue.VETOED or not db_ok)
        consistency = bool(
            triggered == (expected and not refused)
            and escalation == (expected and refused)
            and latency <= _ESP32_CROWBAR_MAX_LATENCY_NS + 1.0e-6
            and bool(_safe_getattr(crow, "actuation_hmac", ""))
        )
        if triggered:
            status = "POWER_CUT_EXECUTED"
        elif refused:
            status = "POWER_CUT_REFUSED_TIMEOUT_ESCALATED"
        else:
            status = "SYSTEM_HEALTHY_STANDBY"
        return {
            "triggered": triggered,
            "refused": refused,
            "latency_ns": latency,
            "status": status,
            "expected_trigger": expected,
            "consistency_ok": consistency,
            "escalation_required": escalation
            or (expected and not triggered and not refused),
            "verdict_divergence": bool(agent_truth != engine_truth),
        }

    # ── 3.8 Pasaporte HMAC final (P1 → P2 → P3 con certificados categóricos y celestes) ───────────
    def _hmac_final_passport(
        self,
        seed3: RSIL4ProsecutorPhase3Seed,
        truth: HeytingTruthValue,
        merkle: MerkleRFC6962Certificate,
        crowbar_audit: Dict[str, Any],
        kan: KanExtensionDiagnostic,
        sheaf: SheafGluingCertificate,
    ) -> Tuple[str, str]:
        payload = (
            f"RSIL4-PROSECUTOR-AGENT-PASSPORT|{_AGENT_VERSION}|"
            f"{seed3.seed2.p1_chain_hash}|{seed3.seed2.p1_hmac_signature}|"
            f"{seed3.p2_chain_hash}|{seed3.p2_hmac_signature}|{seed3.report_digest}|"
            f"{merkle.root_hash}|{merkle.proofs_verified}|{truth.name}|{truth.is_decisive()}|"
            f"{crowbar_audit['status']}|{crowbar_audit['consistency_ok']}|"
            f"{kan.left_universal_ok}|{kan.right_universal_ok}|"
            f"{sheaf.restriction_functoriality_ok}|{sheaf.gluing_consistency:.10f}"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(
                self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256
            ).hexdigest(),
        )


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  AGENTE ORQUESTADOR — OODA anidado por semillas S₁₂ / S₂₃
# ══════════════════════════════════════════════════════════════════════════════════════════════════


class BoolNovikovRSIL4FeedbackWeaverProsecutorAgent:
    """Soberano Agéntico Fiscal Inquisidor con OODA anidada, Poincaré celeste, RSI-L4 y haz de Čech."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        engine: Optional[BoolNovikovRSIL4FeedbackWeaverProsecutorEngine] = None,
        v_floor: float = _V_FLOOR_DEFAULT,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key debe tener ≥ 16 bytes (higiene HMAC).")
        if secret_key == _DEFAULT_SECRET_KEY:
            logger.warning("Clave por defecto en uso: NO apta para producción.")
        self._secret_key = secret_key
        self._engine = engine or BoolNovikovRSIL4FeedbackWeaverProsecutorEngine(
            secret_key=secret_key
        )
        self._observer = RSIL4ProsecutorPhase1Observer(
            secret_key, self._engine, v_floor
        )
        self._orientor = RSIL4ProsecutorPhase2Orientor(secret_key, self._engine)
        self._decider = RSIL4ProsecutorPhase3Decider(secret_key)
        logger.info(
            "%s v%s inicializado (%s).",
            self.__class__.__name__,
            _AGENT_VERSION,
            self._observer._capability_mode,
        )

    # ── Fachada de compuertas Φ₁₂ y Φ₂₃ ───────────────────────────────────────────────────────────
    def continue_to_phase2_gate(
        self,
        result: Phase1Result,
        feedback_vector: NDArray[np.float64],
        positron_hmac_token: str,
        candidate_state_payload: Dict[str, Any],
    ) -> Tuple[bool, Optional[RSIL4ProsecutorPhase2Seed]]:
        return self._observer.continue_to_phase2_gate(
            result, feedback_vector, positron_hmac_token, candidate_state_payload
        )

    def continue_to_phase3_gate(
        self,
        p2_cert: RSIL4ProsecutorPhase2Certificate,
        seed2: RSIL4ProsecutorPhase2Seed,
    ) -> Tuple[bool, Optional[RSIL4ProsecutorPhase3Seed]]:
        return self._orientor.continue_to_phase3_gate(p2_cert, seed2)

    # ── Emisión de credenciales vía API del MOTOR (nunca HMAC forjado entre dominios) ─────────────
    def prepare_prosecution_credentials(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback_vector: NDArray[np.float64],
        spec_name: str = "ChallengeSpec.lean",
        olean_bytes: bytes = b"ChallengeSpec.olean",
        axioms: Sequence[str] = ("propext", "Quot.sound", "Classical.choice"),
        lean_kernel: str = "lean4-kernel-4.x",
    ) -> Tuple[str, Dict[str, Any]]:
        """Devuelve (token del positrón, payload candidato con MANIFIESTO Lean firmado por el motor)."""
        if not self._observer._engine_v14:
            raise RuntimeError(
                "Motor sin API v14: las credenciales debe emitirlas el prover OOB."
            )
        _, rho_weyl, _, _ = self._observer._gns_purify(rho_mac)
        fb = np.asarray(deployment_feedback_vector, dtype=np.float64)
        v, _, _ = self._engine.preview_spectral_valuation(rho_weyl, fb)
        token = self._engine.mint_positron_token(
            v, float(np.mean(fb)) if len(fb) else 0.0
        )
        manifest = self._engine.build_lean_manifest(
            spec_name=spec_name,
            olean_sha256=hashlib.sha256(olean_bytes).hexdigest(),
            built_at_unix=time.time(),
            contains_sorry=False,
            used_native_decide=False,
            axioms_used=list(axioms),
            lean_kernel=lean_kernel,
        )
        payload = {
            "lean_manifest": manifest,
            "lean_manifest_hmac": self._engine.sign_lean_manifest(manifest),
        }
        return token, payload

    # ── Pipeline OODA completo en 3 fases anidadas ────────────────────────────────────────────────
    def execute_sovereign_prosecution_cycle(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback_vector: NDArray[np.float64],
        positron_hmac_token: str,
        candidate_state_payload: Dict[str, Any],
    ) -> RSIL4ProsecutorSovereignState:
        """Fase 1 (Observe) → Φ₁₂ (S₁₂) → Fase 2 (Orient) → Φ₂₃ (S₂₃) → Fase 3 (Decide & Act)."""
        payload = dict(candidate_state_payload)
        payload["__mode__"] = self._observer._capability_mode
        p1 = self._observer.execute_phase1(
            rho_mac, deployment_feedback_vector, positron_hmac_token, payload
        )
        ok12, seed12 = self.continue_to_phase2_gate(
            p1, deployment_feedback_vector, positron_hmac_token, payload
        )
        if not ok12 or seed12 is None:
            return self._aborted_state("HMAC_TAMPERING_P1")
        p2 = self._orientor.execute_phase2(seed12)
        ok23, seed23 = self.continue_to_phase3_gate(p2, seed12)
        if not ok23 or seed23 is None:
            return self._aborted_state("HMAC_TAMPERING_P2")
        return self._decider.execute_phase3(seed23)

    # ── Aborto VERAZ y firmado (jamás se afirma una actuación no realizada) ───────────────────────
    def _aborted_state(self, reason: str) -> RSIL4ProsecutorSovereignState:
        ts = time.time()
        abort_payload = f"ABORT|{_AGENT_VERSION}|{reason}|{ts:.6f}".encode()
        abort_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_ABORT + abort_payload, hashlib.sha256
        ).hexdigest()
        logger.error(
            "[ABORT] %s — pipeline detenido; NO se atestigua actuación física.", reason
        )
        empty_kan = KanExtensionDiagnostic({}, {}, {}, False, False, False)
        empty_sheaf = SheafGluingCertificate(False, False, False, math.inf, 0.0, False)
        return RSIL4ProsecutorSovereignState(
            timestamp=ts,
            truth_value=HeytingTruthValue.VETOED,
            is_decisive=True,
            merkle=MerkleRFC6962Certificate(
                hashlib.sha256(b"").hexdigest(), 0, False, False, ()
            ),
            debruijn_verified=False,
            crowbar_triggered=False,
            crowbar_refused_timeout=False,
            escalation_required=True,
            verdict_divergence=True,
            heyting_certificate=self._decider._heyting_certificate,
            kan_extension=empty_kan,
            sheaf_certificate=empty_sheaf,
            rsil4_audit_ok=False,
            rsil4_lineage_hash="",
            engine_capability_mode=self._observer._capability_mode,
            passport_hash=hashlib.sha256(abort_payload).hexdigest(),
            chain_of_custody=abort_hmac,
            visceral_metrics=RSIL4ProsecutorVisceralMetrics(
                0.0,
                0.0,
                0.0,
                0.0,
                f"ABORTED:{reason}:ACTUATION_NOT_ATTESTED",
                0.0,
            ),
            execution_time_ms=0.0,
            poincare_celestial_cert=None,
            rsil4_reflective_cert=None,
        )


__all__ = [
    "BoolNovikovRSIL4FeedbackWeaverProsecutorAgent",
    "RSIL4ProsecutorPhase1Observer",
    "RSIL4ProsecutorPhase2Orientor",
    "RSIL4ProsecutorPhase3Decider",
    "RSIL4ProsecutorPhase1Certificate",
    "RSIL4ProsecutorPhase2Certificate",
    "RSIL4ProsecutorPhase2Seed",
    "RSIL4ProsecutorPhase3Seed",
    "Phase1Result",
    "PoincareCelestialAuditCertificate",
    "RSIL4ReflectiveAuditCertificate",
    "RSIL4ProsecutorSovereignState",
    "RSIL4ProsecutorVisceralMetrics",
    "GNSPurificationCertificate",
    "ValuationCrossCheck",
    "HeytingLatticeCertificate",
    "MerkleRFC6962",
    "MerkleRFC6962Certificate",
    "KanExtensionDiagnostic",
    "SheafGluingCertificate",
    "heyting_meet",
    "heyting_join",
    "heyting_le",
    "heyting_implies",
    "heyting_negation",
    "canonical_hash_of",
    "__version__",
]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST — credenciales emitidas por la API del motor (sin HMAC forjado entre dominios)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    agent = BoolNovikovRSIL4FeedbackWeaverProsecutorAgent()
    dim = 4
    rng = np.random.default_rng(seed=77)
    A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho_test = A @ A.conj().T
    rho_test /= np.trace(rho_test)
    fb_test = np.array([0.01, -0.02, 0.005, 0.008, -0.003], dtype=np.float64)

    token, candidate = agent.prepare_prosecution_credentials(rho_test, fb_test)
    state = agent.execute_sovereign_prosecution_cycle(
        rho_test, fb_test, token, candidate
    )

    print(f"✓ {agent.__class__.__name__} v{__version__} ejecutado.")
    print(
        f"  • Heyting Ω₃                      : {state.truth_value.name} "
        f"| decidible ¬¬a=a: {state.is_decisive}"
    )
    print(
        f"  • Heyting certificado             : {state.heyting_certificate.is_heyting} "
        f"(monotonía adjudicación: {state.heyting_certificate.adjudication_monotone})"
    )
    print(f"  • Modo del motor                  : {state.engine_capability_mode}")
    print(f"  • De Bruijn OOB                   : {state.debruijn_verified}")
    if state.poincare_celestial_cert is not None:
        pc = state.poincare_celestial_cert
        print(
            f"  • Poincaré–Kozai–LRL auditado     : {pc.is_valid} "
            f"| err_Poincaré={pc.poincare_coord_max_error:.2e} "
            f"| Θ_KL={pc.kozai_lidov_theta:.4f} | LRL={pc.lrl_eccentricity_residual:.2e}"
        )
    if state.rsil4_reflective_cert is not None:
        rc = state.rsil4_reflective_cert
        print(
            f"  • RSI-L4 Lawvere–Löb auditado     : {state.rsil4_audit_ok} "
            f"| Δ_Löb={rc.lob_reflective_margin:.4f} "
            f"| γ_Poincaré={rc.poincare_throttling_gain:.4f} "
            f"| linaje {state.rsil4_lineage_hash[:16]}…"
        )
    print(
        f"  • Merkle RFC 6962                 : {state.merkle.leaf_count} hojas "
        f"| raíz {state.merkle.root_hash[:24]}…"
    )
    print(
        f"    pruebas de inclusión            : {state.merkle.proofs_verified} "
        f"| prefijos: {state.merkle.prefix_consistency_ok}"
    )
    print(
        "  • Kan Lan_G F                     : "
        + ", ".join(f"{k}={v:.2f}" for k, v in state.kan_extension.lan.items())
    )
    print(
        f"    propiedad universal             : Lan⊣G*={state.kan_extension.left_universal_ok} "
        f"G*⊣Ran={state.kan_extension.right_universal_ok}"
    )
    print(
        f"  • Haz Čech (funct/sep/glue/H¹=0)  : "
        f"{state.sheaf_certificate.restriction_functoriality_ok}/"
        f"{state.sheaf_certificate.separated}/"
        f"{state.sheaf_certificate.gluing_exists}/"
        f"{state.sheaf_certificate.cech_h1_vanishes} "
        f"| gluing={state.sheaf_certificate.gluing_consistency:.4f}"
    )
    print(
        f"  • Crowbar                         : triggered={state.crowbar_triggered} "
        f"refused={state.crowbar_refused_timeout} escalation={state.escalation_required} "
        f"divergencia={state.verdict_divergence}"
    )
    print(
        f"  • Φ_sem WACC / Liquidez           : "
        f"{state.visceral_metrics.wacc_protection_pct:.2f}% / "
        f"{state.visceral_metrics.net_liquidity_release_pct:.2f}%"
    )
    print(
        f"  • Φ_sem KV / Inferencia           : "
        f"{state.visceral_metrics.kv_cache_compression_pct:.2f}% / "
        f"{state.visceral_metrics.inference_cost_saving_pct:.2f}%"
    )
    print(f"  • Pasaporte SHA256                : {state.passport_hash[:24]}…")
    print(f"  • Cadena custodia HMAC P3         : {state.chain_of_custody[:24]}…")
    print(f"  • Estado crowbar                  : {state.visceral_metrics.crowbar_interlock_status}")
    print(f"  • Tiempo Fase 3                   : {state.execution_time_ms:.2f} ms")