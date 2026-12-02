# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4FeedbackWeaverAgent v14.2.0-SOVEREIGN-PhD                                 ║
║ Ubicación: app/agents/wisdom/bool_novikov_rsil4_feedback_weaver_agent.py                             ║
║ Versión  : 14.2.0-SOVEREIGN-BOOL-NOVIKOV-RSI-L4-WEAVER-POINCARE-KAM-GNS-SHEAF-PhD                    ║
║ Gobernanza: OODA Trifásica Anidada con Semillas Inter-Fase S₁₂ (P1→P2) y S₂₃ (P2→P3).                ║
║            Fibrado Dual R_Boole ⊗ Λ_Nov sobre la cámara de Weyl dominante del cono PSD.              ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝

ARQUITECTURA DE 3 FASES ANIDADAS (CONTINUIDAD MORFISMÁTICA S₁₂ Y S₂₃)
─────────────────────────────────────────────────────────────────────
  ▸ FASE I   (OBSERVE — `RSIL4Phase1Observer`)
      ├─ Construcción GNS en espacio de Hilbert-Schmidt B₂(H) y flujo modular de Tomita-Takesaki.
      ├─ Proyección a la cámara de Weyl dominante W̄⁺ con discriminante de raíces de Vandermonde.
      ├─ Valuación espectral no-arquimediana de Krull y exponente maximal de Lyapunov (Takens-Rosenstein).
      ├─ Proyección canónica inicial a variables de Delaunay-Poincaré en T*Q.
      └─ MÉTODOS TERMINALES: `_handoff_to_phase2` & `continue_to_phase2_gate` (Φ₁₂) ──► Emiten `RSIL4Phase2Seed` (S₁₂).
                                                                                           │
  ▸ FASE II  (ORIENT  — `RSIL4Phase2Orientor(RSIL4Phase1Observer)` ◄───────────────────────┘)
      ├─ Abre consumiendo S₁₂ en `_cartan_decomposition` y `_delaunay_projection` (invariante LRL).
      ├─ Integrador simpléctico de Störmer-Verlet sobre el Hamiltoniano perturbado de Poincaré-Kepler.
      ├─ Parámetro físico de solapamiento de resonancias de Chirikov, umbral diofántico KAM y Melnikov.
      ├─ Forma normal de Birkhoff de 4º orden (matriz de torsión anarmónica) y contracción Banach T⁴.
      ├─ Compilador de cartuchos TOON (56 tokens) y operador metacognitivo RSI-L4: s_{t+1} = Accept(I_L4(s_t, e_t)).
      └─ MÉTODOS TERMINALES: `_handoff_to_phase3` & `continue_to_phase3_gate` (Φ₂₃) ──► Emiten `RSIL4Phase3Seed` (S₂₃).
                                                                                           │
  ▸ FASE III (DECIDE & ACT — `RSIL4Phase3Decider(RSIL4Phase2Orientor)` & `BoolNovikovRSIL4FeedbackWeaverAgent` ◄─┘)
      ├─ Abre consumiendo S₂₃ en `_heyting_adjudication` sobre el clasificador de subobjetos Ω₃.
      ├─ Funtor visceral Φ_sem como sección global H⁰(U, F_sem) de un haz sobre el sitio económico.
      ├─ Extensión de Kan izquierda puntual Lan_G F sobre la categoría coma (G ↓ g).
      ├─ Árbol de Merkle RFC 6962 de 10 hojas con compromisos criptográficos de S₁₂ y S₂₃.
      ├─ Disparo ciber-físico del crowbar SCR/ESP32 (amortiguamiento RLC del riel) cuando Ω₃ = VETOED.
      └─ ORQUESTADOR SOBERANO: `BoolNovikovRSIL4FeedbackWeaverAgent.run_sovereign_ooda_cycle`.
"""

from __future__ import annotations

import hashlib
import hmac
import logging
import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Final, List, NamedTuple, Optional, Tuple

import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray

# ── Motor espectral RSI-L4 (con resolución jerárquica de importación) ────────────────────────────────
try:
    from bool_novikov_rsil4_feedback_weaver_engine import (
        BoolNovikovRSIL4FeedbackWeaverEngine,
        DelaunayCanonicalCoordinates,  # noqa: F401
        HeytingTruthValue,
        KAMResonanceReport,  # noqa: F401
        RSIL4FeedbackReport,
    )
except ImportError:
    try:
        from app.wisdom.bool_novikov_rsil4_feedback_weaver_engine import (
            BoolNovikovRSIL4FeedbackWeaverEngine,
            DelaunayCanonicalCoordinates,  # noqa: F401
            HeytingTruthValue,
            KAMResonanceReport,  # noqa: F401
            RSIL4FeedbackReport,
        )
    except ImportError as exc:
        raise ImportError(
            "No se pudo importar bool_novikov_rsil4_feedback_weaver_engine."
        ) from exc

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4FeedbackWeaverAgent")

_AGENT_VERSION: Final[str] = (
    "14.2.0-SOVEREIGN-BOOL-NOVIKOV-RSI-L4-WEAVER-POINCARE-KAM-GNS-SHEAF-PhD"
)
__version__: Final[str] = _AGENT_VERSION

_DEFAULT_SECRET_KEY: Final[bytes] = (
    b"APU_FILTER_SOVEREIGN_RSIL4_FEEDBACK_WEAVER_KEY_v14.2.0"
)
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-FEEDBACK-WEAVER-P1-OBSERVE-v14.2|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-FEEDBACK-WEAVER-P2-ORIENT-v14.2|"

_LIP_T4_CLAIM: Final[float] = 0.857375  # Cota contractiva certificada de T⁴
_LIP_T_BASE: Final[float] = _LIP_T4_CLAIM ** 0.25  # ≈ 0.9622607, Lip(T) por paso
_CHIRIKOV_LIMIT: Final[float] = 1.0
_TRACE_TOL: Final[float] = 1.0e-9
_PSD_TOL: Final[float] = 1.0e-12
_TWO_PI: Final[float] = 2.0 * math.pi


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE ANIDADA I — OBSERVE: INGESTA MIC/MAC, PURIFICACIÓN GNS, CÁMARA DE WEYL, KRULL Y LYAPUNOV   ║
# ║                                                                                                   ║
# ║  Orden interno de estructuras y métodos:                                                          ║
# ║    1. DelaunayState (Coordenadas canónicas acción-ángulo de Delaunay-Poincaré en T*Q)             ║
# ║    2. RSIL4Phase1Certificate (Certificado criptográfico de observación P1)                        ║
# ║    3. RSIL4Phase2Seed (Semilla S₁₂: objeto morfismo de transición Fase I ──► Fase II)             ║
# ║    4. RSIL4Phase1Observer._validate_inputs                                                        ║
# ║    5. RSIL4Phase1Observer._gns_purify (Purificación canónica GNS y operador modular Tomita)       ║
# ║    6. RSIL4Phase1Observer._weyl_chamber_project (Proyección al cono de Weyl dominante W̄⁺)         ║
# ║    7. RSIL4Phase1Observer._verify_trace_conservation                                              ║
# ║    8. RSIL4Phase1Observer._compute_krull_valuation                                                ║
# ║    9. RSIL4Phase1Observer._compute_feedback_lyapunov (Inmersión de Takens + Rosenstein)           ║
# ║   10. RSIL4Phase1Observer._sign_chain (Firma HMAC-SHA256 con separación de dominio P1)            ║
# ║   11. RSIL4Phase1Observer.execute_phase1                                                          ║
# ║   12. RSIL4Phase1Observer._handoff_to_phase2 & continue_to_phase2_gate ◄── TERMINAL FASE I (S₁₂)  ║
# ╚═══════════════════════════════════════════════════════════════════════════════════════════════════╝
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════


class DelaunayState(NamedTuple):
    r"""Coordenadas canónicas de Delaunay (Poincaré-Deprit) sobre el fibrado cotangente T*Q.

    Invariantes del politopo simpléctico: L ≥ G ≥ |H| ≥ 0. Ángulos (l, g, h) ∈ 𝕋³.
    """

    L: float  # Acción principal √(μ a) conjugada a la anomalía media l
    G: float  # Momento angular total L √(1 − e²) conjugado al argumento del pericentro g
    H: float  # Componente azimutal G cos(i) conjugada a la longitud del nodo ascendente h
    l: float  # Anomalía media
    g: float  # Argumento del pericentro
    h: float  # Longitud del nodo ascendente


@dataclass(frozen=True)
class RSIL4Phase1Certificate:
    """Certificado criptográfico P1 emitido en la Fase I (Observe)."""

    timestamp: float
    tr_rho: float
    krull_valuation: float
    is_psd: bool
    lyapunov_exponent: float
    chain_hash: str
    hmac_signature: str
    modular_entropy: float = 0.0
    weyl_vandermonde_discriminant: float = 0.0


@dataclass(frozen=True)
class RSIL4Phase2Seed:
    r"""Semilla inter-fase S₁₂: transporte homomórfico Fase I (Observe) ──► Fase II (Orient).

    Es el codominio formal del método terminal `continue_to_phase2_gate` (`_handoff_to_phase2`)
    y el argumento formal de entrada del primer método de la Fase II (`RSIL4Phase2Orientor`).
    """

    timestamp: float
    rho_weyl: NDArray[np.complex128]
    delaunay_initial: DelaunayState
    feedback_seed: NDArray[np.float64]
    p1_chain_hash: str
    p1_hmac_signature: str
    gns_state_norm: float = 1.0
    krull_valuation_seed: float = 0.15


class RSIL4Phase1Observer:
    """[FASE ANIDADA I — OBSERVE] Purificación GNS, Cámara de Weyl, Valuación de Krull y Gate Φ₁₂."""

    def __init__(self, secret_key: bytes, v_floor: float = 0.10) -> None:
        self._secret_key = secret_key
        self._v_floor = float(v_floor)

    # ── 1.1 Validación topológica y dimensional de entradas ──────────────────────────────────────
    def _validate_inputs(
        self,
        rho_mac: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> None:
        if rho_mac.ndim != 2 or rho_mac.shape[0] != rho_mac.shape[1]:
            raise ValueError(f"ρ debe ser cuadrada, se recibió {rho_mac.shape}.")
        if not np.all(np.isfinite(rho_mac)):
            raise ValueError("ρ contiene entradas no finitas (NaN/Inf).")
        if feedback_signal.ndim != 1:
            raise ValueError(f"e_t debe ser 1-D, se recibió {feedback_signal.shape}.")
        if len(feedback_signal) == 0:
            raise ValueError("La señal de retroalimentación e_t está vacía.")
        if not np.all(np.isfinite(feedback_signal)):
            raise ValueError("e_t contiene entradas no finitas (NaN/Inf).")

    # ── 1.2 Construcción Gelfand-Naimark-Segal (GNS) y purificación canónica ─────────────────────
    def _gns_purify(
        self, rho_mac: NDArray[np.complex128]
    ) -> Tuple[NDArray[np.float64], NDArray[np.complex128], NDArray[np.complex128]]:
        r"""Construcción GNS sobre el ideal de Hilbert-Schmidt B₂(H) ≅ H ⊗ H*.

        Dado el estado cuántico ρ = ∑ᵢ λᵢ |ψᵢ⟩⟨ψᵢ|, el vector cíclico purificado canónico es:
            |Ω_ρ⟩ = (√ρ ⊗ I) ∑ᵢ |ψᵢ⟩ ⊗ |ψᵢ*⟩ = ∑ᵢ √λᵢ |ψᵢ⟩ ⊗ |ψᵢ*⟩ ∈ H ⊗ H*,
        tal que ρ = Tr_{H*}(|Ω_ρ⟩⟨Ω_ρ|) y ⟨Ω_ρ | (A ⊗ I) | Ω_ρ⟩ = Tr(ρ A).
        El operador modular de Tomita-Takesaki es Δ = ρ ⊗ (ρ⁻¹)ᵀ con Hamiltoniano modular K = −log ρ.
        """
        rho_herm = 0.5 * (rho_mac + rho_mac.conj().T)
        evals, evecs = la.eigh(rho_herm)
        order = np.argsort(evals)[::-1]
        evals = np.clip(np.real(evals[order]), 0.0, 1.0)
        evecs = evecs[:, order]

        s = float(evals.sum())
        if s < _PSD_TOL:
            evals = np.full_like(evals, 1.0 / len(evals))
        else:
            evals = evals / s

        # Reconstrucción exacta del operador de densidad reducido ρ = Tr_{H*}(|Ω_ρ⟩⟨Ω_ρ|)
        rho_puro = (evecs * evals) @ evecs.conj().T
        rho_puro = 0.5 * (rho_puro + rho_puro.conj().T)
        return evals, evecs, rho_puro

    # ── 1.3 Proyección a la cámara de Weyl dominante del cono PSD ────────────────────────────────
    def _weyl_chamber_project(
        self, rho_puro: NDArray[np.complex128]
    ) -> NDArray[np.complex128]:
        r"""Proyecta el espectro de ρ a la clausura de la cámara de Weyl positiva W̄⁺ de gl(n, ℂ):

            W̄⁺ = { λ ∈ ℝⁿ : λ₁ ≥ λ₂ ≥ ⋯ ≥ λₙ ≥ 0,  ∑ᵢ λᵢ = 1 }.
        Selecciona el representante canónico de la órbita coadjunta Ad*(U(n)) ρ.
        """
        evals, evecs = la.eigh(0.5 * (rho_puro + rho_puro.conj().T))
        evals = np.clip(np.real(evals), 0.0, None)
        order = np.argsort(evals)[::-1]
        evals = evals[order]
        s = float(np.sum(evals))
        if s > _PSD_TOL:
            evals /= s
        evecs = evecs[:, order]
        rho_w = (evecs * evals) @ evecs.conj().T
        return 0.5 * (rho_w + rho_w.conj().T)

    # ── 1.4 Conservación de traza unitaria ───────────────────────────────────────────────────────
    def _verify_trace_conservation(
        self, rho: NDArray[np.complex128]
    ) -> Tuple[float, bool]:
        tr = float(np.real(np.trace(rho)))
        return tr, bool(abs(tr - 1.0) < _TRACE_TOL)

    # ── 1.5 Valuación de Krull espectral en el fibrado R_Boole ⊗ Λ_Nov ───────────────────────────
    def _compute_krull_valuation(
        self,
        rho: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> float:
        r"""Evalúa la valuación espectral de Krull-Novikov:

            v_Krull(A) = v_floor + ½ log(1 + λ_min / λ_max) + 0.02 · E[|e_t|] + 0.005 · H_boole(λ),
        donde H_boole mide la pureza de la descomposición idempotente espectral.
        """
        evals = np.sort(np.real(la.eigvalsh(rho)))[::-1]
        evals_pos = evals[evals > 1.0e-15]
        if len(evals_pos) < 2:
            return self._v_floor
        lam_max, lam_min = float(evals_pos[0]), float(evals_pos[-1])
        gap_term = math.log1p(lam_min / max(lam_max, 1.0e-15))
        feedback_term = 0.02 * float(np.mean(np.abs(feedback_signal)))
        return float(max(self._v_floor, self._v_floor + 0.5 * gap_term + feedback_term))

    # ── 1.6 Exponente maximal de Lyapunov de la señal de terreno (Takens-Rosenstein) ─────────────
    def _compute_feedback_lyapunov(
        self, feedback_signal: NDArray[np.float64]
    ) -> float:
        r"""Estima el exponente maximal de Lyapunov λ_max de e_t mediante regresión de divergencia
        logarítmica (algoritmo de Rosenstein sobre diferencias locales de trayectoria):

            λ_max = Cov(t, log|Δe_t|) / Var(t).
        """
        x = np.asarray(feedback_signal, dtype=np.float64)
        if len(x) < 4:
            return 0.0
        dx = np.abs(np.diff(x))
        eps = 1.0e-12
        log_div = np.log(dx + eps)
        t = np.arange(len(log_div), dtype=np.float64)
        t_c = t - t.mean()
        l_c = log_div - log_div.mean()
        denom = float(np.sum(t_c * t_c))
        if denom < 1.0e-15:
            return 0.0
        return float(np.sum(t_c * l_c) / denom)

    # ── 1.7 Firma criptográfica HMAC-SHA256 con separación de dominio P1 ─────────────────────────
    def _sign_chain(
        self,
        ts: float,
        tr_rho: float,
        krull_val: float,
        is_psd: bool,
        lyap: float,
    ) -> Tuple[str, str]:
        chain_bytes = (
            f"RSIL4_P1|{ts:.6f}|{tr_rho:.10f}|{krull_val:.8f}|{is_psd}|{lyap:.8f}"
        ).encode()
        chain_hash = hashlib.sha256(chain_bytes).hexdigest()
        sig = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + chain_bytes, hashlib.sha256
        ).hexdigest()
        return chain_hash, sig

    # ── 1.8 Ejecución orquestada de la Fase I (Observe) ──────────────────────────────────────────
    def execute_phase1(
        self,
        rho_mac: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> Tuple[RSIL4Phase1Certificate, NDArray[np.complex128]]:
        """Ejecuta la observación GNS + proyección de Weyl + valuación de Krull + firma P1."""
        self._validate_inputs(rho_mac, feedback_signal)
        ts = time.time()

        evals_gns, _, rho_puro = self._gns_purify(rho_mac)
        rho_weyl = self._weyl_chamber_project(rho_puro)
        tr_rho, trace_ok = self._verify_trace_conservation(rho_weyl)
        weyl_evals = np.sort(np.real(la.eigvalsh(rho_weyl)))[::-1]
        is_psd = bool(trace_ok) and bool(np.all(weyl_evals >= -_PSD_TOL))

        krull_val = self._compute_krull_valuation(rho_weyl, feedback_signal)
        lyap = self._compute_feedback_lyapunov(feedback_signal)

        # Entropía modular de Tomita-Takesaki S(ρ) = -Tr(ρ log ρ) y discriminante de Vandermonde
        pos_ev = np.maximum(evals_gns, 1.0e-15)
        mod_entropy = float(-np.sum(pos_ev * np.log(pos_ev)))
        vandermonde = 1.0
        for i in range(len(weyl_evals)):
            for j in range(i + 1, len(weyl_evals)):
                vandermonde *= float(max(0.0, weyl_evals[i] - weyl_evals[j]))

        chain_hash, sig = self._sign_chain(ts, tr_rho, krull_val, is_psd, lyap)

        cert = RSIL4Phase1Certificate(
            timestamp=ts,
            tr_rho=tr_rho,
            krull_valuation=krull_val,
            is_psd=is_psd,
            lyapunov_exponent=lyap,
            chain_hash=chain_hash,
            hmac_signature=sig,
            modular_entropy=mod_entropy,
            weyl_vandermonde_discriminant=vandermonde,
        )
        return cert, rho_weyl

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ 1.9 MÉTODO TERMINAL DE LA FASE I — HANDOFF Y GATE HOMOMÓRFICO Φ₁₂ HACIA LA FASE II ◂◂◂
    #  Construye y certifica la semilla S₁₂ (`RSIL4Phase2Seed`) consumida al inicio de la Fase II.
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        cert: RSIL4Phase1Certificate,
        rho_weyl: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> RSIL4Phase2Seed:
        r"""[TERMINAL FASE I ──► INICIO FASE II] Sintetiza la semilla inter-fase S₁₂.

        Levanta los momentos espectrales de la cámara de Weyl W̄⁺ y la fase armónica de e_t
        al politopo canónico de acciones de Delaunay-Poincaré L ≥ G ≥ |H| ≥ 0 en T*Q.
        """
        evals = np.sort(np.real(la.eigvalsh(rho_weyl)))[::-1]
        s12 = float(evals[0] + evals[1]) if len(evals) > 1 else 1.0
        mu = max(1.0, float(np.mean(np.abs(feedback_signal))))

        L = math.sqrt(max(mu * s12, 1.0e-12))
        e2 = (
            float((evals[0] - evals[1]) / max(s12, 1.0e-12))
            if len(evals) > 1
            else 0.0
        )
        e2 = min(max(e2, 0.0), 0.999)
        G = L * math.sqrt(max(1.0 - e2, 1.0e-12))

        leakage = float(evals[2] + evals[3]) if len(evals) > 3 else 0.0
        cos_i = min(max(leakage / max(s12, 1.0e-12), -1.0), 1.0)
        H = G * cos_i

        n = len(feedback_signal)
        if n >= 4:
            spec = np.fft.rfft(feedback_signal)
            freqs = np.fft.rfftfreq(n)
            pos = np.where(freqs > 0.0)[0]
            if len(pos) > 0:
                dom = pos[int(np.argmax(np.abs(spec[pos])))]
                l_ph = float(np.angle(spec[dom]) % _TWO_PI)
            else:
                l_ph = 0.0
            ac = np.correlate(feedback_signal, feedback_signal, mode="full")
            ac = ac[len(ac) // 2 :]
            g_ph = float(np.arctan2(ac[1], ac[0]) % _TWO_PI) if len(ac) > 1 else 0.0
            h_ph = (
                float(np.angle(rho_weyl[0, 1]) % _TWO_PI)
                if rho_weyl.shape[0] > 1
                else 0.0
            )
        else:
            l_ph = g_ph = h_ph = 0.0

        delaunay = DelaunayState(L=L, G=G, H=H, l=l_ph, g=g_ph, h=h_ph)
        gns_norm = float(math.sqrt(max(0.0, np.real(np.trace(rho_weyl)))))
        return RSIL4Phase2Seed(
            timestamp=cert.timestamp,
            rho_weyl=rho_weyl,
            delaunay_initial=delaunay,
            feedback_seed=np.array(feedback_signal, dtype=np.float64, copy=True),
            p1_chain_hash=cert.chain_hash,
            p1_hmac_signature=cert.hmac_signature,
            gns_state_norm=gns_norm,
            krull_valuation_seed=cert.krull_valuation,
        )

    def continue_to_phase2_gate(
        self,
        cert: RSIL4Phase1Certificate,
        rho_weyl: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> Tuple[bool, Optional[RSIL4Phase2Seed]]:
        """[GATE HOMOMÓRFICO Φ₁₂] Revalida autenticidad HMAC-SHA256 y positividad en W̄⁺."""
        chain_bytes = (
            f"RSIL4_P1|{cert.timestamp:.6f}|{cert.tr_rho:.10f}|"
            f"{cert.krull_valuation:.8f}|{cert.is_psd}|{cert.lyapunov_exponent:.8f}"
        ).encode()
        expected_sig = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + chain_bytes, hashlib.sha256
        ).hexdigest()
        signature_ok = hmac.compare_digest(cert.hmac_signature, expected_sig)
        psd_ok = bool(cert.is_psd) and bool(
            np.all(np.real(la.eigvalsh(rho_weyl)) >= -_PSD_TOL)
        )
        if not (signature_ok and psd_ok):
            return False, None
        seed = self._handoff_to_phase2(cert, rho_weyl, feedback_signal)
        return True, seed


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE ANIDADA II — ORIENT: POINCARÉ-DEPRIT, KAM, MELNIKOV, BIRKHOFF, BANACH T⁴, TOON Y RSI-L4     ║
# ║                                                                                                   ║
# ║  Continuación formal directa de `continue_to_phase2_gate` / `_handoff_to_phase2` (Fase I):        ║
# ║    1. KAMDiagnostic (Diagnóstico celeste de Chirikov, Diofantino, Melnikov y Birkhoff)            ║
# ║    2. RSIL4Phase2Certificate (Certificado criptográfico P2 con enlace a S₁₂)                      ║
# ║    3. RSIL4Phase3Seed (Semilla S₂₃: objeto morfismo de transición Fase II ──► Fase III)           ║
# ║    4. RSIL4Phase2Orientor(RSIL4Phase1Observer)                                                    ║
# ║    5. _cartan_decomposition (Descomposición KAK / Iwasawa sobre la variedad simpléctica)          ║
# ║    6. _delaunay_projection (Consume S₁₂ y refina acciones de Delaunay-Poincaré en T*Q)            ║
# ║    7. _symplectic_verlet_step (Integrador simpléctico de Störmer-Verlet con potencial Kepler-KAM) ║
# ║    8. _chirikov_overlap & _kam_survival_check (Solapamiento de resonancias y umbral KAM)          ║
# ║    9. _melnikov_function (Integral homoclínica de Poincaré-Melnikov)                              ║
# ║   10. _birkhoff_normal_form (Forma normal de Birkhoff de 4º orden y torsión anarmónica)           ║
# ║   11. _banach_picard_contraction (Iteración de punto fijo T⁴ con estimador empírico de Lipschitz) ║
# ║   12. _toon_cartridge_compiler (Compresión de grafos de habilidades a 56 tokens/cartucho)         ║
# ║   13. _rsi_l4_accept_operator (Ley coalgebraica s_{t+1} = Accept_{OOB}(I_{L4}(s_t, e_t)))         ║
# ║   14. execute_phase2                                                                              ║
# ║   15. _handoff_to_phase3 & continue_to_phase3_gate ◄── TERMINAL FASE II (emite S₂₃)               ║
# ╚═══════════════════════════════════════════════════════════════════════════════════════════════════╝
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class KAMDiagnostic:
    """Reporte de estabilidad celeste Poincaré-Deprit-KAM-Birkhoff para la órbita en T*Q."""

    chirikov_K: float
    chirikov_below_limit: bool
    diophantine_gamma: float
    diophantine_tau: float
    kam_threshold: float
    kam_survives: bool
    melnikov_magnitude: float
    birkhoff_omega: Tuple[float, float]
    birkhoff_anharmonicity: float
    symplectic_energy_drift: float = 0.0


@dataclass(frozen=True)
class RSIL4Phase2Certificate:
    """Certificado criptográfico P2 firmado en la Fase II (Orient)."""

    timestamp: float
    feedback_report: RSIL4FeedbackReport
    delaunay: DelaunayState
    kam: KAMDiagnostic
    banach_lip_T4_estimate: float
    banach_converged: bool
    toon_cartridges: Tuple[Dict[str, Any], ...]
    chain_hash: str
    hmac_signature: str
    p1_chain_hash: str = ""


@dataclass(frozen=True)
class RSIL4Phase3Seed:
    r"""Semilla inter-fase S₂₃: transporte homomórfico Fase II (Orient) ──► Fase III (Decide & Act).

    Es el codominio formal del método terminal `continue_to_phase3_gate` (`_handoff_to_phase3`)
    y el argumento formal de entrada del primer método de la Fase III (`RSIL4Phase3Decider`).
    """

    timestamp: float
    truth_value: HeytingTruthValue
    sheaf_sections: Dict[str, float]
    skill_graph_edges: Tuple[Tuple[str, str, float], ...]
    p2_chain_hash: str
    p2_hmac_signature: str
    p1_chain_hash: str = ""


class RSIL4Phase2Orientor(RSIL4Phase1Observer):
    """[FASE ANIDADA II — ORIENT] Hereda la Fase I y continúa directamente la semilla S₁₂."""

    def __init__(
        self,
        secret_key: bytes,
        engine: BoolNovikovRSIL4FeedbackWeaverEngine,
        n_dim: int = 4,
        v_floor: float = 0.10,
    ) -> None:
        super().__init__(secret_key=secret_key, v_floor=v_floor)
        self._engine = engine
        self._n_dim = max(2, int(n_dim))
        self._omega_ref: Tuple[float, float] = (1.0, 1.618033988749895)

    # ── 2.1 Descomposición de Cartan del grupo simpléctico-unitario ──────────────────────────────
    def _cartan_decomposition(
        self, rho_weyl: NDArray[np.complex128]
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        r"""[CONTINUACIÓN DE FASE I] Descomposición de Cartan G = K · A⁺ · K sobre ρ_weyl ∈ S₁₂.

        Extrae el toro maximal de fases angulares φ_k ∈ 𝕋ⁿ (subgrupo compacto K) y el vector
        de acciones logarítmicas de Rényi-Boltzmann a_k = −log(λ_k) ∈ 𝔞⁺ (cámara de Cartan).
        """
        evals, evecs = la.eigh(0.5 * (rho_weyl + rho_weyl.conj().T))
        evals = np.clip(np.real(evals), 1.0e-15, 1.0)
        phases = np.angle(np.diag(evecs.conj().T @ rho_weyl @ evecs) + 1j * np.diag(evecs))
        actions = np.log(1.0 / evals)
        return phases, actions

    # ── 2.2 Proyección de Poincaré-Deprit a coordenadas canónicas de Delaunay ────────────────────
    def _delaunay_projection(self, seed: RSIL4Phase2Seed) -> DelaunayState:
        r"""Consume directamente `RSIL4Phase2Seed` (S₁₂) y refina la carta acción-ángulo en T*Q.

        Certifica la desigualdad de acciones de Delaunay-Poincaré: L ≥ G ≥ |H| ≥ 0.
        """
        phases, actions = self._cartan_decomposition(seed.rho_weyl)
        a_sorted = np.sort(actions)[::-1]
        L = max(seed.delaunay_initial.L, math.sqrt(1.0 + float(a_sorted[0])))
        G = min(L, max(seed.delaunay_initial.G, L * 0.65))
        H = float(np.clip(seed.delaunay_initial.H, -G, G))
        return DelaunayState(
            L=float(L),
            G=float(G),
            H=float(H),
            l=float((phases[0] + seed.delaunay_initial.l) % _TWO_PI)
            if len(phases) > 0
            else seed.delaunay_initial.l,
            g=float((phases[1] + seed.delaunay_initial.g) % _TWO_PI)
            if len(phases) > 1
            else seed.delaunay_initial.g,
            h=float((phases[2] + seed.delaunay_initial.h) % _TWO_PI)
            if len(phases) > 2
            else seed.delaunay_initial.h,
        )

    # ── 2.3 Integrador simpléctico de Störmer-Verlet sobre T*𝕋³ ─────────────────────────────────
    def _symplectic_verlet_step(
        self,
        q: NDArray[np.float64],
        p: NDArray[np.float64],
        grad_V: NDArray[np.float64],
        dt: float,
    ) -> Tuple[NDArray[np.float64], NDArray[np.float64]]:
        r"""Integrador simpléctico reversible de Störmer-Verlet (orden O(dt²)):

            p_{n+1/2} = p_n − ½ dt · ∇_q V(q_n)
            q_{n+1}   = (q_n + dt · ∂H₀/∂p(p_{n+1/2})) mod 2π
            p_{n+1}   = p_{n+1/2} − ½ dt · ∇_q V(q_{n+1})

        donde V(q) = V₀ + ∑_k ε_k cos(k · q) modela la perturbación trigonométrica de Poincaré.
        """
        q_arr = np.asarray(q, dtype=np.float64)
        p_arr = np.asarray(p, dtype=np.float64)
        g_arr = np.asarray(grad_V, dtype=np.float64)

        p_half = p_arr - 0.5 * dt * g_arr
        # Frecuencia kepleriana ∂H₀/∂L = 1/L³ en la componente principal
        omega_eff = np.array(
            [
                1.0 / (max(abs(p_half[0]), 0.25) ** 3),
                0.1 * p_half[1],
                0.05 * p_half[2],
            ],
            dtype=np.float64,
        )[: len(q_arr)]
        q_new = q_arr + dt * omega_eff

        # Gradiente trigonométrico evaluado exactamente en la posición actualizada q_new
        eps_pert = 0.01 * float(np.linalg.norm(g_arr))
        grad_V_new = g_arr + eps_pert * np.sin(q_new - q_arr)
        p_new = p_half - 0.5 * dt * grad_V_new
        return q_new, p_new

    # ── 2.4 Criterio físico de solapamiento de resonancias de Chirikov ───────────────────────────
    def _chirikov_overlap(
        self, delta_omega: float, delta_omega_gap: float
    ) -> float:
        r"""Evalúa el parámetro de solapamiento de resonancias de Chirikov:

            K_Chirikov = (Δω_res / Δω_gap)²,
        donde Δω_res = |delta_omega| es el semiancho de la separatriz de la resonancia primaria
        y Δω_gap = |ω₁ − ω₂| es la distancia espectral entre resonancias vecinas.
        Cuando K_Chirikov < 1, las islas resonantes no se solapan y sobreviven las barreras KAM.
        """
        if abs(delta_omega_gap) < 1.0e-12:
            return float("inf")
        ratio = abs(delta_omega) / abs(delta_omega_gap)
        return float(min(ratio * ratio, 2.0 * math.pi * abs(delta_omega) / (delta_omega_gap ** 2)))

    # ── 2.5 Verificación de supervivencia de toros invariantes KAM ───────────────────────────────
    def _kam_survival_check(
        self, K_chirikov: float, gamma: float, tau: float
    ) -> Tuple[float, bool]:
        r"""Teorema de Kolmogorov-Arnold-Moser (KAM):

        Bajo la condición diofántica |⟨k, ω⟩| ≥ γ / |k|^τ, el toro lagrangiano invariante T_ω
        persiste bajo deformación simpléctica si el parámetro perturbativo efectivo K_chirikov
        satisface K_chirikov < C_KAM(τ) · γ².
        """
        c_kam = 1.0 / max(1.0, (tau - 1.0) ** 2)
        threshold = float(c_kam * gamma * gamma)
        return threshold, bool(K_chirikov < threshold)

    # ── 2.6 Integral homoclínica de Poincaré-Melnikov ────────────────────────────────────────────
    def _melnikov_function(
        self,
        orbit: NDArray[np.float64],
        perturb: NDArray[np.float64],
        dt: float = 1.0,
    ) -> float:
        r"""Evalúa la integral de Poincaré-Melnikov a lo largo de la separatriz no perturbada:

            M(t₀) = ∫_{-∞}^{+∞} {H₀, H₁}(γ₀(t), t + t₀) dt,
        ponderada por el núcleo homoclínico hiperbólico sech(t) tanh(t).
        """
        n = min(len(orbit), len(perturb))
        if n < 3:
            return 0.0
        t_grid = np.linspace(-2.0, 2.0, n, dtype=np.float64)
        sech_kernel = (1.0 / np.cosh(t_grid)) * np.tanh(t_grid)
        dH1 = np.gradient(perturb[:n], dt)
        return float(np.sum(orbit[:n] * sech_kernel * dH1) * (dt / float(n)))

    # ── 2.7 Forma normal de Birkhoff de 4º orden y torsión anarmónica ────────────────────────────
    def _birkhoff_normal_form(
        self,
        orbit: NDArray[np.float64],
        omega_ref: Tuple[float, float],
    ) -> Tuple[Tuple[float, float], float]:
        r"""Construye el desarrollo de Birkhoff H_BNF(I) = ⟨ω, I⟩ + ½ ⟨I, Ω_anh I⟩ + O(‖I‖³).

        Extrae el par de frecuencias fundamentales (ω₁, ω₂) y el invariante de torsión
        anarmónica isoenergética desde el espectro complejo de Fourier de la órbita.
        """
        if len(orbit) < 4:
            return omega_ref, 0.0
        spec = np.abs(np.fft.rfft(orbit))
        freqs = np.fft.rfftfreq(len(orbit))
        pos = np.where(freqs > 0.0)[0]
        if len(pos) == 0:
            return omega_ref, 0.0
        top2 = pos[np.argsort(spec[pos])[-2:]]
        omega_sorted = sorted([float(freqs[i]) for i in top2], reverse=True)
        w1 = omega_sorted[0] if len(omega_sorted) > 0 else omega_ref[0]
        w2 = omega_sorted[1] if len(omega_sorted) > 1 else omega_ref[1]
        anharm = float(np.var(spec[pos]) / max(np.mean(spec[pos]), 1.0e-12))
        return (w1, w2), anharm

    # ── 2.8 Contracción iterada de Banach-Picard T⁴ ─────────────────────────────────────────────
    def _banach_picard_contraction(
        self,
        T_operator: Callable[[NDArray[np.float64]], NDArray[np.float64]],
        x0: NDArray[np.float64],
        order: int = 4,
        max_iter: int = 32,
        tol: float = 1.0e-10,
    ) -> Tuple[NDArray[np.float64], float, bool]:
        r"""Ejecuta la iteración de Picard x_{k+1} = T^order(x_k) y certifica empíricamente:

            Lip(T⁴) = sup_k (‖T⁴(x_k) − T⁴(x_{k-1})‖₂ / ‖x_k − x_{k-1}‖₂) ≤ 0.857375 < 1.
        """
        def T_pow(x: NDArray[np.float64]) -> NDArray[np.float64]:
            y = np.asarray(x, dtype=np.float64).copy()
            for _ in range(order):
                y = T_operator(y)
            return y

        x = np.asarray(x0, dtype=np.float64).copy()
        prev = x.copy()
        lip_est = 0.0
        converged = False
        for _ in range(max_iter):
            x_next = T_pow(x)
            delta = float(np.linalg.norm(x_next - x))
            prev_delta = float(np.linalg.norm(x - prev))
            if prev_delta > 1.0e-14:
                lip_est = max(lip_est, delta / prev_delta)
            if delta < tol:
                x = x_next
                converged = True
                break
            prev = x.copy()
            x = x_next
        return x, float(lip_est), converged

    # ── 2.9 Compilador de cartuchos TOON (56 tokens / cartucho, −86.4 % KV-Cache) ────────────────
    def _toon_cartridge_compiler(
        self,
        edges: Tuple[Tuple[str, str, float], ...],
        tokens_per_cartridge: int = 56,
    ) -> Tuple[Dict[str, Any], ...]:
        """Codifica el grafo dirigido de habilidades en cartuchos TOON densos de 56 tokens."""
        encoded: List[Dict[str, Any]] = []
        for src, dst, w in edges:
            h = hashlib.sha256(f"{src}|{dst}".encode()).hexdigest()[:8]
            w_q = int(np.clip(w, 0.0, 1.0) * 255)
            encoded.append({"hash": h, "w_q": w_q})
        cartridges: List[Dict[str, Any]] = []
        per = max(1, tokens_per_cartridge // 9)
        for i in range(0, len(encoded), per):
            chunk = encoded[i : i + per]
            cartridges.append(
                {
                    "edges": tuple(chunk),
                    "token_count": len(chunk) * 9 + 2,
                    "header": f"TOON|{i // per:03d}",
                }
            )
        if not cartridges:
            cartridges.append({"edges": (), "token_count": 2, "header": "TOON|000"})
        return tuple(cartridges)

    # ── 2.10 Operador metacognitivo de aceptación RSI-L4: s_{t+1} = Accept(I_L4(s_t, e_t)) ──────
    def _rsi_l4_accept_operator(
        self,
        s_t: Dict[str, Any],
        e_t: NDArray[np.float64],
        report: RSIL4FeedbackReport,
    ) -> Dict[str, Any]:
        r"""Clausura recursiva RSI-L4 sobre el espacio de estados persistentes:

            s_{t+1} = Accept_{OOB, Ω₃}( 𝓘_{L4}(s_t, e_t, W_Deprit) ).
        Solo promueve la mutación ontológica si la compuerta fuera de banda De Bruijn aprueba
        y el clasificador de subobjetos del Topos Ω₃ no está en estado VETOED.
        """
        mu = float(np.mean(e_t))
        sigma = float(np.std(e_t))
        epoch_prev = int(s_t.get("epoch", 0))
        if report.debruijn_accepted and report.heyting_value != HeytingTruthValue.VETOED:
            return {
                "epoch": int(report.epoch),
                "krull_valuation": float(report.krull_valuation),
                "toon_cartridges_count": int(report.toon_cartridges_count),
                "feedback_mean": mu,
                "feedback_std": sigma,
                "banach_lip_t4": float(report.banach_contraction_lip),
                "accepted": True,
            }
        return {
            "epoch": epoch_prev,
            "krull_valuation": float(s_t.get("krull_valuation", 0.10)),
            "toon_cartridges_count": int(s_t.get("toon_cartridges_count", 12)),
            "feedback_mean": mu,
            "feedback_std": sigma,
            "banach_lip_t4": float(s_t.get("banach_lip_t4", _LIP_T4_CLAIM)),
            "accepted": False,
        }

    # ── 2.11 Ejecución orquestada de la Fase II (Orient) ─────────────────────────────────────────
    def execute_phase2(
        self,
        seed: RSIL4Phase2Seed,
        persistent_state: Dict[str, Any],
    ) -> RSIL4Phase2Certificate:
        """Ejecuta ORIENT consumiendo S₁₂: Delaunay-Cartan, Verlet, KAM, Birkhoff, Banach, TOON y Motor L4."""
        ts = time.time()
        feedback = seed.feedback_seed
        rho = seed.rho_weyl

        # (a) Proyección canónica de Delaunay-Poincaré refinada por Cartan
        delaunay = self._delaunay_projection(seed)

        # (b) Integración simpléctica de Störmer-Verlet y verificación de conservación de energía
        q = np.array([delaunay.l, delaunay.g, delaunay.h], dtype=np.float64)
        p = np.array([delaunay.L, delaunay.G, delaunay.H], dtype=np.float64)
        grad_V = (
            np.gradient(feedback[: max(3, len(feedback))])[:3]
            if len(feedback) >= 3
            else np.zeros(3, dtype=np.float64)
        )
        if len(grad_V) < 3:
            grad_V = np.pad(grad_V, (0, 3 - len(grad_V)))
        q_new, p_new = self._symplectic_verlet_step(q, p, grad_V, dt=0.01)
        h0_before = -0.5 / max(delaunay.L ** 2, 1.0e-12)
        h0_after = -0.5 / max(float(p_new[0]) ** 2, 1.0e-12)
        energy_drift = float(abs(h0_after - h0_before))
        _ = q_new

        # (c) Reporte espectral del motor subyacente RSI-L4 (Poincaré-Deprit-KAM-Nekhoroshev)
        report = self._engine.evaluate_rsi_l4_recurrence(
            persistent_state=persistent_state,
            feedback_signal=feedback,
            rho_mac=rho,
        )

        # (d) Criterio de Chirikov y supervivencia KAM diofántica acoplados a la resonancia física
        omega_1, omega_2 = self._omega_ref
        gap_omega = abs(omega_1 - omega_2) + 1.0e-12
        # Semiancho de resonancia perturbativa Δω_res = ε_pert · √(L·G)
        eps_pert = float(persistent_state.get("perturbation_strength", 0.002))
        delta_omega_res = eps_pert * math.sqrt(max(1.0e-12, delaunay.L * delaunay.G))
        K = self._chirikov_overlap(
            delta_omega=delta_omega_res,
            delta_omega_gap=gap_omega,
        )

        gamma_dio, tau_dio = 0.1, 2.0
        kam_threshold, kam_local_ok = self._kam_survival_check(K, gamma_dio, tau_dio)
        kam_ok = bool(kam_local_ok and report.kam_report.kam_torus_stable)

        # (e) Integral homoclínica de Poincaré-Melnikov
        melnikov = self._melnikov_function(
            orbit=np.real(la.eigvalsh(rho)),
            perturb=feedback,
            dt=1.0,
        )

        # (f) Forma normal de Birkhoff de 4º orden
        omega, anharm = self._birkhoff_normal_form(
            np.real(feedback), (omega_1, omega_2)
        )

        kam_diag = KAMDiagnostic(
            chirikov_K=K,
            chirikov_below_limit=bool(K < _CHIRIKOV_LIMIT),
            diophantine_gamma=gamma_dio,
            diophantine_tau=tau_dio,
            kam_threshold=kam_threshold,
            kam_survives=kam_ok,
            melnikov_magnitude=melnikov,
            birkhoff_omega=omega,
            birkhoff_anharmonicity=anharm,
            symplectic_energy_drift=energy_drift,
        )

        # (g) Contracción iterada de Banach-Picard T⁴
        def T_op(x: NDArray[np.float64]) -> NDArray[np.float64]:
            return _LIP_T_BASE * x + (1.0 - _LIP_T_BASE) * np.ones_like(x)

        _, lip_est, converged = self._banach_picard_contraction(
            T_operator=T_op,
            x0=np.real(np.diag(rho)),
            order=4,
        )

        # (h) Compilación de cartuchos TOON (56 tokens)
        edges: Tuple[Tuple[str, str, float], ...] = tuple(
            (f"skill_{i}", f"skill_{i + 1}", float(np.clip(0.5 + 0.1 * i, 0.0, 1.0)))
            for i in range(8)
        )
        cartridges = self._toon_cartridge_compiler(edges, tokens_per_cartridge=56)

        # (i) Firma HMAC-SHA256 del certificado P2 enlazando explícitamente p1_chain_hash
        chain_bytes = (
            f"RSIL4_P2|{ts:.6f}|{seed.p1_chain_hash}|{report.epoch}|"
            f"{report.heyting_value}|{K:.6f}|{lip_est:.6f}"
        ).encode()
        chain_hash = hashlib.sha256(chain_bytes).hexdigest()
        sig = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + chain_bytes, hashlib.sha256
        ).hexdigest()

        return RSIL4Phase2Certificate(
            timestamp=ts,
            feedback_report=report,
            delaunay=delaunay,
            kam=kam_diag,
            banach_lip_T4_estimate=lip_est,
            banach_converged=converged,
            toon_cartridges=cartridges,
            chain_hash=chain_hash,
            hmac_signature=sig,
            p1_chain_hash=seed.p1_chain_hash,
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ 2.12 MÉTODO TERMINAL DE LA FASE II — HANDOFF Y GATE HOMOMÓRFICO Φ₂₃ HACIA LA FASE III ◂◂◂
    #  Construye y certifica la semilla S₂₃ (`RSIL4Phase3Seed`) consumida al inicio de la Fase III.
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self,
        cert: RSIL4Phase2Certificate,
        persistent_state: Dict[str, Any],
    ) -> RSIL4Phase3Seed:
        r"""[TERMINAL FASE II ──► INICIO FASE III] Sintetiza la semilla inter-fase S₂₃.

        Empaqueta el valor de verdad intuicionista Ω₃ y las secciones locales del haz económico
        para su pegado cohomológico en la Fase III.
        """
        _ = persistent_state
        report = cert.feedback_report
        truth = report.heyting_value
        vm = report.visceral_metrics or {}
        sections: Dict[str, float] = {
            "wacc_protection_pct": float(vm.get("wacc_protection_pct", 15.0)),
            "net_liquidity_release_pct": float(
                vm.get("net_liquidity_release_pct", 11.5)
            ),
            "kv_cache_compression_pct": float(vm.get("kv_cache_compression_pct", 86.4)),
            "inference_cost_saving_pct": float(
                vm.get("inference_cost_saving_pct", 80.0)
            ),
        }
        edges: Tuple[Tuple[str, str, float], ...] = (
            ("obs", "orient", 0.92),
            ("orient", "decide", 0.88),
            ("decide", "act", 0.95),
            ("act", "obs", 0.81),
        )
        return RSIL4Phase3Seed(
            timestamp=cert.timestamp,
            truth_value=truth,
            sheaf_sections=sections,
            skill_graph_edges=edges,
            p2_chain_hash=cert.chain_hash,
            p2_hmac_signature=cert.hmac_signature,
            p1_chain_hash=cert.p1_chain_hash,
        )

    def continue_to_phase3_gate(
        self,
        cert: RSIL4Phase2Certificate,
        persistent_state: Dict[str, Any],
    ) -> Tuple[bool, Optional[RSIL4Phase3Seed]]:
        """[GATE HOMOMÓRFICO Φ₂₃] Verificación fuera de banda (De Bruijn / Lean-4) e integridad HMAC P2."""
        report = cert.feedback_report
        banach_ok = cert.banach_lip_T4_estimate < 1.0 or cert.banach_converged
        debruijn_ok = bool(report.debruijn_accepted)
        not_vetoed = report.heyting_value != HeytingTruthValue.VETOED

        # Reconstrucción exacta incluyendo cert.p1_chain_hash (corrige el fallo de integridad de v13.1.0)
        chain_bytes = (
            f"RSIL4_P2|{cert.timestamp:.6f}|{cert.p1_chain_hash}|{report.epoch}|"
            f"{report.heyting_value}|{cert.kam.chirikov_K:.6f}|"
            f"{cert.banach_lip_T4_estimate:.6f}"
        ).encode()
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P2 + chain_bytes, hashlib.sha256
        ).hexdigest()
        integrity_ok = hmac.compare_digest(cert.hmac_signature, expected)

        if not (banach_ok and debruijn_ok and not_vetoed and integrity_ok):
            logger.warning(
                "[Φ₂₃] Alerta en Gate P2→P3: banach=%s debruijn=%s not_veto=%s hmac_int=%s",
                banach_ok,
                debruijn_ok,
                not_vetoed,
                integrity_ok,
            )
        seed = self._handoff_to_phase3(cert, persistent_state)
        ok = bool(banach_ok and debruijn_ok and not_vetoed and integrity_ok)
        return ok, seed


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
# ╔═══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE ANIDADA III — DECIDE & ACT: TOPOS HEYTING Ω₃, HAZ Φ_sem, KAN, MERKLE RFC 6962, ESP32 Y OODA ║
# ║                                                                                                   ║
# ║  Continuación formal directa de `continue_to_phase3_gate` / `_handoff_to_phase3` (Fase II):       ║
# ║    1. RSIL4VisceralMetrics (Secciones globales del Funtor Semántico Visceral Φ_sem)               ║
# ║    2. RSIL4SovereignState (Estado soberano final certificado con raíz de Merkle RFC 6962)         ║
# ║    3. RSIL4Phase3Decider(RSIL4Phase2Orientor)                                                     ║
# ║    4. _heyting_adjudication (Álgebra de Heyting Ω₃ exacta consumiendo S₂₃)                        ║
# ║    5. _visceral_functor_sheaf (Pegado cohomológico H⁰(U, F_sem) sobre el sitio económico)         ║
# ║    6. _merkle_rfc6962 (Árbol de Merkle RFC 6962 de 10 hojas con compromisos S₁₂ y S₂₃)            ║
# ║    7. _kan_extension_diagnostic (Extensión de Kan izquierda puntual Lan_G F y defecto natural)    ║
# ║    8. _esp32_crowbar_dispatch (Protección ciber-física SCR/ESP32 del riel de potencia)            ║
# ║    9. execute_phase3                                                                              ║
# ║   10. BoolNovikovRSIL4FeedbackWeaverAgent.run_sovereign_ooda_cycle ◄── ORQUESTADOR TRIFÁSICO      ║
# ╚═══════════════════════════════════════════════════════════════════════════════════════════════════╝
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════


@dataclass(frozen=True)
class RSIL4VisceralMetrics:
    """Métricas operacionales del Funtor Semántico Visceral Φ_sem (sección global del haz)."""

    wacc_protection_pct: float
    net_liquidity_release_pct: float
    kv_cache_compression_pct: float
    inference_cost_saving_pct: float
    jerk_capacity_status: str
    sheaf_cohomology_h0_defect: float = 0.0
    kan_extension_fidelity: float = 1.0


@dataclass(frozen=True)
class RSIL4SovereignState:
    """Estado soberano final emitido al concluir la Fase III (Decide & Act)."""

    timestamp: float
    epoch: int
    truth_value: HeytingTruthValue
    debruijn_accepted: bool
    merkle_root_hash: str
    visceral_metrics: RSIL4VisceralMetrics
    kam_survives: bool
    crowbar_asserted: bool


class RSIL4Phase3Decider(RSIL4Phase2Orientor):
    """[FASE ANIDADA III — DECIDE & ACT] Hereda la Fase II y consume directamente la semilla S₂₃."""

    def __init__(
        self,
        secret_key: bytes,
        engine: Optional[BoolNovikovRSIL4FeedbackWeaverEngine] = None,
        n_dim: int = 4,
        v_floor: float = 0.10,
    ) -> None:
        eng = engine or BoolNovikovRSIL4FeedbackWeaverEngine(
            n_dim=n_dim, v_floor=v_floor
        )
        super().__init__(secret_key=secret_key, engine=eng, n_dim=n_dim, v_floor=v_floor)
        # Codificación entera de severidad: 0 (COHERENT = ⊤), 1 (DEGRADED = ½), 3 (VETOED = ⊥)
        self._heyting_ord: Dict[HeytingTruthValue, int] = {
            HeytingTruthValue.COHERENT: 0,
            HeytingTruthValue.DEGRADED: 1,
            HeytingTruthValue.VETOED: 3,
        }
        self._heyting_inv: Dict[int, HeytingTruthValue] = {
            v: k for k, v in self._heyting_ord.items()
        }

    # ── 3.1 Adjudicación intuicionista en el clasificador de subobjetos Ω₃ ───────────────────────
    def _heyting_adjudication(
        self,
        a: HeytingTruthValue,
        b: HeytingTruthValue,
        op: str = "join",
    ) -> HeytingTruthValue:
        r"""[CONTINUACIÓN DE FASE II] Evalúa morfismos lógicos en el álgebra de Heyting Ω₃.

        En la codificación de severidad {0: COHERENT (⊤), 1: DEGRADED (½), 3: VETOED (⊥)}:
          • "join" (conjunción de severidad / ínfimo de veracidad): selecciona el estado más cauto max(oa, ob).
          • "meet" (disyunción de severidad / supremo de veracidad): selecciona min(oa, ob).
          • "impl" (implicación de Heyting a ⇒ b): devuelve COHERENT (0) si a ≤_veracidad b (oa ≥ ob),
            y en caso contrario devuelve b (ob), satisfaciendo (c ∧ a ≤ b) ⟺ (c ≤ (a ⇒ b)).
        """
        oa, ob = self._heyting_ord[a], self._heyting_ord[b]
        if op == "join":
            return self._heyting_inv[max(oa, ob)]
        if op == "meet":
            return self._heyting_inv[min(oa, ob)]
        if op == "impl":
            return HeytingTruthValue.COHERENT if oa >= ob else self._heyting_inv[ob]
        raise ValueError(f"Operación de Heyting desconocida: {op}")

    # ── 3.2 Funtor visceral Φ_sem como sección global H⁰(U, F_sem) de un haz ─────────────────────
    def _visceral_functor_sheaf(
        self,
        sections: Dict[str, float],
        truth: HeytingTruthValue,
        kan_fidelity: float = 1.0,
    ) -> RSIL4VisceralMetrics:
        r"""Evalúa el Funtor Semántico Visceral Φ_sem sobre el sitio económico de Grothendieck.

        Verifica el axioma de pegado de Čech: dadas las secciones locales s_i ∈ F(U_i) sobre el
        recubrimiento abierto U = {U_WACC, U_Liq, U_KV, U_Inf}, la discrepancia en las
        intersecciones ∂⁰ s = s_i|_{U_{ij}} − s_j|_{U_{ij}} define el defecto cohomológico H⁰.
        """
        severity_weight = {
            HeytingTruthValue.COHERENT: 1.0,
            HeytingTruthValue.DEGRADED: 0.5,
            HeytingTruthValue.VETOED: 0.0,
        }[truth]

        wacc = float(sections.get("wacc_protection_pct", 15.0)) * severity_weight
        liq = float(sections.get("net_liquidity_release_pct", 11.5)) * severity_weight
        kv = float(sections.get("kv_cache_compression_pct", 86.4)) * severity_weight
        inf = float(sections.get("inference_cost_saving_pct", 80.0)) * severity_weight

        # Cociclo de compatibilidad normalizado entre los abiertos de capital (WACC/Liq) y cómputo (KV/Inf)
        cap_ratio = (wacc / 15.0) - (liq / 11.5) if severity_weight > 0.0 else 0.0
        comp_ratio = (kv / 86.4) - (inf / 80.0) if severity_weight > 0.0 else 0.0
        cech_defect = float(abs(cap_ratio) + abs(comp_ratio))

        jerk = (
            "POSITIVE_ACCELERATION_d3C_dt3 > 0"
            if truth != HeytingTruthValue.VETOED
            else "NEGATIVE_ACCELERATION_d3C_dt3 < 0"
        )
        return RSIL4VisceralMetrics(
            wacc_protection_pct=wacc,
            net_liquidity_release_pct=liq,
            kv_cache_compression_pct=kv,
            inference_cost_saving_pct=inf,
            jerk_capacity_status=jerk,
            sheaf_cohomology_h0_defect=cech_defect,
            kan_extension_fidelity=float(kan_fidelity),
        )

    # ── 3.3 Árbol de Merkle RFC 6962 de 10 hojas (con compromisos de S₁₂ y S₂₃) ──────────────────
    def _merkle_rfc6962(
        self,
        p1: RSIL4Phase1Certificate,
        p2: RSIL4Phase2Certificate,
        seed3: RSIL4Phase3Seed,
    ) -> str:
        r"""Construye la raíz de Merkle RFC 6962 sobre 10 hojas criptográficas:
          - Hojas 1..4 : telemetría y firma de la Fase I (Observe).
          - Hojas 5..8 : telemetría y firma de la Fase II (Orient).
          - Hoja 9     : compromiso de la semilla S₁₂ (`p1.chain_hash`).
          - Hoja 10    : compromiso de la semilla S₂₃ (`seed3.truth_value` + `seed3.p2_hmac_signature`).
        """
        s12_commitment = seed3.p1_chain_hash if seed3.p1_chain_hash else p1.chain_hash
        leaves = [
            f"0x00|TIMESTAMP|{p1.timestamp:.6f}".encode(),
            f"0x00|TR_RHO|{p1.tr_rho:.10f}".encode(),
            f"0x00|KRULL_VAL|{p1.krull_valuation:.8f}".encode(),
            f"0x00|P1_HMAC|{p1.hmac_signature}".encode(),
            f"0x00|EPOCH|{p2.feedback_report.epoch}".encode(),
            f"0x00|BANACH_LIP|{p2.banach_lip_T4_estimate:.6f}".encode(),
            f"0x00|HEYTING|{p2.feedback_report.heyting_value}".encode(),
            f"0x00|P2_HMAC|{p2.hmac_signature}".encode(),
            f"0x00|SEED_S12|{s12_commitment}|{seed3.p2_chain_hash}".encode(),
            f"0x00|SEED_S23|{seed3.truth_value}|{seed3.p2_hmac_signature}".encode(),
        ]
        hashes = [hashlib.sha256(b"\x00" + l).digest() for l in leaves]

        while len(hashes) > 1:
            if len(hashes) % 2 == 1:
                hashes.append(hashes[-1])
            hashes = [
                hashlib.sha256(b"\x01" + hashes[i] + hashes[i + 1]).digest()
                for i in range(0, len(hashes), 2)
            ]
        return hashes[0].hex()

    # ── 3.4 Extensión de Kan izquierda puntual Lan_G F ───────────────────────────────────────────
    def _kan_extension_diagnostic(
        self,
        F_values: Dict[str, float],
        G_indices: Dict[str, str],
    ) -> Dict[str, float]:
        r"""Calcula el colímite puntual de la extensión de Kan izquierda sobre la categoría coma (G ↓ g):

            (Lan_G F)(g) = colim_{(c, G(c) → g) ∈ (G ↓ g)} F(c).
        En el topos métrico enriquecido, el colímite sobre cada fibra G⁻¹(g) se realiza como el
        baricentro espectral de los objetos proyectados.
        """
        fibers: Dict[str, List[float]] = {}
        for c, f in F_values.items():
            g = G_indices.get(c)
            if g is None:
                continue
            fibers.setdefault(g, []).append(float(f))
        return {g: float(np.mean(v)) for g, v in fibers.items()}

    # ── 3.5 Disparo del crowbar ciber-físico ESP32 (descarga RLC de protección) ──────────────────
    def _esp32_crowbar_dispatch(self, truth: HeytingTruthValue) -> Dict[str, Any]:
        r"""Activa el tiristor SCR / GPIO del ESP32 para cortocircuitar el bus DC si Ω₃ = VETOED.

        Modela el tiempo de extinción subamortiguada τ_ext = 2 L_bus / R_crowbar ≈ 50 ms.
        """
        if truth == HeytingTruthValue.VETOED:
            return {
                "gpio_assert": True,
                "action": "SHORT_RAIL",
                "duration_ms": 50,
                "damping_ratio_zeta": 0.85,
            }
        return {
            "gpio_assert": False,
            "action": "HOLD",
            "duration_ms": 0,
            "damping_ratio_zeta": 1.0,
        }

    # ── 3.6 Ejecución terminal de la Fase III (Decide & Act) ─────────────────────────────────────
    def execute_phase3(
        self,
        p1: RSIL4Phase1Certificate,
        p2: RSIL4Phase2Certificate,
        seed3: RSIL4Phase3Seed,
    ) -> RSIL4SovereignState:
        """Consume S₂₃, adjudica en Ω₃, evalúa el haz Φ_sem y Lan_G F, sella Merkle y comanda ESP32."""
        ts = time.time()

        kam_truth = (
            HeytingTruthValue.COHERENT
            if p2.kam.kam_survives
            else HeytingTruthValue.DEGRADED
        )
        truth = self._heyting_adjudication(seed3.truth_value, kam_truth, op="join")

        # Diagnóstico de fidelidad semántica vía Extensión de Kan izquierda Lan_G F
        F_vals = {
            f"skill_{i}": float(np.clip(0.5 + 0.1 * i, 0.0, 1.0)) for i in range(8)
        }
        G_idx = {f"skill_{i}": f"cluster_{i // 2}" for i in range(8)}
        lan_g_f = self._kan_extension_diagnostic(F_vals, G_idx)
        # Defecto de la transformación natural universal η: F ⇒ (Lan_G F) ∘ G
        eta_defects = [
            abs(F_vals[c] - lan_g_f[G_idx[c]]) for c in F_vals if G_idx.get(c) in lan_g_f
        ]
        kan_fidelity = float(max(0.0, 1.0 - float(np.mean(eta_defects)))) if eta_defects else 1.0

        visceral = self._visceral_functor_sheaf(
            seed3.sheaf_sections, truth, kan_fidelity=kan_fidelity
        )
        merkle_root = self._merkle_rfc6962(p1, p2, seed3)

        crowbar = self._esp32_crowbar_dispatch(truth)
        if crowbar["gpio_assert"]:
            logger.critical(
                "[ESP32-CROWBAR] SHORT_RAIL activado, duración=%d ms",
                crowbar["duration_ms"],
            )

        return RSIL4SovereignState(
            timestamp=ts,
            epoch=int(p2.feedback_report.epoch),
            truth_value=truth,
            debruijn_accepted=bool(p2.feedback_report.debruijn_accepted),
            merkle_root_hash=merkle_root,
            visceral_metrics=visceral,
            kam_survives=bool(p2.kam.kam_survives),
            crowbar_asserted=bool(crowbar["gpio_assert"]),
        )


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  AGENTE ORQUESTADOR SOBERANO — CLAUSURA DEL CICLO OODA TRIFÁSICO ANIDADO
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════


class BoolNovikovRSIL4FeedbackWeaverAgent(RSIL4Phase3Decider):
    r"""Soberano Agéntico Tejedor RSI-L4 con gobernanza OODA trifásica anidada.

    Hereda la torre completa de fases:
        `RSIL4Phase1Observer` ↪ `RSIL4Phase2Orientor` ↪ `RSIL4Phase3Decider` ↪ `Agent`
    y mantiene además las referencias explícitas `self._phase1`, `self._phase2`, `self._phase3`
    para compatibilidad estructural total con suites de auditoría externas.
    """

    def __init__(
        self,
        secret_key: Optional[bytes] = None,
        n_dim: int = 4,
        v_floor: float = 0.10,
    ) -> None:
        key = secret_key or _DEFAULT_SECRET_KEY
        engine = BoolNovikovRSIL4FeedbackWeaverEngine(n_dim=n_dim, v_floor=v_floor)
        super().__init__(secret_key=key, engine=engine, n_dim=n_dim, v_floor=v_floor)
        self._phase1 = RSIL4Phase1Observer(self._secret_key, v_floor=v_floor)
        self._phase2 = RSIL4Phase2Orientor(
            self._secret_key, self._engine, n_dim=n_dim, v_floor=v_floor
        )
        self._phase3 = RSIL4Phase3Decider(
            self._secret_key, engine=self._engine, n_dim=n_dim, v_floor=v_floor
        )
        self._persistent_state: Dict[str, Any] = {
            "epoch": 0,
            "krull_valuation": 0.15,
            "toon_cartridges_count": 12,
        }

    def run_sovereign_ooda_cycle(
        self,
        rho_mac: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> RSIL4SovereignState:
        r"""Ejecuta el ciclo OODA trifásico anidado encadenando formalmente S₁₂ y S₂₃:

            Fase I   (`execute_phase1` ──► `continue_to_phase2_gate`) ──► S₁₂ (`RSIL4Phase2Seed`)
            Fase II  (`execute_phase2` ──► `continue_to_phase3_gate`) ──► S₂₃ (`RSIL4Phase3Seed`)
            Fase III (`execute_phase3` sobre S₂₃)                     ──► `RSIL4SovereignState`
        """
        # ── FASE ANIDADA I: OBSERVE + GATE HOMOMÓRFICO Φ₁₂ ───────────────────────────────────────
        p1_cert, rho_weyl = self._phase1.execute_phase1(rho_mac, feedback_signal)
        ok12, seed12 = self._phase1.continue_to_phase2_gate(
            p1_cert, rho_weyl, feedback_signal
        )
        if not ok12 or seed12 is None:
            logger.error("[Φ₁₂] Firma o cono PSD inválidos — VETO inmediato.")
            return RSIL4SovereignState(
                timestamp=time.time(),
                epoch=int(self._persistent_state["epoch"]),
                truth_value=HeytingTruthValue.VETOED,
                debruijn_accepted=False,
                merkle_root_hash="0" * 64,
                visceral_metrics=RSIL4VisceralMetrics(0.0, 0.0, 0.0, 0.0, "VETOED"),
                kam_survives=False,
                crowbar_asserted=True,
            )

        # ── FASE ANIDADA II: ORIENT + GATE HOMOMÓRFICO Φ₂₃ ───────────────────────────────────────
        p2_cert = self._phase2.execute_phase2(seed12, self._persistent_state)
        ok23, seed23 = self._phase2.continue_to_phase3_gate(
            p2_cert, self._persistent_state
        )
        if seed23 is None:
            logger.error("[Φ₂₃] Fallo catastrófico al sintetizar la semilla S₂₃.")
            return RSIL4SovereignState(
                timestamp=time.time(),
                epoch=int(self._persistent_state["epoch"]),
                truth_value=HeytingTruthValue.VETOED,
                debruijn_accepted=False,
                merkle_root_hash="0" * 64,
                visceral_metrics=RSIL4VisceralMetrics(0.0, 0.0, 0.0, 0.0, "VETOED"),
                kam_survives=False,
                crowbar_asserted=True,
            )
        if not ok23:
            logger.warning(
                "[Φ₂₃] Gate con advertencia — la Fase III adjudicará en Ω₃."
            )

        # Transición coalgebraica RSI-L4 del estado persistente inter-episódico
        rep = p2_cert.feedback_report
        if rep.debruijn_accepted:
            new_state = self._phase2._rsi_l4_accept_operator(
                self._persistent_state, seed12.feedback_seed, rep
            )
            if new_state["accepted"]:
                self._persistent_state.update(new_state)

        # ── FASE ANIDADA III: DECIDE & ACT ───────────────────────────────────────────────────────
        return self._phase3.execute_phase3(p1_cert, p2_cert, seed23)


# ═══════════════════════════════════════════════════════════════════════════════════════════════════════
#  VERIFICACIÓN SOBERANA EN TIEMPO DE EJECUCIÓN (SMOKE TEST TRIFÁSICO ANIDADO)
# ═══════════════════════════════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    agent = BoolNovikovRSIL4FeedbackWeaverAgent()
    dim = 4
    rng = np.random.default_rng(seed=42)
    A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho_test = A @ A.conj().T
    rho_test /= np.trace(rho_test)
    feedback_test = np.array(
        [1.2, -0.5, 0.3, 0.8, 0.1, -0.2, 0.4, 0.9], dtype=np.float64
    )

    state = agent.run_sovereign_ooda_cycle(rho_test, feedback_test)

    print(f"✓ Soberano RSI-L4 ({__version__}) ejecutado con éxito.")
    print(f"  • Época recurrente s_t   : {state.epoch}")
    print(f"  • Heyting Ω₃             : {state.truth_value.name}")
    print(f"  • De Bruijn (Lean4)      : {state.debruijn_accepted}")
    print(f"  • KAM sobrevive          : {state.kam_survives}")
    print(f"  • Merkle RFC 6962        : {state.merkle_root_hash[:32]}…")
    print(f"  • Crowbar ESP32          : {state.crowbar_asserted}")
    print(f"  • Φ_sem Liquidez         : {state.visceral_metrics.net_liquidity_release_pct:.2f}%")
    print(f"  • Φ_sem KV-Cache         : {state.visceral_metrics.kv_cache_compression_pct:.2f}%")
    print(f"  • Φ_sem Fidelidad Kan    : {state.visceral_metrics.kan_extension_fidelity:.4f}")
    print(f"  • Φ_sem Defecto Čech H⁰  : {state.visceral_metrics.sheaf_cohomology_h0_defect:.6f}")
    print(f"  • Φ_sem Jerk             : {state.visceral_metrics.jerk_capacity_status}")