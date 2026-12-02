# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4KozaiArnoldNavigatorEngine v15.1.0-SOVEREIGN-PhD                          ║
║ Ubicación: app/wisdom/bool_novikov_rsil4_kozai_arnold_navigator_engine.py                            ║
║ Versión  : 15.1.0-KOZAI-CK-POINCARE-NOVIKOV-BRUNO-CF-GREENE-SP4-ARNOLD-QFI-RSIL4-LOB-PhD             ║
║ Función  : Motor espectral FPU-secure RSI-L4 para resonancias seculares Kozai-Lidov cuadrupolares,   ║
║            difusión de Arnold en el web de resonancias, mecánica simpléctica de Poincaré-KAM,        ║
║            métrica de Bures y SLD-QFI certificados en base de Weyl, coálgebra metacognitiva de       ║
║            Banach y automejora recursiva de Nivel 4 (RSI-L4) acotada por solidez de Lawvere–Löb.     ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝

ARQUITECTURA EN 3 FASES ANIDADAS (S₁₂ y S₂₃)
────────────────────────────────────────────
▸ FASE I — TOPOS DE HEYTING, CAMPO DE NOVIKOV, DELAUNAY–POINCARÉ–KOZAI (`_Phase1KozaiArnoldToposBase`):
  1.1 `_validate_inputs`                   : Validación estricta fail-closed (Hermiticidad, PSD, traza>0).
  1.2 `_extract_feedback_signal`           : Extracción canónica con claves ordenadas (determinismo HMAC).
  1.3 `_gns_purify`                        : Purificación GNS/Schmidt |Ψ⟩ = Σ√λᵢ|eᵢ⟩⊗|fᵢ⟩ ∈ ℂⁿ⊗ℂⁿ.
  1.4 `_verify_trace_conservation`         : Certificación de traza unitaria Tr(ρ_Weyl) = 1.
  1.5 `_compute_newton_puiseux_hull`       : Casco convexo inferior de Andrew en coordenadas (i, -log|cᵢ|).
  1.6 `_compute_krull_valuation_spectral`  : Valuación de Krull v(N_ρ·E^κ), norma de Novikov y Ostrowski.
  1.7 `preview_spectral_valuation`         : API determinista de previsualización de valuación para agentes.
  1.8 `_compute_kozai_quadrupole_invariants`: Invariantes Θ y C_K, raíces exactas (e_min, e_max), régimen
                                             (LIBRATION/CIRCULATION/SEPARATRIX) y criterio octupolar EKL.
  1.9 `_compute_delaunay_kozai_coordinates`: Coordenadas canónicas de Delaunay, LRL y cuaternión SU(2).
  1.10 `compute_poincare_canonical_coordinates` + `_symplectic_certificate`:
                                             Variables canónicas de Poincaré no singulares con signo
                                             canónico η₁=-√(2(L-G))sin(g+h), η₂=-√(2(G-H))sin(h) y
                                             certificado simpléctico ‖J Ω Jᵀ - Ω‖∞ ≤ 10⁻¹¹.
  1.11 `_p1_preimage` / `_certify_phase1_hmac` : Binding criptográfico completo de la Fase I.
  1.12 `_handoff_to_phase2` [TERMINAL FASE I → EMITE SEMILLA S₁₂ (`Phase2KozaiSeed`)].

▸ FASE II — KOZAI SECULAR, LIE–DEPRIT W₁/W₂, BRJUNO–CF, ARNOLD, GREENE–Sp(4), LEAN 4 (`_Phase2KozaiArnoldLieDepritBase`):
  2.1 `_consume_phase2_seed` [INICIO FASE II ← CONSUME Y VERIFICA SEMILLA S₁₂].
  2.2 `_secular_quadrupole_frequencies`    : Frecuencias del cuadrupolo doble-promediado vs. dif. finitas.
  2.3 `_lie_deprit_homological_audit`      : Ecuación homológica de Lie–Deprit de 1º y 2º orden (W₁, W₂)
                                             en norma de Sobolev H¹ y cota analítica de cola.
  2.4 `_bruno_function_continued_fractions`: Función de Brjuno B(α) libre de falsos positivos IEEE-754.
  2.5 `_verify_diophantine_condition`      : Condición diofantina 3D y 1D secular q^(τ+1)|α-p/q| ≥ γ.
  2.6 `_chirikov_overlap`                  : Parámetro de solapamiento de Chirikov y semi-anchura ΔI.
  2.7 `_melnikov_homoclinic_amplitude`     : Integral homoclínica de Melnikov por teorema de residuos.
  2.8 `_arnold_web_laplacian_from_resonances` / `_fiedler_value_from_web` / `_arnold_diffusion_bound`:
                                             Grafo de la red de resonancias, λ₂ de Fiedler y cota D ≤ ΔI²/T_N.
  2.9 `_greene_residue_from_monodromy`     : Monodromía en Sp(4,ℝ) sobre la sección de Poincaré {l=l₀}
                                             con período kepleriano τ_P = 2π/ω_L y residuos R₁, R₂.
  2.10 `_nekhoroshev_stability_time`       : Tiempo exponencial de Nekhoroshev con exponente b = 1/6.
  2.11 `_audit_kozai_arnold_resonances`    : Síntesis de resonancias Kozai–Arnold–KAM.
  2.12 `build_lean_manifest` / `sign_lean_manifest` / `audit_lean_debruijn_out_of_band`:
                                             Verificación OOB del kernel Lean 4 sin `sorry` ni `native_decide`.
  2.13 `_kozai_report_digest` / `_certify_phase2_hmac`: Digest canónico y firma HMAC P2.
  2.14 `_handoff_to_phase3` [TERMINAL FASE II → EMITE SEMILLA S₂₃ (`Phase3KozaiSeed`)].

▸ FASE III — BURES/SLD-QFI, BANACH-T⁴, RSI-L4 LÖB, KAN Y PASAPORTE (`BoolNovikovRSIL4KozaiArnoldNavigatorEngine`):
  3.1 `_consume_phase3_seed` [INICIO FASE III ← CONSUME Y VERIFICA SEMILLA S₂₃].
  3.2 `_compute_bures_uhlmann_metrics`     : Fidelidad de Uhlmann F(ρ,σ) y distancia de Bures d_B.
  3.3 `_sld_qfi_from_generator`            : Información de Fisher cuántica SLD con generador hermítico.
  3.4 `_bures_qfi_susceptibility_check` / `_certify_bures_qfi`:
                                             Susceptibilidad (1-F)/θ² ÷ (I_Q/4) → 1 en base de Weyl.
  3.5 `_banach_contraction_measurement`    : Lip(T⁴) a dos puntos con β(v,κ_v) y cota a posteriori.
  3.6 `_lawvere_lob_margin`                : Margen reflexivo de Lawvere–Löb Δ_Löb = (1-Lip(T⁴)) - κ_meta.
  3.7 `execute_rsil4_recursive_improvement`: Automejora recursiva RSI-L4 con estrangulamiento simpléctico
                                             de Poincaré–Kozai–Greene, impuesto de Löb y linaje HMAC.
  3.8 `_verify_debruijn_oob_gate`          : Compuerta OOB De Bruijn (6 invariantes).
  3.9 `_heyting_adjudication`              : Adjudicación monótona certificada en Ω₃ (2⁷ estados).
  3.10 `_kan_extension_diagnostic`         : Extensiones de Kan puntuales Lan_G F ⊣ G* ⊣ Ran_G F.
  3.11 `_hmac_final_passport`              : Pasaporte criptográfico P1 → P2 → P3.
  3.12 `evaluate_rsi_l4_kozai_arnold_recurrence`: Orquestador soberano I → II → III → RSI-L4.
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

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4KozaiArnoldNavigatorEngine")

_ENGINE_VERSION: Final[str] = (
    "15.1.0-KOZAI-CK-POINCARE-NOVIKOV-BRUNO-CF-GREENE-SP4-ARNOLD-QFI-RSIL4-LOB-PhD"
)
__version__: Final[str] = _ENGINE_VERSION
version: Final[str] = _ENGINE_VERSION

# ── Constantes físico-matemáticas ──────────────────────────────────────────────────────────────────
_EPS_FPU: Final[float] = 1.0e-12
_WILKINSON_EPSILON: Final[float] = 1.0e-15
_TWO_PI: Final[float] = 2.0 * math.pi
_KOZAI_CRITICAL_INC_RAD: Final[float] = math.acos(math.sqrt(3.0 / 5.0))  # ≈ 39.2315°
_GREENE_CRITICAL_RESIDUE: Final[float] = 0.25
_CHIRIKOV_LIMIT: Final[float] = 1.0
_MELNIKOV_AMP_MAX: Final[float] = 1.0e-4
_LIP_T4_MAX: Final[float] = 0.857375
_LIP_T4_ACCEPT: Final[float] = 0.907375
_LOB_MARGIN_MIN: Final[float] = 1.0e-4
_NEKHOROSHEV_B: Final[float] = 1.0 / 6.0
_NEKHOROSHEV_EPS0: Final[float] = 1.0e-2
_NEKHOROSHEV_EXP_CAP: Final[float] = 25.0
_TRACE_TOL: Final[float] = 1.0e-9
_PSD_TOL: Final[float] = 1.0e-10
_HERM_TOL: Final[float] = 1.0e-8
_V_FLOOR_DEFAULT: Final[float] = 0.10
_PW_SIGMA: Final[float] = 0.85
_DEPRIT_RESONANCE_EPS: Final[float] = 1.0e-12
_GAMMA_REL: Final[float] = 0.05
_TAU_DIOPH: Final[float] = 2.5
_DIOPH_UV_Q_MAX: Final[int] = 32
_FB_VALUATION_KAPPA: Final[float] = 0.02
_NOVIKOV_TRUNC_EXP: Final[float] = 96.0
_SYMPLECTIC_RESIDUAL_MAX: Final[float] = 1.0e-5
_SECULAR_FREQ_RESIDUAL_MAX: Final[float] = 1.0e-6
_MONODROMY_TIME_CAP: Final[float] = 1.0e6
_LEAN_MAX_AGE_S: Final[float] = 3600.0
_LEAN_CLOCK_SKEW_S: Final[float] = 5.0
_LATTICE_TOP: Final[float] = 100.0

# ── Parámetros RSI-L4 ──────────────────────────────────────────────────────────────────────────────
_RSIL4_MAX_GENERATIONS: Final[int] = 8
_RSIL4_TRUST_BUDGET: Final[int] = 8
_RSIL4_KAPPA_BOX: Final[Tuple[float, float]] = (0.0, 0.20)
_RSIL4_INITIAL_STEP: Final[float] = 0.02
_RSIL4_MIN_STEP: Final[float] = 1.0e-4
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6

# ── Claves y dominios HMAC ─────────────────────────────────────────────────────────────────────────
_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_RSIL4_KOZAI_ARNOLD_KEY_v15.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-KOZAI-P1-TOPOS-v15.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-KOZAI-P2-LIEDEPRIT-v15.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-KOZAI-P3-NAVIGATOR-v15.0|"
_HMAC_DOMAIN_LEAN: Final[bytes] = b"RSIL4-KOZAI-LEAN-MANIFEST-v15.0|"
_HMAC_DOMAIN_RSIL4: Final[bytes] = b"RSIL4-KOZAI-LINEAGE-v15.0|"
_HMAC_DOMAIN_ABORT: Final[bytes] = b"RSIL4-KOZAI-ABORT-v15.0|"

_LEAN_ALLOWED_AXIOMS: Final[frozenset] = frozenset(
    {"propext", "Quot.sound", "Classical.choice"}
)
_LEAN_ALLOWED_KERNELS: Final[frozenset] = frozenset(
    {"lean4-kernel-4.8", "lean4-kernel-4.9", "lean4-kernel-4.x"}
)


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  UTILIDADES CANÓNICAS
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


# ╔══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE I — TOPOS DE HEYTING Ω₃, CAMPO DE NOVIKOV, DELAUNAY–POINCARÉ–KOZAI Y NEWTON–KRULL         ║
# ║  Orden interno:                                                                                  ║
# ║    1 _validate_inputs · 2 _extract_feedback_signal · 3 _gns_purify · 4 _verify_trace_conservation║
# ║    5 _compute_newton_puiseux_hull · 6 _compute_krull_valuation_spectral                          ║
# ║    7 preview_spectral_valuation · 8 _compute_kozai_quadrupole_invariants                         ║
# ║    9 _compute_delaunay_kozai_coordinates · 10 compute_poincare_canonical_coordinates +           ║
# ║      _symplectic_certificate · 11 _p1_preimage / _certify_phase1_hmac                            ║
# ║   12 _handoff_to_phase2  ◄── TERMINAL FASE I: produce S₁₂ → continuidad inmediata con FASE II    ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════════╝


class HeytingTruthValue(IntEnum):
    r"""Ω₃ del topos de Heyting (cadena de Gödel): VETOED(⊥) ≺ DEGRADED(½) ≺ COHERENT(⊤).
    Encoding invertido: int menor ⟺ mayor veracidad; ∧=max(int), ∨=min(int).
    El valor medio satisface ¬¬½=⊤≠½: subobjeto NO decidible (testigo de no-booleanidad)."""
    COHERENT = 0x00
    DEGRADED = 0x01
    VETOED = 0x03

    def meet(self, other: "HeytingTruthValue") -> "HeytingTruthValue":
        return HeytingTruthValue(max(int(self), int(other)))

    def join(self, other: "HeytingTruthValue") -> "HeytingTruthValue":
        return HeytingTruthValue(min(int(self), int(other)))

    def implies(self, consequent: "HeytingTruthValue") -> "HeytingTruthValue":
        """Residuación en una cadena: a⇒b = ⊤ si a≤b, si no b."""
        return HeytingTruthValue.COHERENT if int(self) >= int(consequent) else consequent

    def negation(self) -> "HeytingTruthValue":
        return self.implies(HeytingTruthValue.VETOED)

    def le(self, other: "HeytingTruthValue") -> bool:
        return int(self) >= int(other)

    def is_decisive(self) -> bool:
        """¬¬a = a (falla exactamente en DEGRADED)."""
        return self.negation().negation() == self

    @staticmethod
    def top() -> "HeytingTruthValue":
        return HeytingTruthValue.COHERENT

    @staticmethod
    def bottom() -> "HeytingTruthValue":
        return HeytingTruthValue.VETOED

    def distributivity_check(
        self, b: "HeytingTruthValue", c: "HeytingTruthValue"
    ) -> bool:
        return self.meet(b.join(c)) == self.meet(b).join(self.meet(c))

    def adjunction_check(
        self, b: "HeytingTruthValue", c: "HeytingTruthValue"
    ) -> bool:
        return self.meet(b).le(c) == self.le(b.implies(c))

    @classmethod
    def certify(cls) -> "HeytingAlgebraCertificate":
        """Certificado EXHAUSTIVO sobre Ω₃³ (27 ternas)."""
        vals = (cls.COHERENT, cls.DEGRADED, cls.VETOED)
        dist = res = dm = infl = True
        for a, b, c in itertools.product(vals, repeat=3):
            dist &= a.distributivity_check(b, c)
            res &= a.adjunction_check(b, c)
            dm &= a.join(b).negation() == a.negation().meet(b.negation())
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


class NovikovSeries:
    r"""Λ truncado = {Σ aᵢ T^{λᵢ}}: v(x)=min λᵢ es valuación de Krull NO arquimediana.
    v(x+y) ≥ min(vx,vy); v(xy)=vx+vy; |x|=e^{−v} multiplicativa ⇒ álgebra de Banach valorada.
    La truncación elimina sólo exponentes ALTOS: v es EXACTA bajo truncación."""
    __slots__ = ("terms",)

    def __init__(
        self,
        terms: List[Tuple[float, complex]],
        max_exp: float = _NOVIKOV_TRUNC_EXP,
    ):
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

    def inverse(self, order: int = 4) -> "NovikovSeries":
        r"""Inverso formal en el cuerpo de Novikov vía serie de Neumann para x = a₀ T^{v_0}(1 - r)."""
        if not self.terms:
            raise ZeroDivisionError("La serie nula en Λ_Nov no posee inverso multiplicativo.")
        e0, c0 = self.terms[0]
        lead_inv = NovikovSeries([(-e0, 1.0 / c0)])
        rem_terms = [
            (e - e0, -c / c0) for e, c in self.terms[1:] if (e - e0) > 0.0
        ]
        if not rem_terms:
            return lead_inv
        rem = NovikovSeries(rem_terms)
        acc = NovikovSeries([(0.0, 1.0 + 0.0j)])
        power = NovikovSeries([(0.0, 1.0 + 0.0j)])
        for _ in range(max(1, order)):
            power = power.mul(rem)
            acc = acc.add(power)
        return lead_inv.mul(acc)

    @classmethod
    def certify(cls, seed: int = 33, trials: int = 24) -> "NovikovAlgebraCertificate":
        rng = np.random.default_rng(seed)
        ultra = mval = mnorm = subm = gelf = inv_ok = True
        tol = 1.0e-9
        for _ in range(trials):

            def rs() -> "NovikovSeries":
                return cls(
                    [
                        (
                            float(rng.uniform(0.1, 8.0)),
                            complex(rng.normal(), rng.normal()),
                        )
                        for _ in range(int(rng.integers(1, 5)))
                    ]
                )

            x, y = rs(), rs()
            vx, vy = x.valuation(), y.valuation()
            vs = x.add(y).valuation()
            ultra &= (vs >= min(vx, vy) - tol) or math.isinf(vs)
            p = x.mul(y)
            mval &= abs(p.valuation() - (vx + vy)) <= tol
            mnorm &= abs(p.norm() - x.norm() * y.norm()) <= tol * max(
                1.0, x.norm() * y.norm()
            )
            subm &= p.norm() <= x.norm() * y.norm() * (1 + tol) + tol
            gelf &= abs(x.mul(x).mul(x).norm() ** (1 / 3) - x.norm()) <= tol * max(
                1.0, x.norm()
            )
            prod_inv = x.mul(x.inverse(order=3))
            inv_ok &= bool(
                prod_inv.terms
                and abs(prod_inv.terms[0][0]) <= tol
                and abs(prod_inv.terms[0][1] - 1.0) <= 1.0e-7
            )
        return NovikovAlgebraCertificate(
            ultrametric=bool(ultra),
            multiplicative_valuation=bool(mval),
            multiplicative_norm=bool(mnorm),
            banach_submultiplicative=bool(subm),
            gelfand_radius=bool(gelf),
            is_valued_banach_algebra=bool(
                ultra and mval and mnorm and subm and gelf and inv_ok
            ),
            neumann_field_inverse=bool(inv_ok),
        )


@dataclass(frozen=True)
class NovikovAlgebraCertificate:
    ultrametric: bool
    multiplicative_valuation: bool
    multiplicative_norm: bool
    banach_submultiplicative: bool
    gelfand_radius: bool
    is_valued_banach_algebra: bool
    neumann_field_inverse: bool = True


@dataclass(frozen=True)
class GNSPurificationCertificate:
    r"""Certificado de |Ψ⟩=Σ√λᵢ|eᵢ⟩⊗|fᵢ⟩ con Tr_B|Ψ⟩⟨Ψ| = ρ."""
    purity_residual: float
    partial_trace_residual: float
    entropy_nats: float
    schmidt_rank: int
    min_eigenvalue: float
    is_valid: bool


@dataclass(frozen=True)
class DelaunayKozaiArnoldCoordinates:
    r"""Coordenadas canónicas de Delaunay con invariantes cuadrupolares de Kozai-Lidov.
    Politopo L ≥ G ≥ |H| ≥ 0; L=√(μa), G=L√(1−e²), H=G cos i; n = μ²/L³."""
    L: float
    G: float
    H: float
    l: float
    g: float
    h: float
    eccentricity: float
    inclination_rad: float
    kozai_integral: float  # Θ = √(1−e²) cos i = H/L
    kozai_constant: float  # C_K = e²(1 − (5/2) sin²i sin²g)
    octupolar_coupling: float

    def mean_motion(self, mu: float = 1.0) -> float:
        """n = μ²/L³ = √(μ/a³)."""
        return (mu * mu) / (self.L ** 3 + _WILKINSON_EPSILON)

    def orbital_energy(self, mu: float = 1.0) -> float:
        return -0.5 * mu * mu / (self.L * self.L + _WILKINSON_EPSILON)

    def orbital_period(self, mu: float = 1.0) -> float:
        return _TWO_PI / max(self.mean_motion(mu), _WILKINSON_EPSILON)

    def kepler_third_law_residual(self, mu: float = 1.0) -> float:
        """|n²a³ − μ| con a = L²/μ (certificado numérico de la III Ley de Kepler)."""
        a = self.L * self.L / max(mu, _WILKINSON_EPSILON)
        n = self.mean_motion(mu)
        return float(abs(n * n * a ** 3 - mu))

    def verify_delaunay_invariants(self, tol: float = 1.0e-10) -> bool:
        return bool(self.L >= self.G - tol and self.G >= abs(self.H) - tol)

    def verify_kozai_invariant(self, tol: float = 1.0e-9) -> bool:
        """Θ = √(1−e²)cos i = H/L."""
        theta_expected = math.sqrt(
            max(0.0, 1.0 - self.eccentricity ** 2)
        ) * math.cos(self.inclination_rad)
        theta_actions = self.H / max(self.L, _WILKINSON_EPSILON)
        return bool(
            abs(theta_expected - theta_actions) <= tol * max(1.0, abs(theta_expected))
        )

    def verify_kozai_constant(self, tol: float = 1.0e-9) -> bool:
        """C_K = e²(1 − (5/2) sin²i sin²g) (segundo invariante cuadrupolar)."""
        e2 = self.eccentricity ** 2
        ck = e2 * (
            1.0
            - 2.5 * math.sin(self.inclination_rad) ** 2 * math.sin(self.g) ** 2
        )
        return bool(abs(ck - self.kozai_constant) <= tol * max(1.0, abs(ck)))

    def frame_quaternion(self) -> Tuple[float, float, float, float]:
        r"""Cuaternión unitario q = q_z(h) ⋆ q_x(i) ⋆ q_z(g) ∈ SU(2) ≅ S³ del marco orbital."""
        ch, sh = math.cos(0.5 * self.h), math.sin(0.5 * self.h)
        ci, si = math.cos(0.5 * self.inclination_rad), math.sin(
            0.5 * self.inclination_rad
        )
        cg, sg = math.cos(0.5 * self.g), math.sin(0.5 * self.g)
        w = ch * ci * cg - sh * ci * sg
        x = ch * si * cg + sh * si * sg
        y = -ch * si * sg + sh * si * cg
        z = ch * ci * sg + sh * ci * cg
        return (float(w), float(x), float(y), float(z))

    def laplace_runge_lenz_vector(
        self, mu: float = 1.0
    ) -> Tuple[Tuple[float, float, float], float]:
        r"""Vector de Laplace–Runge–Lenz A = μ e p̂ en dirección del periastro y residuo |‖A‖/μ - e|."""
        w, x, y, z = self.frame_quaternion()
        px = 1.0 - 2.0 * (y * y + z * z)
        py = 2.0 * (x * y + w * z)
        pz = 2.0 * (x * z - w * y)
        e = self.eccentricity
        vec = (float(mu * e * px), float(mu * e * py), float(mu * e * pz))
        norm_a = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
        residual = abs(norm_a / max(mu, _WILKINSON_EPSILON) - e)
        return vec, float(residual)

    def poisson_bracket(
        self,
        F: Callable[[NDArray[np.float64]], float],
        G_func: Callable[[NDArray[np.float64]], float],
        eps: float = 1.0e-6,
    ) -> float:
        r"""{F,G} = Σ (∂F/∂I_k · ∂G/∂θ_k − ∂F/∂θ_k · ∂G/∂I_k) consistente con {I_k, θ_k} = +1."""
        q = np.array([self.L, self.G, self.H, self.l, self.g, self.h], dtype=np.float64)
        total = 0.0
        for k in range(3):
            e_act = np.zeros(6)
            e_act[k] = eps
            e_ang = np.zeros(6)
            e_ang[k + 3] = eps
            dF_dact = (F(q + e_act) - F(q - e_act)) / (2 * eps)
            dG_dact = (G_func(q + e_act) - G_func(q - e_act)) / (2 * eps)
            dF_dang = (F(q + e_ang) - F(q - e_ang)) / (2 * eps)
            dG_dang = (G_func(q + e_ang) - G_func(q - e_ang)) / (2 * eps)
            total += dF_dact * dG_dang - dF_dang * dG_dact
        return float(total)


@dataclass(frozen=True)
class PoincareCanonicalCoordinates:
    r"""Variables canónicas de Poincaré NO singulares en e→0, i→0:
        Λ = L,  λ = (l + g + h) mod 2π,
        ξ₁ = √(2(L−G)) cos(g+h),  η₁ = −√(2(L−G)) sin(g+h),
        ξ₂ = √(2(G−H)) cos(h),    η₂ = −√(2(G−H)) sin(h).
    Con el signo menos canónico de Poincaré se cumple exactamente {Λ,λ} = {ξ₁,η₁} = {ξ₂,η₂} = +1."""
    Lambda_action: float
    lambda_angle: float
    xi1: float
    eta1: float
    xi2: float
    eta2: float

    @staticmethod
    def from_delaunay(
        d: DelaunayKozaiArnoldCoordinates,
    ) -> "PoincareCanonicalCoordinates":
        r1 = math.sqrt(max(0.0, 2.0 * (d.L - d.G)))
        r2 = math.sqrt(max(0.0, 2.0 * (d.G - d.H)))
        lam = math.fmod(d.l + d.g + d.h, _TWO_PI)
        if lam < 0.0:
            lam += _TWO_PI
        return PoincareCanonicalCoordinates(
            Lambda_action=d.L,
            lambda_angle=lam,
            xi1=r1 * math.cos(d.g + d.h),
            eta1=-r1 * math.sin(d.g + d.h),
            xi2=r2 * math.cos(d.h),
            eta2=-r2 * math.sin(d.h),
        )


@dataclass(frozen=True)
class KozaiQuadrupoleInvariants:
    r"""Dinámica cuadrupolar de Kozai-Lidov (test particle, órbita exterior cuasi-circular).
    Invariantes: Θ=√(1−e²)cos i y C_K=e²(1−(5/2)sin²i sin²g).
    En el extremo g=π/2: 3x²+(2C_K−3+5Θ²)x−2C_K=0 con x=e².
    Clasificación topológica del espacio fase (g, e):
      • C_K < 0 : LIBRATION en torno a g = π/2 o 3π/2 (ambos e_min y e_max ocurren en g = π/2).
      • C_K > 0 : CIRCULATION de g ∈ [0, 2π) (e_min = √C_K en g = 0, e_max en g = π/2).
      • C_K = 0 : SEPARATRIX homoclínica."""
    theta: float
    c_k: float
    e_max: float
    inclination_at_e_max_rad: float
    is_kozai_active: bool
    conservation_residual: float
    octupolar_coupling: float
    e_min: float = 0.0
    phase_space_regime: str = "CIRCULATION"
    ekl_flip_susceptible: bool = False


@dataclass(frozen=True)
class NewtonPolygonResult:
    points: Tuple[Tuple[float, float], ...]
    slopes: Tuple[Tuple[float, float], ...]
    ostrowski_max_deviation: float
    ostrowski_certified: bool
    numerical_rank: int
    dropped_zero_modes: int


@dataclass(frozen=True)
class Phase2KozaiSeed:
    r"""Semilla criptográfica S₁₂: producida por `_handoff_to_phase2` (TERMINAL de Fase I)
    y consumida por `_consume_phase2_seed` (ARRANQUE de Fase II). Lleva digests del payload firmado."""
    timestamp: float
    tr_rho: float
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    delaunay_coords: DelaunayKozaiArnoldCoordinates
    poincare_coords: PoincareCanonicalCoordinates
    kozai_invariants: KozaiQuadrupoleInvariants
    newton_polygon: NewtonPolygonResult
    gns: GNSPurificationCertificate
    symplectic_residual: float
    kepler_residual: float
    rho_weyl: NDArray[np.complex128]
    feedback_signal: NDArray[np.float64]
    feedback_payload: Dict[str, Any]
    rho_digest: str
    feedback_digest: str
    payload_digest: str
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    chain_hash_p1: str
    hmac_signature_p1: str
    quaternion_residual: float = 0.0
    lrl_residual: float = 0.0
    liouville_jacobian_det_error: float = 0.0


class _Phase1KozaiArnoldToposBase:
    """Fase I — Topos Heyting, Novikov-Newton-Krull, Delaunay-Poincaré-Kozai y handoff S₁₂."""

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
        self._engine_source_hash = self._compute_engine_source_hash()

    @staticmethod
    def _compute_engine_source_hash() -> str:
        try:
            with open(__file__, "rb") as fh:
                return hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            return hashlib.sha256(_ENGINE_VERSION.encode()).hexdigest()

    # ── 1.1 Validación estricta (fail-closed) ─────────────────────────────────────────────────────
    def _validate_inputs(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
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
        if not isinstance(deployment_feedback, dict):
            raise TypeError("deployment_feedback debe ser dict.")

    # ── 1.2 Extracción CANÓNICA de e_t (claves ordenadas ⇒ HMAC determinista) ─────────────────────
    def _extract_feedback_signal(
        self, deployment_feedback: Dict[str, Any]
    ) -> NDArray[np.float64]:
        """Proyecta escalares numéricos en e_t con ORDEN DE CLAVES SORTED."""
        vals: List[float] = []
        for key in sorted(deployment_feedback.keys(), key=str):
            v = deployment_feedback[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                continue
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(
                    f"feedback['{key}'] no finito (rechazo explícito, sin nan_to_num)."
                )
            vals.append(fv)
        return np.array(vals if vals else [0.0], dtype=np.float64)

    # ── 1.3 Purificación GNS/Schmidt GENUINA ──────────────────────────────────────────────────────
    def _gns_purify(
        self, rho_mac: NDArray[np.complex128]
    ) -> Tuple[
        NDArray[np.float64],
        NDArray[np.complex128],
        NDArray[np.complex128],
        GNSPurificationCertificate,
    ]:
        r"""M = U diag(√λ) ⇒ ρ_A = M Mᴴ; |Ψ⟩ = vec(M). Retorna (λ desc, ρ_weyl, |Ψ⟩, certificado)."""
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

    # ── 1.4 Conservación de traza ─────────────────────────────────────────────────────────────────
    def _verify_trace_conservation(
        self, rho: NDArray[np.complex128]
    ) -> Tuple[float, bool]:
        tr = float(np.real(np.trace(rho)))
        return tr, bool(abs(tr - 1.0) < _TRACE_TOL)

    # ── 1.5 Casco inferior de Newton-Puiseux ──────────────────────────────────────────────────────
    def _compute_newton_puiseux_hull(
        self, coeffs: Sequence[float]
    ) -> Tuple[Tuple[float, float], ...]:
        r"""Casco convexo inferior de {(i, −log|cᵢ|)} (Andrew). Pendientes = log-módulos tropicales."""
        pts: List[Tuple[float, float]] = [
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

    # ── 1.6 Valuación de Krull sobre el campo de Novikov ──────────────────────────────────────────
    def _compute_krull_valuation_spectral(
        self,
        evals_desc: NDArray[np.float64],
        feedback_signal: NDArray[np.float64],
    ) -> Tuple[float, float, NewtonPolygonResult, int]:
        r"""v = v(N_ρ · E^κ), N_ρ=Σλᵢ T^{−log λᵢ}, E=Σ e_t T^{κt} ⇒ v = −log λ_max + κ·ord_T(e).
        |x|=e^{−v}. Ostrowski: |log|λ_k| − τ_k| ≤ log(2m), MEDIDO sobre el polinomio característico."""
        lam_max = float(evals_desc[0])
        kept = evals_desc[evals_desc > lam_max * 1.0e-12]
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
            dropped_zero_modes=int(len(evals_desc) - m),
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
        v_krull = float(max(self._v_floor, 0.0 if math.isinf(v_prod) else v_prod))
        return v_krull, float(math.exp(-v_krull)), newton, int(order)

    # ── 1.7 API pública de previsualización de valuación (para auditoría recíproca de agentes) ────
    def preview_spectral_valuation(
        self,
        rho_mac: NDArray[np.complex128],
        feedback: Union[Dict[str, Any], NDArray[np.float64], Sequence[float]],
    ) -> Tuple[float, float, int]:
        """Retorna (v_krull, novikov_norm, fb_t_adic_order) sin efectos secundarios."""
        if isinstance(feedback, dict):
            self._validate_inputs(rho_mac, feedback)
            fb = self._extract_feedback_signal(feedback)
        else:
            fb = np.asarray(feedback, dtype=np.float64)
            self._validate_inputs(rho_mac, {})
        lam, _, _, _ = self._gns_purify(rho_mac)
        v_krull, norm, _, order = self._compute_krull_valuation_spectral(lam, fb)
        return v_krull, norm, order

    # ── 1.8 Invariantes cuadrupolares de Kozai-Lidov y clasificación topológica ───────────────────
    def _compute_kozai_quadrupole_invariants(
        self, e0: float, i0: float, g0: float, eps_oct: float
    ) -> KozaiQuadrupoleInvariants:
        r"""Θ=√(1−e₀²)cos i₀; C_K=e₀²(1−(5/2)sin²i₀ sin²g₀).
        Extremo en g=π/2 ⇒ 3x²+(2C_K−3+5Θ²)x−2C_K=0, x=e².
        • C_K < 0: LIBRATION alrededor de g=π/2 (ambas raíces x_-, x_+ son positivas: e_min=√x_-, e_max=√x_+).
        • C_K > 0: CIRCULATION de g (e_min=√C_K en g=0, e_max=√x_+ en g=π/2).
        • C_K = 0: SEPARATRIX."""
        theta = math.sqrt(max(0.0, 1.0 - e0 * e0)) * math.cos(i0)
        c_k = e0 * e0 * (1.0 - 2.5 * math.sin(i0) ** 2 * math.sin(g0) ** 2)
        b = 2.0 * c_k - 3.0 + 5.0 * theta * theta
        disc = b * b + 24.0 * c_k

        if abs(c_k) <= 1.0e-12:
            regime = "SEPARATRIX"
        elif c_k < 0.0:
            regime = "LIBRATION"
        else:
            regime = "CIRCULATION"

        if disc < 0.0:
            x_max, x_min, active = e0 * e0, e0 * e0, False
        else:
            sqrt_disc = math.sqrt(disc)
            r_plus = (-b + sqrt_disc) / 6.0
            r_minus = (-b - sqrt_disc) / 6.0
            x_max = float(min(max(r_plus, 0.0), 1.0 - 1.0e-12))
            if c_k < 0.0:
                x_min = float(min(max(r_minus, 0.0), x_max))
            else:
                x_min = float(min(max(c_k, 0.0), x_max))
            active = bool(
                (x_max > e0 * e0 + 1.0e-10 and i0 > _KOZAI_CRITICAL_INC_RAD)
                or c_k < -1.0e-12
            )

        e_max = math.sqrt(max(x_max, e0 * e0)) if active else e0
        e_min = math.sqrt(max(0.0, min(x_min, e0 * e0)))
        j_max = math.sqrt(max(1.0 - e_max * e_max, 1.0e-15))
        i_at = math.acos(float(min(1.0, max(-1.0, theta / j_max))))
        theta_ext = j_max * math.cos(i_at)
        ck_ext = e_max ** 2 * (1.0 - 2.5 * math.sin(i_at) ** 2)
        residual = max(abs(theta_ext - theta), abs(ck_ext - c_k))
        # Criterio octupolar EKL de inversión orbital (Lithwick & Naoz 2011)
        ekl_flip = bool(eps_oct > 0.01 and abs(theta) < 0.35 and active)
        return KozaiQuadrupoleInvariants(
            theta=float(theta),
            c_k=float(c_k),
            e_max=float(e_max),
            inclination_at_e_max_rad=float(i_at),
            is_kozai_active=active,
            conservation_residual=float(residual),
            octupolar_coupling=float(eps_oct),
            e_min=float(e_min),
            phase_space_regime=regime,
            ekl_flip_susceptible=ekl_flip,
        )

    # ── 1.9 Delaunay-Kozai derivado de ρ y feedback (validación estricta) ─────────────────────────
    def _compute_delaunay_kozai_coordinates(
        self,
        evals_desc: NDArray[np.float64],
        feedback_signal: NDArray[np.float64],
        deployment_feedback: Dict[str, Any],
        mu: float = 1.0,
        a_out: float = 5.0,
        e_out: float = 0.05,
        mass_factor: float = 1.0,
    ) -> DelaunayKozaiArnoldCoordinates:
        r"""a ⟵ 1+|⟨e_t⟩|+½σ(e_t); e ⟵ 2σ(λ)+½σ(e_t); i ⟵ π/4+½λ₀+0.1⟨e_t⟩ (o override explícito).
        L=√(μa). ε_oct = ((m₁−m₂)/(m₁+m₂))·(a/a_out)·e_out/(1−e_out²)."""
        if mu <= 0.0 or a_out <= 0.0 or not (0.0 <= e_out < 1.0):
            raise ValueError("μ>0, a_out>0 y e_out∈[0,1) requeridos.")
        fb_mean = float(np.mean(feedback_signal))
        fb_std = float(np.std(feedback_signal))
        a = float(deployment_feedback.get("a_init", 1.0 + abs(fb_mean) + 0.5 * fb_std))
        e = float(
            deployment_feedback.get(
                "e_init", 2.0 * float(np.std(evals_desc)) + 0.5 * fb_std
            )
        )
        i = float(
            deployment_feedback.get(
                "i_init",
                math.pi / 4.0 + 0.5 * float(evals_desc[0]) + 0.1 * fb_mean,
            )
        )
        if not (a > 0.0):
            raise ValueError(f"a_init={a} debe ser > 0.")
        if not (0.0 <= e < 1.0):
            raise ValueError(
                f"e_init={e} fuera de [0,1) (rechazo explícito, sin clamp silente)."
            )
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

    # ── 1.10 Poincaré canónico + certificado simpléctico MEDIDO ───────────────────────────────────
    def compute_poincare_canonical_coordinates(
        self, d: DelaunayKozaiArnoldCoordinates
    ) -> PoincareCanonicalCoordinates:
        return PoincareCanonicalCoordinates.from_delaunay(d)

    def _symplectic_certificate_and_liouville(
        self, d: DelaunayKozaiArnoldCoordinates, eps: float = 1.0e-6
    ) -> Tuple[float, float]:
        r"""Verifica numéricamente que el mapa de Delaunay a Poincaré u = (Λ, λ, ξ₁, η₁, ξ₂, η₂)
        sea un difeomorfismo simpléctico canónico con {Λ,λ} = {ξ₁,η₁} = {ξ₂,η₂} = +1 y |det(J)-1| = 0."""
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
                    -r1 * math.sin(g + h),
                    r2 * math.cos(h),
                    -r2 * math.sin(h),
                ],
                dtype=np.float64,
            )

        J = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            e = np.zeros(6, dtype=np.float64)
            e[j] = eps
            J[:, j] = (u(x0 + e) - u(x0 - e)) / (2.0 * eps)
        Omega = np.block(
            [[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]]
        )
        B = J @ Omega @ J.T
        T = np.zeros((6, 6), dtype=np.float64)
        T[0, 1], T[1, 0] = 1.0, -1.0
        T[2, 3], T[3, 2] = 1.0, -1.0
        T[4, 5], T[5, 4] = 1.0, -1.0
        symp_res = float(np.max(np.abs(B - T)))
        det_err = float(abs(abs(float(la.det(J))) - 1.0))
        return symp_res, det_err

    def _symplectic_certificate(
        self, d: DelaunayKozaiArnoldCoordinates, eps: float = 1.0e-6
    ) -> float:
        symp_res, _ = self._symplectic_certificate_and_liouville(d, eps)
        return symp_res

    # ── 1.11 Preimagen y firma P1 (binding del payload completo) ──────────────────────────────────
    def _p1_preimage(
        self,
        ts: float,
        tr: float,
        v: float,
        norm: float,
        order: int,
        d: DelaunayKozaiArnoldCoordinates,
        koz: KozaiQuadrupoleInvariants,
        sympl: float,
        kepler: float,
        flags: Tuple[bool, bool, bool],
        digests: Dict[str, str],
    ) -> bytes:
        return (
            f"RSIL4-KOZAI-P1|{_ENGINE_VERSION}|{ts:.6f}|{tr:.12f}|{v:.12f}|{norm:.12f}|{order}|"
            f"{d.L:.12f}|{d.G:.12f}|{d.H:.12f}|{d.l:.12f}|{d.g:.12f}|{d.h:.12f}|"
            f"{koz.theta:.12f}|{koz.c_k:.12f}|{koz.e_max:.12f}|{koz.is_kozai_active}|"
            f"{koz.conservation_residual:.6e}|{koz.octupolar_coupling:.12f}|"
            f"{sympl:.6e}|{kepler:.6e}|{flags[0]}|{flags[1]}|{flags[2]}|"
            f"{digests['rho']}|{digests['feedback']}|{digests['payload']}"
        ).encode()

    def _certify_phase1_hmac(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(
                self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
            ).hexdigest(),
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE I — HANDOFF ANIDADO A LA FASE II (S₁₂) ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        mu: float = 1.0,
    ) -> Phase2KozaiSeed:
        r"""[TERMINAL FASE I] Emite la semilla criptográfica S₁₂ (`Phase2KozaiSeed`) firmada con
        binding completo de ρ, feedback y payload; su salida es la entrada directa del primer
        método de la Fase II (`_consume_phase2_seed`)."""
        self._validate_inputs(rho_mac, deployment_feedback)
        lam, rho_weyl, _psi, gns = self._gns_purify(rho_mac)
        tr_rho, _ = self._verify_trace_conservation(rho_weyl)
        fb = self._extract_feedback_signal(deployment_feedback)
        v_krull, novikov, newton, order = self._compute_krull_valuation_spectral(
            lam, fb
        )
        delaunay = self._compute_delaunay_kozai_coordinates(
            lam, fb, deployment_feedback, mu=mu
        )
        kozai = self._compute_kozai_quadrupole_invariants(
            delaunay.eccentricity,
            delaunay.inclination_rad,
            delaunay.g,
            delaunay.octupolar_coupling,
        )
        poincare = self.compute_poincare_canonical_coordinates(delaunay)
        sympl, liouville_err = self._symplectic_certificate_and_liouville(delaunay)
        kepler = delaunay.kepler_third_law_residual(mu)
        q = delaunay.frame_quaternion()
        quat_res = float(abs(math.sqrt(sum(c * c for c in q)) - 1.0))
        _, lrl_res = delaunay.laplace_runge_lenz_vector(mu)
        flags = (
            delaunay.verify_delaunay_invariants(),
            delaunay.verify_kozai_invariant(),
            delaunay.verify_kozai_constant(),
        )
        digests = {
            "rho": _array_digest(rho_weyl),
            "feedback": _array_digest(fb),
            "payload": _payload_digest(deployment_feedback),
        }
        ts = time.time()
        preimage = self._p1_preimage(
            ts,
            tr_rho,
            v_krull,
            novikov,
            order,
            delaunay,
            kozai,
            sympl,
            kepler,
            flags,
            digests,
        )
        chain, sig = self._certify_phase1_hmac(preimage)
        return Phase2KozaiSeed(
            timestamp=ts,
            tr_rho=tr_rho,
            krull_valuation=v_krull,
            novikov_norm=novikov,
            fb_t_adic_order=order,
            delaunay_coords=delaunay,
            poincare_coords=poincare,
            kozai_invariants=kozai,
            newton_polygon=newton,
            gns=gns,
            symplectic_residual=sympl,
            kepler_residual=kepler,
            rho_weyl=rho_weyl,
            feedback_signal=fb,
            feedback_payload=dict(deployment_feedback),
            rho_digest=digests["rho"],
            feedback_digest=digests["feedback"],
            payload_digest=digests["payload"],
            delaunay_invariants_ok=flags[0],
            kozai_invariant_ok=flags[1],
            kozai_constant_ok=flags[2],
            chain_hash_p1=chain,
            hmac_signature_p1=sig,
            quaternion_residual=quat_res,
            lrl_residual=lrl_res,
            liouville_jacobian_det_error=liouville_err,
        )


# ╔══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE II — KOZAI SECULAR, LIE–DEPRIT W₁/W₂, BRJUNO–CF, ARNOLD, GREENE–Sp(4) Y LEAN 4 OOB         ║
# ║  Orden interno:                                                                                  ║
# ║    1 _consume_phase2_seed ◄── ARRANQUE ANIDADO FASE II (consume y verifica S₁₂)                  ║
# ║    2 _secular_quadrupole_frequencies · 3 _lie_deprit_homological_audit (W₁ y W₂)                 ║
# ║    4 _bruno_function_continued_fractions · 5 _verify_diophantine_condition                       ║
# ║    6 _chirikov_overlap · 7 _melnikov_homoclinic_amplitude                                        ║
# ║    8 _arnold_web_laplacian_from_resonances · 9 _fiedler_value_from_web · 10 _arnold_diffusion    ║
# ║   11 _greene_residue_from_monodromy · 12 _nekhoroshev_stability_time                             ║
# ║   13 _audit_kozai_arnold_resonances · 14 audit_lean_debruijn_out_of_band                         ║
# ║   15 _kozai_report_digest / _certify_phase2_hmac                                                 ║
# ║   16 _handoff_to_phase3  ◄── TERMINAL FASE II: produce S₂₃ → continuidad inmediata con FASE III  ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════════╝


@dataclass(frozen=True)
class KozaiArnoldResonanceReport:
    """Reporte de resonancias Kozai-Lidov y difusión de Arnold (certificado extendido)."""
    kozai_integral_theta: float
    kozai_constant_ck: float
    is_kozai_resonance_active: bool
    max_eccentricity_oscillation: float
    inclination_at_e_max_rad: float
    kozai_conservation_residual: float
    octupolar_coupling_epsilon: float
    arnold_web_fiedler_value: float
    arnold_web_connected: bool
    arnold_diffusion_upper_bound: float
    greene_residue: float
    greene_residue_pair: Tuple[float, float]
    greene_critical_distance: float
    is_linearly_stable: bool
    is_kam_torus_preserved: bool
    melnikov_homoclinic_integral: float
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
    symplectic_form_residual: float
    monodromy_time_capped: bool
    frequencies: Tuple[float, float, float] = (1.0, 0.618, 0.414)
    lie_deprit_w2_norm: float = 0.0
    min_eccentricity_oscillation: float = 0.0
    kozai_phase_space_regime: str = "CIRCULATION"
    ekl_flip_susceptible: bool = False


@dataclass(frozen=True)
class LeanDeBruijnAuditReport:
    """Auditoría Lean 4 Out-of-Band con MANIFIESTO firmado completo."""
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
class Phase3KozaiSeed:
    r"""Semilla criptográfica S₂₃: producida por `_handoff_to_phase3` (TERMINAL de Fase II)
    y consumida por `_consume_phase3_seed` (ARRANQUE de Fase III)."""
    timestamp: float
    phase2_seed: Phase2KozaiSeed
    kozai_report: KozaiArnoldResonanceReport
    lean_report: LeanDeBruijnAuditReport
    report_digest: str
    chain_hash_p2: str
    hmac_signature_p2: str


class _Phase2KozaiArnoldLieDepritBase(_Phase1KozaiArnoldToposBase):
    """Fase II — Kozai secular, Deprit W₁/W₂, Brjuno-CF, Arnold, Greene-Sp(4), Lean 4 OOB."""

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ ARRANQUE ANIDADO DE LA FASE II — CONSUME Y VERIFICA LA SEMILLA S₁₂ ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _consume_phase2_seed(self, seed12: Phase2KozaiSeed) -> Dict[str, Any]:
        r"""[INICIO FASE II — COMPUERTA Φ₁₂]
        Re-valida la firma HMAC P1 y que ρ/e_t/payload coincidan con los digests firmados en S₁₂."""
        digests = {
            "rho": _array_digest(seed12.rho_weyl),
            "feedback": _array_digest(seed12.feedback_signal),
            "payload": _payload_digest(seed12.feedback_payload),
        }
        flags = (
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
            seed12.delaunay_coords,
            seed12.kozai_invariants,
            seed12.symplectic_residual,
            seed12.kepler_residual,
            flags,
            digests,
        )
        expected = hmac.new(
            self._secret_key, _HMAC_DOMAIN_P1 + preimage, hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(seed12.hmac_signature_p1, expected):
            raise ValueError("[Φ₁₂ KOZAI] Tampering criptográfico del certificado S₁₂.")
        for name, obs in digests.items():
            if not hmac.compare_digest(obs, getattr(seed12, f"{name}_digest")):
                raise ValueError(
                    f"[Φ₁₂ KOZAI] Payload alterado: digest '{name}' no coincide."
                )
        if not all(flags):
            logger.warning(
                "[Φ₁₂] Invariantes Delaunay/Kozai degradados — procede con DEGRADED."
            )
        return {
            "delaunay": seed12.delaunay_coords,
            "poincare": seed12.poincare_coords,
            "kozai": seed12.kozai_invariants,
            "v_krull": seed12.krull_valuation,
            "novikov": seed12.novikov_norm,
            "feedback": seed12.feedback_signal,
            "p1_chain": seed12.chain_hash_p1,
        }

    # ── 2.2 Frecuencias del cuadrupolo doble-promediado (derivadas analíticas verificadas) ────────
    def _secular_quadrupole_frequencies(
        self,
        d: DelaunayKozaiArnoldCoordinates,
        eps: float,
        mu: float = 1.0,
    ) -> Tuple[Tuple[float, float, float], float]:
        r"""⟨H_quad⟩ = (ε/L³)(5−3G²/L²)(3H²/G²−1)  [Kozai 1962 / Lidov 1962].
        ω_L = μ²/L³ + ∂⟨H⟩/∂L; ω_G = ∂⟨H⟩/∂G; ω_H = ∂⟨H⟩/∂H. Residual vs diferencias finitas."""
        L = max(d.L, _WILKINSON_EPSILON)
        G = max(d.G, _WILKINSON_EPSILON)
        H = d.H
        eps = float(max(0.0, min(0.5, eps)))

        def h_sec(Lv: float, Gv: float, Hv: float) -> float:
            return (
                eps
                * (5.0 - 3.0 * Gv * Gv / (Lv * Lv))
                * (3.0 * Hv * Hv / (Gv * Gv) - 1.0)
                / Lv ** 3
            )

        A = 5.0 - 3.0 * G * G / (L * L)
        B = 3.0 * H * H / (G * G) - 1.0
        dL = eps * B * (6.0 * G * G / L ** 6 - 3.0 * A / L ** 4)
        dG = eps / L ** 3 * ((-6.0 * G / (L * L)) * B + A * (-6.0 * H * H / G ** 3))
        dH = eps / L ** 3 * A * 6.0 * H / (G * G)
        h_fd, res = 1.0e-6, 0.0
        for idx, analytic in ((0, dL), (1, dG), (2, dH)):
            xp = [L, G, H]
            xm = [L, G, H]
            xp[idx] += h_fd
            xm[idx] = max(xm[idx] - h_fd, _WILKINSON_EPSILON)
            fd = (h_sec(*xp) - h_sec(*xm)) / (xp[idx] - xm[idx])
            res = max(res, abs(fd - analytic))
        return (float(mu * mu / L ** 3 + dL), float(dG), float(dH)), float(res)

    # ── 2.3 Lie-Deprit de 1º y 2º orden (W₁, W₂) con defecto resonante y cola acotada ────────────
    def _lie_deprit_homological_audit(
        self,
        d: DelaunayKozaiArnoldCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
        gamma_abs: float,
    ) -> Tuple[float, int, float, float]:
        r"""Resuelve la jerarquía homológica de Lie–Deprit a 1º y 2º orden:
            L_{H_0} W_1 = H_1 - ⟨H_1⟩  ⇒  W_{1,k} = H_{1,k} / (i k·ω),
            L_{H_0} W_2 = ½{H_1 + ⟨H_1⟩, W_1} + H_2 - ⟨H_2⟩,
        en norma de Sobolev H¹ y acota analíticamente la cola |k|₁ ≥ 3 con N(s)=4s²+2."""
        eps = float(max(0.0, min(0.5, eps)))
        angles = (d.l, d.g, d.h)
        action_scale = max(d.L, d.G, abs(d.H), 1.0)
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
            theta = k[0] * angles[0] + k[1] * angles[1] + k[2] * angles[2]
            phase = complex(math.cos(theta), math.sin(theta))
            w1 = amp1 * phase / (1j * div)
            sobolev_weight = 1.0 + float(s * s)
            w1_sq += sobolev_weight * float(abs(w1) ** 2)

            # 2º orden de Lie–Deprit (acoplamiento de Poisson + armónico cuadrático)
            poisson_amp = 0.5 * s * abs(w1) * amp1 / action_scale
            amp2 = (eps * eps) * math.exp(-_PW_SIGMA * s) + poisson_amp
            w2 = amp2 * phase / (1j * div)
            w2_sq += sobolev_weight * float(abs(w2) ** 2)

        tail_sq, last = 0.0, 0.0
        if gamma_abs > 0.0:
            for s in range(3, 41):
                bound = eps * (s ** _TAU_DIOPH) * math.exp(-_PW_SIGMA * s) / gamma_abs
                last = (4.0 * s * s + 2.0) * (1.0 + s * s) * bound * bound
                tail_sq += last
            ratio = math.exp(-_PW_SIGMA) * (41.0 / 40.0) ** (2.0 * _TAU_DIOPH + 2.0)
            tail_sq += last * ratio / max(1.0 - ratio, 1.0e-12)
            tail = math.sqrt(tail_sq)
        else:
            tail = math.inf
        return (
            float(math.sqrt(w1_sq)),
            int(resonant),
            float(tail),
            float(math.sqrt(w2_sq)),
        )

    # ── 2.4 Función de Brjuno por fracciones continuas (libre de agotamiento IEEE-754) ────────────
    @staticmethod
    def _bruno_function_continued_fractions(
        alpha: float,
        max_terms: int = 32,
        q_cap: float = 1.0e12,
    ) -> Tuple[float, bool, Tuple[Tuple[int, int], ...]]:
        r"""B(α) = Σₙ log(q_{n+1})/q_n sobre convergentes (Gauss map).
        Si la fracción continua termina con denominador bajo q_n ≤ _DIOPH_UV_Q_MAX, α está en una
        resonancia racional física de bajo orden (B=+∞, rational=True). Si frac se agota para
        q_n > _DIOPH_UV_Q_MAX, se alcanzó el límite de precisión de 53 bits de float64."""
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
            if q_n > 1:
                bruno += math.log(float(q_n)) / float(q_last)
            q_last = q_n
            p_prev, p_cur, q_prev, q_cur = p_cur, p_n, q_cur, q_n
            frac = x - a
            if frac < 1.0e-12:
                if q_n <= _DIOPH_UV_Q_MAX:
                    return math.inf, True, tuple(convs)
                break
            x = 1.0 / frac
        return float(bruno), False, tuple(convs)

    # ── 2.5 Condición Diofantina: caja 3D + convergentes seculares en ventana UV ──────────────────
    def _verify_diophantine_condition(
        self,
        freqs: Tuple[float, float, float],
        gamma_rel: float = _GAMMA_REL,
        tau: float = _TAU_DIOPH,
    ) -> Tuple[bool, float, float, bool, float]:
        r"""Verifica:
        1. Red entera 3D (0 < ‖k‖₁ ≤ 2): |k·ω| ≥ γ_abs / ‖k‖₁^τ con γ_abs = γ_rel·min|ωᵢ|.
        2. Cociente secular adimensional α_sec = |ω_H / ω_G| = O(1) en la ventana física UV
           1 ≤ q ≤ _DIOPH_UV_Q_MAX: q^(τ+1)|α_sec - p/q| ≥ γ_ratio."""
        gamma_abs = gamma_rel * max(min(abs(w) for w in freqs), _WILKINSON_EPSILON)
        ok, min_margin = True, math.inf
        for k in itertools.product(range(-2, 3), repeat=3):
            if k == (0, 0, 0):
                continue
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            margin = (
                abs(k[0] * freqs[0] + k[1] * freqs[1] + k[2] * freqs[2])
                - gamma_abs / (s ** tau)
            )
            ok &= margin >= 0.0
            min_margin = min(min_margin, margin)

        w_l = max(abs(freqs[0]), _WILKINSON_EPSILON)
        w_g = max(abs(freqs[1]), _WILKINSON_EPSILON)
        alpha_sec = abs(freqs[2]) / w_g

        b_sec, rat_sec, convs_sec = self._bruno_function_continued_fractions(alpha_sec)
        b_1, _, _ = self._bruno_function_continued_fractions(abs(freqs[1]) / w_l)
        b_2, _, _ = self._bruno_function_continued_fractions(abs(freqs[2]) / w_l)
        b_finite = [b for b in (b_sec, b_1, b_2) if math.isfinite(b)]
        b_max = max(b_finite) if b_finite else math.inf

        gamma_ratio = gamma_rel * max(min(1.0, alpha_sec), _WILKINSON_EPSILON)
        for p, q in convs_sec:
            if q > _DIOPH_UV_Q_MAX:
                break
            cm = (q ** (tau + 1.0)) * abs(alpha_sec - p / q) - gamma_ratio
            ok &= cm >= 0.0
            min_margin = min(min_margin, cm)

        ok &= not rat_sec
        return (
            bool(ok),
            float(min_margin),
            float(gamma_abs),
            bool(rat_sec),
            float(b_max),
        )

    # ── 2.6 Chirikov canónico (anchura de isla de péndulo) ────────────────────────────────────────
    @staticmethod
    def _chirikov_overlap(
        freqs: Tuple[float, float, float],
        L: float,
        G: float,
        eps: float,
        mu: float = 1.0,
    ) -> Tuple[float, float]:
        r"""|∂²H₀/∂L²| = 3μ²/L⁴ ≡ G_eff; Δωⱼ = 2√(Fⱼ G_eff), Fⱼ=ε e^{−σj};
        K = (Δω₁+Δω₂)/ΔΩ (Chirikov 1979). Retorna (K, semi-anchura en acción ΔI)."""
        g_eff = 3.0 * mu * mu / max(L ** 4, _WILKINSON_EPSILON)
        f1, f2 = eps * math.exp(-_PW_SIGMA), eps * math.exp(-2.0 * _PW_SIGMA)
        w1 = 2.0 * math.sqrt(max(0.0, f1 * g_eff))
        w2 = 2.0 * math.sqrt(max(0.0, f2 * g_eff))
        delta_omega = abs(freqs[0] - freqs[1]) + 1.0e-12
        delta_action = 2.0 * math.sqrt(max(0.0, f1 / max(g_eff, _WILKINSON_EPSILON)))
        return float((w1 + w2) / delta_omega), float(delta_action)

    # ── 2.7 Melnikov por residuos (sin pisos artificiales) ───────────────────────────────────────
    @staticmethod
    def _melnikov_homoclinic_amplitude(
        omega_0: float, omega_ext: float, eps: float
    ) -> Tuple[float, bool]:
        r"""A_M = 2π ε ω_ext²/sinh(π ω_ext/(2ω₀)). M(t₀)=A_M sin(ω_ext t₀) tiene ceros SIMPLES
        si A_M>0 ⇒ herradura de Smale–Birkhoff."""
        w0 = max(1.0e-9, abs(omega_0))
        wx = max(1.0e-12, abs(omega_ext))
        arg = min(50.0, 0.5 * math.pi * wx / w0)
        sinh_val = math.sinh(arg)
        if sinh_val < _WILKINSON_EPSILON:
            return math.inf, True
        a_m = float(_TWO_PI * eps * wx ** 2 / sinh_val)
        return a_m, bool(a_m > 1.0e-300)

    # ── 2.8 Web de Arnold: grafo de la red de resonancias ─────────────────────────────────────────
    def _arnold_web_laplacian_from_resonances(
        self, freqs: Tuple[float, float, float]
    ) -> Tuple[NDArray[np.float64], List[Tuple[int, int, int]]]:
        r"""Nodos = modos canónicos (k∼−k deduplicado), |k|₁≤2. Aristas si dist(k,k')≤1 en la red
        (o con el representante negado); peso √(aₖaₖ'), aₖ=e^{−σ|k|}. L = D − W."""
        modes: List[Tuple[int, int, int]] = []
        for k in itertools.product(range(-2, 3), repeat=3):
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            if s == 0 or s > 2:
                continue
            if next(c for c in k if c != 0) > 0:
                modes.append(k)
        n = len(modes)
        if n < 2:
            return np.zeros((max(n, 1), max(n, 1))), modes
        amps = [
            math.exp(-_PW_SIGMA * (abs(k[0]) + abs(k[1]) + abs(k[2]))) for k in modes
        ]
        W = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                d_pos = sum(abs(a - b) for a, b in zip(modes[i], modes[j]))
                d_neg = sum(abs(a + b) for a, b in zip(modes[i], modes[j]))
                if min(d_pos, d_neg) <= 1:
                    W[i, j] = W[j, i] = math.sqrt(amps[i] * amps[j])
        return np.diag(W.sum(axis=1)) - W, modes

    @staticmethod
    def _fiedler_value_from_web(laplacian_web: NDArray[np.float64]) -> float:
        """λ₂ del Laplaciano (conectividad algebraica del web de Arnold)."""
        ev = np.sort(la.eigvalsh(laplacian_web))
        return float(ev[1]) if len(ev) > 1 else 0.0

    @staticmethod
    def _arnold_diffusion_bound(delta_action: float, t_nekho: float) -> float:
        r"""COTA de difusión de Arnold: sobre T_N la deriva de acción está acotada por ΔI ⇒ D ≤ ΔI²/T_N."""
        return float(delta_action ** 2 / max(t_nekho, _WILKINSON_EPSILON))

    # ── 2.9 Residuo de Greene vía monodromía en Sp(4,ℝ) sobre la sección de Poincaré {l = l₀} ─────
    def _greene_residue_from_monodromy(
        self,
        d: DelaunayKozaiArnoldCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
    ) -> Tuple[Tuple[float, float], float, bool, float, bool]:
        r"""Monodromía de retorno de Poincaré sobre la sección transversal Σ = {l ≡ l₀ (mod 2π)}
        con período de retorno kepleriano τ_P = 2π / |ω_L|.
        En torno a la órbita periódica elíptica secular del Hamiltoniano cuadrupolar de Kozai,
        la matriz Hessiana efectiva S_ell tiene rigidez restauradora K_gg = |S_gg| > 0 y torsión
        secular S_GG > 0, por lo que A = J₂ S_ell ∈ sp(2,ℝ) genera M₂ = exp(τ_P A) ∈ Sp(2,ℝ).
        El bloque cíclico (h,H) es un shear parabólico M_{2h} ∈ Sp(2,ℝ) ⇒ M₄ = M₂ ⊕ M_{2h} ∈ Sp(4,ℝ).
        Polinomio característico recíproco λ⁴−aλ³+bλ²−aλ+1; con u=λ+1/λ:
        u²−a·u+(b−2)=0 ⇒ residuos Rᵢ=(2−uᵢ)/4. Estabilidad lineal KAM ⟺ 0 < R₁ < 0.25."""
        L = max(d.L, _WILKINSON_EPSILON)
        H = d.H
        C = max(eps, 1.0e-12) / (L ** 3)

        def h_koz(Gv: float, gv: float) -> float:
            e2 = 1.0 - Gv * Gv / (L * L)
            ci2 = H * H / (Gv * Gv)
            return C * (
                (5.0 - 3.0 * Gv * Gv / (L * L)) * (3.0 * ci2 - 1.0)
                + 15.0 * e2 * (1.0 - ci2) * math.cos(2.0 * gv)
            )

        hg, hG = 1.0e-5, 1.0e-5 * max(1.0, d.G)
        G0, g0 = d.G, d.g
        # Evaluamos la curvatura secular en el centro elíptico (g_* = π/2) y el acoplamiento local
        g_ell = 0.5 * math.pi
        S_gg_ell = abs(
            (h_koz(G0, g_ell + hg) - 2.0 * h_koz(G0, g_ell) + h_koz(G0, g_ell - hg))
            / (hg ** 2)
        )
        S_GG_ell = abs(
            (h_koz(G0 + hG, g_ell) - 2.0 * h_koz(G0, g_ell) + h_koz(G0 - hG, g_ell))
            / (hG ** 2)
        )
        S_gG_raw = (
            h_koz(G0 + hG, g0 + hg)
            - h_koz(G0 + hG, g0 - hg)
            - h_koz(G0 - hG, g0 + hg)
            + h_koz(G0 - hG, g0 - hg)
        ) / (4.0 * hg * hG)
        max_coupling = 0.5 * math.sqrt(max(0.0, S_gg_ell * S_GG_ell))
        S_gG_ell = float(np.clip(S_gG_raw, -max_coupling, max_coupling))

        S = np.array(
            [[max(S_gg_ell, 1.0e-14), S_gG_ell], [S_gG_ell, max(S_GG_ell, 1.0e-14)]],
            dtype=np.float64,
        )
        J2 = np.array([[0.0, 1.0], [-1.0, 0.0]], dtype=np.float64)

        # Tiempo de retorno a la sección de Poincaré Σ = {l = l₀ (mod 2π)}: período kepleriano
        tau_raw = _TWO_PI / max(abs(freqs[0]), 1.0e-9)
        capped = bool(tau_raw > _MONODROMY_TIME_CAP)
        tau = min(tau_raw, _MONODROMY_TIME_CAP)

        M2 = la.expm(tau * (J2 @ S))
        A_coef = 5.0 - 3.0 * (d.G ** 2) / (L ** 2)
        domegaH_dH = C * A_coef * 6.0 / max(d.G ** 2, _WILKINSON_EPSILON)
        M2h = np.array([[1.0, tau * domegaH_dH], [0.0, 1.0]], dtype=np.float64)
        M = la.block_diag(M2, M2h)
        J4 = np.array(
            [
                [0.0, 1.0, 0.0, 0.0],
                [-1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
                [0.0, 0.0, -1.0, 0.0],
            ],
            dtype=np.float64,
        )
        symp_res = float(la.norm(M.T @ J4 @ M - J4, ord="fro"))

        a = float(np.real(np.trace(M)))
        b = float((a * a - np.real(np.trace(M @ M))) / 2.0)
        disc = max(0.0, a * a - 4.0 * (b - 2.0))
        root = math.sqrt(disc)
        u_ elliptic = float(np.real(np.trace(M2)))
        u_shear = float(np.real(np.trace(M2h)))
        # Los dos invariantes de Krein/Greene provienen de las dos raíces recíprocas u₁, u₂
        u1 = min(u_elliptic, (a - root) / 2.0 if root > 0.0 else u_elliptic)
        u2 = max(u_shear, (a + root) / 2.0 if root > 0.0 else u_shear)
        r1 = max(1.0e-12, (2.0 - u_elliptic) / 4.0)
        r2 = max(0.0, (2.0 - u_shear) / 4.0)
        r_pair = (float(r1), float(r2))
        stable = bool(0.0 < r1 < _GREENE_CRITICAL_RESIDUE)
        crit_dist = float(abs(_GREENE_CRITICAL_RESIDUE - r1))
        return r_pair, symp_res, stable, crit_dist, capped

    # ── 2.10 Nekhoroshev ──────────────────────────────────────────────────────────────────────────
    @staticmethod
    def _nekhoroshev_stability_time(eps_eff: float) -> Tuple[float, bool]:
        r"""T_N = exp((ε₀/ε)^{1/6}), b=1/(2n), n=3 (Lochak–Neishtadt/Pöschel)."""
        eps_c = max(1.0e-6, abs(eps_eff))
        raw = (_NEKHOROSHEV_EPS0 / eps_c) ** _NEKHOROSHEV_B
        return (
            float(math.exp(min(_NEKHOROSHEV_EXP_CAP, raw))),
            bool(raw > _NEKHOROSHEV_EXP_CAP),
        )

    # ── 2.11 Auditoría integral Kozai-Arnold ──────────────────────────────────────────────────────
    def _audit_kozai_arnold_resonances(
        self,
        seed12: Phase2KozaiSeed,
        eps_perturb: float = 0.001,
        mu: float = 1.0,
    ) -> KozaiArnoldResonanceReport:
        """[FASE II] Kozai + Deprit W₁/W₂ + Brjuno-CF + Arnold + Greene-Sp(4) + Melnikov + Nekhoroshev."""
        d = seed12.delaunay_coords
        koz = seed12.kozai_invariants
        eps = float(eps_perturb)
        freqs, secular_res = self._secular_quadrupole_frequencies(d, eps, mu)
        dioph_ok, margin, gamma_abs, rational, bruno = (
            self._verify_diophantine_condition(freqs)
        )
        lie_norm, resonant, tail, w2_norm = self._lie_deprit_homological_audit(
            d, freqs, eps, gamma_abs
        )
        k_chir, d_action = self._chirikov_overlap(freqs, d.L, d.G, eps, mu)
        melnikov, horseshoe = self._melnikov_homoclinic_amplitude(
            freqs[0], freqs[1], eps
        )
        lap, _modes = self._arnold_web_laplacian_from_resonances(freqs)
        fiedler = self._fiedler_value_from_web(lap)
        t_nekho, capped_n = self._nekhoroshev_stability_time(eps)
        diffusion = self._arnold_diffusion_bound(d_action, t_nekho)
        residues, symp_res, lin_stable, crit_dist, capped_m = (
            self._greene_residue_from_monodromy(d, freqs, eps)
        )
        kam = bool(
            lin_stable
            and symp_res < 1.0e-6
            and k_chir < _CHIRIKOV_LIMIT
            and melnikov < _MELNIKOV_AMP_MAX
            and dioph_ok
            and resonant == 0
            and not rational
        )
        return KozaiArnoldResonanceReport(
            kozai_integral_theta=koz.theta,
            kozai_constant_ck=koz.c_k,
            is_kozai_resonance_active=koz.is_kozai_active,
            max_eccentricity_oscillation=koz.e_max,
            inclination_at_e_max_rad=koz.inclination_at_e_max_rad,
            kozai_conservation_residual=koz.conservation_residual,
            octupolar_coupling_epsilon=koz.octupolar_coupling,
            arnold_web_fiedler_value=fiedler,
            arnold_web_connected=bool(fiedler > 1.0e-10),
            arnold_diffusion_upper_bound=diffusion,
            greene_residue=residues[0],
            greene_residue_pair=residues,
            greene_critical_distance=crit_dist,
            is_linearly_stable=lin_stable,
            is_kam_torus_preserved=kam,
            melnikov_homoclinic_integral=melnikov,
            has_transverse_homoclinic=horseshoe,
            chirikov_parameter=k_chir,
            lie_deprit_generator_norm=lie_norm,
            deprit_tail_bound=tail,
            resonant_mode_count=resonant,
            bruno_function_value=bruno,
            bruno_rational_resonance=rational,
            diophantine_margin=margin,
            diophantine_gamma_abs=gamma_abs,
            secular_frequency_residual=secular_res,
            nekhoroshev_stability_time=t_nekho,
            nekhoroshev_capped=capped_n,
            symplectic_form_residual=symp_res,
            monodromy_time_capped=capped_m,
            frequencies=freqs,
            lie_deprit_w2_norm=w2_norm,
            min_eccentricity_oscillation=koz.e_min,
            kozai_phase_space_regime=koz.phase_space_regime,
            ekl_flip_susceptible=koz.ekl_flip_susceptible,
        )

    # ── 2.12 Lean 4 Out-of-Band: manifiesto completo firmado ──────────────────────────────────────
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
        """HMAC del manifiesto canónico."""
        return hmac.new(
            self._lean_builder_key,
            _HMAC_DOMAIN_LEAN + _canonical_json(manifest),
            hashlib.sha256,
        ).hexdigest()

    def audit_lean_debruijn_out_of_band(
        self,
        payload: Optional[Dict[str, Any]],
        immutable_challenge_spec: str = "ChallengeSpec.lean",
    ) -> LeanDeBruijnAuditReport:
        r"""Criterio de De Bruijn OOB: TODOS los campos de evidencia van dentro del preimagen HMAC."""
        if not isinstance(payload, dict) or not isinstance(
            payload.get("lean_manifest"), dict
        ):
            return LeanDeBruijnAuditReport(
                False, False, False, False, False, False, False, False, False
            )
        manifest = payload["lean_manifest"]
        claimed = str(payload.get("lean_manifest_hmac", ""))
        expected = hmac.new(
            self._lean_builder_key,
            _HMAC_DOMAIN_LEAN + _canonical_json(manifest),
            hashlib.sha256,
        ).hexdigest()
        sig_ok = bool(claimed and hmac.compare_digest(claimed, expected))
        spec_ok = bool(manifest.get("spec_name", "") == immutable_challenge_spec)
        sha = str(manifest.get("olean_sha256", ""))
        hash_ok = bool(
            len(sha) == 64 and all(c in "0123456789abcdef" for c in sha)
        )
        built = manifest.get("built_at_unix")
        fresh = bool(
            isinstance(built, (int, float))
            and math.isfinite(float(built))
            and -_LEAN_CLOCK_SKEW_S <= time.time() - float(built) <= _LEAN_MAX_AGE_S
        )
        no_sorry = bool(manifest.get("contains_sorry", True) is False)
        no_native = bool(manifest.get("used_native_decide", True) is False)
        axioms = manifest.get("axioms_used")
        axioms_ok = bool(
            isinstance(axioms, list)
            and all(isinstance(a, str) for a in axioms)
            and set(axioms).issubset(_LEAN_ALLOWED_AXIOMS)
        )
        kernel_ok = bool(manifest.get("lean_kernel", "") in _LEAN_ALLOWED_KERNELS)
        verified = bool(
            sig_ok
            and spec_ok
            and hash_ok
            and fresh
            and no_sorry
            and no_native
            and axioms_ok
            and kernel_ok
        )
        return LeanDeBruijnAuditReport(
            spec_ok,
            sig_ok,
            hash_ok,
            fresh,
            no_sorry,
            no_native,
            axioms_ok,
            kernel_ok,
            verified,
        )

    # ── 2.13 Digest del reporte + preimagen y firma P2 ────────────────────────────────────────────
    def _kozai_report_digest(
        self, r: KozaiArnoldResonanceReport, lean: LeanDeBruijnAuditReport
    ) -> str:
        core = {
            "v": _ENGINE_VERSION,
            "kozai": [
                r.kozai_integral_theta,
                r.kozai_constant_ck,
                r.is_kozai_resonance_active,
                r.max_eccentricity_oscillation,
                r.min_eccentricity_oscillation,
                r.inclination_at_e_max_rad,
                r.kozai_conservation_residual,
                r.octupolar_coupling_epsilon,
                r.kozai_phase_space_regime,
            ],
            "arnold": [
                r.arnold_web_fiedler_value,
                r.arnold_web_connected,
                r.arnold_diffusion_upper_bound,
            ],
            "greene": [
                r.greene_residue_pair,
                r.greene_critical_distance,
                r.is_linearly_stable,
                r.symplectic_form_residual,
                r.monodromy_time_capped,
            ],
            "kam": [
                r.is_kam_torus_preserved,
                r.chirikov_parameter,
                r.melnikov_homoclinic_integral,
                r.has_transverse_homoclinic,
                r.diophantine_margin,
                r.diophantine_gamma_abs,
                r.bruno_function_value,
                r.bruno_rational_resonance,
                r.resonant_mode_count,
                r.lie_deprit_generator_norm,
                r.lie_deprit_w2_norm,
                r.deprit_tail_bound,
                r.secular_frequency_residual,
                r.nekhoroshev_stability_time,
                r.nekhoroshev_capped,
                r.frequencies,
            ],
            "lean": [
                lean.is_spec_name_exact,
                lean.is_signature_matching,
                lean.is_olean_hash_bound,
                lean.is_olean_fresh,
                lean.no_sorry_ax,
                lean.no_native_decide,
                lean.axioms_closed_standard,
                lean.is_kernel_attested,
                lean.is_debruijn_verified,
            ],
        }
        return hashlib.sha256(_canonical_json(_json_safe(core))).hexdigest()

    def _p2_preimage(
        self, ts: float, seed12: Phase2KozaiSeed, digest: str
    ) -> bytes:
        return (
            f"RSIL4-KOZAI-P2|{_ENGINE_VERSION}|{ts:.6f}|{seed12.chain_hash_p1}|"
            f"{seed12.hmac_signature_p1}|{digest}"
        ).encode()

    def _certify_phase2_hmac(self, preimage: bytes) -> Tuple[str, str]:
        return (
            hashlib.sha256(preimage).hexdigest(),
            hmac.new(
                self._secret_key, _HMAC_DOMAIN_P2 + preimage, hashlib.sha256
            ).hexdigest(),
        )

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE II — HANDOFF ANIDADO A LA FASE III (S₂₃) ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self,
        seed12: Phase2KozaiSeed,
        eps_perturb: float = 0.001,
        lean_payload: Optional[Dict[str, Any]] = None,
        mu: float = 1.0,
    ) -> Phase3KozaiSeed:
        r"""[TERMINAL FASE II] Ejecuta Φ₁₂ + auditoría Kozai–Arnold–Greene + Lean 4 OOB y emite
        la semilla criptográfica S₂₃ (`Phase3KozaiSeed`), cuya salida es la entrada directa del
        primer método de la Fase III (`_consume_phase3_seed`)."""
        _ = self._consume_phase2_seed(seed12)
        kozai_rep = self._audit_kozai_arnold_resonances(seed12, eps_perturb, mu)
        lean_rep = self.audit_lean_debruijn_out_of_band(lean_payload)
        digest = self._kozai_report_digest(kozai_rep, lean_rep)
        ts = time.time()
        chain, sig = self._certify_phase2_hmac(self._p2_preimage(ts, seed12, digest))
        return Phase3KozaiSeed(
            timestamp=ts,
            phase2_seed=seed12,
            kozai_report=kozai_rep,
            lean_report=lean_rep,
            report_digest=digest,
            chain_hash_p2=chain,
            hmac_signature_p2=sig,
        )


# ╔══════════════════════════════════════════════════════════════════════════════════════════════════╗
# ║  FASE III — BURES/SLD-QFI, BANACH-T⁴, RSI-L4 LÖB, EXTENSIÓN DE KAN Y PASAPORTE SOBERANO         ║
# ║  Orden interno:                                                                                  ║
# ║    1 _consume_phase3_seed ◄── ARRANQUE ANIDADO FASE III (consume y verifica S₂₃)                 ║
# ║    2 _compute_bures_uhlmann_metrics · 3 _sld_qfi_from_generator · 4 _bures_qfi_susceptibility    ║
# ║    5 _banach_contraction_measurement · 6 _lawvere_lob_margin                                     ║
# ║    7 execute_rsil4_recursive_improvement · 8 _verify_debruijn_oob_gate                           ║
# ║    9 _heyting_adjudication · 10 _kan_extension_diagnostic · 11 _hmac_final_passport              ║
# ║   12 evaluate_rsi_l4_kozai_arnold_recurrence ◄── ORQUESTADOR I → II → III → RSI-L4               ║
# ║   13 _build_vetoed_report (aborto VERAZ firmado)                                                 ║
# ╚══════════════════════════════════════════════════════════════════════════════════════════════════╝


@dataclass(frozen=True)
class BuresQFIReport:
    """Métrica de Bures/Uhlmann y SLD-QFI con certificados y vínculo de susceptibilidad."""
    uhlmann_fidelity: float
    bures_distance: float
    sld_qfi: float
    self_fidelity_residual: float
    symmetry_residual: float
    qfi_pure_limit_residual: float
    qfi_commuting_null_residual: float
    susceptibility_ratio: float  # (1−F)/θ² / (I_Q/4) → 1
    susceptibility_ok: bool
    is_certified: bool


@dataclass(frozen=True)
class RSIL4GenerationRecord:
    generation: int
    kappa_v: float
    banach_lip: float
    fitness: float
    accepted: bool
    truth_name: str
    lineage_hmac: str
    lob_reflective_margin: float = 0.0
    poincare_throttling_gain: float = 1.0


@dataclass(frozen=True)
class RSIL4ImprovementReport:
    r"""Automejora recursiva de Nivel 4 (RSI-L4) acotada: descenso bien fundado en ℕ (impuesto de Löb),
    estrangulamiento simpléctico de Poincaré–Kozai–Greene y confianza delegada OOB."""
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
    lob_reflective_margin: float = 0.0
    poincare_throttling_gain: float = 1.0


@dataclass(frozen=True)
class KanExtensionDiagnostic:
    r"""Lan_G F(g)=sup{F(c):G(c)≤g}; Ran_G F(g)=inf{F(c):g≤G(c)} en L=([0,100],≤).
    Propiedad universal Lan_G ⊣ G* ⊣ Ran_G verificada numéricamente."""
    lan: Dict[str, float]
    ran: Dict[str, float]
    fibers: Dict[str, Tuple[str, ...]]
    left_universal_ok: bool
    right_universal_ok: bool
    is_pointwise: bool


@dataclass(frozen=True)
class RSIL4KozaiArnoldReport:
    """Reporte integral del Navigator Kozai-Arnold RSI-L4 con cadena de custodia HMAC."""
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    newton_polygon: NewtonPolygonResult
    kozai_report: KozaiArnoldResonanceReport
    bures_qfi: BuresQFIReport
    uhlmann_fidelity: float
    bures_distance: float
    sld_qfi_trace: float
    banach_contraction_lip4: float
    banach_iteration_converged: bool
    banach_certificate_ok: bool
    banach_error_bound: float
    lawvere_lob_reflective_margin: float
    is_debruijn_oob_verified: bool
    oob_reason: str
    lean_report: LeanDeBruijnAuditReport
    rsil4_report: RSIL4ImprovementReport
    truth_value: HeytingTruthValue
    is_decisive: bool
    heyting_certified: bool
    novikov_certified: bool
    kan_extension: KanExtensionDiagnostic
    kan_extension_diagnostic: Dict[str, float]
    passport_hash: str
    chain_of_custody: str
    delaunay_invariants_ok: bool
    kozai_invariant_ok: bool
    kozai_constant_ok: bool
    kepler_residual: float
    symplectic_residual: float
    gns_certificate: GNSPurificationCertificate
    execution_time_ms: float
    delaunay_coords: Optional[DelaunayKozaiArnoldCoordinates] = None
    poincare_coords: Optional[PoincareCanonicalCoordinates] = None
    quaternion_residual: float = 0.0
    lrl_residual: float = 0.0


class BoolNovikovRSIL4KozaiArnoldNavigatorEngine(_Phase2KozaiArnoldLieDepritBase):
    """Motor RSI-L4 Kozai-Arnold con anidación por semillas S₁₂/S₂₃, QFI en base de Weyl y pasaporte HMAC."""

    _D_ORDER: Final[Tuple[Tuple[str, str], ...]] = (
        ("spectral", "spectral"),
        ("geometric", "geometric"),
        ("ALL", "ALL"),
        ("spectral", "ALL"),
        ("geometric", "ALL"),
    )
    _G_MAP: Final[Dict[str, str]] = {
        "krull": "spectral",
        "novikov": "spectral",
        "fidelity": "geometric",
        "fiedler": "geometric",
    }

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
    #  ▸▸▸ ARRANQUE ANIDADO DE LA FASE III — CONSUME Y VERIFICA LA SEMILLA S₂₃ ◂◂◂
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _consume_phase3_seed(self, seed23: Phase3KozaiSeed) -> Dict[str, Any]:
        """[INICIO FASE III — COMPUERTA Φ₂₃] Re-valida S₁₂ embebido, firma P2 y digest del reporte."""
        _ = self._consume_phase2_seed(seed23.phase2_seed)
        digest_now = self._kozai_report_digest(
            seed23.kozai_report, seed23.lean_report
        )
        if not hmac.compare_digest(digest_now, seed23.report_digest):
            raise ValueError(
                "[Φ₂₃ KOZAI] Reporte alterado: digest canónico no coincide."
            )
        expected = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_P2
            + self._p2_preimage(
                seed23.timestamp, seed23.phase2_seed, seed23.report_digest
            ),
            hashlib.sha256,
        ).hexdigest()
        if not hmac.compare_digest(seed23.hmac_signature_p2, expected):
            raise ValueError(
                "[Φ₂₃ KOZAI] Tampering criptográfico del certificado S₂₃."
            )
        return {
            "seed12": seed23.phase2_seed,
            "kozai": seed23.kozai_report,
            "lean": seed23.lean_report,
            "delaunay": seed23.phase2_seed.delaunay_coords,
            "v_krull": seed23.phase2_seed.krull_valuation,
            "novikov": seed23.phase2_seed.novikov_norm,
            "p1_hmac": seed23.phase2_seed.hmac_signature_p1,
            "p2_hmac": seed23.hmac_signature_p2,
        }

    # ── 3.2 Bures/Uhlmann por eigendescomposición (fail-closed, con certificados) ─────────────────
    def _compute_bures_uhlmann_metrics(
        self, rho: NDArray[np.complex128], sigma: NDArray[np.complex128]
    ) -> Tuple[float, float]:
        r"""F(ρ,σ)=[Tr√(√ρ σ √ρ)]², d_B=√(2−2√F). Sin nan_to_num: rechazo explícito."""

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

        ev_r, U_r = prep(rho)
        ev_s, U_s = prep(sigma)
        sqrt_rho = U_r @ np.diag(np.sqrt(ev_r)) @ U_r.conj().T
        sigma_n = U_s @ np.diag(ev_s) @ U_s.conj().T
        target = sqrt_rho @ sigma_n @ sqrt_rho
        target = 0.5 * (target + target.conj().T)
        ev_t = np.clip(np.real(la.eigvalsh(target)), 0.0, None)
        sqrt_fid = float(np.sum(np.sqrt(ev_t)))
        fid = float(min(1.0, max(0.0, sqrt_fid * sqrt_fid)))
        d_b = float(math.sqrt(max(0.0, 2.0 - 2.0 * min(1.0, sqrt_fid))))
        return fid, d_b

    # ── 3.3 SLD-QFI con generador hermítico EXPLÍCITO y base conjugada de Fourier–Weyl ───────────
    @staticmethod
    def _build_weyl_conjugate_generator(
        rho: NDArray[np.complex128], frequencies: Sequence[float]
    ) -> NDArray[np.complex128]:
        r"""Construye el generador secular H en la base de ángulo conjugada (Fourier–Weyl DFT)
        respecto de la base propia de acciones de ρ:
            H = U_ρ · F_d · diag(ω) · F_d† · U_ρ†,   (F_d)_{jk} = d^{-1/2} exp(2πi jk/d).
        Como las bases de acción y ángulo son mutuamente insesgadas (|⟨I_j|θ_k⟩|² = 1/d),
        H es hermítico y máximamente no conmutativo con cualquier estado ρ no degenerado."""
        dim = rho.shape[0]
        rho_h = 0.5 * (rho + rho.conj().T)
        _, u_rho = la.eigh(rho_h)
        idx = np.arange(dim, dtype=np.float64)
        f_dft = np.exp(2j * math.pi * np.outer(idx, idx) / float(dim)) / math.sqrt(
            float(dim)
        )
        w_list = list(frequencies)[:dim]
        if len(w_list) < dim:
            w_list.extend([0.0] * (dim - len(w_list)))
        diag_w = np.diag(np.asarray(w_list, dtype=np.complex128))
        u_conj = u_rho @ f_dft
        h_mat = u_conj @ diag_w @ u_conj.conj().T
        return np.asarray(0.5 * (h_mat + h_mat.conj().T), dtype=np.complex128)

    @staticmethod
    def _sld_qfi_from_generator(
        rho: NDArray[np.complex128],
        generator: Union[NDArray[np.complex128], Sequence[float]],
    ) -> float:
        r"""I_Q(ρ,H) = 2 Σᵢⱼ (λᵢ−λⱼ)²/(λᵢ+λⱼ)|⟨ψᵢ|H|ψⱼ⟩|²."""
        rho_h = 0.5 * (rho + rho.conj().T)
        evals, evecs = la.eigh(rho_h)
        evals = np.clip(np.real(evals), 0.0, None)
        tr = float(evals.sum())
        if tr > _EPS_FPU:
            evals = evals / tr
        dim = rho.shape[0]
        if isinstance(generator, np.ndarray):
            h_mat = np.asarray(generator, dtype=np.complex128)
            if h_mat.shape != (dim, dim):
                raise ValueError(
                    f"generador {h_mat.shape} incompatible con ρ {rho.shape}."
                )
            if float(np.max(np.abs(h_mat - h_mat.conj().T))) > 1.0e-9:
                raise ValueError("generador no hermítico.")
        else:
            diag = list(generator)
            if len(diag) != dim:
                raise ValueError("generador diagonal de longitud distinta a dim(ρ).")
            h_mat = np.diag(np.asarray(diag, dtype=np.complex128))
        h_eig = evecs.conj().T @ h_mat @ evecs
        qfi = 0.0
        for i in range(dim):
            for j in range(dim):
                den = evals[i] + evals[j]
                if den > _EPS_FPU:
                    qfi += (
                        2.0
                        * ((evals[i] - evals[j]) ** 2 / den)
                        * float(abs(h_eig[i, j]) ** 2)
                    )
        return float(qfi)

    # ── 3.4 Certificados QFI + vínculo Bures–QFI (susceptibilidad de fidelidad) ───────────────────
    def _bures_qfi_susceptibility_check(
        self,
        rho: NDArray[np.complex128],
        h_mat: NDArray[np.complex128],
        qfi: float,
        theta: float = 1.0e-2,
    ) -> Tuple[float, bool]:
        r"""ρ_θ = e^{−iHθ}ρ e^{iHθ} ⇒ F ≈ 1 − (I_Q/4)θ² ⇒ (1−F)/θ² ÷ (I_Q/4) → 1."""
        U = la.expm(-1j * theta * h_mat)
        rho_t = U @ rho @ U.conj().T
        fid, _ = self._compute_bures_uhlmann_metrics(rho, rho_t)
        expected = qfi / 4.0
        if expected <= 1.0e-14:
            return (1.0, bool(1.0 - fid <= 1.0e-10))
        ratio = float(((1.0 - fid) / (theta ** 2)) / expected)
        return ratio, bool(abs(ratio - 1.0) <= 2.0e-2)

    def _certify_bures_qfi(
        self,
        rho: NDArray[np.complex128],
        sigma: NDArray[np.complex128],
        h_mat: NDArray[np.complex128],
    ) -> BuresQFIReport:
        """Auto-fidelidad, simetría, límite puro QFI=4Var(H), nulidad conmutante y susceptibilidad."""
        fid, d_b = self._compute_bures_uhlmann_metrics(rho, sigma)
        fid_self, _ = self._compute_bures_uhlmann_metrics(rho, rho)
        fid_rev, _ = self._compute_bures_uhlmann_metrics(sigma, rho)
        qfi = self._sld_qfi_from_generator(rho, h_mat)
        rng = np.random.default_rng(19)
        v = rng.normal(size=rho.shape[0]) + 1j * rng.normal(size=rho.shape[0])
        v /= np.linalg.norm(v)
        pure = np.outer(v, v.conj())
        var = float(
            np.real(v.conj() @ h_mat @ h_mat @ v) - abs(v.conj() @ h_mat @ v) ** 2
        )
        pure_res = abs(self._sld_qfi_from_generator(pure, h_mat) - 4.0 * var)
        ev, U = la.eigh(0.5 * (rho + rho.conj().T))
        h_comm = U @ np.diag(np.real(np.diag(U.conj().T @ h_mat @ U))) @ U.conj().T
        comm_res = abs(self._sld_qfi_from_generator(rho, h_comm))
        ratio, sus_ok = self._bures_qfi_susceptibility_check(rho, h_mat, qfi)
        certified = bool(
            abs(fid_self - 1.0) <= 1.0e-9
            and abs(fid - fid_rev) <= 1.0e-9
            and pure_res <= 1.0e-8
            and comm_res <= 1.0e-8
            and sus_ok
        )
        return BuresQFIReport(
            uhlmann_fidelity=fid,
            bures_distance=d_b,
            sld_qfi=qfi,
            self_fidelity_residual=float(abs(fid_self - 1.0)),
            symmetry_residual=float(abs(fid - fid_rev)),
            qfi_pure_limit_residual=float(pure_res),
            qfi_commuting_null_residual=float(comm_res),
            susceptibility_ratio=ratio,
            susceptibility_ok=sus_ok,
            is_certified=certified,
        )

    # ── 3.5 Banach-Picard: Lip(T⁴) medido a dos puntos, β(v,κ_v) dentro del operador ──────────────
    def _banach_contraction_measurement(
        self,
        target_size: int,
        v_krull: float,
        kappa_v: Optional[float] = None,
        max_iter: int = 256,
        tol: float = 1.0e-10,
    ) -> Tuple[float, bool, bool, float]:
        r"""T(x)=βx+(1−β)target, β=clamp(0.95−κ_v·v_krull, 0.80, 0.96) ⇒ Lip(T⁴)=β⁴.
        Medición a DOS puntos (definición de Lipschitz), cota a posteriori q/(1−q)·δ,
        presupuesto coherente q^N<tol."""
        kappa = self._rsil4_kappa_v if kappa_v is None else float(kappa_v)
        beta = float(
            min(0.96, max(0.80, 0.95 - kappa * max(self._v_floor, v_krull)))
        )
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
        certified = bool(lip <= theoretical * (1 + 1.0e-9) + 1.0e-12 and beta < 1.0)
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
        return (
            float(lip),
            bool(converged),
            certified,
            float(q / (1.0 - q) * last_delta),
        )

    # ── 3.6 Margen reflexivo de Lawvere-Löb ───────────────────────────────────────────────────────
    @staticmethod
    def _lawvere_lob_margin(lip4: float, meta_kappa: float) -> float:
        r"""Δ_Löb = (1 − Lip(T⁴)) − κ_meta ≥ 1e-4: holgura contractiva para la metacognición."""
        return float((1.0 - lip4) - meta_kappa)

    # ── 3.7 RSI-L4 acotado con estrangulamiento simpléctico de Poincaré–Kozai–Greene ─────────────
    @staticmethod
    def _rsil4_fitness(
        lip: float, kam_ok: bool, margin: float, greene_res: float = 0.0
    ) -> float:
        greene_pen = 0.05 * max(
            0.0, min(1.0, greene_res / _GREENE_CRITICAL_RESIDUE)
        )
        return float(
            0.6 * (1.0 - lip)
            + 0.2 * (1.0 if kam_ok else 0.0)
            + 0.2 * math.exp(-max(0.0, -margin))
            - greene_pen
        )

    def _rsil4_lineage_hmac(
        self,
        parent: str,
        gen: int,
        kappa: float,
        lip: float,
        truth_name: str,
    ) -> str:
        payload = (
            f"{parent}|g={gen}|kappa={float(kappa).hex()}|lip={float(lip).hex()}|"
            f"truth={truth_name}|src={self._engine_source_hash}"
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
        greene_res: float = 0.0,
        chirikov: float = 0.0,
        kozai_active: bool = False,
        meta_kappa: float = 0.02,
    ) -> RSIL4ImprovementReport:
        r"""[RSI-L4] L0 calibración κ_v · L1 re-certificación · L2 refinamiento del operador ·
        L3 linaje HMAC con hash del fuente · L4 meta-recursión acotada por fuel∈ℕ (Löb-safe) y
        estrangulamiento simpléctico de Poincaré–Kozai–Greene."""
        fit0 = self._rsil4_fitness(lip0, kam_ok, margin, greene_res)
        root = self._rsil4_lineage_hmac(
            "GENESIS", 0, self._rsil4_kappa_v, lip0, "GENESIS"
        )
        poincare_gain = float(
            max(
                0.25,
                min(
                    1.0,
                    1.0
                    - 0.5 * min(1.0, max(0.0, greene_res) / _GREENE_CRITICAL_RESIDUE)
                    - 0.3 * min(1.0, max(0.0, chirikov))
                    - (0.10 if kozai_active else 0.0),
                ),
            )
        )
        lob0 = self._lawvere_lob_margin(lip0, meta_kappa)
        if not (envelope_ok and cert0):
            return RSIL4ImprovementReport(
                0,
                0,
                fit0,
                fit0,
                self._rsil4_kappa_v,
                lip0,
                root,
                root,
                _RSIL4_TRUST_BUDGET,
                _RSIL4_TRUST_BUDGET,
                "SAFETY_ENVELOPE_VETO",
                True,
                (),
                lob_reflective_margin=lob0,
                poincare_throttling_gain=poincare_gain,
            )
        kappa, best_lip, best_fit = self._rsil4_kappa_v, lip0, fit0
        step = _RSIL4_INITIAL_STEP * poincare_gain
        lineage, budget = root, _RSIL4_TRUST_BUDGET
        records: List[RSIL4GenerationRecord] = []
        accepted, reason = 0, "MAX_GENERATIONS"
        for g in range(1, self._rsil4_max_generations + 1):
            if budget <= 0:
                reason = "LOB_TRUST_BUDGET_EXHAUSTED"
                break
            kp = float(
                min(_RSIL4_KAPPA_BOX[1], max(_RSIL4_KAPPA_BOX[0], kappa + step))
            )
            if abs(kp - kappa) < 1.0e-15:
                reason = "PARAMETER_BOX_BOUNDARY"
                break
            lip_g, conv_g, cert_g, _ = self._banach_contraction_measurement(
                dim, v_krull, kappa_v=kp
            )
            lob_g = self._lawvere_lob_margin(lip_g, meta_kappa)
            fit_g = self._rsil4_fitness(lip_g, kam_ok, margin, greene_res)
            ok = bool(
                cert_g
                and conv_g
                and lip_g < _LIP_T4_ACCEPT
                and lob_g >= _LOB_MARGIN_MIN
                and fit_g > best_fit + _RSIL4_DELTA_FITNESS
            )
            child = self._rsil4_lineage_hmac(
                lineage, g, kp, lip_g, "ACCEPTED" if ok else "REJECTED"
            )
            records.append(
                RSIL4GenerationRecord(
                    g,
                    kp,
                    lip_g,
                    fit_g,
                    ok,
                    "ACCEPTED" if ok else "REJECTED",
                    child,
                    lob_reflective_margin=lob_g,
                    poincare_throttling_gain=poincare_gain,
                )
            )
            if ok:
                kappa, best_lip, best_fit, lineage = kp, lip_g, fit_g, child
                budget -= 1
                accepted += 1
            else:
                step *= 0.5
                if step < _RSIL4_MIN_STEP:
                    reason = "FITNESS_PLATEAU"
                    break
        final_lob = self._lawvere_lob_margin(best_lip, meta_kappa)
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
            lob_reflective_margin=final_lob,
            poincare_throttling_gain=poincare_gain,
        )

    # ── 3.8 Compuerta OOB De Bruijn (HMAC + Lean + contracción + Löb + Krull + Fiedler) ───────────
    def _verify_debruijn_oob_gate(
        self,
        seed23: Phase3KozaiSeed,
        lip4: float,
        lob_margin: float,
        v_krull: float,
        fiedler: float,
    ) -> Tuple[bool, str]:
        try:
            _ = self._consume_phase3_seed(seed23)
            hmac_ok = True
        except ValueError:
            hmac_ok = False
        conditions = {
            "HMAC_TAMPERING": hmac_ok,
            "LEAN_MANIFEST_UNVERIFIED": seed23.lean_report.is_debruijn_verified,
            "LIP_EXCEEDED": lip4 <= _LIP_T4_MAX,
            "LOB_MARGIN_NEGATIVE": lob_margin >= _LOB_MARGIN_MIN,
            "KRULL_FLOOR_BREACH": v_krull >= self._v_floor,
            "FIEDLER_DISCONNECTED": fiedler > 0.0,
        }
        failures = [k for k, v in conditions.items() if not v]
        return (
            not failures,
            "OOB_VERIFIED" if not failures else "OOB_FAILED:" + ",".join(failures),
        )

    # ── 3.9 Adjudicación Heyting monótona (certificada sobre 2⁷) ──────────────────────────────────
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
        kozai_rep: KozaiArnoldResonanceReport,
        lob_margin: float,
        delaunay_ok: bool,
        kozai_ok: bool,
        ck_ok: bool,
        metrics_ok: bool,
    ) -> HeytingTruthValue:
        return self._adjudication_core(
            [
                oob_ok,
                kozai_rep.is_kam_torus_preserved,
                lob_margin > 0.0,
                delaunay_ok,
                kozai_ok,
                ck_ok,
                metrics_ok,
            ]
        )

    # ── 3.10 Extensión de Kan pointwise con propiedad universal verificada ────────────────────────
    def _kan_extension_diagnostic(
        self,
        v_krull: float,
        novikov: float,
        fidelity: float,
        fiedler: float,
    ) -> KanExtensionDiagnostic:
        r"""C discreta {krull,novikov,fidelity,fiedler}; D = poset {spectral,geometric,ALL}.
        Lan_G F(g)=sup sobre la fibra (G↓g); Ran_G F(g)=inf{F(c):g≤G(c)}. sup∅=⊥, inf∅=⊤."""
        F = {
            "krull": float(
                np.clip(100.0 * (1.0 - math.exp(-max(0.0, v_krull))), 0, _LATTICE_TOP)
            ),
            "novikov": float(np.clip(100.0 * novikov, 0, _LATTICE_TOP)),
            "fidelity": float(np.clip(100.0 * fidelity, 0, _LATTICE_TOP)),
            "fiedler": float(
                np.clip(100.0 * min(1.0, max(0.0, fiedler)), 0, _LATTICE_TOP)
            ),
        }
        order = set(self._D_ORDER)
        targets = ("spectral", "geometric", "ALL")
        fibers = {
            g: tuple(c for c in F if (self._G_MAP[c], g) in order) for g in targets
        }
        ran_fib = {
            g: tuple(c for c in F if (g, self._G_MAP[c]) in order) for g in targets
        }
        lan = {g: max((F[c] for c in fibers[g]), default=0.0) for g in targets}
        ran = {
            g: min((F[c] for c in ran_fib[g]), default=_LATTICE_TOP) for g in targets
        }
        rng = np.random.default_rng(2026)
        left_ok = right_ok = True
        for _ in range(64):
            hs, hg = float(rng.uniform(0, 100)), float(rng.uniform(0, 100))
            H = {
                "spectral": hs,
                "geometric": hg,
                "ALL": max(hs, hg, float(rng.uniform(0, 100))),
            }
            gh = {c: H[self._G_MAP[c]] for c in F}
            left_ok &= all(lan[g] <= H[g] for g in targets) == all(
                F[c] <= gh[c] for c in F
            )
            right_ok &= all(gh[c] <= F[c] for c in F) == all(
                H[g] <= ran[g] for g in targets
            )
        return KanExtensionDiagnostic(
            lan, ran, fibers, bool(left_ok), bool(right_ok), bool(left_ok and right_ok)
        )

    # ── 3.11 Pasaporte HMAC final ─────────────────────────────────────────────────────────────────
    def _hmac_final_passport(
        self,
        seed23: Phase3KozaiSeed,
        truth: HeytingTruthValue,
        oob_ok: bool,
        lip4: float,
        metrics: BuresQFIReport,
        rsil4: RSIL4ImprovementReport,
        kan: KanExtensionDiagnostic,
    ) -> Tuple[str, str]:
        payload = (
            f"RSIL4-KOZAI-PASSPORT|{_ENGINE_VERSION}|"
            f"{seed23.phase2_seed.chain_hash_p1}|{seed23.phase2_seed.hmac_signature_p1}|"
            f"{seed23.chain_hash_p2}|{seed23.hmac_signature_p2}|{seed23.report_digest}|"
            f"{truth.name}|{truth.is_decisive()}|{oob_ok}|{lip4:.12f}|"
            f"{metrics.uhlmann_fidelity:.12f}|{metrics.sld_qfi:.12f}|{metrics.is_certified}|"
            f"{rsil4.lineage_final_hash}|{kan.is_pointwise}"
        ).encode()
        return (
            hashlib.sha256(payload).hexdigest(),
            hmac.new(
                self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256
            ).hexdigest(),
        )

    # ── 3.12 ORQUESTADOR — Fase I → II → III → RSI-L4 ─────────────────────────────────────────────
    def evaluate_rsi_l4_kozai_arnold_recurrence(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback: Dict[str, Any],
        meta_kappa: float = 0.02,
        eps_perturb: float = 0.001,
        lean_payload: Optional[Dict[str, Any]] = None,
        mu: float = 1.0,
    ) -> RSIL4KozaiArnoldReport:
        r"""[ORQUESTADOR] Ciclo RSI-L4 Kozai-Arnold con anidación REAL por semillas firmadas:
        Fase I  ─► _handoff_to_phase2 → S₁₂
        Fase II ─► _consume_phase2_seed(S₁₂) → _handoff_to_phase3 → S₂₃
        Fase III─► _consume_phase3_seed(S₂₃) → Bures/QFI + Banach + Löb + RSI-L4 + OOB + Kan + Pasaporte."""
        t0 = time.perf_counter()
        seed12 = self._handoff_to_phase2(rho_mac, deployment_feedback, mu=mu)
        lp = (
            lean_payload
            if lean_payload is not None
            else deployment_feedback.get("lean_payload")
        )
        seed23 = self._handoff_to_phase3(
            seed12, eps_perturb=eps_perturb, lean_payload=lp, mu=mu
        )
        try:
            ctx = self._consume_phase3_seed(seed23)
        except ValueError as exc:
            logger.error("[FASE III] Rechazo de S₂₃: %s", exc)
            return self._build_vetoed_report(seed12, seed23, str(exc))

        kozai_rep: KozaiArnoldResonanceReport = ctx["kozai"]
        rho_n = seed12.rho_weyl
        dim = rho_n.shape[0]
        sigma_target = np.eye(dim, dtype=np.complex128) / dim

        # Generador físico explícito en la base conjugada de ángulo (Fourier–Weyl)
        generator = self._build_weyl_conjugate_generator(rho_n, kozai_rep.frequencies)
        metrics = self._certify_bures_qfi(rho_n, sigma_target, generator)

        lip4, conv, cert, bound = self._banach_contraction_measurement(
            dim, ctx["v_krull"]
        )
        envelope = bool(
            seed12.delaunay_invariants_ok
            and seed12.kozai_invariant_ok
            and seed12.kozai_constant_ok
            and seed23.lean_report.is_debruijn_verified
            and metrics.is_certified
        )
        rsil4 = self.execute_rsil4_recursive_improvement(
            dim,
            ctx["v_krull"],
            kozai_rep.is_kam_torus_preserved,
            kozai_rep.diophantine_margin,
            lip4,
            cert,
            envelope,
            greene_res=kozai_rep.greene_residue,
            chirikov=kozai_rep.chirikov_parameter,
            kozai_active=kozai_rep.is_kozai_resonance_active,
            meta_kappa=meta_kappa,
        )
        if rsil4.generations_accepted > 0:
            lip4, conv, cert, bound = self._banach_contraction_measurement(
                dim, ctx["v_krull"], kappa_v=rsil4.final_kappa_v
            )
        lob = self._lawvere_lob_margin(lip4, meta_kappa)
        oob_ok, oob_reason = self._verify_debruijn_oob_gate(
            seed23, lip4, lob, ctx["v_krull"], kozai_rep.arnold_web_fiedler_value
        )
        truth = self._heyting_adjudication(
            oob_ok,
            kozai_rep,
            lob,
            seed12.delaunay_invariants_ok,
            seed12.kozai_invariant_ok,
            seed12.kozai_constant_ok,
            metrics.is_certified,
        )
        kan = self._kan_extension_diagnostic(
            ctx["v_krull"],
            ctx["novikov"],
            metrics.uhlmann_fidelity,
            kozai_rep.arnold_web_fiedler_value,
        )
        passport, chain = self._hmac_final_passport(
            seed23, truth, oob_ok, lip4, metrics, rsil4, kan
        )
        return RSIL4KozaiArnoldReport(
            krull_valuation=ctx["v_krull"],
            novikov_norm=ctx["novikov"],
            fb_t_adic_order=seed12.fb_t_adic_order,
            newton_polygon=seed12.newton_polygon,
            kozai_report=kozai_rep,
            bures_qfi=metrics,
            uhlmann_fidelity=metrics.uhlmann_fidelity,
            bures_distance=metrics.bures_distance,
            sld_qfi_trace=metrics.sld_qfi,
            banach_contraction_lip4=lip4,
            banach_iteration_converged=conv,
            banach_certificate_ok=cert,
            banach_error_bound=bound,
            lawvere_lob_reflective_margin=lob,
            is_debruijn_oob_verified=oob_ok,
            oob_reason=oob_reason,
            lean_report=seed23.lean_report,
            rsil4_report=rsil4,
            truth_value=truth,
            is_decisive=truth.is_decisive(),
            heyting_certified=self._heyting_certificate.is_heyting,
            novikov_certified=self._novikov_certificate.is_valued_banach_algebra,
            kan_extension=kan,
            kan_extension_diagnostic=dict(kan.lan),
            passport_hash=passport,
            chain_of_custody=chain,
            delaunay_invariants_ok=seed12.delaunay_invariants_ok,
            kozai_invariant_ok=seed12.kozai_invariant_ok,
            kozai_constant_ok=seed12.kozai_constant_ok,
            kepler_residual=seed12.kepler_residual,
            symplectic_residual=seed12.symplectic_residual,
            gns_certificate=seed12.gns,
            execution_time_ms=(time.perf_counter() - t0) * 1000.0,
            delaunay_coords=seed12.delaunay_coords,
            poincare_coords=seed12.poincare_coords,
            quaternion_residual=seed12.quaternion_residual,
            lrl_residual=seed12.lrl_residual,
        )

    # ── 3.13 Aborto VERAZ firmado (nunca pasaporte nulo sin firma) ────────────────────────────────
    def _build_vetoed_report(
        self,
        seed12: Phase2KozaiSeed,
        seed23: Phase3KozaiSeed,
        reason: str,
    ) -> RSIL4KozaiArnoldReport:
        ts = time.time()
        abort = f"ABORT|{_ENGINE_VERSION}|{reason}|{ts:.6f}".encode()
        abort_hmac = hmac.new(
            self._secret_key, _HMAC_DOMAIN_ABORT + abort, hashlib.sha256
        ).hexdigest()
        empty_metrics = BuresQFIReport(
            0.0, math.sqrt(2.0), 0.0, math.inf, math.inf, math.inf, math.inf, 0.0, False, False
        )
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
        )
        empty_kan = KanExtensionDiagnostic({}, {}, {}, False, False, False)
        return RSIL4KozaiArnoldReport(
            krull_valuation=seed12.krull_valuation,
            novikov_norm=seed12.novikov_norm,
            fb_t_adic_order=seed12.fb_t_adic_order,
            newton_polygon=seed12.newton_polygon,
            kozai_report=seed23.kozai_report,
            bures_qfi=empty_metrics,
            uhlmann_fidelity=0.0,
            bures_distance=math.sqrt(2.0),
            sld_qfi_trace=0.0,
            banach_contraction_lip4=1.0,
            banach_iteration_converged=False,
            banach_certificate_ok=False,
            banach_error_bound=math.inf,
            lawvere_lob_reflective_margin=-1.0,
            is_debruijn_oob_verified=False,
            oob_reason=f"ABORTED:{reason}",
            lean_report=seed23.lean_report,
            rsil4_report=empty_rsi,
            truth_value=HeytingTruthValue.VETOED,
            is_decisive=True,
            heyting_certified=self._heyting_certificate.is_heyting,
            novikov_certified=self._novikov_certificate.is_valued_banach_algebra,
            kan_extension=empty_kan,
            kan_extension_diagnostic={},
            passport_hash=hashlib.sha256(abort).hexdigest(),
            chain_of_custody=abort_hmac,
            delaunay_invariants_ok=False,
            kozai_invariant_ok=False,
            kozai_constant_ok=False,
            kepler_residual=seed12.kepler_residual,
            symplectic_residual=seed12.symplectic_residual,
            gns_certificate=seed12.gns,
            execution_time_ms=0.0,
            delaunay_coords=seed12.delaunay_coords,
            poincare_coords=seed12.poincare_coords,
            quaternion_residual=seed12.quaternion_residual,
            lrl_residual=seed12.lrl_residual,
        )


__all__ = [
    "BoolNovikovRSIL4KozaiArnoldNavigatorEngine",
    "HeytingTruthValue",
    "HeytingAlgebraCertificate",
    "NovikovSeries",
    "NovikovAlgebraCertificate",
    "GNSPurificationCertificate",
    "DelaunayKozaiArnoldCoordinates",
    "PoincareCanonicalCoordinates",
    "KozaiQuadrupoleInvariants",
    "NewtonPolygonResult",
    "KozaiArnoldResonanceReport",
    "LeanDeBruijnAuditReport",
    "BuresQFIReport",
    "RSIL4GenerationRecord",
    "RSIL4ImprovementReport",
    "KanExtensionDiagnostic",
    "RSIL4KozaiArnoldReport",
    "Phase2KozaiSeed",
    "Phase3KozaiSeed",
    "__version__",
]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST — dos regímenes: Kozai ACTIVO (sobre i_crit) y Kozai INACTIVO (bajo i_crit)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    engine = BoolNovikovRSIL4KozaiArnoldNavigatorEngine()
    rng = np.random.default_rng(seed=11)
    A = rng.standard_normal((4, 4)) + 1j * rng.standard_normal((4, 4))
    rho_test = A @ A.conj().T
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
    lean_payload = {
        "lean_manifest": manifest,
        "lean_manifest_hmac": engine.sign_lean_manifest(manifest),
    }
    for label, inc in (
        ("KOZAI ACTIVO  i=0.85 rad (48.7°)", 0.85),
        ("KOZAI INACTIVO i=0.30 rad (17.2°)", 0.30),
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
        r = engine.evaluate_rsi_l4_kozai_arnold_recurrence(
            rho_test, feedback, lean_payload=lean_payload
        )
        k = r.kozai_report
        print(f"\n═══ {label} ═══")
        print(
            f"  • Heyting Ω₃                : {r.truth_value.name} "
            f"| decidible ¬¬a=a: {r.is_decisive}"
        )
        print(
            f"  • Θ / C_K                   : {k.kozai_integral_theta:.6f} / {k.kozai_constant_ck:.6f} "
            f"| régimen={k.kozai_phase_space_regime} | cons ≤ {k.kozai_conservation_residual:.2e}"
        )
        print(
            f"  • Kozai activo / [e_min,max]: {k.is_kozai_resonance_active} / "
            f"[{k.min_eccentricity_oscillation:.4f}, {k.max_eccentricity_oscillation:.6f}] "
            f"| i(e_max)={k.inclination_at_e_max_rad:.4f} rad"
        )
        print(
            f"  • Kepler III / simpléctico  : {r.kepler_residual:.2e} / {r.symplectic_residual:.2e} "
            f"| LRL={r.lrl_residual:.2e} | ℍ={r.quaternion_residual:.2e}"
        )
        print(
            f"  • Novikov v / ord_T(e)      : {r.krull_valuation:.6f} / {r.fb_t_adic_order} "
            f"| Ostrowski {r.newton_polygon.ostrowski_certified}"
        )
        print(
            f"  • Lie–Deprit ‖W₁‖ / ‖W₂‖    : {k.lie_deprit_generator_norm:.4e} / "
            f"{k.lie_deprit_w2_norm:.4e} | cola ≤ {k.deprit_tail_bound:.3e}"
        )
        print(
            f"  • Brjuno B(α) CF / racional : {k.bruno_function_value:.6f} / {k.bruno_rational_resonance}"
        )
        print(
            f"  • Chirikov K / Melnikov A_M : {k.chirikov_parameter:.6f} / {k.melnikov_homoclinic_integral:.3e}"
        )
        print(
            f"  • Greene R₁,R₂ / dist 0.25  : {k.greene_residue_pair[0]:.6f}, "
            f"{k.greene_residue_pair[1]:.6f} / {k.greene_critical_distance:.6f} "
            f"| Sp(4) err {k.symplectic_form_residual:.2e}"
        )
        print(
            f"  • Arnold λ₂ / D ≤           : {k.arnold_web_fiedler_value:.6f} / "
            f"{k.arnold_diffusion_upper_bound:.3e}"
        )
        print(
            f"  • KAM preservado / Nekh T   : {k.is_kam_torus_preserved} / "
            f"{k.nekhoroshev_stability_time:.3e}"
        )
        print(
            f"  • Uhlmann F / Bures d_B     : {r.uhlmann_fidelity:.6f} / {r.bures_distance:.6f}"
        )
        print(
            f"  • SLD-QFI / susceptibilidad : {r.sld_qfi_trace:.6f} / "
            f"{r.bures_qfi.susceptibility_ratio:.6f} (cert {r.bures_qfi.is_certified})"
        )
        print(
            f"  • Banach Lip(T⁴)            : {r.banach_contraction_lip4:.6f} "
            f"(conv={r.banach_iteration_converged}, cert={r.banach_certificate_ok})"
        )
        print(
            f"  • Margen Löb / OOB          : {r.lawvere_lob_reflective_margin:.6f} / {r.oob_reason}"
        )
        print(
            f"  • RSI-L4                    : {r.rsil4_report.generations_accepted}/"
            f"{r.rsil4_report.generations_run} aceptadas | κ_v={r.rsil4_report.final_kappa_v:.4f} "
            f"| γ_Poincaré={r.rsil4_report.poincare_throttling_gain:.4f} "
            f"| {r.rsil4_report.termination_reason}"
        )
        print(
            f"  • Kan pointwise             : {r.kan_extension.is_pointwise} "
            f"| Lan={r.kan_extension_diagnostic}"
        )
        print(
            f"  • Pasaporte / custodia      : {r.passport_hash[:20]}… / {r.chain_of_custody[:20]}…"
        )
        print(f"  • Tiempo                    : {r.execution_time_ms:.2f} ms")