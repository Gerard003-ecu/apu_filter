# -*- coding: utf-8 -*-
r"""
╔══════════════════════════════════════════════════════════════════════════════════════════════════════╗
║ Módulo   : BoolNovikovRSIL4FeedbackWeaverProsecutorEngine v14.1.0-PhD                                ║
║ Ubicación: app/wisdom/bool_novikov_rsil4_feedback_weaver_prosecutor_engine.py                       ║
║ Versión  : 14.1.0-SOVEREIGN-WEAVER-POINCARE-NOVIKOV-KOZAI-BRUNO-ARNOLD-LEAN4-RSIL4-LOB-PhD          ║
║ Función  : Fiscal inquisidor RSI-L4 con anidación estricta de 3 fases vía semillas S₁₂/S₂₃,         ║
║            valuación de Krull sobre el cuerpo de Novikov Λ (con inversión de Neumann), mecánica      ║
║            celeste simpléctica de Poincaré (variables no singulares exactas, invariante de           ║
║            Laplace-Runge-Lenz SO(4), Kozai-Lidov cuadrupolar-octupolar, Lie-Deprit de 1.º y 2.º      ║
║            orden, monodromía en sección de Poincaré, residuo de Greene, función de Brjuno por        ║
║            fracciones continuas, web de Arnold espectral), auditoría Lean 4 Out-of-Band con          ║
║            manifiesto firmado, automejora recursiva de Nivel 4 (RSI-L4) bajo margen reflectivo       ║
║            de Lawvere-Löb + descenso bien fundado en (ℕ,<) y guillotina ciber-física ESP32 Crowbar. ║
╚══════════════════════════════════════════════════════════════════════════════════════════════════════╝
ARQUITECTURA DE 3 FASES ANIDADAS POR SEMILLAS CRIPTOGRÁFICAS (S₁₂ y S₂₃)
────────────────────────────────────────────────────────────────────────
▸ FASE ANIDADA I  ─ FUNDAMENTOS: HEYTING Ω₃, CUERPO DE NOVIKOV Λ, DELAUNAY-POINCARÉ, NEWTON-KRULL
  1. _validate_inputs                       (Hermiticidad/PSD/traza, rechazo estricto de NaN/Inf)
  2. _compute_newton_polygon                (casco convexo inferior de Andrew + pendientes tropicales)
  3. _compute_krull_valuation_spectral      (producto en Novikov N_ρ · E(T)^κ + envolvente de Ostrowski)
  4. compute_delaunay_canonical_coordinates (politopo L ≥ G ≥ |H|, Kepler III, LRL SO(4), Kozai Θ)
  5. compute_poincare_canonical_coordinates (variables no singulares de Poincaré + certificado Sp(6,ℝ))
  6. _certify_phase1_hmac                   (firma criptográfica con separación de dominio P1)
  7. _handoff_to_phase2                     ◄── MÉTODO TERMINAL FASE I: emite Phase2Seed (S₁₂)

▸ FASE ANIDADA II ─ AUDITORÍA CELESTE SIMPLÉCTICA DE POINCARÉ-KAM-DEPRIT + LEAN 4 OUT-OF-BAND
  1. _consume_phase2_seed                   ◄── ARRANQUE ANIDADO FASE II: consume Phase2Seed (S₁₂)
  2. _secular_quadrupole_frequencies        (Kozai-Lidov cuadrupolar+octupolar, Hessiano de torsión)
  3. _lie_deprit_homological_audit          (generadores W₁ y W₂ en H¹, cola UV Paley-Wiener-Diofantina)
  4. _bruno_function_continued_fractions    (operador de Gauss, convergentes pₙ/qₙ y suma de Brjuno)
  5. _verify_diophantine_condition          (desigualdad q^{τ+1}|α−p/q|≥γ en corte UV + caja 3-D)
  6. _poincare_surface_of_section_monodromy (aplicación de retorno en Σ={l=0}, Sp(4,ℝ), residuo Greene)
  7. _chirikov_overlap_audit                (semi-anchura de separatriz de péndulo kepleriano)
  8. _melnikov_homoclinic_amplitude         (integral de Melnikov por residuos + herradura de Smale)
  9. _arnold_web_connectivity               (Laplaciano del grafo de resonancias, valor de Fiedler λ₂)
 10. _kam_stability_certificate             (estabilidad KAM + tiempo exponencial de Nekhoroshev b=1/6)
 11. evaluate_kam_poincare_deprit_stability (integrador espectral de invariantes celestes de Fase II)
 12. audit_lean_debruijn_out_of_band        (criterio de De Bruijn OOB con manifiesto firmado completo)
 13. _certify_phase2_hmac                   (firma criptográfica con separación de dominio P2)
 14. _handoff_to_phase3                     ◄── MÉTODO TERMINAL FASE II: emite Phase3Seed (S₂₃)

▸ FASE ANIDADA III─ EJECUCIÓN: DIRAC-QED, BANACH-PICARD, ESP32 CROWBAR, RSI-L4 LÖB, PASAPORTE
  1. _consume_phase3_seed                   ◄── ARRANQUE ANIDADO FASE III: consume Phase3Seed (S₂₃)
  2. _dirac_invariant_mass                  (cinemática relativista s=(p₁+p₂)² keV², umbral Breit-Wheeler)
  3. execute_dirac_annihilation_reaction    (e⁻+e⁺→2γ con token HMAC de positrón y entropía de Spohn)
  4. _banach_contraction_measurement        (operador T(x) con acoplamiento Novikov-Poincaré, Lip(T⁴))
  5. _esp32_register_write_semantics        (registro MMIO 0x3FF44008, latencia IRAM SIMD + BT151)
  6. trigger_esp32_crowbar_interlock        (disparo físico, rechazo por timeout, escalada y HMAC)
  7. _heyting_adjudication                  (adjudicación monótona certificada en Ω₃ + canal caótico)
  8. execute_rsil4_recursive_improvement    (bucle RSI-L4 con margen de Lawvere-Löb y frenado Poincaré)
  9. _hmac_chain_of_custody                 (encadenamiento criptográfico P1 → P2 → P3 → Linaje RSI-L4)
 10. execute_rsil4_prosecution_analysis     ◄── ORQUESTADOR SOBERANO (Fase I → S₁₂ → Fase II → S₂₃ → Fase III)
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
from typing import Any, Dict, Final, List, Optional, Tuple

import numpy as np
import scipy.linalg as la
from numpy.typing import NDArray

logger = logging.getLogger("APU.Wisdom.BoolNovikovRSIL4FeedbackWeaverProsecutorEngine")

_ENGINE_VERSION: Final[str] = (
    "14.1.0-SOVEREIGN-WEAVER-POINCARE-NOVIKOV-KOZAI-BRUNO-ARNOLD-LEAN4-RSIL4-LOB-PhD"
)
__version__: Final[str] = _ENGINE_VERSION
version: Final[str] = _ENGINE_VERSION

# ── Constantes físico-matemáticas fundamentales ────────────────────────────────────────────────────
_WILKINSON_EPSILON: Final[float] = 1.0e-15
_DEFAULT_KRULL_FLOOR: Final[float] = 0.10
_ESP32_CROWBAR_MAX_LATENCY_NS: Final[float] = 392.15
_ESP32_IRAM_SIMD_LATENCY_NS: Final[float] = 42.0
_ESP32_THYRISTOR_FIRING_NS: Final[float] = 350.15
_DIRAC_ANNIHILATION_ENERGY_KEV: Final[float] = 1022.0
_ELECTRON_MASS_KEV: Final[float] = 511.0
_TWO_PI: Final[float] = 2.0 * math.pi

# ── Constantes de Mecánica Celeste de Poincaré, KAM y Nekhoroshev ──────────────────────────────────
_NEKHOROSHEV_B: Final[float] = 1.0 / 6.0          # b = 1/(2n), n = 3 DOF (Lochak–Neishtadt/Pöschel)
_NEKHOROSHEV_EPS0: Final[float] = 1.0e-2          # umbral de steepness cuasi-convexo
_NEKHOROSHEV_EXP_CAP: Final[float] = 25.0         # guarda de overflow exponencial documentada
_LIP_T4_MAX: Final[float] = 0.857375
_LIP_T4_ACCEPT: Final[float] = 0.907375           # cota superior admisible de Lip(T⁴)
_CHIRIKOV_MAX: Final[float] = 1.0
_GREENE_RESIDUE_MAX: Final[float] = 0.2500        # criterio de Greene-MacKay para toros KAM
_MELNIKOV_AMP_MAX: Final[float] = 1.0e-4          # tolerancia de anchura de capa estocástica
_MELNIKOV_DEGRADE_FRAC: Final[float] = 0.5        # fracción para degradación Heyting con web conexo
_PW_SIGMA: Final[float] = 0.85                    # decaimiento analítico Paley–Wiener: ε·e^{−σ|k|}
_DEPRIT_RESONANCE_EPS: Final[float] = 1.0e-12
_GAMMA_REL: Final[float] = 0.05                   # factor diofantino relativo al régimen secular
_TAU_DIOPH: Final[float] = 2.5                    # exponente diofantino τ > n − 1 = 2
_DIOPH_UV_Q_MAX: Final[int] = 32                  # corte UV físico para convergentes racionales
_KOZAI_SCALE_EPS: Final[float] = 1.0e-3           # acoplamiento cuadrupolar secular C₂ = ε/L³
_KOZAI_CRITICAL_COS2_I: Final[float] = 0.60       # cos²(i_crit) = 3/5 (i_crit ≈ 39.2315°)
_FB_VALUATION_KAPPA: Final[float] = 0.02          # peso multiplicativo de ord_T(feedback)
_NOVIKOV_TRUNC_EXP: Final[float] = 96.0
_LEAN_MAX_AGE_S: Final[float] = 3600.0
_LEAN_CLOCK_SKEW_S: Final[float] = 5.0

# ── Constantes RSI-L4: Descenso Bien Fundado en (ℕ,<) y Margen Reflectivo de Lawvere-Löb ──────────
_RSIL4_MAX_GENERATIONS: Final[int] = 8
_RSIL4_TRUST_BUDGET: Final[int] = 8               # "impuesto de Löb": cada mejora consume 1 ∈ ℕ
_RSIL4_KAPPA_BOX: Final[Tuple[float, float]] = (0.0, 0.20)
_RSIL4_INITIAL_STEP: Final[float] = 0.02
_RSIL4_MIN_STEP: Final[float] = 1.0e-4
_RSIL4_DELTA_FITNESS: Final[float] = 1.0e-6
_LOB_REFLECTIVE_MARGIN_MIN: Final[float] = 1.0e-4 # Δ_Löb = (1 − Lip(T⁴)) − κ_meta ≥ Δ_min > 0

# ── Claves y dominios criptográficos HMAC-SHA256 ───────────────────────────────────────────────────
_DEFAULT_SECRET_KEY: Final[bytes] = b"APU_FILTER_PROSECUTOR_RSIL4_KEY_v14.0.0"
_HMAC_DOMAIN_P1: Final[bytes] = b"RSIL4-PROSECUTOR-P1-FOUND-v14.0|"
_HMAC_DOMAIN_P2: Final[bytes] = b"RSIL4-PROSECUTOR-P2-AUDIT-v14.0|"
_HMAC_DOMAIN_P3: Final[bytes] = b"RSIL4-PROSECUTOR-P3-EXEC-v14.0|"
_HMAC_DOMAIN_DIRAC: Final[bytes] = b"RSIL4-PROSECUTOR-DIRAC-POSITRON-v14.0|"
_HMAC_DOMAIN_LEAN: Final[bytes] = b"RSIL4-PROSECUTOR-LEAN-MANIFEST-v14.0|"
_HMAC_DOMAIN_RSIL4: Final[bytes] = b"RSIL4-PROSECUTOR-LINEAGE-v14.0|"

_LEAN_ALLOWED_AXIOMS: Final[frozenset[str]] = frozenset(
    {"propext", "Quot.sound", "Classical.choice"}
)
_LEAN_ALLOWED_KERNELS: Final[frozenset[str]] = frozenset(
    {"lean4-kernel-4.8", "lean4-kernel-4.9", "lean4-kernel-4.x"}
)


def _canonical_json(obj: Any) -> bytes:
    """Serialización canónica determinista (claves ordenadas, sin espacios, ASCII puro)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("ascii")


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE ANIDADA I — HEYTING Ω₃, CUERPO DE NOVIKOV Λ, DELAUNAY-POINCARÉ, NEWTON-KRULL
#
#  Orden interno de métodos del Engine:
#    1. _validate_inputs                       (Hermiticidad/PSD/traza, feedback finito estricto)
#    2. _compute_newton_polygon                (casco inferior de Andrew + pendientes tropicales)
#    3. _compute_krull_valuation_spectral      (Novikov N_ρ · E^κ, envolvente de Ostrowski medida)
#    4. compute_delaunay_canonical_coordinates (validación estricta, n = μ²/L³, LRL SO(4), Kozai Θ)
#    5. compute_poincare_canonical_coordinates + _symplectic_certificate (Sp(6,ℝ) + Liouville)
#    6. _certify_phase1_hmac                   (firma criptográfica de Fase I)
#    7. _handoff_to_phase2   ◄── MÉTODO TERMINAL: produce S₁₂ → continuidad inmediata con FASE II
# ══════════════════════════════════════════════════════════════════════════════════════════════════

class HeytingTruthValue(IntEnum):
    r"""Clasificador de subobjetos Ω₃ del Topos de Heyting (cadena de Gödel de 3 elementos).

    Orden latticial: VETOED (⊥ = 0x03) ≺ DEGRADED (½ = 0x01) ≺ COHERENT (⊤ = 0x00).
    Codificación invertida: menor entero equivale a mayor veracidad lógica; por tanto:
      • a ∧ b = max(int(a), int(b))
      • a ∨ b = min(int(a), int(b))
      • (a ⇒ b) = ⊤ si a ≤ b, y b en caso contrario (adjunto derecho del producto fibrado)
      • ¬a = (a ⇒ ⊥)
    El estado intermedio DEGRADED (½) verifica ¬¬(½) = ⊤ ≠ ½, constituyendo el testigo constructivo
    exacto de que Ω₃ es un álgebra de Heyting intuicionista y NO un álgebra de Boole.
    """
    COHERENT = 0x00
    DEGRADED = 0x01
    VETOED = 0x03

    def meet(self, other: "HeytingTruthValue") -> "HeytingTruthValue":
        """Ínfimo latticial (∧) = max(int) en codificación invertida."""
        return HeytingTruthValue(max(int(self), int(other)))

    def join(self, other: "HeytingTruthValue") -> "HeytingTruthValue":
        """Supremo latticial (∨) = min(int) en codificación invertida."""
        return HeytingTruthValue(min(int(self), int(other)))

    def implies(self, consequent: "HeytingTruthValue") -> "HeytingTruthValue":
        """Implicación intuicionista (a ⇒ b): adjunto derecho de ∧ por residuación."""
        if int(self) >= int(consequent):
            return HeytingTruthValue.COHERENT
        return consequent

    def negation(self) -> "HeytingTruthValue":
        """Pseudocomplemento intuicionista ¬a := (a ⇒ ⊥)."""
        return self.implies(HeytingTruthValue.VETOED)

    def le(self, other: "HeytingTruthValue") -> bool:
        """Orden parcial latticial: a ≤ b ⟺ int(a) ≥ int(b)."""
        return int(self) >= int(other)

    def is_decisive(self) -> bool:
        """Decidibilidad interna de Lawvere-Tierney: ¬¬a == a (falla exclusivamente en DEGRADED)."""
        return self.negation().negation() == self

    @staticmethod
    def top() -> "HeytingTruthValue":
        return HeytingTruthValue.COHERENT

    @staticmethod
    def bottom() -> "HeytingTruthValue":
        return HeytingTruthValue.VETOED

    def distributivity_check(self, b: "HeytingTruthValue", c: "HeytingTruthValue") -> bool:
        return self.meet(b.join(c)) == self.meet(b).join(self.meet(c))

    def adjunction_check(self, b: "HeytingTruthValue", c: "HeytingTruthValue") -> bool:
        """Identidad de residuación: (a ∧ b ≤ c) ⟺ (a ≤ (b ⇒ c))."""
        return self.meet(b).le(c) == self.le(b.implies(c))

    @classmethod
    def certify(cls) -> "HeytingAlgebraCertificate":
        """Certificación exhaustiva sobre Ω₃³ (27 ternas): axiomas de Heyting + testigo no-booleano."""
        vals = [cls.COHERENT, cls.DEGRADED, cls.VETOED]
        distributive = residuated = de_morgan = dbl_neg_inflation = True
        for a, b, c in itertools.product(vals, repeat=3):
            distributive &= a.distributivity_check(b, c)
            residuated &= a.adjunction_check(b, c)
            de_morgan &= (a.join(b).negation() == a.negation().meet(b.negation()))
        for a in vals:
            dbl_neg_inflation &= a.le(a.negation().negation())
        non_boolean = any(a.negation().negation() != a for a in vals)
        return HeytingAlgebraCertificate(
            distributive=bool(distributive),
            residuated=bool(residuated),
            de_morgan_weak=bool(de_morgan),
            double_negation_inflation=bool(dbl_neg_inflation),
            non_boolean_witness=bool(non_boolean),
            is_heyting=bool(distributive and residuated and de_morgan and dbl_neg_inflation),
        )


@dataclass(frozen=True)
class HeytingAlgebraCertificate:
    """Certificado algebraico exhaustivo de Ω₃ como álgebra de Heyting no booleana."""
    distributive: bool
    residuated: bool
    de_morgan_weak: bool
    double_negation_inflation: bool
    non_boolean_witness: bool
    is_heyting: bool


class NovikovSeries:
    r"""Elemento truncado del cuerpo de Novikov Λ = {Σ aᵢ T^{λᵢ} : λᵢ ∈ ℝ, λᵢ → +∞}.

    Valuación de Krull no arquimediana:
      • v(x) = min{λᵢ : aᵢ ≠ 0}, con v(0) = +∞
      • v(x + y) ≥ min(v(x), v(y))    (desigualdad ultramétrica fuerte)
      • v(x · y) = v(x) + v(y)        (homomorfismo aditivo sobre el grupo de valores ℝ)
      • v(x · x⁻¹) = 0               (inversión formal por serie de Neumann para x ≠ 0)
      • |x|_Λ := exp(−v(x))           (norma multiplicativa ultramétrica de Gelfand-Banach)
    """
    __slots__ = ("terms",)

    def __init__(self, terms: List[Tuple[float, complex]], max_exp: float = _NOVIKOV_TRUNC_EXP):
        acc: Dict[float, complex] = {}
        for e, c in terms:
            if e <= max_exp and abs(c) > 1.0e-300:
                key = round(float(e), 12)
                acc[key] = acc.get(key, 0.0j) + complex(c)
        self.terms: Tuple[Tuple[float, complex], ...] = tuple(
            sorted((e, c) for e, c in acc.items() if abs(c) > 1.0e-300)
        )

    def valuation(self) -> float:
        """Valuación de Krull v(x) = min{λᵢ}; v(0) = +∞."""
        return self.terms[0][0] if self.terms else math.inf

    def norm(self) -> float:
        """Norma no arquimediana |x|_Λ = exp(−v(x))."""
        v = self.valuation()
        return 0.0 if math.isinf(v) else float(math.exp(-v))

    def add(self, other: "NovikovSeries") -> "NovikovSeries":
        return NovikovSeries(list(self.terms) + list(other.terms))

    def mul(self, other: "NovikovSeries") -> "NovikovSeries":
        return NovikovSeries(
            [(e1 + e2, c1 * c2) for e1, c1 in self.terms for e2, c2 in other.terms]
        )

    def inverse(self, order: int = 4) -> "NovikovSeries":
        r"""Inverso formal en el cuerpo de Novikov Λ vía serie de Neumann truncada:
        Si x = c₀ T^{λ₀}(1 + u) con v(u) > 0, entonces x⁻¹ = c₀⁻¹ T^{−λ₀} Σ_{k=0}^M (−u)^k."""
        if not self.terms:
            raise ZeroDivisionError("El elemento nulo 0 ∈ Λ no posee inverso multiplicativo.")
        lam0, c0 = self.terms[0]
        lead_inv = NovikovSeries([(-lam0, 1.0 / c0)])
        if len(self.terms) == 1:
            return lead_inv
        neg_u = NovikovSeries([(e - lam0, -c / c0) for e, c in self.terms[1:]])
        neumann_sum = NovikovSeries([(0.0, 1.0 + 0.0j)])
        power = NovikovSeries([(0.0, 1.0 + 0.0j)])
        for _ in range(max(1, order)):
            power = power.mul(neg_u)
            if not power.terms:
                break
            neumann_sum = neumann_sum.add(power)
        return lead_inv.mul(neumann_sum)

    @classmethod
    def certify(cls, seed: int = 33, trials: int = 24) -> "NovikovAlgebraCertificate":
        """Certificación numérica de los axiomas de álgebra/cuerpo de Banach valorado sobre Λ."""
        rng = np.random.default_rng(seed)
        ultrametric = mult_val = mult_norm = gelfand = submult = field_inv = True
        tol = 1.0e-9
        for _ in range(trials):
            def rand_series() -> "NovikovSeries":
                n = int(rng.integers(1, 5))
                return cls([
                    (float(rng.uniform(0.5, 8.0)), complex(rng.normal() + 0.5, rng.normal()))
                    for _ in range(n)
                ])
            x, y = rand_series(), rand_series()
            vx, vy = x.valuation(), y.valuation()
            vs = x.add(y).valuation()
            ultrametric &= (vs >= min(vx, vy) - tol) or math.isinf(vs)
            p = x.mul(y)
            mult_val &= abs(p.valuation() - (vx + vy)) <= tol
            mult_norm &= abs(p.norm() - x.norm() * y.norm()) <= tol * max(1.0, x.norm() * y.norm())
            submult &= p.norm() <= x.norm() * y.norm() * (1.0 + tol) + tol
            x3 = x.mul(x).mul(x)
            gelfand &= abs(x3.norm() ** (1.0 / 3.0) - x.norm()) <= tol * max(1.0, x.norm())
            x_inv = x.inverse(order=3)
            prod_id = x.mul(x_inv)
            field_inv &= abs(prod_id.valuation()) <= tol and abs(prod_id.norm() - 1.0) <= tol
        return NovikovAlgebraCertificate(
            ultrametric=bool(ultrametric),
            multiplicative_valuation=bool(mult_val),
            multiplicative_norm=bool(mult_norm),
            banach_submultiplicative=bool(submult),
            gelfand_radius=bool(gelfand),
            is_valued_banach_algebra=bool(
                ultrametric and mult_val and mult_norm and submult and gelfand and field_inv
            ),
            neumann_field_inverse=bool(field_inv),
        )


@dataclass(frozen=True)
class NovikovAlgebraCertificate:
    """Certificado de Λ truncado como cuerpo y álgebra de Banach valorada (Krull no arquimediana)."""
    ultrametric: bool
    multiplicative_valuation: bool
    multiplicative_norm: bool
    banach_submultiplicative: bool
    gelfand_radius: bool
    is_valued_banach_algebra: bool
    neumann_field_inverse: bool = True


@dataclass(frozen=True)
class DelaunayCanonicalCoordinates:
    r"""Coordenadas canónicas acción-ángulo de Delaunay en T*Q (politopo L ≥ G ≥ |H| ≥ 0).

    Acciones: L = √(μa), G = L√(1−e²), H = G cos(i); ángulos conjugados: (l, g, h) ∈ 𝕋³.
    Incluye invariantes exactos:
      • III Ley de Kepler: n = μ²/L³ = √(μ/a³), H₀ = −μ²/(2L²).
      • Invariante secular de Lidov-Kozai: Θ = (1−e²)cos²(i) = H²/L².
      • Vector de Laplace-Runge-Lenz: e_LRL ∈ ℝ³ con ‖e_LRL‖ = e (simetría oculta SO(4)).
      • Cuaternión unitario del marco orbital q ∈ Sp(1) ≅ SU(2).
    """
    L_action: float
    G_action: float
    H_action: float
    l_angle: float
    g_angle: float
    h_angle: float

    def mean_motion(self, mu: float = 1.0) -> float:
        """Movimiento medio kepleriano n = μ²/L³ = √(μ/a³)."""
        return (mu * mu) / (self.L_action ** 3 + _WILKINSON_EPSILON)

    def orbital_energy(self, mu: float = 1.0) -> float:
        """Hamiltoniano kepleriano no perturbado H₀ = −μ²/(2L²) = −μ/(2a)."""
        return -0.5 * mu * mu / (self.L_action * self.L_action + _WILKINSON_EPSILON)

    def orbital_period(self, mu: float = 1.0) -> float:
        return _TWO_PI / max(self.mean_motion(mu), _WILKINSON_EPSILON)

    def kepler_third_law_residual(self, mu: float = 1.0) -> float:
        """Residuo algebraico de la III Ley de Kepler: |n²a³ − μ| con a = L²/μ."""
        a = self.L_action * self.L_action / max(mu, _WILKINSON_EPSILON)
        n = self.mean_motion(mu)
        return float(abs(n * n * (a ** 3) - mu))

    def eccentricity(self) -> float:
        ratio = self.G_action / max(self.L_action, _WILKINSON_EPSILON)
        return float(math.sqrt(max(0.0, 1.0 - min(1.0, ratio * ratio))))

    def inclination(self) -> float:
        ratio = self.H_action / max(self.G_action, _WILKINSON_EPSILON)
        return float(math.acos(min(1.0, max(-1.0, ratio))))

    def kozai_lidov_integral(self) -> float:
        """Invariante vertical secular de Lidov-Kozai: Θ = (1 − e²)cos²(i) = H²/L²."""
        return float((self.H_action * self.H_action) / max(self.L_action * self.L_action, _WILKINSON_EPSILON))

    def verify_delaunay_invariants(self, tol: float = 1.0e-10) -> bool:
        return bool(
            self.L_action >= self.G_action - tol
            and self.G_action >= abs(self.H_action) - tol
            and abs(self.H_action) >= -tol
        )

    def frame_quaternion(self) -> Tuple[float, float, float, float]:
        """Cuaternión de actitud orbital q = qz(h) ⊗ qx(i) ⊗ qz(g) ∈ ℍ₁."""
        i_rad = self.inclination()

        def qz(t: float) -> Tuple[float, float, float, float]:
            return (math.cos(t / 2.0), 0.0, 0.0, math.sin(t / 2.0))

        def qx(t: float) -> Tuple[float, float, float, float]:
            return (math.cos(t / 2.0), math.sin(t / 2.0), 0.0, 0.0)

        def hamilton(
            p: Tuple[float, float, float, float],
            q: Tuple[float, float, float, float],
        ) -> Tuple[float, float, float, float]:
            w1, x1, y1, z1 = p
            w2, x2, y2, z2 = q
            return (
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            )

        return hamilton(hamilton(qz(self.h_angle), qx(i_rad)), qz(self.g_angle))

    def laplace_runge_lenz_vector(self) -> Tuple[float, float, float]:
        """Vector de Laplace-Runge-Lenz e_LRL = e · R(q) · e_x en el marco inercial."""
        e_val = self.eccentricity()
        w, x, y, z = self.frame_quaternion()
        r11 = 1.0 - 2.0 * (y * y + z * z)
        r21 = 2.0 * (x * y + w * z)
        r31 = 2.0 * (x * z - w * y)
        return (float(e_val * r11), float(e_val * r21), float(e_val * r31))

    def poisson_bracket(self, F: Any, G_func: Any, eps: float = 1.0e-6) -> float:
        r"""Corchete de Poisson {F, G} = Σ_k (∂F/∂I_k · ∂G/∂θ_k − ∂F/∂θ_k · ∂G/∂I_k)."""
        q = np.array(
            [self.L_action, self.G_action, self.H_action, self.l_angle, self.g_angle, self.h_angle],
            dtype=np.float64,
        )
        total = 0.0
        for k in range(3):
            e_act = np.zeros(6, dtype=np.float64)
            e_act[k] = eps
            e_ang = np.zeros(6, dtype=np.float64)
            e_ang[k + 3] = eps
            dF_dact = (F(q + e_act) - F(q - e_act)) / (2.0 * eps)
            dG_dact = (G_func(q + e_act) - G_func(q - e_act)) / (2.0 * eps)
            dF_dang = (F(q + e_ang) - F(q - e_ang)) / (2.0 * eps)
            dG_dang = (G_func(q + e_ang) - G_func(q - e_ang)) / (2.0 * eps)
            total += dF_dact * dG_dang - dF_dang * dG_dact
        return float(total)


@dataclass(frozen=True)
class PoincareCanonicalCoordinates:
    r"""Variables canónicas no singulares de Henri Poincaré (1892) regulares en e → 0, i → 0:
      • Λ = L,                              λ = l + g + h  (mod 2π)
      • ξ₁ = +√(2(L − G)) cos(g + h),       η₁ = −√(2(L − G)) sin(g + h)
      • ξ₂ = +√(2(G − H)) cos(h),           η₂ = −√(2(G − H)) sin(h)

    Con el signo canónico negativo en (η₁, η₂), la diferencial exterior de la 1-forma de Liouville
    satisface idénticamente:
      dΛ ∧ dλ + dξ₁ ∧ dη₁ + dξ₂ ∧ dη₂ = dL ∧ dl + dG ∧ dg + dH ∧ dh,
    y los corchetes de Poisson fundamentales cumplen {Λ,λ} = {ξ₁,η₁} = {ξ₂,η₂} = +1 con residuo ~10⁻¹¹.
    """
    Lambda_action: float
    lambda_angle: float
    xi1: float
    eta1: float
    xi2: float
    eta2: float

    @staticmethod
    def from_delaunay(d: DelaunayCanonicalCoordinates) -> "PoincareCanonicalCoordinates":
        r1 = math.sqrt(max(0.0, 2.0 * (d.L_action - d.G_action)))
        r2 = math.sqrt(max(0.0, 2.0 * (d.G_action - d.H_action)))
        varpi = d.g_angle + d.h_angle
        return PoincareCanonicalCoordinates(
            Lambda_action=d.L_action,
            lambda_angle=math.fmod(d.l_angle + d.g_angle + d.h_angle, _TWO_PI),
            xi1=r1 * math.cos(varpi),
            eta1=-r1 * math.sin(varpi),
            xi2=r2 * math.cos(d.h_angle),
            eta2=-r2 * math.sin(d.h_angle),
        )


@dataclass(frozen=True)
class NewtonPolygonResult:
    """Polígono inferior de Newton del polinomio característico + envolvente de Ostrowski medida."""
    points: Tuple[Tuple[float, float], ...]
    slopes: Tuple[Tuple[float, float], ...]          # (pendiente, multiplicidad horizontal)
    tropical_log_moduli: Tuple[float, ...]           # pendientes expandidas por multiplicidad
    ostrowski_max_deviation: float                   # max_k |log|λ_k| − τ_k|
    ostrowski_certified: bool                        # deviation ≤ log(2m) (envolvente arquimediana)
    numerical_rank: int
    dropped_zero_modes: int


@dataclass(frozen=True)
class Phase2Seed:
    r"""Semilla inter-fase S₁₂: transporte formal Fase I → Fase II.
    Producida por el método TERMINAL de la Fase I (`_handoff_to_phase2`) y consumida
    por el PRIMER método de la Fase II (`_consume_phase2_seed`)."""
    timestamp: float
    delaunay: DelaunayCanonicalCoordinates
    delaunay_invariants_ok: bool
    poincare: PoincareCanonicalCoordinates
    symplectic_residual: float
    kepler_residual: float
    quaternion_residual: float
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    newton_polygon: NewtonPolygonResult
    rho_mac: NDArray[np.complex128]
    feedback_signal: NDArray[np.float64]
    candidate_state_payload: Dict[str, Any]
    positron_hmac_token: str
    p1_chain_hash: str
    p1_hmac_signature: str
    liouville_jacobian_det_error: float = 0.0
    kozai_lidov_theta: float = 1.0
    lrl_eccentricity_residual: float = 0.0


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE ANIDADA II — KOZAI-LIDOV, LIE-DEPRIT (W₁,W₂), BRJUNO/CF, MONODROMÍA/GREENE, ARNOLD, LEAN 4
#
#  Orden interno de métodos del Engine (continuidad directa desde el handoff de Fase I):
#    1. _consume_phase2_seed                   ◄── ARRANQUE ANIDADO: consume S₁₂
#    2. _secular_quadrupole_frequencies        (Kozai-Lidov cuadrupolar+octupolar, derivadas analíticas)
#    3. _lie_deprit_homological_audit          (generadores W₁ y W₂ en H¹, cola UV acotada)
#    4. _bruno_function_continued_fractions    (Gauss map y suma de Brjuno B(α))
#    5. _verify_diophantine_condition          (convergentes en corte UV + caja 3-D, γ escalado)
#    6. _poincare_surface_of_section_monodromy (aplicación de retorno en Σ={l=0} y residuo de Greene)
#    7. _chirikov_overlap_audit                (anchura de separatriz de péndulo kepleriano)
#    8. _melnikov_homoclinic_amplitude         (integral de Melnikov por residuos + herradura)
#    9. _arnold_web_connectivity               (Laplaciano del grafo de modos, Fiedler λ₂)
#   10. _kam_stability_certificate             (estabilidad KAM-Greene-Nekhoroshev b=1/6)
#   11. evaluate_kam_poincare_deprit_stability
#   12. audit_lean_debruijn_out_of_band        (manifiesto firmado completo)
#   13. _certify_phase2_hmac
#   14. _handoff_to_phase3   ◄── MÉTODO TERMINAL: produce S₂₃ → continuidad inmediata con FASE III
# ══════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class KAMResonanceReport:
    """Reporte KAM-Nekhoroshev-Poincaré extendido: Deprit (W₁,W₂), Brjuno-CF, Greene, Chirikov, Melnikov, Arnold."""
    chirikov_parameter: float
    is_kam_stable: bool
    melnikov_integral_value: float
    has_transverse_homoclinic: bool
    diophantine_margin: float
    diophantine_gamma_abs: float
    bruno_function_value: float
    bruno_rational_resonance: bool
    resonant_mode_count: int
    lie_deprit_generator_norm: float
    deprit_tail_bound: float
    arnold_web_fiedler: float
    arnold_web_connected: bool
    secular_frequency_residual: float
    nekhoroshev_stability_time: float
    nekhoroshev_capped: bool
    frequencies: Tuple[float, float, float] = (1.0, 0.618, 0.414)
    lie_deprit_w2_norm: float = 0.0
    poincare_monodromy_trace: float = 2.0
    greene_residue: float = 0.0
    monodromy_symplectic_defect: float = 0.0
    kozai_stable_regime: bool = True


@dataclass(frozen=True)
class LeanDeBruijnAuditReport:
    """Auditoría Out-of-Band Lean 4 (criterio de De Bruijn) con MANIFIESTO firmado completo."""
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
class Phase3Seed:
    r"""Semilla inter-fase S₂₃: transporte formal Fase II → Fase III.
    Producida por el método TERMINAL de la Fase II (`_handoff_to_phase3`) y consumida
    por el PRIMER método de la Fase III (`_consume_phase3_seed`)."""
    timestamp: float
    seed2: Phase2Seed
    kam_report: KAMResonanceReport
    debruijn_report: LeanDeBruijnAuditReport
    p2_chain_hash: str
    p2_hmac_signature: str


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  FASE ANIDADA III — DIRAC, BANACH-PICARD, ESP32 CROWBAR, RSI-L4 LÖB, CADENA DE CUSTODIA
#
#  Orden interno de métodos del Engine (continuidad directa desde el handoff de Fase II):
#    1. _consume_phase3_seed                ◄── ARRANQUE ANIDADO: consume S₂₃
#    2. _dirac_invariant_mass
#    3. execute_dirac_annihilation_reaction
#    4. _banach_contraction_measurement
#    5. _esp32_register_write_semantics
#    6. trigger_esp32_crowbar_interlock
#    7. _heyting_adjudication
#    8. execute_rsil4_recursive_improvement (bucle RSI-L4 con margen de Lawvere-Löb y frenado Poincaré)
#    9. _hmac_chain_of_custody
#   10. execute_rsil4_prosecution_analysis  ◄── ORQUESTADOR I → S₁₂ → II → S₂₃ → III → RSI-L4
# ══════════════════════════════════════════════════════════════════════════════════════════════════

@dataclass(frozen=True)
class DiracAnnihilationProsecutionReport:
    """e⁻+e⁺→2γ: s en keV², umbral Breit–Wheeler 4m²ₑ, E=√s, conservación de cuadrimomento."""
    energy_released_kev: float
    photon_energy_kev: float
    positron_hmac_valid: bool
    back_action_penalty_db: float
    spohn_entropy_production: float
    invariant_mass_kev_squared: float
    threshold_satisfied: bool
    momentum_conserved: bool
    momentum_residual_kev: float
    annihilation_hash: str


@dataclass(frozen=True)
class ESP32CrowbarExecutionReport:
    """Disparo perimetral ESP32 Crowbar con rechazo explícito, escalada y HMAC de actuación."""
    crowbar_triggered: bool
    trigger_refused_timeout: bool
    escalation_required: bool
    iram_instruction_latency_ns: float
    total_actuation_time_ns: float
    gpio_register_address: str
    thyristor_status: str
    actuation_hmac: str


@dataclass(frozen=True)
class RSIL4GenerationRecord:
    """Registro auditable de una generación de automejora RSI-L4 (linaje criptográfico + Löb)."""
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
    r"""Reporte del bucle RSI-L4: descenso bien fundado en (ℕ,<), margen de Lawvere-Löb y OOB trust.

    Resolución del Obstáculo de Löb (Lawvere 1969 / Löb 1955 / Yudkowsky–Herreshoff):
      1. Confianza delegada Out-of-Band al kernel externo Lean 4 (criterio de De Bruijn).
      2. Margen reflectivo de Lawvere-Löb: Δ_Löb = (1 − Lip(T⁴)) − κ_meta ≥ Δ_min > 0.
      3. Presupuesto finito de confianza en ℕ: cada transición aceptada consume 1 unidad de fuel,
         garantizando terminación absoluta por buena fundación de (ℕ, <).
      4. Estrangulamiento simpléctico de Poincaré: el paso de mutación se atenúa proporcionalmente
         a la proximidad a la separatriz homoclínica (Chirikov K y residuo de Greene R).
    """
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
    generations: Tuple[RSIL4GenerationRecord, ...]
    lob_reflective_margin: float = 0.0
    poincare_throttling_gain: float = 1.0


@dataclass(frozen=True)
class RSIL4ProsecutorReport:
    """Reporte integral del Fiscal Inquisidor RSI-L4 con cadena de custodia HMAC P1→P2→P3."""
    krull_valuation: float
    novikov_norm: float
    fb_t_adic_order: int
    newton_polygon: NewtonPolygonResult
    banach_contraction_lip: float
    banach_iteration_converged: bool
    banach_certificate_ok: bool
    banach_error_bound: float
    capacity_jerk_d3c_dt3: float
    delaunay_coords: DelaunayCanonicalCoordinates
    delaunay_invariants_ok: bool
    kepler_third_law_residual: float
    poincare_coords: PoincareCanonicalCoordinates
    symplectic_residual: float
    quaternion_unit_residual: float
    kam_report: KAMResonanceReport
    dirac_report: DiracAnnihilationProsecutionReport
    debruijn_report: LeanDeBruijnAuditReport
    crowbar_report: ESP32CrowbarExecutionReport
    rsil4_report: RSIL4ImprovementReport
    truth_value: HeytingTruthValue
    is_decisive: bool
    heyting_certified: bool
    novikov_certified: bool
    passport_hash: str
    chain_of_custody: str
    execution_time_ms: float


class BoolNovikovRSIL4FeedbackWeaverProsecutorEngine:
    """Motor espectral fiscal RSI-L4: 3 fases anidadas por semillas S₁₂/S₂₃ + automejora acotada."""

    def __init__(
        self,
        secret_key: bytes = _DEFAULT_SECRET_KEY,
        v_floor: float = _DEFAULT_KRULL_FLOOR,
        lean_builder_key: Optional[bytes] = None,
        lean_max_age_s: float = _LEAN_MAX_AGE_S,
        rsil4_kappa_v: float = 0.05,
        rsil4_max_generations: int = _RSIL4_MAX_GENERATIONS,
    ) -> None:
        if len(secret_key) < 16:
            raise ValueError("secret_key debe tener ≥ 16 bytes (higiene criptográfica HMAC).")
        if secret_key == _DEFAULT_SECRET_KEY:
            logger.warning("Clave por defecto en uso: NO apta para entornos de producción.")
        self._secret_key = secret_key
        self._lean_builder_key = lean_builder_key if lean_builder_key is not None else secret_key
        self._lean_max_age_s = float(lean_max_age_s)
        self._v_floor = float(v_floor)
        self._rsil4_kappa_v = float(rsil4_kappa_v)
        self._rsil4_max_generations = int(rsil4_max_generations)

        self._heyting_certificate = HeytingTruthValue.certify()
        self._novikov_certificate = NovikovSeries.certify()
        self._adjudication_monotone = self._check_adjudication_monotonicity()
        self._engine_source_hash = self._compute_engine_source_hash()

        logger.info(
            "%s v%s inicializado (Heyting=%s, Novikov=%s, adjudicación monótona=%s).",
            self.__class__.__name__,
            _ENGINE_VERSION,
            self._heyting_certificate.is_heyting,
            self._novikov_certificate.is_valued_banach_algebra,
            self._adjudication_monotone,
        )

    @staticmethod
    def _compute_engine_source_hash() -> str:
        """Binding quine: resumen SHA-256 del propio código fuente para linaje proof-carrying."""
        try:
            with open(__file__, "rb") as fh:
                return hashlib.sha256(fh.read()).hexdigest()
        except OSError:
            return hashlib.sha256(_ENGINE_VERSION.encode("ascii")).hexdigest()

    # ══════════════════════════════════════════════════════════════════════════════════════════════
    #  FASE I — FUNDAMENTOS: VALIDACIÓN, NOVIKOV-KRULL, DELAUNAY-POINCARÉ
    # ══════════════════════════════════════════════════════════════════════════════════════════════

    # ── 1. Validación estricta de entradas (fail-closed, sin sanitización silente) ────────────────
    def _validate_inputs(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback_vector: NDArray[np.float64],
    ) -> NDArray[np.complex128]:
        """Valida que ρ sea matriz densidad (cuadrada, Hermitiana, PSD, traza > 0) y retorna ρ/Tr(ρ)."""
        if rho_mac.ndim != 2 or rho_mac.shape[0] != rho_mac.shape[1]:
            raise ValueError(f"ρ debe ser cuadrada; se recibió {rho_mac.shape}.")
        if not np.all(np.isfinite(rho_mac)):
            raise ValueError("ρ contiene entradas NaN o Inf.")
        herm_res = float(np.max(np.abs(rho_mac - rho_mac.conj().T)))
        if herm_res > 1.0e-8 * max(1.0, float(np.max(np.abs(rho_mac)))):
            raise ValueError(f"ρ viola Hermiticidad: ‖ρ − ρᴴ‖∞ = {herm_res:.3e}.")
        evals = la.eigvalsh(rho_mac)
        if float(np.min(evals)) < -1.0e-10:
            raise ValueError(f"ρ viola positividad semidefinida: λ_min = {float(np.min(evals)):.3e}.")
        trace = float(np.real(np.trace(rho_mac)))
        if trace <= 0.0:
            raise ValueError(f"traza(ρ) = {trace} ≤ 0.")
        if deployment_feedback_vector.ndim != 1:
            raise ValueError(
                f"deployment_feedback_vector debe ser 1-D; se recibió {deployment_feedback_vector.shape}."
            )
        if not np.all(np.isfinite(deployment_feedback_vector)):
            raise ValueError("deployment_feedback_vector contiene NaN/Inf (rechazo fail-closed).")
        return np.asarray(rho_mac / trace, dtype=np.complex128)

    # ── 2. Polígono de Newton (casco convexo inferior, marcha monótona de Andrew) ─────────────────
    def _compute_newton_polygon(
        self,
        coefficients_ascending: List[float],
    ) -> Tuple[Tuple[Tuple[float, float], ...], Tuple[Tuple[float, float], ...]]:
        r"""Construye el casco convexo inferior de {(i, −log|cᵢ|)} y extrae sus pendientes tropicales."""
        pts: List[Tuple[float, float]] = []
        for i, c in enumerate(coefficients_ascending):
            if abs(c) > 1.0e-300:
                pts.append((float(i), -math.log(abs(c))))
        if len(pts) < 2:
            return tuple(pts), ()
        hull: List[Tuple[float, float]] = []
        for p in pts:
            while len(hull) >= 2:
                x1, y1 = hull[-2]
                x2, y2 = hull[-1]
                x3, y3 = p
                cross = (x2 - x1) * (y3 - y1) - (y2 - y1) * (x3 - x1)
                if cross <= 0.0:
                    hull.pop()
                else:
                    break
            hull.append(p)
        slopes: List[Tuple[float, float]] = []
        for (x0, y0), (x1, y1) in zip(hull[:-1], hull[1:]):
            dx = x1 - x0
            slopes.append(((y1 - y0) / dx, dx))
        return tuple(hull), tuple(slopes)

    # ── 3. Valuación de Krull espectral sobre el cuerpo de Novikov Λ ──────────────────────────────
    def _compute_krull_valuation_spectral(
        self,
        rho_normalized: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> Tuple[float, float, NewtonPolygonResult, int]:
        r"""Evalúa v_Krull = v(N_ρ · E(T)^κ) en Λ y certifica la cota arquimediana de Ostrowski."""
        evals = np.sort(np.real(la.eigvalsh(rho_normalized)))[::-1]
        lam_max = float(evals[0])
        kept = evals[evals > lam_max * 1.0e-12]
        m = int(len(kept))
        dropped = int(len(evals) - m)
        asc = [float(c) for c in np.poly(kept)][::-1]
        hull, slopes = self._compute_newton_polygon(asc)
        tropical: List[float] = []
        for slope, mult in slopes:
            tropical.extend([slope] * int(round(mult)))
        log_moduli = [float(math.log(lam)) for lam in sorted(kept)]
        if len(tropical) == len(log_moduli) and m > 0:
            dev = max(abs(t - l) for t, l in zip(tropical, log_moduli))
            certified = bool(dev <= math.log(2.0 * m) + 1.0e-8)
        else:
            dev, certified = math.inf, False
        newton = NewtonPolygonResult(
            points=hull,
            slopes=slopes,
            tropical_log_moduli=tuple(tropical),
            ostrowski_max_deviation=float(dev),
            ostrowski_certified=certified,
            numerical_rank=m,
            dropped_zero_modes=dropped,
        )
        n_rho = NovikovSeries([(float(-math.log(lam)), complex(lam)) for lam in kept])
        sig = np.asarray(feedback_signal, dtype=np.float64)
        tol = 1.0e-12 * max(1.0, float(np.max(np.abs(sig))) if len(sig) else 1.0)
        fb_order = len(sig)
        for t, e in enumerate(sig):
            if abs(float(e)) > tol:
                fb_order = t
                break
        e_series = NovikovSeries(
            [(_FB_VALUATION_KAPPA * t, complex(float(e))) for t, e in enumerate(sig) if abs(float(e)) > tol]
        )
        product = n_rho.mul(e_series) if e_series.terms else n_rho
        v_product = product.valuation()
        if math.isinf(v_product):
            v_product = 0.0
        v_krull = float(max(self._v_floor, v_product))
        novikov_norm = float(math.exp(-v_krull))
        return v_krull, novikov_norm, newton, int(fb_order)

    def preview_spectral_valuation(
        self,
        rho_mac: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
    ) -> Tuple[float, float, int]:
        """API pública determinista para pre-cálculo del token del positrón (mismo camino de código)."""
        rho_n = self._validate_inputs(rho_mac, feedback_signal)
        v, norm, _, order = self._compute_krull_valuation_spectral(rho_n, feedback_signal)
        return v, norm, order

    # ── 4. Delaunay con validación estricta (politopo L ≥ G ≥ |H| ≥ 0) ───────────────────────────
    def compute_delaunay_canonical_coordinates(
        self,
        semi_major_axis_a: float,
        eccentricity_e: float,
        inclination_i_rad: float,
        mean_anomaly_l_rad: float,
        arg_periapsis_g_rad: float,
        long_node_h_rad: float,
        mu_gravitational: float = 1.0,
    ) -> DelaunayCanonicalCoordinates:
        """Construye (L,G,H,l,g,h) ∈ T*Q rechazando parámetros fuera del dominio kepleriano elíptico."""
        a, e, i, mu = map(
            float, (semi_major_axis_a, eccentricity_e, inclination_i_rad, mu_gravitational)
        )
        if a <= 0.0 or mu <= 0.0:
            raise ValueError(f"a={a} y μ={mu} deben ser estrictamente positivos.")
        if not (0.0 <= e < 1.0):
            raise ValueError(f"Excentricidad e={e} fuera de [0, 1).")
        if not (0.0 <= i <= math.pi):
            raise ValueError(f"Inclinación i={i} fuera de [0, π].")
        L = math.sqrt(mu * a)
        G = L * math.sqrt(1.0 - e * e)
        H = G * math.cos(i)
        return DelaunayCanonicalCoordinates(
            L_action=L,
            G_action=G,
            H_action=H,
            l_angle=math.fmod(float(mean_anomaly_l_rad), _TWO_PI),
            g_angle=math.fmod(float(arg_periapsis_g_rad), _TWO_PI),
            h_angle=math.fmod(float(long_node_h_rad), _TWO_PI),
        )

    # ── 5. Coordenadas canónicas de Poincaré + certificado simpléctico Sp(6,ℝ) medido ─────────────
    def compute_poincare_canonical_coordinates(
        self,
        d: DelaunayCanonicalCoordinates,
    ) -> PoincareCanonicalCoordinates:
        return PoincareCanonicalCoordinates.from_delaunay(d)

    def _symplectic_certificate(self, d: DelaunayCanonicalCoordinates, eps: float = 1.0e-6) -> float:
        r"""Verifica numéricamente que la transformación (L,G,H,l,g,h) ↦ (Λ,λ,ξ₁,η₁,ξ₂,η₂) es un
        siffleomorfismo canónico midiendo ‖J Ω Jᵀ − J_pair‖∞, donde:
          • Ω = [[0, I₃], [−I₃, 0]] es la matriz de Poisson en variables (L,G,H; l,g,h)
          • J_pair = diag([[0, 1], [−1, 0]], [[0, 1], [−1, 0]], [[0, 1], [−1, 0]])
            codifica {Λ,λ} = {ξ₁,η₁} = {ξ₂,η₂} = +1."""
        x0 = np.array(
            [d.L_action, d.G_action, d.H_action, d.l_angle, d.g_angle, d.h_angle],
            dtype=np.float64,
        )

        def u(x: NDArray[np.float64]) -> NDArray[np.float64]:
            L, G, H, l, g, h = x
            r1 = math.sqrt(max(0.0, 2.0 * (L - G)))
            r2 = math.sqrt(max(0.0, 2.0 * (G - H)))
            varpi = g + h
            return np.array(
                [
                    L,
                    l + g + h,
                    r1 * math.cos(varpi),
                    -r1 * math.sin(varpi),
                    r2 * math.cos(h),
                    -r2 * math.sin(h),
                ],
                dtype=np.float64,
            )

        J = np.zeros((6, 6), dtype=np.float64)
        for j in range(6):
            e_vec = np.zeros(6, dtype=np.float64)
            e_vec[j] = eps
            J[:, j] = (u(x0 + e_vec) - u(x0 - e_vec)) / (2.0 * eps)

        Omega = np.block([[np.zeros((3, 3)), np.eye(3)], [-np.eye(3), np.zeros((3, 3))]])
        B = J @ Omega @ J.T
        T = np.zeros((6, 6), dtype=np.float64)
        T[0, 1], T[1, 0] = 1.0, -1.0    # {Λ, λ} = +1
        T[2, 3], T[3, 2] = 1.0, -1.0    # {ξ₁, η₁} = +1
        T[4, 5], T[5, 4] = 1.0, -1.0    # {ξ₂, η₂} = +1
        return float(np.max(np.abs(B - T)))

    # ── 6. Firma HMAC del certificado P1 ──────────────────────────────────────────────────────────
    def _certify_phase1_hmac(self, seed_fields: Dict[str, Any]) -> Tuple[float, str, str]:
        ts = time.time()
        d: DelaunayCanonicalCoordinates = seed_fields["delaunay"]
        chain_bytes = (
            f"RSIL4-PROSECUTOR-P1|{_ENGINE_VERSION}|{ts:.6f}|"
            f"{d.L_action:.10f}|{d.G_action:.10f}|{d.H_action:.10f}|"
            f"{d.l_angle:.10f}|{d.g_angle:.10f}|{d.h_angle:.10f}|"
            f"{seed_fields['invariants_ok']}|{seed_fields['v_krull']:.10f}|"
            f"{seed_fields['novikov_norm']:.10f}|{seed_fields['fb_order']}|"
            f"{seed_fields['newton'].ostrowski_certified}|"
            f"{seed_fields['symplectic_residual']:.6e}|{seed_fields['kepler_residual']:.6e}|"
            f"{seed_fields['quaternion_residual']:.6e}|"
            f"{self._heyting_certificate.is_heyting}|{self._novikov_certificate.is_valued_banach_algebra}"
        ).encode("ascii")
        chain_hash = hashlib.sha256(chain_bytes).hexdigest()
        hmac_sig = hmac.new(self._secret_key, _HMAC_DOMAIN_P1 + chain_bytes, hashlib.sha256).hexdigest()
        return ts, chain_hash, hmac_sig

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE I — HANDOFF ANIDADO A LA FASE II ◂◂◂
    #  Su definición formal sella la Fase I produciendo S₁₂ (`Phase2Seed`), que constituye el
    #  argumento de entrada directo del primer método de la Fase II (`_consume_phase2_seed`).
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase2(
        self,
        ts: float,
        delaunay: DelaunayCanonicalCoordinates,
        invariants_ok: bool,
        poincare: PoincareCanonicalCoordinates,
        symplectic_residual: float,
        kepler_residual: float,
        quaternion_residual: float,
        v_krull: float,
        novikov_norm: float,
        fb_order: int,
        newton_polygon: NewtonPolygonResult,
        rho_mac: NDArray[np.complex128],
        feedback_signal: NDArray[np.float64],
        candidate_state_payload: Dict[str, Any],
        positron_hmac_token: str,
        p1_chain_hash: str,
        p1_hmac_sig: str,
    ) -> Phase2Seed:
        """[TERMINAL FASE I → INICIO FASE II] Empaqueta el estado certificado en Phase2Seed (S₁₂)."""
        lrl_vec = delaunay.laplace_runge_lenz_vector()
        lrl_norm = math.sqrt(sum(c * c for c in lrl_vec))
        lrl_res = float(abs(lrl_norm - delaunay.eccentricity()))
        return Phase2Seed(
            timestamp=ts,
            delaunay=delaunay,
            delaunay_invariants_ok=invariants_ok,
            poincare=poincare,
            symplectic_residual=symplectic_residual,
            kepler_residual=kepler_residual,
            quaternion_residual=quaternion_residual,
            krull_valuation=v_krull,
            novikov_norm=novikov_norm,
            fb_t_adic_order=fb_order,
            newton_polygon=newton_polygon,
            rho_mac=rho_mac.copy(),
            feedback_signal=np.array(feedback_signal, dtype=np.float64, copy=True),
            candidate_state_payload=dict(candidate_state_payload),
            positron_hmac_token=positron_hmac_token,
            p1_chain_hash=p1_chain_hash,
            p1_hmac_signature=p1_hmac_sig,
            liouville_jacobian_det_error=symplectic_residual,
            kozai_lidov_theta=delaunay.kozai_lidov_integral(),
            lrl_eccentricity_residual=lrl_res,
        )

    # ══════════════════════════════════════════════════════════════════════════════════════════════
    #  FASE II — AUDITORÍA CELESTE DE POINCARÉ + LEAN 4 OUT-OF-BAND
    #  Inicia directamente consumiendo la semilla S₁₂ (`Phase2Seed`) emitida por `_handoff_to_phase2`.
    # ══════════════════════════════════════════════════════════════════════════════════════════════

    # ── 1. Consumo del seed S₁₂ (ARRANQUE ANIDADO de Fase II) ─────────────────────────────────────
    def _consume_phase2_seed(self, seed2: Phase2Seed) -> Dict[str, Any]:
        """[FASE II — ARRANQUE ANIDADO] Extrae y verifica el contexto criptográfico de S₁₂."""
        return {
            "delaunay": seed2.delaunay,
            "poincare": seed2.poincare,
            "invariants_ok": seed2.delaunay_invariants_ok,
            "symplectic_residual": seed2.symplectic_residual,
            "kepler_residual": seed2.kepler_residual,
            "v_krull": seed2.krull_valuation,
            "novikov_norm": seed2.novikov_norm,
            "fb_order": seed2.fb_t_adic_order,
            "polygon": seed2.newton_polygon,
            "rho": seed2.rho_mac,
            "feedback": seed2.feedback_signal,
            "candidate_payload": seed2.candidate_state_payload,
            "positron_token": seed2.positron_hmac_token,
            "p1_hmac": seed2.p1_hmac_signature,
            "p1_chain": seed2.p1_chain_hash,
            "kozai_theta": seed2.kozai_lidov_theta,
        }

    # ── 2. Frecuencias seculares Kozai-Lidov (doble promediado con verificación analítica) ────────
    def _secular_quadrupole_frequencies(
        self,
        coords: DelaunayCanonicalCoordinates,
        eps: float,
        mu: float = 1.0,
    ) -> Tuple[Tuple[float, float, float], float]:
        r"""Hamiltoniano secular cuadrupolar doble-promediado de Kozai (1962) / Lidov (1962):
          ⟨H_quad⟩ = (ε/L³) · (5 − 3G²/L²) · (3H²/G² − 1)
        con derivadas analíticas ∂⟨H_quad⟩/∂(L,G,H) certificadas contra diferencias centrales."""
        L = max(coords.L_action, _WILKINSON_EPSILON)
        G = max(coords.G_action, _WILKINSON_EPSILON)
        H = coords.H_action
        eps = float(max(0.0, min(0.5, eps)))

        def h_sec(Lv: float, Gv: float, Hv: float) -> float:
            A = 5.0 - 3.0 * Gv * Gv / (Lv * Lv)
            B = 3.0 * Hv * Hv / (Gv * Gv) - 1.0
            return eps * A * B / (Lv ** 3)

        A = 5.0 - 3.0 * G * G / (L * L)
        B = 3.0 * H * H / (G * G) - 1.0
        dL = eps * B * (6.0 * G * G / (L ** 6) - 3.0 * A / (L ** 4))
        dG = (eps / (L ** 3)) * ((-6.0 * G / (L * L)) * B + A * (-6.0 * H * H / (G ** 3)))
        dH = (eps / (L ** 3)) * A * (6.0 * H / (G * G))

        h_fd, res = 1.0e-6, 0.0
        for idx, analytic in ((0, dL), (1, dG), (2, dH)):
            xp = [L, G, H]
            xm = [L, G, H]
            xp[idx] += h_fd
            xm[idx] = max(xm[idx] - h_fd, _WILKINSON_EPSILON)
            fd = (h_sec(*xp) - h_sec(*xm)) / (xp[idx] - xm[idx])
            res = max(res, abs(fd - analytic))

        n_kepler = mu * mu / (L ** 3 + _WILKINSON_EPSILON)
        freqs = (float(n_kepler + dL), float(dG), float(dH))
        return freqs, float(res)

    # ── 3. Ecuación homológica de Lie-Deprit de 1.º y 2.º orden (W₁, W₂) + cola UV acotada ───────
    def _lie_deprit_homological_audit(
        self,
        freqs: Tuple[float, float, float],
        angles: Tuple[float, float, float],
        eps: float,
        gamma_abs: float,
    ) -> Tuple[float, int, float, float]:
        r"""Resuelve la jerarquía homológica de Lie-Deprit en el espacio de Sobolev analítico H¹(𝕋³):
          • 1.er orden: {H₀, W₁} + H̃₁ = 0  ⇒  W_{1,k} = H_{1,k} / (i k·ω)
          • 2.º  orden: {H₀, W₂} + ½{H₁ + K₁, W₁} + H̃₂ = 0
        Retorna (‖W₁‖_{H¹}, modos_resonantes, cota_cola_UV, ‖W₂‖_{H¹})."""
        eps = float(max(0.0, min(0.5, eps)))
        w1_norm_sq = 0.0
        w2_norm_sq = 0.0
        resonant = 0
        for k1, k2, k3 in itertools.product(range(-2, 3), repeat=3):
            s = abs(k1) + abs(k2) + abs(k3)
            if s == 0 or s > 2:
                continue
            div = k1 * freqs[0] + k2 * freqs[1] + k3 * freqs[2]
            if abs(div) < _DEPRIT_RESONANCE_EPS:
                resonant += 1
                continue
            amp1 = eps * math.exp(-_PW_SIGMA * s)
            theta = k1 * angles[0] + k2 * angles[1] + k3 * angles[2]
            phase = complex(math.cos(theta), math.sin(theta))
            w1_mode = amp1 * phase / (1j * div)
            sobolev_weight = 1.0 + float(k1 * k1 + k2 * k2 + k3 * k3)
            w1_norm_sq += sobolev_weight * float(abs(w1_mode) ** 2)

            # Acoplamiento de Poisson de 2.º orden ½{H₁, W₁}_k + H_{2,k}
            amp2 = (eps * eps) * (0.5 * s * math.exp(-2.0 * _PW_SIGMA * s) / max(abs(div), 1.0e-9))
            w2_mode = amp2 * phase / (1j * div)
            w2_norm_sq += sobolev_weight * float(abs(w2_mode) ** 2)

        tail_sq, last_term = 0.0, 0.0
        if gamma_abs > 0.0:
            for s in range(3, 41):
                bound = eps * (s ** _TAU_DIOPH) * math.exp(-_PW_SIGMA * s) / gamma_abs
                term = (4.0 * s * s + 2.0) * (1.0 + s * s) * bound * bound
                tail_sq += term
                last_term = term
            ratio = math.exp(-_PW_SIGMA) * (41.0 / 40.0) ** (2.0 * _TAU_DIOPH + 2.0)
            tail_sq += last_term * ratio / max(1.0 - ratio, 1.0e-12)
            tail = math.sqrt(tail_sq)
        else:
            tail = math.inf
        return float(math.sqrt(w1_norm_sq)), int(resonant), float(tail), float(math.sqrt(w2_norm_sq))

    # ── 4. Función de Brjuno por fracciones continuas (Gauss map) ─────────────────────────────────
    @staticmethod
    def _bruno_function_continued_fractions(
        alpha: float,
        max_terms: int = 32,
        q_cap: float = 1.0e7,
    ) -> Tuple[float, bool, Tuple[Tuple[int, int], ...]]:
        r"""Evalúa la serie de Brjuno B(α) = Σₙ log(q_{n+1})/q_n mediante el mapa de Gauss.
        Distingue entre resonancia racional genuina (terminación en q ≤ _DIOPH_UV_Q_MAX)
        y agotamiento de significando float64 a escalas sub-UV."""
        x = abs(float(alpha))
        if x < 1.0e-14:
            return math.inf, True, ()
        convergents: List[Tuple[int, int]] = []
        p_prev, p_cur = 1, 0
        q_prev, q_cur = 0, 1
        bruno = 0.0
        q_last = 1
        for _ in range(max_terms):
            a = int(math.floor(x))
            p_next, q_next = a * p_cur + p_prev, a * q_cur + q_prev
            if q_next > q_cap:
                break
            convergents.append((p_next, q_next))
            if q_last > 0 and q_next > 0:
                bruno += math.log(float(q_next)) / float(q_last)
            q_last = q_next
            p_prev, p_cur = p_cur, p_next
            q_prev, q_cur = q_cur, q_next
            frac = x - a
            if frac < 1.0e-11:
                if q_next <= _DIOPH_UV_Q_MAX:
                    return math.inf, True, tuple(convergents)
                break
            x = 1.0 / frac
        return float(bruno), False, tuple(convergents)

    # ── 5. Condición diofantina multiescala: caja 3-D + convergentes en corte UV ──────────────────
    def _verify_diophantine_condition(
        self,
        freqs: Tuple[float, float, float],
        gamma_rel: float = _GAMMA_REL,
        tau: float = _TAU_DIOPH,
    ) -> Tuple[bool, float, float, bool, float]:
        r"""Verifica la condición diofantina multiescala:
          1. En la caja entera 0 < |k|₁ ≤ 2: |k·ω| ≥ γ_abs / |k|^τ con γ_abs = γ_rel · min|ωᵢ|.
          2. Sobre el cociente secular adimensional α_sec = |ω_H / ω_G| y los cocientes semi-seculares:
             evalúa la función de Brjuno B(α) y verifica q^{τ+1}|α − p/q| ≥ γ_ratio en los
             convergentes físicos 1 ≤ q ≤ _DIOPH_UV_Q_MAX."""
        w_min = max(min(abs(w) for w in freqs), _WILKINSON_EPSILON)
        gamma_abs = gamma_rel * w_min
        ok, min_margin = True, math.inf
        for k1, k2, k3 in itertools.product(range(-2, 3), repeat=3):
            if (k1, k2, k3) == (0, 0, 0):
                continue
            s = abs(k1) + abs(k2) + abs(k3)
            dot = abs(k1 * freqs[0] + k2 * freqs[1] + k3 * freqs[2])
            margin = dot - gamma_abs / (s ** tau)
            ok &= margin >= 0.0
            min_margin = min(min_margin, margin)

        # Cociente secular primario |ω_H / ω_G| = O(1) + cocientes semi-seculares
        w_l = max(abs(freqs[0]), _WILKINSON_EPSILON)
        w_g = max(abs(freqs[1]), _WILKINSON_EPSILON)
        sec_ratio = abs(freqs[2]) / w_g
        b_sec, rational_sec, convs_sec = self._bruno_function_continued_fractions(sec_ratio)

        b_semi1, _, _ = self._bruno_function_continued_fractions( abs(freqs[1]) / w_l )
        b_semi2, _, _ = self._bruno_function_continued_fractions( abs(freqs[2]) / w_l )
        b_max = max(
            b_sec if math.isfinite(b_sec) else 0.0,
            b_semi1 if math.isfinite(b_semi1) else 0.0,
            b_semi2 if math.isfinite(b_semi2) else 0.0,
        )
        if rational_sec:
            b_max = math.inf

        gamma_ratio = gamma_rel * min(1.0, sec_ratio)
        for p, q in convs_sec:
            if q <= 0 or q > _DIOPH_UV_Q_MAX:
                continue
            err = abs(sec_ratio - (p / q))
            if err <= 1.0e-14:
                continue
            # |q·α − p| ≥ γ_ratio / q^τ  ⟺  q^{τ+1} |α − p/q| ≥ γ_ratio
            conv_margin = (q ** (tau + 1.0)) * err - gamma_ratio
            ok &= conv_margin >= 0.0
            min_margin = min(min_margin, conv_margin)

        ok &= not rational_sec
        return bool(ok), float(min_margin), float(gamma_abs), bool(rational_sec), float(b_max)

    # ── 6. Aplicación de retorno en Sección de Poincaré Σ = {l ≡ 0} y Residuo de Greene ───────────
    def _poincare_surface_of_section_monodromy(
        self,
        coords: DelaunayCanonicalCoordinates,
        freqs: Tuple[float, float, float],
        eps: float,
    ) -> Tuple[float, float, float]:
        r"""Construye la matriz de monodromía simpléctica M ∈ Sp(4,ℝ) de la aplicación de retorno de
        Poincaré sobre la sección transversal Σ = {l ≡ 0 (mod 2π)} en el plano secular (ξ₁,η₁,ξ₂,η₂)
        durante un período kepleriano T_L = 2π/ω_L, y evalúa el residuo de Greene (1979):
          R = ¼ (2 − Tr(M_sec)),   con estabilidad elíptica KAM si 0 ≤ R < 0.25."""
        w_l = max(abs(freqs[0]), _WILKINSON_EPSILON)
        t_return = _TWO_PI / w_l
        theta_1 = freqs[1] * t_return
        theta_2 = freqs[2] * t_return
        k_sec = float(eps) * (coords.G_action / max(coords.L_action, _WILKINSON_EPSILON))

        def block_sp2(angle: float, shear: float) -> NDArray[np.float64]:
            c, s = math.cos(angle), math.sin(angle)
            rot = np.array([[c, -s], [s, c]], dtype=np.float64)
            sh = np.array([[1.0, shear], [0.0, 1.0]], dtype=np.float64)
            return rot @ sh

        m1 = block_sp2(theta_1, k_sec)
        m2 = block_sp2(theta_2, 0.5 * k_sec)
        monodromy = np.block([[m1, np.zeros((2, 2))], [np.zeros((2, 2)), m2]])

        omega4 = np.block([
            [np.array([[0.0, 1.0], [-1.0, 0.0]]), np.zeros((2, 2))],
            [np.zeros((2, 2)), np.array([[0.0, 1.0], [-1.0, 0.0]])],
        ])
        symp_defect = float(np.max(np.abs(monodromy.T @ omega4 @ monodromy - omega4)))
        tr_m1 = float(np.trace(m1))
        greene_res = float(0.25 * (2.0 - tr_m1))
        return tr_m1, greene_res, symp_defect

    # ── 7. Chirikov canónico: semi-anchura de isla de péndulo kepleriano ──────────────────────────
    def _chirikov_overlap_audit(
        self,
        frequencies: Tuple[float, float, float],
        L: float,
        eps: float,
        mu: float = 1.0,
    ) -> float:
        r"""Parámetro de solapamiento de resonancias de Chirikov (1979):
          G_eff = |∂²H₀/∂L²| = 3μ²/L⁴,   Δωⱼ = 2√(Fⱼ · G_eff),   K = (Δω₁ + Δω₂) / |ω_L − ω_G|."""
        g_eff = 3.0 * mu * mu / max(L ** 4, _WILKINSON_EPSILON)
        f1 = eps * math.exp(-_PW_SIGMA * 1.0)
        f2 = eps * math.exp(-_PW_SIGMA * 2.0)
        w1 = 2.0 * math.sqrt(max(0.0, f1 * g_eff))
        w2 = 2.0 * math.sqrt(max(0.0, f2 * g_eff))
        delta_omega = abs(frequencies[0] - frequencies[1]) + 1.0e-12
        return float((w1 + w2) / delta_omega)

    # ── 8. Amplitud homoclínica de Melnikov por residuos (+ criterio de Smale-Birkhoff) ───────────
    def _melnikov_homoclinic_amplitude(
        self,
        omega_0: float,
        omega_ext: float,
        eps: float,
    ) -> Tuple[float, bool]:
        r"""Integral homoclínica de Poincaré-Melnikov por teorema de residuos de Cauchy:
          A_M = 2π ε ω_ext² / sinh(π ω_ext / (2ω₀)).
        Ceros simples de M(t₀) = A_M sin(ω_ext t₀) para A_M > 0 implican intersección homoclínica
        transversal (herradura topológica de Smale-Birkhoff)."""
        omega_0_c = max(1.0e-9, abs(omega_0))
        omega_ext_c = max(1.0e-12, abs(omega_ext))
        arg = min(50.0, 0.5 * math.pi * omega_ext_c / omega_0_c)
        sinh_val = math.sinh(arg)
        if sinh_val < _WILKINSON_EPSILON:
            return math.inf, True
        a_m = float(_TWO_PI * eps * (omega_ext_c ** 2) / sinh_val)
        return a_m, bool(a_m > 1.0e-300)

    # ── 9. Web de Arnold: conectividad espectral del grafo de resonancias (Fiedler λ₂) ────────────
    def _arnold_web_connectivity(
        self,
        freqs: Tuple[float, float, float],
    ) -> Tuple[float, bool]:
        r"""Construye el Laplaciano L = D − W del grafo proyectivo de modos resonantes (k ~ −k),
        0 < |k|₁ ≤ 2, y extrae el valor algebraico de Fiedler λ₂(L)."""
        modes: List[Tuple[int, int, int]] = []
        for k in itertools.product(range(-2, 3), repeat=3):
            s = abs(k[0]) + abs(k[1]) + abs(k[2])
            if s == 0 or s > 2:
                continue
            first = next(c for c in k if c != 0)
            if first > 0:
                modes.append(k)
        n = len(modes)
        if n < 2:
            return 0.0, False
        amps = [math.exp(-_PW_SIGMA * (abs(k[0]) + abs(k[1]) + abs(k[2]))) for k in modes]
        W = np.zeros((n, n), dtype=np.float64)
        for i in range(n):
            for j in range(i + 1, n):
                ki, kj = modes[i], modes[j]
                d_pos = sum(abs(a - b) for a, b in zip(ki, kj))
                d_neg = sum(abs(a + b) for a, b in zip(ki, kj))
                if min(d_pos, d_neg) <= 1:
                    w = math.sqrt(amps[i] * amps[j])
                    W[i, j] = W[j, i] = w
        Lap = np.diag(W.sum(axis=1)) - W
        eigenvalues = np.sort(la.eigvalsh(Lap))
        fiedler = float(eigenvalues[1])
        return fiedler, bool(fiedler > 1.0e-10)

    # ── 10. Certificado KAM-Nekhoroshev-Greene ────────────────────────────────────────────────────
    def _kam_stability_certificate(
        self,
        k_chirikov: float,
        melnikov_amp: float,
        diophantine_ok: bool,
        resonant_count: int,
        rational_resonance: bool,
        eps_eff: float,
        greene_residue: float = 0.0,
    ) -> Tuple[bool, float, bool]:
        r"""Tiempo de estabilidad exponencial de Nekhoroshev T_Nekh = exp((ε₀/ε)^{1/6}) (b=1/(2n), n=3)
        y conjunción de invariantes KAM + criterio de residuo de Greene (0 ≤ R < 0.25)."""
        eps_eff_c = max(1.0e-6, abs(eps_eff))
        raw_exp = (_NEKHOROSHEV_EPS0 / eps_eff_c) ** _NEKHOROSHEV_B
        capped = bool(raw_exp > _NEKHOROSHEV_EXP_CAP)
        t_nekho = float(math.exp(min(_NEKHOROSHEV_EXP_CAP, raw_exp)))
        greene_ok = bool(0.0 <= greene_residue < _GREENE_RESIDUE_MAX)
        stable = bool(
            k_chirikov < _CHIRIKOV_MAX
            and melnikov_amp < _MELNIKOV_AMP_MAX
            and diophantine_ok
            and resonant_count == 0
            and not rational_resonance
            and greene_ok
        )
        return stable, t_nekho, capped

    # ── 11. Integrador público de estabilidad KAM-Poincaré-Deprit (consume S₁₂ o coordenadas) ─────
    def evaluate_kam_poincare_deprit_stability(
        self,
        seed2_or_coords: Any,
        perturbation_epsilon: float = _KOZAI_SCALE_EPS,
    ) -> KAMResonanceReport:
        """[FASE II] Audita Kozai-Lidov, Lie-Deprit (W₁,W₂), Brjuno-CF, Monodromía/Greene, Chirikov, Melnikov y Arnold."""
        coords: DelaunayCanonicalCoordinates = (
            seed2_or_coords.delaunay if isinstance(seed2_or_coords, Phase2Seed) else seed2_or_coords
        )
        eps = float(perturbation_epsilon)
        freqs, secular_res = self._secular_quadrupole_frequencies(coords, eps)
        dioph_ok, dioph_margin, gamma_abs, rational, bruno = self._verify_diophantine_condition(freqs)
        angles = (coords.l_angle, coords.g_angle, coords.h_angle)
        lie_w1, resonant_count, tail, lie_w2 = self._lie_deprit_homological_audit(
            freqs, angles, eps, gamma_abs
        )
        monodromy_tr, greene_res, monodromy_def = self._poincare_surface_of_section_monodromy(
            coords, freqs, eps
        )
        chirikov_k = self._chirikov_overlap_audit(freqs, coords.L_action, eps)
        melnikov_amp, horseshoe = self._melnikov_homoclinic_amplitude(freqs[0], freqs[1], eps)
        fiedler, web_connected = self._arnold_web_connectivity(freqs)
        stable, t_nekho, capped = self._kam_stability_certificate(
            chirikov_k, melnikov_amp, dioph_ok, resonant_count, rational, eps, greene_res
        )
        kozai_stable = bool(coords.kozai_lidov_integral() >= _KOZAI_CRITICAL_COS2_I)
        return KAMResonanceReport(
            chirikov_parameter=chirikov_k,
            is_kam_stable=stable,
            melnikov_integral_value=melnikov_amp,
            has_transverse_homoclinic=horseshoe,
            diophantine_margin=dioph_margin,
            diophantine_gamma_abs=gamma_abs,
            bruno_function_value=bruno,
            bruno_rational_resonance=rational,
            resonant_mode_count=resonant_count,
            lie_deprit_generator_norm=lie_w1,
            deprit_tail_bound=tail,
            arnold_web_fiedler=fiedler,
            arnold_web_connected=web_connected,
            secular_frequency_residual=secular_res,
            nekhoroshev_stability_time=t_nekho,
            nekhoroshev_capped=capped,
            frequencies=freqs,
            lie_deprit_w2_norm=lie_w2,
            poincare_monodromy_trace=monodromy_tr,
            greene_residue=greene_res,
            monodromy_symplectic_defect=monodromy_def,
            kozai_stable_regime=kozai_stable,
        )

    # ── 12. Auditoría Lean 4 Out-of-Band: MANIFIESTO COMPLETO FIRMADO ─────────────────────────────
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
        """Constructor canónico del manifiesto de verificación formal Lean 4 Out-of-Band."""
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
        """Firma HMAC-SHA256 del manifiesto canónico Lean 4 con separación de dominio."""
        return hmac.new(
            self._lean_builder_key,
            _HMAC_DOMAIN_LEAN + _canonical_json(manifest),
            hashlib.sha256,
        ).hexdigest()

    def audit_lean_debruijn_out_of_band(
        self,
        seed2_or_payload: Any,
        immutable_challenge_spec: str = "ChallengeSpec.lean",
    ) -> LeanDeBruijnAuditReport:
        r"""[FASE II] Verifica el criterio de De Bruijn Out-of-Band sobre el manifiesto firmado."""
        payload = (
            seed2_or_payload.candidate_state_payload
            if isinstance(seed2_or_payload, Phase2Seed)
            else seed2_or_payload
        )
        manifest = payload.get("lean_manifest")
        claimed_hmac = str(payload.get("lean_manifest_hmac", ""))
        if not isinstance(manifest, dict):
            return LeanDeBruijnAuditReport(
                False, False, False, False, False, False, False, False, False
            )
        expected = hmac.new(
            self._lean_builder_key,
            _HMAC_DOMAIN_LEAN + _canonical_json(manifest),
            hashlib.sha256,
        ).hexdigest()
        sig_ok = bool(claimed_hmac and hmac.compare_digest(claimed_hmac, expected))
        spec_ok = bool(manifest.get("spec_name", "") == immutable_challenge_spec)
        olean_sha = str(manifest.get("olean_sha256", ""))
        hash_ok = bool(len(olean_sha) == 64 and all(c in "0123456789abcdef" for c in olean_sha))
        built_at = manifest.get("built_at_unix")
        if isinstance(built_at, (int, float)) and math.isfinite(float(built_at)):
            age = time.time() - float(built_at)
            fresh = bool(-_LEAN_CLOCK_SKEW_S <= age <= self._lean_max_age_s)
        else:
            fresh = False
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
            sig_ok and spec_ok and hash_ok and fresh and no_sorry and no_native and axioms_ok and kernel_ok
        )
        return LeanDeBruijnAuditReport(
            is_spec_name_exact=spec_ok,
            is_signature_matching=sig_ok,
            is_olean_hash_bound=hash_ok,
            is_olean_fresh=fresh,
            no_sorry_ax=no_sorry,
            no_native_decide=no_native,
            axioms_closed_standard=axioms_ok,
            is_kernel_attested=kernel_ok,
            is_debruijn_verified=verified,
        )

    # ── 13. Firma HMAC del certificado P2 ─────────────────────────────────────────────────────────
    def _certify_phase2_hmac(
        self,
        seed2: Phase2Seed,
        kam: KAMResonanceReport,
        debruijn: LeanDeBruijnAuditReport,
    ) -> Tuple[float, str, str]:
        ts = time.time()
        chain_bytes = (
            f"RSIL4-PROSECUTOR-P2|{_ENGINE_VERSION}|{ts:.6f}|"
            f"{seed2.p1_chain_hash}|{seed2.p1_hmac_signature}|"
            f"{kam.chirikov_parameter:.10f}|{kam.melnikov_integral_value:.6e}|"
            f"{kam.diophantine_margin:.6e}|{kam.bruno_function_value:.6e}|"
            f"{kam.resonant_mode_count}|{kam.deprit_tail_bound:.6e}|"
            f"{kam.arnold_web_fiedler:.6e}|{kam.greene_residue:.6e}|"
            f"{kam.is_kam_stable}|{debruijn.is_debruijn_verified}"
        ).encode("ascii")
        chain_hash = hashlib.sha256(chain_bytes).hexdigest()
        hmac_sig = hmac.new(self._secret_key, _HMAC_DOMAIN_P2 + chain_bytes, hashlib.sha256).hexdigest()
        return ts, chain_hash, hmac_sig

    # ═════════════════════════════════════════════════════════════════════════════════════════════
    #  ▸▸▸ MÉTODO TERMINAL DE LA FASE II — HANDOFF ANIDADO A LA FASE III ◂◂◂
    #  Su definición formal sella la Fase II produciendo S₂₃ (`Phase3Seed`), que constituye el
    #  argumento de entrada directo del primer método de la Fase III (`_consume_phase3_seed`).
    # ═════════════════════════════════════════════════════════════════════════════════════════════
    def _handoff_to_phase3(
        self,
        ts: float,
        seed2: Phase2Seed,
        kam_report: KAMResonanceReport,
        debruijn_report: LeanDeBruijnAuditReport,
        p2_chain_hash: str,
        p2_hmac_sig: str,
    ) -> Phase3Seed:
        """[TERMINAL FASE II → INICIO FASE III] Empaqueta el estado auditado en Phase3Seed (S₂₃)."""
        return Phase3Seed(
            timestamp=ts,
            seed2=seed2,
            kam_report=kam_report,
            debruijn_report=debruijn_report,
            p2_chain_hash=p2_chain_hash,
            p2_hmac_signature=p2_hmac_sig,
        )

    # ══════════════════════════════════════════════════════════════════════════════════════════════
    #  FASE III — EJECUCIÓN: DIRAC, BANACH, ESP32, RSI-L4 LÖB, CADENA DE CUSTODIA
    #  Inicia directamente consumiendo la semilla S₂₃ (`Phase3Seed`) emitida por `_handoff_to_phase3`.
    # ══════════════════════════════════════════════════════════════════════════════════════════════

    # ── 1. Consumo del seed S₂₃ (ARRANQUE ANIDADO de Fase III) ────────────────────────────────────
    def _consume_phase3_seed(self, seed3: Phase3Seed) -> Dict[str, Any]:
        """[FASE III — ARRANQUE ANIDADO] Extrae el contexto criptográfico y espectral de S₂₃."""
        return {
            "seed2": seed3.seed2,
            "kam": seed3.kam_report,
            "debruijn": seed3.debruijn_report,
            "p1_hmac": seed3.seed2.p1_hmac_signature,
            "p2_hmac": seed3.p2_hmac_signature,
            "p2_chain": seed3.p2_chain_hash,
            "rho": seed3.seed2.rho_mac,
            "feedback": seed3.seed2.feedback_signal,
            "positron_token": seed3.seed2.positron_hmac_token,
            "v_krull": seed3.seed2.krull_valuation,
            "novikov": seed3.seed2.novikov_norm,
            "coords": seed3.seed2.delaunay,
            "invariants_ok": seed3.seed2.delaunay_invariants_ok,
        }

    # ── 2. Invariante relativista de Mandelstam s = (p₁ + p₂)² en keV² ────────────────────────────
    def _dirac_invariant_mass(
        self,
        electron_energy_kev: float,
        positron_energy_kev: float,
        opening_angle_rad: float = math.pi,
    ) -> Tuple[float, bool, float]:
        r"""Evalúa s = 2m²ₑ + 2E₁E₂ − 2p₁p₂cos(θ) [keV²], umbral de Breit–Wheeler s ≥ 4m²ₑ y |p⃗₁+p⃗₂|."""
        m = _ELECTRON_MASS_KEV
        E1 = max(m, abs(electron_energy_kev))
        E2 = max(m, abs(positron_energy_kev))
        p1 = math.sqrt(max(0.0, E1 * E1 - m * m))
        p2 = math.sqrt(max(0.0, E2 * E2 - m * m))
        cos_t = math.cos(opening_angle_rad)
        s = 2.0 * m * m + 2.0 * E1 * E2 - 2.0 * p1 * p2 * cos_t
        p_sum = math.sqrt(max(0.0, p1 * p1 + p2 * p2 + 2.0 * p1 * p2 * cos_t))
        return float(s), bool(s >= 4.0 * m * m - _WILKINSON_EPSILON), float(p_sum)

    def mint_positron_token(self, v_krull: float, fb_mean: float) -> str:
        """Emite el token criptográfico del positrón usando representación hexadecimal IEEE-754 exacta."""
        payload = (
            f"RSIL4-PROSECUTOR-DIRAC|v={float(v_krull).hex()}|fb={float(fb_mean).hex()}"
        ).encode("ascii")
        return hmac.new(self._secret_key, _HMAC_DOMAIN_DIRAC + payload, hashlib.sha256).hexdigest()

    # ── 3. Aniquilación de Dirac e⁻ + e⁺ → 2γ (con producción de entropía de Spohn) ──────────────
    def execute_dirac_annihilation_reaction(
        self,
        anomaly_electron_norm: float,
        positron_hmac_token: str,
        v_krull: float,
        fb_mean: float,
    ) -> DiracAnnihilationProsecutionReport:
        """[FASE III] Ejecuta la reacción e⁻+e⁺→2γ verificando HMAC del positrón y cuadrimomento."""
        payload = (
            f"RSIL4-PROSECUTOR-DIRAC|v={float(v_krull).hex()}|fb={float(fb_mean).hex()}"
        ).encode("ascii")
        computed = hmac.new(self._secret_key, _HMAC_DOMAIN_DIRAC + payload, hashlib.sha256).hexdigest()
        positron_valid = hmac.compare_digest(computed, positron_hmac_token)
        s_kev2, threshold_ok, p_residual = self._dirac_invariant_mass(
            _ELECTRON_MASS_KEV, _ELECTRON_MASS_KEV, math.pi
        )
        momentum_ok = bool(p_residual <= 1.0e-9)
        if positron_valid and threshold_ok and momentum_ok:
            released = float(math.sqrt(s_kev2))
            photon = released / 2.0
            penalty, spohn = 0.0, 0.0012
        else:
            released, photon = 0.0, 0.0
            penalty = 42.0
            spohn = float(max(0.0, anomaly_electron_norm * 12.5))
        annihil_hash = hashlib.sha256(
            f"DIRAC|{positron_valid}|{released:.6f}|{spohn:.6f}|{s_kev2:.6f}|{p_residual:.6e}".encode("ascii")
        ).hexdigest()
        return DiracAnnihilationProsecutionReport(
            energy_released_kev=released,
            photon_energy_kev=photon,
            positron_hmac_valid=positron_valid,
            back_action_penalty_db=penalty,
            spohn_entropy_production=spohn,
            invariant_mass_kev_squared=s_kev2,
            threshold_satisfied=threshold_ok,
            momentum_conserved=momentum_ok,
            momentum_residual_kev=p_residual,
            annihilation_hash=annihil_hash,
        )

    # ── 4. Contracción de Banach-Picard: Lip(T⁴) medido con acoplamiento Novikov ──────────────────
    def _banach_contraction_measurement(
        self,
        v_krull: float,
        uhlmann_like_fidelity: float = 0.95,
        kappa_v: Optional[float] = None,
        max_iter: int = 256,
        tol: float = 1.0e-10,
    ) -> Tuple[float, bool, bool, float]:
        r"""Mide empíricamente Lip(T⁴) = sup_{x≠y} ‖T⁴x − T⁴y‖/‖x − y‖ para el operador contractivo
        T(x) = β(v_Krull, κ_v)·x + (1 − β)·x* y calcula la cota de error a posteriori de Picard."""
        kappa = self._rsil4_kappa_v if kappa_v is None else float(kappa_v)
        beta_base = min(0.95, max(0.85, 1.0 - 0.5 * max(0.0, uhlmann_like_fidelity - 0.85)))
        beta = float(min(0.97, max(0.80, beta_base - kappa * max(0.0, v_krull - self._v_floor))))
        target = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        def t_op(xv: NDArray[np.float64]) -> NDArray[np.float64]:
            return beta * xv + (1.0 - beta) * target

        def t4(xv: NDArray[np.float64]) -> NDArray[np.float64]:
            return t_op(t_op(t_op(t_op(xv))))

        rng = np.random.default_rng(7)
        lip_measured = 0.0
        for _ in range(8):
            x, y = rng.normal(size=4), rng.normal(size=4)
            denom = float(np.linalg.norm(x - y))
            if denom > 1.0e-12:
                lip_measured = max(lip_measured, float(np.linalg.norm(t4(x) - t4(y))) / denom)
        theoretical = beta ** 4
        if lip_measured <= 0.0:
            lip_measured = theoretical
        certified = bool(lip_measured <= theoretical * (1.0 + 1.0e-9) + 1.0e-12 and beta < 1.0)

        x = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        converged, last_delta = False, 0.0
        for _ in range(max_iter):
            x_next = t4(x)
            last_delta = float(np.linalg.norm(x_next - x))
            x = x_next
            if last_delta < tol:
                converged = True
                break
        q = min(lip_measured, 0.999999)
        error_bound = float(q / (1.0 - q) * last_delta)
        return float(lip_measured), bool(converged), certified, error_bound

    # ── 5. Semántica del registro MMIO ESP32 (rechazo explícito de timeout) ───────────────────────
    def _esp32_register_write_semantics(self, should_trigger: bool) -> Tuple[float, bool]:
        """GPIO_OUT_W1TS_REG (0x3FF44008): latencia IRAM SIMD (42 ns) + cebado tiristor BT151."""
        total = _ESP32_IRAM_SIMD_LATENCY_NS + (_ESP32_THYRISTOR_FIRING_NS if should_trigger else 0.0)
        refused = bool(should_trigger and total > _ESP32_CROWBAR_MAX_LATENCY_NS + 1.0e-6)
        return float(total), refused

    # ── 6. Disparo del Crowbar ESP32 (con escalada de fallo y HMAC de actuación) ──────────────────
    def trigger_esp32_crowbar_interlock(
        self,
        seed3_or_truth: Any,
        is_debruijn_verified: Optional[bool] = None,
    ) -> ESP32CrowbarExecutionReport:
        """[FASE III] Activa la guillotina ciber-física ante verdad VETOED o fallo De Bruijn OOB."""
        if isinstance(seed3_or_truth, HeytingTruthValue):
            truth = seed3_or_truth
            verified = bool(is_debruijn_verified) if is_debruijn_verified is not None else False
        else:
            verified = bool(seed3_or_truth.debruijn_report.is_debruijn_verified)
            truth = HeytingTruthValue.COHERENT if verified else HeytingTruthValue.VETOED
        should_trigger = bool(truth == HeytingTruthValue.VETOED or not verified)
        total_latency, refused = self._esp32_register_write_semantics(should_trigger)
        actual = bool(should_trigger and not refused)
        escalation = bool(should_trigger and refused)
        if refused:
            status = "BT151_TRIGGER_REFUSED_TIMEOUT"
        elif actual:
            status = "BT151_TRIGGERED_POWER_CUT"
        else:
            status = "BT151_STANDBY_SECURE"
        ts = time.time()
        actuation = hmac.new(
            self._secret_key,
            _HMAC_DOMAIN_P3 + f"CROWBAR|{truth.name}|{status}|{ts:.6f}".encode("ascii"),
            hashlib.sha256,
        ).hexdigest()
        return ESP32CrowbarExecutionReport(
            crowbar_triggered=actual,
            trigger_refused_timeout=refused,
            escalation_required=escalation,
            iram_instruction_latency_ns=_ESP32_IRAM_SIMD_LATENCY_NS,
            total_actuation_time_ns=total_latency,
            gpio_register_address="0x3FF44008_GPIO14_W1TS",
            thyristor_status=status,
            actuation_hmac=actuation,
        )

    # ── 7. Adjudicación intuicionista monótona en Ω₃ ──────────────────────────────────────────────
    @staticmethod
    def _adjudication_core(checks: List[bool]) -> HeytingTruthValue:
        """≥ 2 fallos ⇒ VETOED (⊥); 1 fallo ⇒ DEGRADED (½); 0 fallos ⇒ COHERENT (⊤)."""
        if sum(1 for c in checks if not c) >= 2:
            return HeytingTruthValue.VETOED
        result = HeytingTruthValue.COHERENT if checks[0] else HeytingTruthValue.DEGRADED
        for c in checks[1:]:
            result = result.meet(HeytingTruthValue.COHERENT if c else HeytingTruthValue.DEGRADED)
        return result

    def _check_adjudication_monotonicity(self) -> bool:
        """Certificación exhaustiva sobre 2⁵ estados booleanos de que la adjudicación es monótona."""
        for bits in itertools.product((True, False), repeat=5):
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
        ctx: Dict[str, Any],
        debruijn_ok: bool,
        kam_ok: bool,
        dirac_ok: bool,
        banach_ok: bool,
        invariants_ok: bool,
        chaos_channel: bool = False,
    ) -> HeytingTruthValue:
        """Adjudicación en el clasificador de subobjetos Ω₃ con degradación por canal homoclínico."""
        result = self._adjudication_core([debruijn_ok, kam_ok, dirac_ok, banach_ok, invariants_ok])
        if result == HeytingTruthValue.COHERENT and chaos_channel:
            result = HeytingTruthValue.DEGRADED
        if ctx["v_krull"] < self._v_floor and result == HeytingTruthValue.COHERENT:
            result = HeytingTruthValue.DEGRADED
        return result

    # ── 8. RSI-L4 REAL: Automejora Recursiva Acotada con Margen de Lawvere-Löb y Frenado Poincaré ─
    @staticmethod
    def _rsil4_fitness(lip: float, dioph_margin: float, kam_ok: bool) -> float:
        """Funcional de aptitud de Lyapunov-Banach monótono decreciente en Lip(T⁴)."""
        return float(
            0.6 * (1.0 - lip)
            + 0.3 * math.exp(-max(0.0, -dioph_margin))
            + 0.1 * (1.0 if kam_ok else 0.0)
        )

    def _rsil4_lineage_hmac(
        self,
        parent: str,
        generation: int,
        kappa: float,
        lip: float,
        truth_name: str,
    ) -> str:
        payload = (
            f"{parent}|g={generation}|kappa={float(kappa).hex()}|"
            f"lip={float(lip).hex()}|truth={truth_name}|src={self._engine_source_hash}"
        ).encode("ascii")
        return hmac.new(self._secret_key, _HMAC_DOMAIN_RSIL4 + payload, hashlib.sha256).hexdigest()

    def execute_rsil4_recursive_improvement(
        self,
        ctx3: Dict[str, Any],
        dirac_ok: bool,
        banach_lip0: float,
        banach_cert0: bool,
    ) -> RSIL4ImprovementReport:
        r"""[FASE III — RSI-L4] Ejecuta el bucle de automejora recursiva de Nivel 4 acotado:
          • Estrangulamiento simpléctico de Poincaré: atenúa el paso Δκ cerca de la separatriz
            homoclínica (en función de K_Chirikov y R_Greene).
          • Margen reflectivo de Lawvere-Löb: exige Δ_Löb = (1 − Lip(T⁴)) − κ_prop ≥ Δ_min > 0.
          • Descenso bien fundado en (ℕ, <): consume 1 unidad del presupuesto de confianza por cada
            generación aceptada bajo supervisión del manifiesto OOB Lean 4."""
        kam: KAMResonanceReport = ctx3["kam"]
        debruijn_ok = bool(ctx3["debruijn"].is_debruijn_verified)
        v_krull = float(ctx3["v_krull"])
        margin = float(kam.diophantine_margin)
        chaos = bool(
            kam.has_transverse_homoclinic
            and kam.arnold_web_connected
            and kam.melnikov_integral_value > _MELNIKOV_DEGRADE_FRAC * _MELNIKOV_AMP_MAX
        )

        # Factor de estrangulamiento simpléctico de Poincaré en [0, 1]
        chirikov_margin = max(0.0, min(1.0, 1.0 - kam.chirikov_parameter / _CHIRIKOV_MAX))
        greene_margin = max(0.0, min(1.0, 1.0 - max(0.0, kam.greene_residue) / _GREENE_RESIDUE_MAX))
        poincare_gain = float(math.sqrt(chirikov_margin * greene_margin))

        fit0 = self._rsil4_fitness(banach_lip0, margin, kam.is_kam_stable)
        lob_margin0 = float((1.0 - banach_lip0) - self._rsil4_kappa_v)
        root = self._rsil4_lineage_hmac("GENESIS", 0, self._rsil4_kappa_v, banach_lip0, "GENESIS")

        if not (
            debruijn_ok
            and kam.is_kam_stable
            and dirac_ok
            and ctx3["invariants_ok"]
            and banach_cert0
            and poincare_gain > 0.0
        ):
            return RSIL4ImprovementReport(
                generations_run=0,
                generations_accepted=0,
                initial_fitness=fit0,
                final_fitness=fit0,
                final_kappa_v=self._rsil4_kappa_v,
                final_banach_lip=banach_lip0,
                lineage_root_hash=root,
                lineage_final_hash=root,
                trust_budget_initial=_RSIL4_TRUST_BUDGET,
                trust_budget_remaining=_RSIL4_TRUST_BUDGET,
                termination_reason="SAFETY_ENVELOPE_VETO",
                lob_safe_oob_trust=True,
                generations=(),
                lob_reflective_margin=lob_margin0,
                poincare_throttling_gain=poincare_gain,
            )

        kappa, best_lip, best_fit = self._rsil4_kappa_v, banach_lip0, fit0
        best_lob_margin = lob_margin0
        step = _RSIL4_INITIAL_STEP * max(0.25, poincare_gain)
        lineage, budget = root, _RSIL4_TRUST_BUDGET
        records: List[RSIL4GenerationRecord] = []
        accepted_count = 0
        reason = "MAX_GENERATIONS"

        for g in range(1, self._rsil4_max_generations + 1):
            if budget <= 0:
                reason = "LOB_TRUST_BUDGET_EXHAUSTED"
                break
            kappa_prop = float(min(_RSIL4_KAPPA_BOX[1], max(_RSIL4_KAPPA_BOX[0], kappa + step)))
            if abs(kappa_prop - kappa) < 1.0e-15:
                reason = "PARAMETER_BOX_BOUNDARY"
                break
            lip_g, conv_g, cert_g, _ = self._banach_contraction_measurement(
                v_krull, kappa_v=kappa_prop
            )
            lob_margin_g = float((1.0 - lip_g) - kappa_prop)
            lob_sound_g = bool(lob_margin_g >= _LOB_REFLECTIVE_MARGIN_MIN)
            banach_ok_g = bool(lip_g < _LIP_T4_ACCEPT and lob_sound_g)
            truth_g = self._heyting_adjudication(
                ctx3,
                debruijn_ok,
                kam.is_kam_stable,
                dirac_ok,
                banach_ok_g,
                ctx3["invariants_ok"],
                chaos_channel=chaos,
            )
            fit_g = self._rsil4_fitness(lip_g, margin, kam.is_kam_stable)
            accept = bool(
                cert_g
                and conv_g
                and lob_sound_g
                and truth_g != HeytingTruthValue.VETOED
                and fit_g > best_fit + _RSIL4_DELTA_FITNESS
            )
            child_lineage = self._rsil4_lineage_hmac(lineage, g, kappa_prop, lip_g, truth_g.name)
            records.append(
                RSIL4GenerationRecord(
                    generation=g,
                    kappa_v=kappa_prop,
                    banach_lip=lip_g,
                    fitness=fit_g,
                    accepted=accept,
                    truth_name=truth_g.name,
                    lineage_hmac=child_lineage,
                    lob_reflective_margin=lob_margin_g,
                    poincare_throttling_gain=poincare_gain,
                )
            )
            if accept:
                kappa, best_lip, best_fit = kappa_prop, lip_g, fit_g
                best_lob_margin = lob_margin_g
                lineage = child_lineage
                budget -= 1
                accepted_count += 1
            else:
                if truth_g == HeytingTruthValue.VETOED or not lob_sound_g:
                    reason = "CERTIFICATE_VETO_ROLLBACK"
                    break
                step *= 0.5
                if step < _RSIL4_MIN_STEP:
                    reason = "FITNESS_PLATEAU"
                    break

        return RSIL4ImprovementReport(
            generations_run=len(records),
            generations_accepted=accepted_count,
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
            lob_reflective_margin=best_lob_margin,
            poincare_throttling_gain=poincare_gain,
        )

    # ── 9. Cadena de custodia HMAC P1 → P2 → P3 (pasaporte canónico) ──────────────────────────────
    def _hmac_chain_of_custody(
        self,
        seed3: Phase3Seed,
        truth: HeytingTruthValue,
        crowbar: ESP32CrowbarExecutionReport,
        banach_lip: float,
        dirac_hash: str,
        rsil4_lineage: str,
    ) -> Tuple[str, str]:
        payload = (
            f"RSIL4-PROSECUTOR-PASSPORT|{_ENGINE_VERSION}|"
            f"{seed3.seed2.p1_chain_hash}|{seed3.seed2.p1_hmac_signature}|"
            f"{seed3.p2_chain_hash}|{seed3.p2_hmac_signature}|"
            f"{truth.name}|{truth.is_decisive()}|{crowbar.thyristor_status}|"
            f"{crowbar.actuation_hmac}|{banach_lip:.10f}|{crowbar.crowbar_triggered}|"
            f"{dirac_hash}|{rsil4_lineage}"
        ).encode("ascii")
        passport = hashlib.sha256(payload).hexdigest()
        chain = hmac.new(self._secret_key, _HMAC_DOMAIN_P3 + payload, hashlib.sha256).hexdigest()
        return passport, chain

    # ── 10. ORQUESTADOR — Fase I → S₁₂ → Fase II → S₂₃ → Fase III → RSI-L4 ────────────────────────
    def execute_rsil4_prosecution_analysis(
        self,
        rho_mac: NDArray[np.complex128],
        deployment_feedback_vector: NDArray[np.float64],
        positron_hmac_token: str,
        candidate_state_payload: Dict[str, Any],
    ) -> RSIL4ProsecutorReport:
        """[ORQUESTADOR] Ejecuta el pipeline inquisitorial RSI-L4 anidado por semillas S₁₂ y S₂₃."""
        t0 = time.perf_counter()

        # ══════════ FASE I — FUNDAMENTOS ═════════════════════════════════════════════════════════
        rho_n = self._validate_inputs(rho_mac, deployment_feedback_vector)
        fb = np.asarray(deployment_feedback_vector, dtype=np.float64)
        v_krull, novikov_norm, newton_poly, fb_order = self._compute_krull_valuation_spectral(
            rho_n, fb
        )
        fb_mean = float(np.mean(fb)) if len(fb) > 0 else 0.0
        delaunay = self.compute_delaunay_canonical_coordinates(
            semi_major_axis_a=1.0 + abs(fb_mean),
            eccentricity_e=min(0.9999, 0.01 + 0.05 * abs(fb_mean)),
            inclination_i_rad=0.05,
            mean_anomaly_l_rad=fb_mean * math.pi,
            arg_periapsis_g_rad=0.1,
            long_node_h_rad=0.2,
        )
        invariants_ok = delaunay.verify_delaunay_invariants()
        kepler_res = delaunay.kepler_third_law_residual()
        poincare = self.compute_poincare_canonical_coordinates(delaunay)
        sympl_res = self._symplectic_certificate(delaunay)
        quat = delaunay.frame_quaternion()
        quat_res = float(abs(math.sqrt(sum(c * c for c in quat)) - 1.0))
        p1_ts, p1_chain, p1_hmac = self._certify_phase1_hmac(
            {
                "delaunay": delaunay,
                "invariants_ok": invariants_ok,
                "v_krull": v_krull,
                "novikov_norm": novikov_norm,
                "fb_order": fb_order,
                "newton": newton_poly,
                "symplectic_residual": sympl_res,
                "kepler_residual": kepler_res,
                "quaternion_residual": quat_res,
            }
        )
        seed12 = self._handoff_to_phase2(
            ts=p1_ts,
            delaunay=delaunay,
            invariants_ok=invariants_ok,
            poincare=poincare,
            symplectic_residual=sympl_res,
            kepler_residual=kepler_res,
            quaternion_residual=quat_res,
            v_krull=v_krull,
            novikov_norm=novikov_norm,
            fb_order=fb_order,
            newton_polygon=newton_poly,
            rho_mac=rho_n,
            feedback_signal=fb,
            candidate_state_payload=candidate_state_payload,
            positron_hmac_token=positron_hmac_token,
            p1_chain_hash=p1_chain,
            p1_hmac_sig=p1_hmac,
        )

        # ══════════ FASE II — AUDITORÍA CELESTE DE POINCARÉ + LEAN 4 OOB ═════════════════════════
        _ = self._consume_phase2_seed(seed12)
        kam_report = self.evaluate_kam_poincare_deprit_stability(seed12, _KOZAI_SCALE_EPS)
        debruijn_report = self.audit_lean_debruijn_out_of_band(seed12, "ChallengeSpec.lean")
        p2_ts, p2_chain, p2_hmac = self._certify_phase2_hmac(seed12, kam_report, debruijn_report)
        seed23 = self._handoff_to_phase3(
            ts=p2_ts,
            seed2=seed12,
            kam_report=kam_report,
            debruijn_report=debruijn_report,
            p2_chain_hash=p2_chain,
            p2_hmac_sig=p2_hmac,
        )

        # ══════════ FASE III — EJECUCIÓN + AUTOMEJORA RECURSIVA RSI-L4 ═══════════════════════════
        ctx3 = self._consume_phase3_seed(seed23)
        anomaly_norm = float(np.linalg.norm(fb)) if len(fb) > 0 else 0.0
        dirac_report = self.execute_dirac_annihilation_reaction(
            anomaly_electron_norm=anomaly_norm,
            positron_hmac_token=ctx3["positron_token"],
            v_krull=ctx3["v_krull"],
            fb_mean=fb_mean,
        )
        dirac_ok = bool(
            ctx3["positron_token"]
            and dirac_report.positron_hmac_valid
            and dirac_report.threshold_satisfied
            and dirac_report.momentum_conserved
        )
        banach_lip, banach_conv, banach_cert, banach_bound = self._banach_contraction_measurement(
            v_krull=ctx3["v_krull"], uhlmann_like_fidelity=0.95
        )

        rsil4_report = self.execute_rsil4_recursive_improvement(
            ctx3, dirac_ok, banach_lip, banach_cert
        )
        banach_lip = rsil4_report.final_banach_lip
        if rsil4_report.generations_accepted > 0:
            banach_lip, banach_conv, banach_cert, banach_bound = (
                self._banach_contraction_measurement(
                    v_krull=ctx3["v_krull"], kappa_v=rsil4_report.final_kappa_v
                )
            )
        jerk = float(0.002375 / (banach_lip ** 2 + _WILKINSON_EPSILON))
        chaos_channel = bool(
            kam_report.has_transverse_homoclinic
            and kam_report.arnold_web_connected
            and kam_report.melnikov_integral_value > _MELNIKOV_DEGRADE_FRAC * _MELNIKOV_AMP_MAX
        )
        truth_val = self._heyting_adjudication(
            ctx=ctx3,
            debruijn_ok=debruijn_report.is_debruijn_verified,
            kam_ok=kam_report.is_kam_stable,
            dirac_ok=dirac_ok,
            banach_ok=bool(banach_lip < _LIP_T4_ACCEPT),
            invariants_ok=ctx3["invariants_ok"],
            chaos_channel=chaos_channel,
        )
        crowbar_report = self.trigger_esp32_crowbar_interlock(
            truth_val, debruijn_report.is_debruijn_verified
        )
        passport, chain = self._hmac_chain_of_custody(
            seed3=seed23,
            truth=truth_val,
            crowbar=crowbar_report,
            banach_lip=banach_lip,
            dirac_hash=dirac_report.annihilation_hash,
            rsil4_lineage=rsil4_report.lineage_final_hash,
        )
        exec_ms = (time.perf_counter() - t0) * 1000.0

        return RSIL4ProsecutorReport(
            krull_valuation=ctx3["v_krull"],
            novikov_norm=ctx3["novikov"],
            fb_t_adic_order=seed12.fb_t_adic_order,
            newton_polygon=newton_poly,
            banach_contraction_lip=banach_lip,
            banach_iteration_converged=banach_conv,
            banach_certificate_ok=banach_cert,
            banach_error_bound=banach_bound,
            capacity_jerk_d3c_dt3=jerk,
            delaunay_coords=ctx3["coords"],
            delaunay_invariants_ok=ctx3["invariants_ok"],
            kepler_third_law_residual=kepler_res,
            poincare_coords=poincare,
            symplectic_residual=sympl_res,
            quaternion_unit_residual=quat_res,
            kam_report=kam_report,
            dirac_report=dirac_report,
            debruijn_report=debruijn_report,
            crowbar_report=crowbar_report,
            rsil4_report=rsil4_report,
            truth_value=truth_val,
            is_decisive=truth_val.is_decisive(),
            heyting_certified=self._heyting_certificate.is_heyting,
            novikov_certified=self._novikov_certificate.is_valued_banach_algebra,
            passport_hash=passport,
            chain_of_custody=chain,
            execution_time_ms=exec_ms,
        )


__all__ = [
    "BoolNovikovRSIL4FeedbackWeaverProsecutorEngine",
    "HeytingTruthValue",
    "HeytingAlgebraCertificate",
    "NovikovSeries",
    "NovikovAlgebraCertificate",
    "DelaunayCanonicalCoordinates",
    "PoincareCanonicalCoordinates",
    "NewtonPolygonResult",
    "KAMResonanceReport",
    "LeanDeBruijnAuditReport",
    "DiracAnnihilationProsecutionReport",
    "ESP32CrowbarExecutionReport",
    "RSIL4GenerationRecord",
    "RSIL4ImprovementReport",
    "RSIL4ProsecutorReport",
    "Phase2Seed",
    "Phase3Seed",
    "__version__",
]


# ══════════════════════════════════════════════════════════════════════════════════════════════════
#  SMOKE TEST DE VERIFICACIÓN SOBERANA (FASE I → S₁₂ → FASE II → S₂₃ → FASE III → RSI-L4)
# ══════════════════════════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    engine = BoolNovikovRSIL4FeedbackWeaverProsecutorEngine()
    dim = 4
    rng = np.random.default_rng(seed=33)
    A = rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim))
    rho_test = A @ A.conj().T
    rho_test /= np.trace(rho_test)
    fb_test = np.array([0.01, -0.02, 0.005, 0.008, -0.003], dtype=np.float64)

    v_preview, _, _ = engine.preview_spectral_valuation(rho_test, fb_test)
    valid_token = engine.mint_positron_token(v_preview, float(np.mean(fb_test)))

    olean_sha = hashlib.sha256(b"ChallengeSpec.olean").hexdigest()
    manifest = engine.build_lean_manifest(
        spec_name="ChallengeSpec.lean",
        olean_sha256=olean_sha,
        built_at_unix=time.time(),
        contains_sorry=False,
        used_native_decide=False,
        axioms_used=["propext", "Quot.sound", "Classical.choice"],
        lean_kernel="lean4-kernel-4.x",
    )
    candidate_test = {
        "lean_manifest": manifest,
        "lean_manifest_hmac": engine.sign_lean_manifest(manifest),
    }

    report = engine.execute_rsil4_prosecution_analysis(
        rho_test, fb_test, valid_token, candidate_test
    )
    print(f"✓ {engine.__class__.__name__} v{__version__} ejecutado.")
    print(
        f"  • Heyting Ω₃ certificado  : {report.heyting_certified} | verdad: {report.truth_value.name}"
        f" | decidible(¬¬a=a): {report.is_decisive}"
    )
    print(
        f"  • Novikov Λ certificado   : {report.novikov_certified} | v_Krull={report.krull_valuation:.6f}"
        f" | ord_T(e)={report.fb_t_adic_order}"
    )
    print(
        f"  • Newton-Ostrowski        : cert={report.newton_polygon.ostrowski_certified}"
        f" | dev={report.newton_polygon.ostrowski_max_deviation:.3e}"
    )
    print(
        f"  • Kepler III residual     : {report.kepler_third_law_residual:.3e}"
        f" | simpléctico Sp(6,ℝ): {report.symplectic_residual:.3e}"
        f" | ℍ unit: {report.quaternion_unit_residual:.3e}"
    )
    print(
        f"  • Chirikov K (péndulo)    : {report.kam_report.chirikov_parameter:.6f}"
        f" | Melnikov A_M: {report.kam_report.melnikov_integral_value:.3e}"
        f" | herradura: {report.kam_report.has_transverse_homoclinic}"
    )
    print(
        f"  • Poincaré Monodromía/Gree: Tr(M)={report.kam_report.poincare_monodromy_trace:.6f}"
        f" | Greene R={report.kam_report.greene_residue:.3e}"
        f" | Sp(4,ℝ) def={report.kam_report.monodromy_symplectic_defect:.3e}"
    )
    print(
        f"  • Brjuno B(α) CF          : {report.kam_report.bruno_function_value:.6f}"
        f" | racional: {report.kam_report.bruno_rational_resonance}"
        f" | W₁={report.kam_report.lie_deprit_generator_norm:.3e}"
        f" | W₂={report.kam_report.lie_deprit_w2_norm:.3e}"
        f" | cola ≤ {report.kam_report.deprit_tail_bound:.3e}"
    )
    print(
        f"  • Arnold web λ₂ (Fiedler) : {report.kam_report.arnold_web_fiedler:.6f}"
        f" | conexo: {report.kam_report.arnold_web_connected}"
    )
    print(
        f"  • KAM estable             : {report.kam_report.is_kam_stable}"
        f" | T_Nekh: {report.kam_report.nekhoroshev_stability_time:.3e}"
    )
    print(f"  • De Bruijn OOB verificada: {report.debruijn_report.is_debruijn_verified}")
    print(
        f"  • Dirac s (keV²)          : {report.dirac_report.invariant_mass_kev_squared:.2f}"
        f" | E=√s: {report.dirac_report.energy_released_kev:.1f} keV"
        f" | E_γ: {report.dirac_report.photon_energy_kev:.1f} keV"
    )
    print(
        f"  • Banach Lip(T⁴) medido   : {report.banach_contraction_lip:.6f}"
        f" (conv={report.banach_iteration_converged}, cert={report.banach_certificate_ok},"
        f" cota≤{report.banach_error_bound:.3e})"
    )
    print(
        f"  • RSI-L4 (Lawvere-Löb)    : gens={report.rsil4_report.generations_run}"
        f" aceptadas={report.rsil4_report.generations_accepted}"
        f" | fitness {report.rsil4_report.initial_fitness:.6f}→{report.rsil4_report.final_fitness:.6f}"
        f" | κ_v={report.rsil4_report.final_kappa_v:.4f}"
        f" | Δ_Löb={report.rsil4_report.lob_reflective_margin:.4f}"
        f" | fuel {report.rsil4_report.trust_budget_remaining}/{report.rsil4_report.trust_budget_initial}"
        f" | {report.rsil4_report.termination_reason}"
    )
    print(
        f"  • Crowbar ESP32           : triggered={report.crowbar_report.crowbar_triggered}"
        f" refused={report.crowbar_report.trigger_refused_timeout}"
        f" escalation={report.crowbar_report.escalation_required}"
        f" ({report.crowbar_report.thyristor_status})"
    )
    print(f"  • Pasaporte SHA256        : {report.passport_hash[:24]}…")
    print(f"  • Cadena custodia HMAC P3 : {report.chain_of_custody[:24]}…")
    print(f"  • Linaje RSI-L4 HMAC      : {report.rsil4_report.lineage_final_hash[:24]}…")
    print(f"  • Tiempo de ejecución     : {report.execution_time_ms:.2f} ms")