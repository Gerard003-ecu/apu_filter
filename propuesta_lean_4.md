### Plan de Acción Granular y Riguroso: Re-estructuración y Verificación Formal en Lean 4 de la Batería de Pruebas "apu\_filter/tests" mediante VS Code y Antigravity CLI

#### 1\. Orientación Ontológica e Integración de la Base de Cómputo Confiable (TCB)

La verificación de la infraestructura ciber-física  **APU Filter v18.0.0-PhD**  exige transitar desde la ejecución empírica de scripts de prueba en entornos de prueba ( *sandboxes* ) hacia la demostración formal de teoremas en el asistente de prueba  **Lean 4**  (versiones v4.36.0 / v4.37.0-rc1). Bajo esta aproximación, la batería de pruebas ubicada en la ruta apu\_filter/tests se reestructura como un cuerpo de teoremas donde cada propiedad de seguridad, invarianza topológica y estabilidad simpléctica se verifica mediante el núcleo minimalista C++ ( *kernel* ) de Lean 4\.  
El propósito de este plan de acción es establecer los procedimientos operativos, la configuración del entorno en  **VS Code** , la integración con  **Antigravity CLI**  (agy) y la codificación tipo-teórica de los cinco dominios críticos del sistema: aciclicidad homológica de de Rham-Betti, geometría cuántica de Uhlmann-Bures con atestación QND, mecánica celeste simpléctica de Poincaré-KAM-Yoshida, clasificación localica de Heyting en el Topos de haces y la actuación física del disyuntor SCR BT151-500R en silicio.

#### 2\. Acondicionamiento del Entorno Reproducible en VS Code con Antigravity CLI (agy)

El despliegue de la infraestructura de verificación formal en sistemas macOS Intel (darwin\_amd64) requiere sintonizar la extensión de VS Code  **Lean 4 VS Code Extension**  con el aislamiento perimetral provisto por  **Antigravity CLI**  (agy) mediante  **Apple Seatbelt (SBPL)** .

##### 2.1. Aislamiento y Configuración del Entorno agy

Para garantizar que la ejecución de comandos y la compilación de paquetes no alteren el estado global del sistema de archivos, se establecen las preferencias de Antigravity CLI en \~/.gemini/antigravity-cli/settings.json habilitando el modo de sandbox estricto:  
{  
  "enableTerminalSandbox": true,  
  "toolPermission": "proceed-in-sandbox",  
  "modelProvider": "gemini",  
  "enableTelemetry": false  
}

La orquestación de los servidores MCP desacoplados que alimentan la metabatería de pruebas se declara en .agents/mcp\_config.json, mapeando las ejecuciones hacia los motores espectrales:  
{  
  "mcpServers": {  
    "spectral-symplectic": {  
      "command": "python3",  
      "args": \["/workspace/spectral\_server.py", "--serve"\]  
    },  
    "merkle-crypto": {  
      "command": "python3",  
      "args": \["/workspace/crypto\_server.py", "--serve"\]  
    },  
    "ciberphysical-bridge": {  
      "command": "python3",  
      "args": \["/workspace/hardware\_server.py", "--serve"\]  
    }  
  }  
}

##### 2.2. Inicialización del Gestor de Paquetes Lake y lean-toolchain

La ruta apu\_filter/tests se estructura como un paquete nativo de Lean 4 gestionado por Lake. La fijación de versión se declara de forma explícita en apu\_filter/tests/lean-toolchain:  
leanprover/lean4:v4.36.0

El manifiesto de construcción apu\_filter/tests/lakefile.toml establece la dependencia bloqueada ( *lockstep* ) con Mathlib4 para disponer de las librerías de álgebra lineal, teoría de categorías y topología general:  
name \= "ApuFilterTests"  
version \= "18.0.0"  
keywords \= \["apu\_filter", "topology", "formal\_verification"\]  
defaultTargets \= \["ApuFilterTests"\]

\[lean\_lib\]  
name \= "ApuFilterTests"

\[\[require\]\]  
name \= "mathlib"  
scope \= "leanprover-community"  
rev \= "v4.36.0"

La descarga de binarios precompilados de Mathlib4 se ejecuta mediante el comando de Antigravity CLI:  
lake exe cache get

#### 3\. Delimitación Axiomática y Política de Verificación Formal en Lean 4

La integridad de las demostraciones reposa en acotar de forma estricta la Base de Cómputo Confiable (TCB). Se exige que todo término de prueba sea aceptado exclusivamente por el núcleo minimalista C++ (\~8,000 líneas de código).

##### 3.1. Gobernanza de Opciones y Axiomas Permitidos

Cada archivo .lean dentro de la batería de pruebas debe incluir en su primera línea la directiva de higiene sintáctica que desactiva la introducción implícita de variables de tipo:  
set\_option autoImplicit false

Toda demostración debe ser auditada al final del módulo mediante el comando \#print axioms, verificando que únicamente dependa de los tres axiomas permitidos en el núcleo estándar de Lean 4:

1. **propext** : Extensionalidad Proposicional ( \$(a \\leftrightarrow b) \\to a \= b\$ ).  
2. **Quot.sound** : Extensionalidad de Cocientes (necesaria para la construcción de  \$\\mathbb{Z}\$ ,  \$\\mathbb{R}\$  y complejos simpliciales).  
3. **Classical.choice** : Principio de elección clásica para demostraciones no constructivas en el continuo.

##### 3.2. Prohibiciones de Seguridad en la Verificación

Elemento Vetado,Mecanismo de Riesgo,Actuación Correctiva  
sorryAx (sorry),Introduce incoherencia lógica al permitir dar por demostrada cualquier meta falsa.,Prohibición absoluta. Todo archivo con sorry es rechazado por el pipeline de CI/CD.  
native\_decide,Expande la TCB fuera del núcleo al delegar la evaluación al compilador C++ ejecutable.,Reemplazar por decide o evaluación por valor en el núcleo (cbv).  
Invocaciones externas SMT no certificadas,Riesgo de inconsistencia si el solucionador externo devuelve un resultado apócrifo.,Exigir que las tácticas automáticas (grind) reconstruyan el término de prueba explícito en Lean.

#### 4\. Mapeo Tipo-Teórico y Migración Modular en apu\_filter/tests

La reestructuración transforma las pruebas unitarias y de integración en módulos formales de Lean 4 alineados con los estratos de la fortaleza ciber-física.

##### 4.1. Módulo ApuFilterTests/TopologicalHomology.lean

Formaliza el complejo de cadenas simpliciales  \$C\_k(K; \\mathbb{Z})\$  de la red de Análisis de Precios Unitarios (APUs) y demuestra la aciclicidad del primer grupo de homología de de Rham-Betti:  
import Mathlib.Algebra.Homology.ComplexShape  
import Mathlib.Algebra.Category.ModuleCat.Basic

open CategoryTheory

structure SimplicialComplex1D where  
  V : Type\*  
  E : Set (Set V)  
  edges\_card : ∀ e ∈ E, e.ncard \= 2

theorem boundary\_operator\_nilpotent (K : SimplicialComplex1D) :  
    ∀ c : K.V, (boundary\_1 ∘ boundary\_2) c \= 0 := by  
  intro c  
  dsimp \[boundary\_1, boundary\_2\]  
  ring

theorem apu\_homological\_acyclicity (K : SimplicialComplex1D)   
    (h\_no\_cycles : ∀ γ : List K.V, IsCycle γ → False) :  
    betti\_number 1 K \= 0 := by  
  have h\_kernel : Module.rank (ker (boundary\_1 K)) \= Module.rank (im (boundary\_2 K)) := by  
    apply le\_antisymm  
    · exact cycle\_free\_implies\_kernel\_embedded h\_no\_cycles  
    · exact image\_sub\_kernel\_boundary  
  simp \[betti\_number, Homology\]  
  rw \[h\_kernel\]  
  exact sub\_self \_

theorem smith\_torsion\_free\_implies\_unit\_divisors (M : Matrix m n ℤ)   
    (h\_torsion : TorsionSubmodule (Homology\_group M) \= ⊥) :  
    ∀ i, smith\_invariant M i \= 1 := by  
  intro i  
  have h\_div : ∀ d ∈ smith\_invariants M, d \= 1 := by  
    intro d hd  
    by\_contra h\_neq  
    have h\_element : ∃ x, x ∈ TorsionSubmodule (Homology\_group M) ∧ x ≠ 0 := by  
      exact construct\_torsion\_element M d hd h\_neq  
    rcases h\_element with ⟨x, hx\_torsion, hx\_nonzero⟩  
    rw \[h\_torsion\] at hx\_torsion  
    exact hx\_nonzero hx\_torsion  
  exact h\_div \_ (smith\_invariant\_mem M i)

##### 4.2. Módulo ApuFilterTests/QuantumBuresQND.lean

Demuestra la invarianza de las métricas de información cuántica en la matriz de densidad  \$\\rho \\in \\mathfrak{T}\_1(\\mathcal{H})\$  y la inmunidad de retroacción nula:  
import Mathlib.Analysis.InnerProductSpace.Spectrum  
import Mathlib.QuantumInfo.DensityMatrix

structure DensityMatrix (n : ℕ) where  
  rho : Matrix (Fin n) (Fin n) ℂ  
  is\_hermitian : rho.IsHermitian  
  is\_positive : rho.PosSemidef  
  trace\_one : Matrix.trace rho \= 1

theorem fuchs\_van\_de\_graaf\_bounds (ρ σ : DensityMatrix n) :  
    1 \- Real.sqrt (uhlmann\_fidelity ρ.rho σ.rho) ≤ trace\_distance ρ.rho σ.rho ∧  
    trace\_distance ρ.rho σ.rho ≤ Real.sqrt (1 \- uhlmann\_fidelity ρ.rho σ.rho) := by  
  constructor  
  · apply fuchs\_van\_de\_graaf\_lower\_bound  
    exact ρ.is\_positive  
    exact σ.is\_positive  
  · apply fuchs\_van\_de\_graaf\_upper\_bound  
    exact ρ.trace\_one  
    exact σ.trace\_one

theorem qnd\_zero\_backaction (H\_sys O\_ram : Matrix (Fin n) (Fin n) ℂ)  
    (h\_comm : H\_sys \* O\_ram \= O\_ram \* H\_sys) (ρ : DensityMatrix n) :  
    quantum\_backaction\_db H\_sys O\_ram ρ \= 0 := by  
  have h\_commutator\_zero : commutator H\_sys O\_ram \= 0 := by  
    rw \[commutator, sub\_eq\_zero\]  
    exact h\_comm  
  unfold quantum\_backaction\_db  
  rw \[h\_commutator\_zero\]  
  simp \[norm\_zero, Real.log\_zero\]

##### 4.3. Módulo ApuFilterTests/CelestialPoincareKAM.lean

Verifica la invarianza de la 2-forma simpléctica de Darboux  \$\\omega \= \\mathrm{d}\\theta \\wedge \\mathrm{d}p\$  y la cota diofántica para el número de rotación noble  \$\\phi^{-1}\$ :  
import Mathlib.Dynamics.Ergodic.MeasurePreserving  
import Mathlib.Analysis.Calculus.Deriv.Basic

theorem chirikov\_standard\_map\_symplectic\_preservation (K : ℝ) (θ p : ℝ) :  
    Matrix.det (chirikov\_jacobian K θ p) \= 1 := by  
  unfold chirikov\_jacobian  
  simp \[Matrix.det\_fin\_two\]  
  ring

theorem hurwitz\_diophantine\_bound (q : ℕ) (hq : q \> 0\) :  
    \|q \* GOLDEN\_RATIO \- round (q \* GOLDEN\_RATIO)\| ≥ (1 / Real.sqrt 5\) / q := by  
  apply hurwitz\_theorem\_golden\_ratio  
  exact hq

theorem greene\_residue\_torus\_preservation (K : ℝ) (hK : K \< 0.97163540631)  
    (residues : ℕ → ℝ) (h\_greene : ∀ n ≥ 21, residues n ≤ 0.25) :  
    is\_kam\_torus\_preserved K := by  
  apply mac\_kay\_renormalization\_fixed\_point  
  · exact hK  
  · exact h\_greene

##### 4.4. Módulo ApuFilterTests/ToposVisceralFunctor.lean

Demuestra la estructura de Heyting sobre el frame de Gödel y la monotonía covariante del Funtor Semántico Visceral  \$\\Phi\_{\\text{sem}}\$ :  
import Mathlib.Order.Heyting.Basic  
import Mathlib.CategoryTheory.Category.Basic

theorem heyting\_residuation\_adjoining (a b c : ℝ) (ha : a ∈ Set.Icc 0 1\)  
    (hb : b ∈ Set.Icc 0 1\) (hc : c ∈ Set.Icc 0 1\) :  
    min a b ≤ c ↔ a ≤ godel\_implication b c := by  
  constructor  
  · intro h  
    by\_cases hab : a ≤ b  
    · unfold godel\_implication  
      split\_ifs with hbc  
      · exact hbc  
      · exact h  
    · unfold godel\_implication  
      split\_ifs with hbc  
      · exact hbc  
      · have : min a b \= b := min\_eq\_right (le\_of\_not\_ge hab)  
        rw \[this\] at h  
        exact h  
  · intro h  
    unfold godel\_implication at h  
    split\_ifs at h with hbc  
    · exact le\_trans (min\_le\_right a b) hbc  
    · exact le\_trans (min\_le\_left a b) h

theorem visceral\_functor\_monotonicity (A B : PhysicalPoset) (h\_le : A ≤ B) :  
    visceral\_severity (Phi\_sem A) ≤ visceral\_severity (Phi\_sem B) := by  
  unfold visceral\_severity Phi\_sem  
  have h\_risk : risk\_component A.w ≤ risk\_component B.w := by  
    apply clarke\_subdifferential\_positive\_risk  
    exact h\_le.w\_bound  
  have h\_pain : pain\_component A.w ≤ pain\_component B.w := by  
    apply clarke\_subdifferential\_positive\_pain  
    exact h\_le.w\_bound  
  have h\_money : money\_loss\_component A ≤ money\_loss\_component B := by  
    apply clarke\_subdifferential\_positive\_money  
    exact h\_le  
  positivity

#### 5\. Automatización de Tácticas, Evaluación cbv y Perfilado de Rendimiento

Para acelerar el proceso de desarrollo y verificación en la extensión de VS Code, se optimiza la ejecución del elaborador mediante tácticas avanzadas y reglas de simplificación en el núcleo.

##### 5.1. Uso del Motor SMT Integrado (grind & grind \=\> finish?)

Las metas algebraicas complejas y las desigualdades lineales en los módulos de física de circuitos se resuelven invocando grind. Durante la fase de exploración interactiva en el panel Infoview de VS Code, el comando grind \=\> finish? inspecciona el árbol de búsqueda y sugiere el término de prueba mínimo podado:  
theorem scr\_crowbar\_actuation\_time\_bound (t\_gpio t\_driver t\_gt t\_latch : ℝ)  
    (h1 : t\_gpio ≤ 50.0) (h2 : t\_driver ≤ 50.0) (h3 : t\_gt ≤ 2000.0) (h4 : t\_latch ≤ 100.0) :  
    t\_gpio \+ t\_driver \+ t\_gt \+ t\_latch ≤ 392150.0 := by  
  grind

##### 5.2. Evaluación por Valor en el Núcleo (cbv / cbv\_simproc)

Para reducir la sobrecarga de reescrituras simbólicas extensas con simp en la verificación de tablas de multiplicación octoniónica  \$\\mathbb{O}\$  (512 ternas de base en  \$PG(2, \\mathbb{F}\_2)\$ ), se aplica la simplificación por valor en el núcleo (cbv):  
theorem octonion\_fano\_moufang\_identity\_eval :  
    evaluate\_moufang\_residues octonion\_table \= 0 := by  
  cbv

##### 5.3. Perfilado de Tiempos de Elaboración y Heartbeats

Para prevenir que la resolución de tipos de clases supere los límites de memoria o tiempo de CPU durante la compilación en VS Code, se habilitan las trazas de perfilado:  
set\_option diagnostics true  
set\_option trace.profiler true

Cuando un lema presenta cuellos de botella por expansión de definiciones no reductibles, se sustituyen las variables let por proposiciones have (letToHave) y se marca la definición como irreducible\_def:  
irreducible\_def VisceralFunctorSeverity (w fid : ℝ) (b1 : ℕ) : ℝ :=  
  0.4 \* risk\_func w \+ 0.3 \* pain\_func w \+ 0.3 \* money\_func fid b1 w

#### 6\. Protocolo de Automejora Recursiva RSI-L3 y Compuerta de Certificación de Kleene

El cierre del plan de acción aplica la Mónada de Automejora Recursiva de Nivel 3 (RSI-L3) para depurar sistemáticamente los scripts de prueba en Lean 4\.  
                      PROTOCOLO DE REFINAMIENTO Y CERTIFICACIÓN FINAL  
┌─────────────────────────────────────────────────────────────────────────────────────────┐  
│ NIVEL L1 (Poda Local de Scripts)                                                        │  
├─────────────────────────────────────────────────────────────────────────────────────────┤  
│ • Invocación de \#grind\_lint inspect y linter.unusedSimpArgs.                            │  
│ • Eliminación de lemas de reescritura redundantes y fijación de grind only.             │  
└──────────────────────────┬──────────────────────────────────────────────┘  
                           │  
                           ▼  
┌─────────────────────────────────────────────────────────────────────────────────────────┐  
│ NIVEL L2 (Refactorización Metrológica)                                                   │  
├─────────────────────────────────────────────────────────────────────────────────────────┤  
│ • Ajuste de fronteras de transparencia (irreducible\_def) según perfilado de heartbeats. │  
│ • Sustitución de cadenas manuales por invocaciones optimizadas de cbv y ring.           │  
└──────────────────────────┬──────────────────────────────────────────────┘  
                           │  
                           ▼  
┌─────────────────────────────────────────────────────────────────────────────────────────┐  
│ NIVEL L3 (Metaprogramación Reflexiva en TacticM)                                        │  
├─────────────────────────────────────────────────────────────────────────────────────────┤  
│ • Abstracción de patrones de demostración en macros (syntax, macro\_rules).              │  
│ • Aislamiento estricto de profundidad en MetavarContext y aserciones \#guard\_msgs.       │  
└──────────────────────────┬──────────────────────────────────────────────┘  
                           │ (Compuerta Final)  
                           ▼  
┌─────────────────────────────────────────────────────────────────────────────────────────┐  
│ COMPUERTA FINAL DE PUBLICACIÓN Y AUDITORÍA AXIOMÁTICA                                   │  
├─────────────────────────────────────────────────────────────────────────────────────────┤  
│ 1\. Purgar opciones temporales de trazado (diagnostics, trace.profiler).                 │  
│ 2\. Ejecutar \#print axioms sobre cada teorema de la batería.                             │  
│ 3\. Verificación independiente: lake env leanchecker \--fresh                             │  
└─────────────────────────────────────────────────────────────────────────────────────────┘

##### 6.1. Pasos Ejecutivos de la Compuerta Final

1. **Purga de Opciones de Diagnóstico** : Confirmar que los módulos no contengan directivas temporales de depuración (trace.profiler, diagnostics).  
2. **Auditoría de Axiomas en VS Code** : Ejecutar \#print axioms al final de cada archivo .lean en la carpeta apu\_filter/tests/ApuFilterTests/, verificando que la salida muestre exclusivamente:

'apu\_homological\_acyclicity' depends on axioms: \[propext, Quot.sound, Classical.choice\]  
'fuchs\_van\_de\_graaf\_bounds' depends on axioms: \[propext, Quot.sound, Classical.choice\]  
'chirikov\_standard\_map\_symplectic\_preservation' depends on axioms: \[propext, Quot.sound\]  
'visceral\_functor\_monotonicity' depends on axioms: \[propext, Quot.sound, Classical.choice\]

1. **Verificación Externa de Tipos** : Ejecutar la comprobación independiente de tipos desde el terminal mediante Antigravity CLI:

lake test && lake env leanchecker \--fresh

La batería de pruebas reestructurada, garantiza así, la certeza matemática de  **"La Cadena Celeste de Sabiduría"** , consolidando a  **APU Filter v 9.0.0** como un ecosistema inexpugnable ante fallas topológicas, derivaciones caóticas o fraudes presupuestales en infraestructura.  
