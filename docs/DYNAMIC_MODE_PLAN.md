# SpecRel 4D — Dynamic ("Causal") Mode: Design Plan

> **Revision 2.** The first attempt at this plan produced a large, uncommitted, non-compiling
> diff that tried to touch every phase at once. It is preserved on branch
> **`draft/dynamic-mode-wip`** (commit `aca4c2b`) as a parts bin. This revision keeps the
> physics design (§0, §5–§6) and replaces the implementation plan with small phases that each
> compile, pass tests, and keep the browser build working. §8 says, phase by phase, which draft
> code to reuse.

## 0. The idea in one paragraph

Today every scene is a closed, precomputed 4D block: worldtubes are extruded once in
`Scene4D::build`, uploaded once to the GPU, and lab time loops in `[t_min, t_max]`.
In **Dynamic Mode** the only source of non-determinism is the player. Their ship's worldline
up to the current camera event `O` is known; everything after `O` is not. An event `E` is
**decided** iff no future input can reach it, i.e. iff `E ∉ I⁺(O)` (the open future light
cone of `O`). As the camera advances, `I⁺(O(τ))` shrinks monotonically
(`I⁺(O(τ₂)) ⊂ I⁺(O(τ₁))` for `τ₂ > τ₁`), so the decided region only ever grows.
The simulation therefore extends every object's worldtube **exactly up to the camera's
future light cone** — the *causal frontier* `∂J⁺(O)` — and no further. Far-away objects are
known far into the lab-frame future; nearby ones are known only a hair past "now".

Two facts make this pleasant:

* **Everything the existing views show is already decided.** The past light cone of `O`
  (Real Camera) and the spacelike slice through `O` (God's Eye) both lie outside `I⁺(O)`.
  Nothing on screen ever needs to be "guessed".
* **Causal closure is automatic.** If `E` is decided then its whole causal past is decided
  (if `Q ∈ J⁻(E) ∩ I⁺(O)` then `E ∈ I⁺(O)`). So any interaction rule that only reads an
  event's past (contact, retarded fields, received signals) can always be evaluated at the
  frontier. Instantaneous action-at-a-distance cannot — which is exactly the rule SR imposes.

The growth only becomes *visible* through new views (§4), which is where most of the
"wow" lives.

---

## 1. Ground rules (lessons from the draft)

1. **Every phase lands green.** `cargo test --release` passes, `cargo build --release
   --target wasm32-unknown-unknown` passes with no new warnings, and the web page
   (`web/index.html`) still runs. The browser build is production code; Dynamic Mode must
   never break it, and each feature should reach the browser in the same phase as the
   desktop build, not later.
2. **Static scenes stay pixel-identical** unless a phase says otherwise. The existing
   GPU-vs-CPU image diffs are the guard.
3. **No placeholders in user-facing lists.** A scene enters `DemoScene` (title, keys, HUD
   text) only in the phase that makes it work. The draft added five dynamic scenes whose
   descriptions advertised controls that didn't exist.
4. **Per-frame state is not scene state.** The frontier origin, the frontier proper time and
   active flashes change every frame. They go in a `FrameDynamics` value that is passed to
   `render_frame`, `GpuRenderer::render` and `web.rs` alongside the camera, and is written
   into the uniform block. They are **not** fields of `Scene4D`, `PackedSceneGpuData` or
   `SceneBuffers`. (The draft stored them on the scene, which forced a full BVH re-upload just
   to move the frontier, and `web.rs` silently ignored them.)
5. **Keys don't collide.** Every letter key is already bound (see README controls). New
   actions get non-letter keys (§7), and these are wired in **both** `main.rs` and `web.rs`
   (and the on-screen buttons in `index.html`).
6. **The simulation is single-threaded, deterministic `f64` code** with no `rayon`, no
   wall-clock reads and no `std::time`, so it runs unchanged on `wasm32`.

---

## 2. Simulation core (`src/dynamic/`)

### 2.1 Types

```rust
pub struct DynWorld {
    pub bodies: Vec<Body>,          // everything with a history
    pub ship: BodyId,               // the body driven by input (camera rides it)
    pub flashes: Vec<FlashEvent>,   // light pulses: event + width + color
    pub input_log: Vec<InputEvent>, // (ship proper time, action) — for replay/branching
    pub frontier_origin: Vec4,      // current O
}

pub struct Body {
    pub kind: BodyKind,             // Puck, Spore, Relay, Moth, SoftBody, String, ...
    pub history: Vec<BodyState>,    // f64, uniformly stepped in this body's own step index
    pub decided_at: Vec<f32>,       // camera proper time when each step was finalized
    pub render: RenderRecipe,       // mesh topology + material(s)
}
```

`BodyState` is the full dynamic state at one step: positions and 4-velocities of all vertices
or beads, proper times, `Φ`, and internal state such as "relay lit". Storing full state per step
makes truncation and branching trivial: integration restarts from any kept step.

Proposed layout: `src/dynamic/mod.rs` (`DynWorld`, scene construction), `frontier.rs`
(decided rule, scheduler), `body.rs`, `retarded.rs`, `collide.rs`, `tube.rs` (history →
`Simplex4D`s). Bodies get their own files as they land (`puck.rs`, `relay.rs`, …).

### 2.2 The frontier rule

```
decided(E, O)  :=  (E.t - O.t) <= |E.x - O.x|      // E ∉ I⁺(O); the boundary counts as decided
```

A body may advance from step `k` to `k+1` only if all of the following hold:

1. Every new vertex or bead event at step `k+1` is `decided` w.r.t. the current `O`.
2. Every body it interacts with *at contact range* can also advance to that lab time. This is
   a conservative neighbour rule; contacts are local, so it rarely blocks.
3. Any retarded inputs it reads (other bodies' worldlines on its past light cone) are already
   in their histories. Causal closure guarantees this exists, but the scheduler must process
   bodies in an order that has computed them.

Scheduler: repeatedly pass over the bodies, advancing each as far as allowed, until a pass
makes no progress. Per frame the frontier moves by `~dt_wall · time_scale`, so each body
typically gains 0–1 steps per frame, which is cheap.

A body nobody can ever influence (`kind.is_inert()`) can be precomputed to the end of time and
skip scheduling. The static scenes are exactly this case.

### 2.3 Retarded lookups

Many interactions need "where was body B on my past light cone?". Implement it once:

```rust
fn retarded_state(hist: &[BodyState], at: Vec4) -> Option<(f64 /*step frac*/, BodyState)>
```

Find the step bracket where `f(k) = (at.t - X_k.t) - |at.x - X_k.x|` changes sign (binary
search; `f` is monotone along a timelike worldline), then solve linearly within the step.
Cache the last bracket per (body, source) pair, since it moves forward by ~0–1 steps per call.

### 2.4 Memory and precision housekeeping

* **Pruning:** the renderer traces past rays up to `λ ≤ 180`. Drop history steps (and their
  geometry) whose events are all further than that into the past of `O`'s past cone.
* **No looping:** dynamic scenes skip the `[t_min, t_max]` wrap in `main.rs`/`web.rs`, so
  `t` grows without bound. Rebase the lab origin (subtract a constant `t₀` from everything)
  every ~1000 s to keep `f32` render coordinates precise. Physics stays in `f64`.
* **Determinism:** fixed step sizes, no wall-clock dependence inside the integrator, and input
  applied at recorded ship proper times. This is required for replay and branching.

---

## 3. Rendering growing geometry

### 3.1 Tube builders

* **Rigid tubes** use the existing `build_worldtube_simplices`, plus per-step `decided_at`
  stamping and **end caps** (`build_worldtube_cap`) at the frontier tip and at
  decay/merge events. Both exist in the draft.
* **Deforming tubes** (`build_deforming_tube` / `build_deforming_cap`, also in the draft)
  give each vertex its own sampled worldline:
  * per-tet `four_velocity` = the normalised average of its vertices' 4-velocities;
  * `surface_normal_4d` recomputed per step from the deformed triangle and projected
    orthogonal to the local 4-velocity;
  * `proper_time` per vertex = that material point's own integrated τ, with `tau_uv_grad = 0`.
    Clock faces painted on jelly visibly *smear* under strain, which is a feature.
  * The guard must reject vertex segments that are not **timelike**. The draft only checked
    `Δt > 0`.

**Kinks.** A collision is an impulse, and a Born-rigid shape can't take one consistently. Two
honest options, chosen per body kind:

* **(a) Soft impulse:** spread the impulse over `δτ` with proper acceleration `|a| < 1/r`
  (the existing Rindler-horizon assert is exactly this bound).
* **(b) Segment break:** end the tube at the contact event with a cap and start a new one.
  This is the default for pucks.

### 3.2 Getting geometry to the GPU

* **Step 1 (enough for phases 3–6):** rebuild the dynamic scene's whole BVH at ~10 Hz and
  replace its GPU buffers. Natively, this is the draft's `GpuRenderer::update_scene`. On the
  web it needs a new `web_scene_dirty(idx)` → JS re-creates that scene's buffers and bind
  group; today `index.html` builds them once at startup. In both existing views, a thing at
  distance `D` was decided ≈ `2D` ago, so a 0.1 s stale BVH only misses geometry closer than
  ~0.05 units. Measure `Bvh4D::build` cost on wasm (single-threaded) before relying on it.
* **Step 2 (only when measurements demand it, phase 7):** a two-level BVH with an append
  arena:
  * Each body emits geometry in chunks of `K` steps; a chunk is sealed once all its steps are
    decided, and only tip chunks are rebuilt.
  * A small TLAS over the chunk AABBs is rebuilt every frame.
  * The GPU storage buffers are preallocated, and chunks are written with
    `queue.write_buffer` at offsets.
  * `trace()`/`is_occluded()` in WGSL become two-level, and the CPU renderer mirrors this so
    the image diffs still guard it.

### 3.3 Flash lighting

`FlashEvent { at: Vec4, width: f32, intensity: f32, color: Vec3 }`. A hit event `E` is lit by
flash `F` iff `F` is on `E`'s past light cone within the pulse width,
`| (E.t − F.t) − |E.x − F.x| | < width/2`, plus a shadow ray along that null segment (reusing
the Lorentz-invariant shadow path). Up to `MAX_FLASHES = 16` go in the per-frame uniform
block. A flash is culled once its shell has passed beyond the scene radius. The result: you
*watch* a wavefront of light sweep the scene, with the extra delay of it reaching you.

---

## 4. New views and render modes

1. **Frontier view (`G` cycles: Real → God's Eye → Frontier → Prophecy).** Cast rays down the
   *future* null cone, `k = +e₀ + n`, from `O' = O − δ·u` (δ = 0.14 s). Every point on
   `∂J⁺(O')` beyond `λ > δ/2` lies outside `I⁺(O)`, so rays land on fully computed geometry.
   You see the world "as it is being written".
2. **Prophecy slice.** God's-Eye slice pushed to `dt' = +Δ` (PageUp/PageDown change Δ). The
   part of the slice inside `I⁺(O)` is a ball of radius `Δ` that is genuinely undecided,
   rendered as an animated "undetermined" haze. Worldtubes visibly end at the bubble surface.
3. **Decision-age render mode (`M`).** Colour by `τ_now − decided_at`. For static geometry
   (`decided_at = DECIDED_AT_STATIC`) the age is analytic: for an inertial camera it is
   `T + R` for an event `T` in the past at distance `R`, which is `2R` on the past cone. This
   shows the central lesson: *you can never influence what you're currently looking at.*
4. **Spacetime-diagram inset (HUD).** A small `(x, t)` plot of worldlines near the ship, your
   past and future cones, and the frontier sweeping forward. It is drawn in `hud.rs` so it
   appears in both the native framebuffer and the web HUD overlay. It is invaluable for
   debugging the scheduler, and great for teaching.

Views 1–3 are meaningful on **static** scenes too, so they ship before the simulation exists
(phase 2).

---

## 5. Objects for a world without rigid bodies

Rigid bodies are out, because pushing one end would move the other end instantly. Every
object below is either a point (no extent to be rigid) or made of parts that talk to each
other no faster than `c`. They are listed roughly in implementation order.

### 5.1 Pucks (relativistic billiards)
Small spheres = point particles with a radius. Elastic collisions are solved exactly: boost to
the pair's CM frame, reflect momenta about the contact normal, boost back, conserving
4-momentum. The ship fires them at a chosen rapidity.
* **Inelastic mode:** pucks stick, and the merged puck's **rest mass exceeds the sum**
  (kinetic energy → mass). Render radius ∝ mass^(1/3) and glow ∝ internal energy: `E = mc²`
  you can see.
* **Your ship is a puck too.** Get rammed at 0.5c and your camera tetrad gets kicked.

### 5.2 Spores (proper-time decays)
A puck with an internal clock that **splits into two pucks after proper time T** (two-body
decay, momenta fixed in its rest frame). Fire spores fast and they travel γ times further
before popping: muon time dilation, interactive. Chains of decays make fireworks. They carry
the existing clock face so the countdown is readable.

### 5.3 Relays (causal dominoes / light-cone cellular automaton)
Beacons that **switch colour and emit a flash** when the first flash reaches them. Trigger one
with your own flash: the set of lit relays at any moment traces a light cone, so a lattice of
them draws your light cone in space.
* **Toggle relays** (flip on/off per received pulse) form a Lorentz-covariant cellular
  automaton.
* **A moving sheet of relays** next to a stationary one lights up in a different order in
  different frames, but never in a different causal order.

### 5.4 Moths (retarded followers)
Agents that steer toward **where they see you**: each step, look up the ship's retarded
position and apply bounded proper acceleration toward it. They swarm around where you *were*.
* **Smart moths** extrapolate your retarded velocity linearly, the same trick that makes a
  uniformly moving charge's field point at its *present* position. Fly inertially and they
  intercept you; swerve and they all overshoot together.

### 5.5 Variational elastic tethers & 1D elastic rods (replacing retarded springs)
> **Design change (rejected approach):** An earlier revision of this plan proposed "Jelly" built
> from beads joined by *retarded springs* (a delay ODE where each bead feels its neighbours at
> their retarded positions). That approach is **rejected**: a purely retarded spring produces
> negative damping ($F \approx -2kq + k\tau\dot{q}$), pumping kinetic energy out of nowhere and
> violating $(E, \mathbf{P}, \mathbf{L}, \mathbf{K})$ conservation (Currie–Jordan–Sudarshan
> no-interaction theorem). Ad-hoc damping does not fix conservation or Lorentz covariance.

To model a material tether that **transmits longitudinal tugs** and **snaps under strain** (as
needed for Bell's spaceship paradox) without sacrificing conservation or causality, discretize
the manifestly Poincaré-invariant action of **Carter's relativistic elastic string**:

$$S = -\int d\tau\, ds \; e(\lambda)\sqrt{-\dot{X}^\mu \dot{X}_\mu}, \qquad \lambda = \sqrt{X'^2 + (X'\cdot u)^2}$$

where $s$ labels material elements, $e(\lambda)$ is rest energy per unit unstretched length
($e(\lambda) = \mu\lambda$ recovers Nambu–Goto), tension is $T = de/d\lambda$, and rest energy
density is $\rho = e/\lambda$. The two local wave speeds are $c_T = \sqrt{T/\rho}$ and
$c_L = \sqrt{\frac{\lambda\, dT/d\lambda}{\rho - T}}$.

* **Discrete variational (multisymplectic) diamond mesh:** Discretize $S$ on a staggered
  checkerboard of spacetime diamonds in $(s, \tau)$, writing each diamond's discrete Lagrangian
  purely in Minkowski dot products of its 4 corner events.
  * **Exact conservation:** By Discrete Noether's Theorem, $E$, $\mathbf{P}$, $\mathbf{L}$, and
    boost charge $\mathbf{K} = t\mathbf{P} - E\mathbf{X}_{\text{cm}}$ are conserved to machine
    precision across every Cauchy slice, with symplectic bounded energy (zero anti-damping).
  * **Zero-slack causality + CFL stability:** Each new apex $(i, k+1)$ depends only on its 3
    past neighbours via a tiny local 3–4 variable Newton solve. Keeping $c_L < 1$ and
    $\lambda\,\Delta s \le \Delta\tau \le \lambda\,\Delta s / c_L$ makes every diamond edge
    strictly timelike (zero-slack causality in every frame) while keeping characteristics inside
    the diamond. The mesh advances diamond-by-diamond right up to the multiplayer frontier.
  * **Causal breaking:** When a diamond's proper stretch exceeds $\lambda_{\max}$ (safely below
    where $c_L \to 1$ or $\lambda\Delta s \to \Delta\tau$), stop emitting diamonds across that
    bond; the two halves separate carrying exact conserved canonical 4-momentum, and the slack
    wave travels to the ends at $c_L$.
* **1D elastic rods (exact Newton's cradle):** Two 1D variational elastic rods colliding along a
  track meet only at their 0D endpoint beads—a single zero-distance spacetime event $E_c$—so
  head-on elastic collisions conserve $(E, P, L, K)$ to machine precision with real compression
  waves and zero overlap. (By contrast, colliding 2D/3D discrete meshes at arbitrary impact
  parameters requires dynamic topological remeshing right at $E_c$; for 2D/3D elastic-ish
  collisions, see §5.10 below.)

### 5.6 Nambu–Goto strings (light-speed "flux strings")
Prototyped in [`web/strings2d/index.html`](../web/strings2d/index.html). Here $T = \mu = \rho$, so
transverse waves travel at **exactly $c$** and free motion is the exact sum of two travelling
waves $x(\sigma, t) = \frac{1}{2}[a(t+\sigma) + b(t-\sigma)]$ with exact $(E, \mathbf{P},
\mathbf{L}, \mathbf{K})$ conservation.
* **Important distinction from §5.5:** Because tension is constant and boost-invariant along the
  string, a Nambu–Goto string has **no rest length** and **no longitudinal pull**—pulling
  straight away along the string simply creates more string from your thruster's work ($dE =
  \mu\,dL$) and never snaps from strain.
* **Interactions:** Transverse whips (kinks at $c$), cusps, local reconnection/partner-swapping
  when two strings cross, or local cutting by a puck/laser event. Anchor strings between pillars
  or connect ships as a constant-tension "flux tether" for sideways-whip and string-slicing
  multiplayer play.

### 5.7 Mirrors and light pulses
Movable mirrors reflect flash pulses, with null worldlines computed exactly. Build an
interactive light clock: nudge one mirror and watch the period change. Push a mirror into a
pulse to see a Doppler-shifted (recoloured) reflection and radiation-pressure 4-momentum recoil.
In multiplayer, ships with reflective shields can play **relativistic photon pong** or bounce a
beam off a teammate's oncoming ship to Doppler-shift it into a frequency-tuned target's band.

### 5.8 Wingmen / Two-Player "Bell's Tow" (Bell's spaceships, interactive)
Connect two ships (solo wingman obeying radio-delayed thrust, or two multiplayer ships) with a
**variational elastic tether (§5.5)**—*not* a Nambu–Goto string. Accelerate identically in the
lab frame and the tether's proper length grows until a bond exceeds $\lambda_{\max}$ and snaps;
to tow without snapping, the lead ship must ease off relative to the trail ship to approximate
Born rigidity.

### 5.9 Charges — REJECTED as delay ODE (use local field only)
> **Status: rejected / dubious as originally written.** Purely retarded Liénard–Wiechert forces
> between point particles (a delay ODE without dynamical field degrees of freedom) suffer from
> the same conservation breakdown and anti-damping/runaway pathologies as retarded springs; adding
> point-particle Abraham–Lorentz–Dirac radiation reaction introduces pre-acceleration and
> runaway solutions. Similarly, faking repulsion with **on-shell carrier-photon emission**
> forces particles to burn their own rest mass ($M'^2 = M^2 + 2 P \cdot q < M^2$), turning
> asymmetric or interrupted collisions into photon rockets and radiation-bath entropy horrors.
> If electromagnetic interactions are ever built, they must evolve a **local dynamical field**
> on a grid (using the $c_m < c$ causality trick in §5.10 or a 1D Courant-1 lattice).

### 5.10 Relativistic Pool (2+1D Q-Ball Field in a $c_m < c$ Pool Medium)
A literal "pool" on the billiard table—a 2+1D local complex scalar field $\psi = \psi_1 +
i\psi_2$ with its own medium wave speed $c_m < c$ (prototyped in
[`web/pool2d/index.html`](../web/pool2d/index.html))—resolves the 2D relativistic billiards impasse
without rigid-body hacks, retarded-force energy blowups, or on-shell carrier entropy horrors:

* **Zero-slack causality via $c_m < c$ on a hexagonal grid:** For a $c = 1$ wave equation on any
  2D fixed explicit grid, CFL requires the stencil polygon to contain the circular light cone of
  radius $c\Delta t$, which forces stencil vertices strictly outside the light cone. Lowering
  the medium's wave speed below $c$ shrinks the physical domain of dependence ($c_m \Delta t$)
  so it fits **inside** a stencil whose neighbours lie strictly on/inside the vacuum light cone
  ($h = c\Delta t$):
  * On a **7-point hexagonal (triangular) grid** with spacing $h = c\Delta t$, every neighbour
    is at exact distance $c\Delta t$ (**bit-exact zero-slack causality** w.r.t. vacuum $c = 1$,
    advancing cell-by-cell right up to the multiplayer frontier $I^+(O_1) \cup I^+(O_2)$), CFL
    allows **$c_m \le \sqrt{2/3}\,c \approx 0.816\,c$** (use e.g. $c_m = 0.75\,c$), and 6-fold
    symmetry gives $O(h^4)$ rotational isotropy.
* **Exact charge, symplectic energy, zero entropy horrors:** Evolving
  $\frac{1}{c_m^2}\partial_t^2\psi - \nabla^2\psi + V'(|\psi|^2)\psi = 0$ with a Q-ball
  potential ($V = m^2|\psi|^2 - \alpha|\psi|^4 + \beta|\psi|^6$) and symplectic leapfrog gives
  bounded energy with **zero secular drift** and **machine-precision $U(1)$ charge conservation**
  ($Q = \sum \operatorname{Im}(\psi_n^* \psi_{n+1})$), keeping lumps intact. Momentum $\mathbf{P}$
  and angular momentum $L_z$ are conserved to grid accuracy ($O(h^2)$–$O(h^4)$). Because the pool
  medium is bolted to the table, vacuum boost invariance is honestly broken by the pool's rest
  frame while ships, flashes, shadows, and 4D camera rays still obey full vacuum SR at $c = 1$.
* **Phase-controlled collisions & time dilation:** Each Q-ball's internal $U(1)$ phase rotates
  in its own proper time ($\psi \sim f(r) e^{i\omega\tau}$). Opposite-phase balls ($\Delta\theta
  \approx \pi$) **bounce elastically**; in-phase balls ($\Delta\theta \approx 0$) **merge
  stickily**; and because moving faster dilates $\omega\tau$, a player's launch speed directly
  changes whether a shot arrives in-phase or out-of-phase.
* **Cherenkov / Mach wakes:** A vacuum ship (flying at $c_m < v < c$, e.g. $0.90c$ over a
  $0.75c$ pool) stays strictly subluminal yet drags a real Cherenkov bow wave ($\sin\theta =
  c_m / v$) across the pool that causally shoves Q-balls aside.
* **4D rendering plan (zero BVH rebuilds):** Never clip tiny field tails in physics (keep the
  full $128^2$–$192^2$ grid alive so conservation stays exact). For rendering in `SpecRel 4D`,
  keep the table as static geometry, upload each finalized time slice into a **3D GPU
  ring-buffer texture `(x, z, t)`** (~16–32 MB), and heightfield-raymarch / shade the glowing
  Q-ball domes, phase rings, and Cherenkov wakes directly in `render.wgsl` at the ray's hit
  event $(t, x, z)$.

---

## 6. Time controls in a causal world

* **Pause / speed (`P`, `-`, `=`):** unchanged; the frontier just moves slower.
* **Rewind (`T`):** move the camera back along its *recorded* worldline. Everything there is
  already decided, so it's a replay.
* **Branching:** new input while rewound starts a new timeline from `O_branch`:
  * truncate every body's history to the steps outside `I⁺(O_branch)`;
  * drop the input log after `O_branch`;
  * invalidate the affected geometry, and resume.

  Optionally keep the discarded branch as fading translucent **"ghost timeline"** geometry.
* **Coordinate scrubbing (`[ ]`, `IJKL/UO`):** these teleport along non-timelike paths, which
  breaks "camera = ship". In Dynamic Mode they detach a non-interacting **drone camera**. Ship
  time pauses while droning (otherwise the ship's future would be fixed and the frontier would
  jump to infinity). Anything the drone sees inside the ship's undecided region is drawn as
  haze.
* **No time loop.** Dynamic scenes run forward indefinitely (`R` resets).

---

## 7. Keys and scenes

All 26 letters are taken, so the new actions use non-letter keys. They must be wired in
`main.rs`, `web.rs` and the `index.html` buttons.

| Key | Action | Phase |
|---|---|---|
| `G` | view cycle gains Frontier, Prophecy | 2 |
| `M` | render-mode cycle gains Decision Age | 2 |
| `PageUp` / `PageDown` | prophecy Δ ± | 2 |
| `/` | emit a light flash from the ship | 2 |
| `Enter` | fire puck (dynamic scenes) | 4 |
| `\` | toggle elastic/inelastic, spore/puck ammo | 4 |
| `6`–`0` | dynamic scenes | 3+ (one key per scene as each lands) |

| Key | Scene | Shows | Phase |
|---|---|---|---|
| 6 | **Relativistic billiards**: rack of pucks + spores | 4-momentum conservation, mass from KE, time dilation, getting rammed | 3–4 |
| 7 | **Causal dominoes**: relay lattice + moving relay sheet | light cones drawn in space, causal-order invariance | 5 |
| 8 | **Moth swarm**: dumb and smart moths | retardation, "field points at present position" | 6 |
| 9 | **Relativistic pool**: 2+1D hex-grid Q-ball field ($c_m < c$) | exact zero-slack causal solitons, phase bounce vs. merge, Cherenkov ship wakes | 8 |
| 0 | **Strings & tethers**: Nambu–Goto flux strings + variational elastic tether / 1D rods | light-speed whips & reconnection vs. longitudinal sound waves, Bell's paradox snapping | 8 |

---

## 8. Phased implementation

Each phase is one PR. "Draft" refers to branch `draft/dynamic-mode-wip` (`aca4c2b`).

### Phase 0 — WASM baseline ✅ (branch `wasm-port`, commit `3d91f62`)
The browser port was sitting uncommitted under the dynamic work. It is now its own commit:
shared GPU packing (`PackedSceneGpuData`, `GpuUniforms::build`, `build_tables_data`), HUD
moved into `hud.rs` with a GPU overlay variant, `src/web.rs`, `web/index.html`, and `wasm32`
gating of native-only dependencies. Built `.wasm` files are gitignored. `main` has been
fast-forwarded to it.

### Phase 1 — Plumbing + flash lighting, no visible change ✅
* `renderer::FrameDynamics { frontier: Option<Frontier { origin, proper_time }>, flashes }`
  (+ `FlashEvent`, `MAX_FLASHES = 16`) is passed per frame to `render_frame`,
  `GpuRenderer::render` and `GpuUniforms::build`. `main.rs` and `web.rs` hold an empty one;
  dynamic scenes will fill it.
* `GpuUniforms` / WGSL `Uniforms` carry `frontier_origin`, `frontier_active`, `frontier_tau`,
  `num_flashes` and 16 flash slots. The frontier fields are not read by the shader yet.
* Per-vertex `decided_at: [f32; 4]` on `Simplex4D`, interpolated into `HitRecord4D`, packed
  into `GpuAttr` / WGSL `Attr` / `HitRecord`; `DECIDED_AT_STATIC`, `with_decided_at`,
  `build_worldtube_simplices_with_decided`.
* **Flash lighting moved here from phase 2** (CPU `compute_flash_illumination` + WGSL
  mirror), because a GPU-vs-CPU render *with* flashes is the only end-to-end check that the
  new uniform layout is right. With no flashes the term is skipped entirely, so static scenes
  render exactly as before.
* **Tests:** `wgsl_struct_layouts_match_rust` (naga parses `render.wgsl` and compares the size
  and member offsets of `Uniforms`, `Attr`, `Node`, `Geom`, `Material` with the Rust
  mirrors); `gpu_matches_cpu_with_flashes` (two flash shells on every static scene, both
  shadow modes, also asserts the flashes visibly light ≥ 1% of pixels);
  `worldtube_decided_at_follows_steps`.

### Phase 2 — New views on static scenes ✅
* `ViewMode::{Frontier, ProphecySlice}` (`G` cycles all four) and `RenderMode::DecisionAge`
  (`M`), on CPU and WGSL; `/` emits a flash from the camera; `PageUp`/`PageDown` step the
  prophecy Δ (`RenderConfig::prophecy_delta`, 0.5–20 s). All of this is wired in `main.rs`,
  `web.rs`, and the `index.html` key map and buttons, and shown in the HUD and README.
* Shared state helpers live on `FrameDynamics` (`emit_flash`, `retire_flashes`, `shift_time`,
  `frontier_or_camera`) and `RenderConfig::step_prophecy_delta`, so both frontends call the
  same logic. When a static scene's clock wraps, flashes shift with it.
* **Decision age** = `T + R` (`analytic_decision_age`) for static geometry, measured from the
  frontier if there is one, else the camera. It is **negative inside `I⁺(O)`**, and those
  events are drawn dark slate as "undecided" rather than clamped to "just decided". The hue
  runs 4°/s up to 240° (60 s), because the draft's 16°/s saturated to the haze's violet
  beyond ~8 ls. Stamped geometry uses `frontier.proper_time − decided_at`.
* **Undecided haze** (`apply_undecided_haze`, the draft's `apply_causal_bubble`) draws only in
  the Prophecy view, which removes the draft's Frontier-view tint. The sky is left untouched
  (no veil).
* **Tests:** five new view/mode configs in `gpu_matches_cpu_reference`;
  `gpu_matches_cpu_decision_age_with_frontier` (stamped tubes + an offset frontier, both views);
  analytic age (`T + R`, and `2λ` on a boosted camera's past cone); flash slot
  eviction/retire/shift; Δ clamping; `test_player_flash_visible_after_round_trip`.
* **Known issue (pre-existing):** HUD line 3 overflows the 1240 px box in its longest
  combinations (isochrones + camera-slice shadows); the Prophecy label adds two characters.

### Phase 3 — Dynamic world skeleton + scene 6 (inert) ✅
* **Shared app state (`app.rs`, own commit).** `App` holds the scenes, camera, `RenderConfig`,
  `FrameDynamics`, time controls and (new) the `DynWorld`. Frontends map keys to
  `Action`/`HeldInput` and keep only backend, resolution, HUD visibility and presentation.
* **`src/dynamic/`.**
  * `body.rs`: `BodyState` (`f64` t/pos/vel/τ), `Body` (rest mesh, radius, `Motion`, history
    + parallel `decided_at`) and the frontier rule `is_decided`. The centre must clear
    `∂J⁺(O)` by `γ(1+β)r`, which bounds every vertex of the moving body in space *and* time.
  * `mod.rs`: `DynWorld`.
    * `new` back-fills each history from 200 s before the camera up to the frontier, stamped
      with the analytic decision time.
    * `advance(frontier)` is the scheduler (one pass, since bodies are inert) and prunes
      history older than 200 s.
    * `rebase`, and `build_scene`: the static table plus each body's tube, merged into
      straight segments (split at kinks and every 50 s) and sealed with a cap at its frontier
      tip.
  * `billiards.rs`: the scene. A resting rack and four movers bouncing off the rails, in
    separate lanes because pucks can't collide yet.
* **Wiring.**
  * `DemoScene::RelativisticBilliards` (key `6`, web button) and `DemoScene::is_dynamic`.
  * In dynamic scenes, `App` sets `FrameDynamics::frontier` to the camera event, never loops,
    and rebases lab time past t = 1000. It disables rewind, negative time scales, `[ ]`
    scrubbing and IJKL/UO moves (camera = ship).
  * The geometry is re-snapshotted at most every 0.1 s wall time while the world grows, and
    `App::scene_generation` signals frontends: natively `GpuRenderer::update_scene`; on the
    web `web_take_dirty_scene()` → JS `uploadScene(i)`, which destroys the old buffers.
* **Measured.** A snapshot is ~12.5k simplices and `build_scene` takes ~9 ms natively
  (`cargo test --release -- --ignored time_build_scene`). The web build holds ~57 FPS with
  the rebuild running. (The first cut, with a finer sphere and 25 s segments, was 32k
  simplices / 27 ms.)
* **Not done (moved):**
  * The **input log** moves to Phase 9 (rewind/branching), the first thing that replays
    input. Phase 3's determinism test instead checks the property that matters now: histories
    are bit-identical however the frontier's motion is split into frames.
  * The **ship as a body** is just its recorded track (`DynWorld::ship`) until Phase 4 gives
    it a mesh and collisions.
* **Tests:**
  * every finalized step is decided, `decided_at` is non-decreasing and ≤ now, and the next
    step is still undecided (along an accelerating camera path);
  * histories are independent of frame chunking;
  * pruning, and causality surviving a rebase;
  * pucks stay on the table and bounce;
  * `step_back` inverts `step`;
  * the snapshot stays small;
  * GPU = CPU on a live dynamic world in all frontier views;
  * `App`: frontier tracking, rebuild cadence, forward-only time, rebase.
* **Known approximation:** the decided region (the complement of a convex cone) is not
  convex, so a tube prism between two decided steps can graze `I⁺(O)` by ~size²/distance.
  This is invisible at puck scale.

### Phase 4 — Pucks and spores ✅
* **`collide.rs`:** exact `f64` relativistic kinematics.
  * Elastic collisions reflect the momenta along the contact normal in the CM frame.
  * Mergers carry the total 4-momentum, so the rest mass exceeds the sum.
  * Two-body decays: fragments of rest mass `M / 2γ` fly back-to-back in the parent frame.
* **Scheduler (`DynWorld::try_advance`).** All bodies share a global step grid (`BodyState::step`;
  `t` is always derived from it). A body advances from step `k` only when:
  1. its next state is decided, and
  2. everything that could touch it at `k` is known: other bodies at `k`, or behind but
     unable to reach contact range at light speed; and the ship's recorded track (bodies near
     the ship wait for it).

  Its next state is then a pure function of finalized data. This replaces the plan's vaguer
  "neighbour rule". Isolated bodies stay tight against the frontier; clustered ones wait for
  their slowest neighbour.
* **Contacts are causal: impulses wait until they have crossed the body.** A contact that
  begins at step `k` computes its impulse exactly from both bodies' states at the touching
  point `P`, in a canonical order so the two impulses cancel. The body puts it in `pending` and
  feels it only at the first step where `P` is in the causal past of *every* point of the body
  (`Impulse::has_reached`: `|P − centre| + r ≤ Δt`). Until then it coasts on and overlaps what
  it hit, as a compressible body would.
  * Each contact acts once, when it begins (`Body::touching`).
  * Why: the first Phase 4 cut changed a body's velocity the very next step, so a push hopped
    a whole diameter per step and crossed a Newton's cradle ~7× faster than light (0.60 s for
    a 4.25 s light-crossing). It now takes 4.70 s (`cradle_pushes_no_faster_than_light`).
  * The causality property test now passes with **zero** slack.
* **Sticky = perfectly inelastic, without merging.** Merging two touching spheres into one at
  their centre would be action at a distance again. Each body instead gets its share of the
  total 4-momentum in proportion to its rest mass (`collide::stick`): both end up co-moving,
  their rest masses grow by `M / (m_a + m_b)`, and each switches to the glowing material from
  that step (`Body::material_changes`). Sharing by energy instead would *lower* a resting
  target's rest mass, which is why rest mass is used.
* **Births and deaths never share a step.** Spore fragments start at `k+1` from a parent that
  ended at `k`. The first version created products at `k`, where they collided with their own
  parents (runaway mass doubling); a test caught it.
* **Ammo** (`\` cycles; `Enter` fires at 0.6c along the view in the ship frame):
  * elastic puck;
  * sticky puck;
  * spore: a clock-faced cube that pops after 2.5 s of its own time into two spores (1.2 s
    fuse), whose fragments are pucks.

  Projectiles leave the ship's center and ignore the ship until clear. Their launch state is
  fixed by the firing input itself, so it is exempt from the "decided" check.
* **Ramming.** The ship is a heavy (6×) sphere of radius 0.8 on its recorded track. Collisions
  hand it exactly the 4-momentum the puck lost (`ship_kicks`). `App` keeps each kick in flight
  until its news has crossed the hull to the camera at the centre, then boosts the camera's
  4-velocity.
* **Table.** The rails reflect, and the felt absorbs vertical motion, so shots fired from above
  land and slide instead of flying off. Rails are static and uninfluenceable, so their
  instant reflection carries no information. The rack is spaced (gaps ≈ 1.1) and the movers
  run in separate lanes, so nothing collides in the back-filled past.
* **Frontier view fix.** Bodies are only finalized once all of them is decided, so tips trail
  the frontier by at least `γ(1+β)r`, and clustered bodies by more. The fixed 0.14 s offset put
  every frontier ray behind every puck. `FrameDynamics::frontier_lag` (the largest decision
  age of a live tip, plus a step, capped at 5 s) now pushes the view origin back accordingly.
* **HUD/keys.**
  * `App::scene_description` shows `[ENTER] FIRE <AMMO> | [\] AMMO`, and the HUD font
    gained `\`.
  * `Enter`/`NumpadEnter`/`\` are wired natively, and on the web as codes 25/26 with buttons.
* **Tests:**
  * collision/merge/decay 4-momentum conserved to 1e-9;
  * the elastic shot sets ≥ 2 rack pucks moving;
  * the sticky shot leaves shot and target co-moving, heavier and glowing; `stick`
    conserves 4-momentum and matches the merged rest mass;
  * Newton's cradle: the push crosses no faster than light;
  * Frontier-view rays hit every live puck with the lag, and none without;
  * a spore fired at 0.8c pops after `γ·T` (± one step) into two fragments;
  * ramming hands the ship exactly the puck's lost 4-momentum;
  * the **causality property test**: two runs with identical input to `O` and extra shots
    after it agree on all 22k compared states outside `I⁺(O)` with no slack, and differ inside;
  * the scheduler is lazy only when waiting on a neighbour;
  * the Phase 3 invariants still hold with interactions;
  * `App` firing/ammo and ship kicks.

### Phase 5 — Relays (scene 7) and HUD spacetime inset
Flash-driven state machines; flashes emitted by the simulation feed `FrameDynamics`. The HUD
inset is drawn in `hud.rs` for both native and web.
* **Reuse from the draft:** materials 11–12.
* **Tests:** relay `k` lights at its retarded time from the trigger.

### Phase 6 — Moths (scene 8)
`retarded_state` (§2.3), dumb vs smart steering.
* **Reuse from the draft:** materials 13–14.
* **Tests:** a retarded lookup on an inertial worldline matches the closed form.

### Phase 7 — Two-level BVH + GPU arena (only if needed)
Only if phase 3–6 measurements show the 10 Hz full rebuild is too slow on web or causes
visible stale tips in Frontier view. Static scenes must stay pixel-identical.

### Phase 8 — Local continua: Relativistic Pool (scene 9) and Strings/Tethers (scene 0)
* **Relativistic Pool (scene 9, §5.10):** Hex-grid 2+1D complex Q-ball field ($h = c\Delta t$,
  $c_m = 0.75\,c \le \sqrt{2/3}\,c$), advanced cell-by-cell up to the union-of-cones frontier;
  rendered via a 3D `(x, z, t)` GPU ring-buffer texture sampled on the table slab in
  `render.wgsl` (no per-step BVH rebuilds).
* **Strings & Tethers (scene 0, §5.5–§5.6):**
  * **Nambu–Goto strings** (ported from `web/strings2d/index.html`) for exact $c$ transverse waves
    and reconnection.
  * **1D variational elastic tethers & rods** (staggered timelike spacetime diamonds) for
    longitudinal tugs, exact 1D Newton's cradle, and Bell's-paradox snapping.
* **Tests:**
  * **Pool:** zero-slack causality across the hex grid (bit-identical outside $I^+(O)$), exact
    $U(1)$ charge conservation to $10^{-14}$, bounded symplectic energy with zero secular drift,
    and Cherenkov wake angle $\sin\theta = c_m / v$.
  * **Variational tether / rods:** $(E, \mathbf{P}, \mathbf{L}, \mathbf{K})$ conserved to
    $10^{-12}$, far end reacts no earlier than $L / c_L$ (and never before $L/c$), clean
    breaking at $\lambda_{\max}$ conserving 4-momentum.
  * **Nambu–Goto strings:** transverse pulse arrival $= L/c$ to step precision.

### Phase 9 — Rewind, branching, ghost timelines, drone camera

### Phase 10 — Stretch: mirrors / photon pong, two-player Bell's Tow, local-field EM (not delay ODE)

### Draft code not carried forward
* The `DemoScene` variants, titles and descriptions for all five dynamic scenes, added in
  bulk. Re-add each with its phase, with descriptions that only mention controls that exist.
* `Scene4D.{flashes, frontier_origin, frontier_tau}`, and their copies in the GPU packing.
* `GpuUniforms::build_with_dynamic` as a separate entry point (folded into `build`).

---

## 9. Tests that keep it honest

* **Causality property test (the big one):** run the world twice with identical input up to
  `O`, then different input; assert that every history step outside `I⁺(O)` is
  bit-identical.
* **Determinism:** replaying the input log reproduces histories bit-exactly. This holds on
  wasm too: a native test can't prove it, so add a check that compares a history hash printed
  by the web build against a hash recorded natively.
* **Monotone frontier:** no step is ever finalized inside `I⁺(O)`; `decided_at` is
  non-decreasing along each history.
* **Collisions:** total 4-momentum conserved to 1e-9 (f64), elastic and inelastic.
* **Strings & tethers:** Nambu–Goto pulse arrival times equal `L/c` to step precision;
  variational elastic tethers conserve $(E, \mathbf{P}, \mathbf{L}, \mathbf{K})$ to $10^{-12}$
  and never transmit disturbances faster than $c_L < c$.
* **Relativistic pool:** zero-slack causality on the hex grid ($h = c\Delta t$, $c_m < \sqrt{2/3}c$),
  exact $U(1)$ charge conservation ($10^{-14}$), and zero secular energy drift.
* **Spores:** decay lab time = `γ·T`.
* **Rendering:** GPU-vs-CPU diffs extended to each new view/mode and to a dynamic snapshot;
  static scenes unchanged pixel-for-pixel through every phase.

---

## 10. Open questions / risks

* **Wasm rebuild budget:** `Bvh4D::build` is single-threaded on the web. If a 10 Hz rebuild
  of a busy dynamic scene costs more than a few ms, phase 7 moves earlier. (Note: the
  Relativistic Pool uses a 3D GPU ring-buffer texture instead of BVH rebuilds.)
* **Variational tether Newton solve & gauge:** Each spacetime diamond needs a small 3–4
  variable Newton solve and a breaking threshold $\lambda_{\max}$ strict enough to keep
  $\lambda\,\Delta s \le \Delta\tau$ and $c_L < c$ everywhere.
* **Pool radiation / persistent ripples:** High-speed Q-ball collisions shed real waves that
  persist in a closed reflective pool; decide per-scenario between fully conservative walls and
  gentle absorbing beaches at the rails.
* **Frontier jitter:** the frontier moves continuously but bodies step discretely; the
  Frontier view relies on the `δ` offset (or interpolated tip caps) to avoid flicker.
* **Scheduler starvation:** a chain of contacting bodies near the ship gates each other; keep
  the neighbour rule conservative but local.
* **Units.** The README mixes "m" and "light-seconds" (c = 1); pin this down before tuning
  sound speeds and accelerations.
