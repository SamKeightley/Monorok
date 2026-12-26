# Monorok Flagship Game Specifications, Human Psychology, Reward Cycles & Level-Design Doctrine (`v21.0` Blueprint)

> **Purpose:** Establish the psychological, neuro-aesthetic, reward-loop, and architectural level-design foundations for **Monorok Engine (`v14.0`–`v21.0`)**, specify **15 original flagship games** (including **5 hard-sci-fi space games**) spanning the **73 First-Principles Engine Primitives (`#01`–`#73`)**, and define the **Kishōtenketsu Interactive Chamber Standard** for runnable examples (`prim_01`–`prim_65` in `SamKeightley/monorok-examples`).

---

## 1. Human Psychology, Cognitive Ergonomics & Neuro-Aesthetics in Systemic Engines

Physics-rich simulations fail as games whenever underlying math remains invisible to human intuition—turning principled causation into perceived randomness. Every Monorok game and interactive example must satisfy four evidence-based psychological pillars:

### 1.1 Self-Determination Theory (`SDT`: Autonomy, Competence, Relatedness)
| Psychological Need | Anti-Pattern in Legacy Engines | Monorok Systemic Design Principle |
|---|---|---|
| **Autonomy** *(Volitional choice over scripted lock-and-key)* | A door only opens if `has_red_keycard == true`; fire and ice spells deal flat HP numbers and ignore geometry. | Every obstacle is governed by `PhysicalSubstance` + `StructuralEquilibriumGraph` + `KirchhoffGridSolver`: pick the lock, freeze and brittle-shatter it (`EntropySHARC`), melt its hinge (`PhaseChangeContinuum`), short its `240 V` solenoid, or lure a guard via `MemeticGossipNetwork`. |
| **Competence** *(Mastery through accurate mental models)* | Hidden RNG crits or arbitrary scripted triggers break player predictions. | **Real-world physical priors transfer 1:1:** dry oak insulates `240 V`, steel conducts, snow muffles footsteps, hot smoke rises while heavy toxin sinks (`ChemosensoryPlumeField`), and corroded bolts (`GalvanicCorrosionCell`) fail first. When a player's real-world intuition works on the first try, perceived mastery spikes. |
| **Relatedness** *(Embodied social & historical presence)* | Omniscient hive-mind AI and spotless static worlds that forget everything. | NPCs hold fallible memories (`EpistemicBeliefWorld`), share rumors over audible speech and UHF radios (`MemeticGossipNetwork`), and inhabit rooms bearing permanent thermal, metallurgical, and forensic biographies (`ChronoSurfaceHistory`, `ForensicCausalGraph`). |

### 1.2 Cognitive Load Theory (`System 1` Pre-Attentive Signifiers vs `System 2` HUD Clutter)
Human visual/auditory working memory holds only `4 ± 1` chunks when reading abstract text (`System 2`), yet processes rich physical affordances pre-attentively in `< 150 ms` (`System 1`).

- **The Dual-Signifier Law (Mandatory for Primitives `#01`–`#73`):**
  > *Every simulated physical variable that can help or harm the player MUST emit at least one **pre-attentive optical signifier** and one **spatialized 3D acoustic signifier** `1.5 s – 4.0 s` before crossing a critical gameplay threshold.*
  - **Structural Yield (`#10` + `#39`):** Rainbow photoelastic fringes in glass/ice + accelerating Kaiser-effect creaks/rivet pops (`LithicWaveNetwork`) *before* Euler buckling.
  - **Thermal Danger (`#09` + `#11` + `#30`):** Airy oxide interference (`502 K` straw -> `546 K` violet -> `590 K` blue) -> `798 K` Draper blackbody glow + steam hiss *before* contact burns or melt.
  - **Electrostatic Breakdown (`#32`):** Dust levitation + purple corona shimmer + rising `48 kHz` crackle pitch *before* a Paschen lightning arc strikes.
  - **AI Suspicion (`#20` + `#36`):** Audible directional radio static (`DiegeticSpectrumField`), flashlight sweep narrowing, and vocalized uncertainty *before* combat alert.

### 1.3 Dopamine Reward-Prediction-Error (`RPE`) & Multi-Timescale Reward Cycles
Sustained engagement comes from nested **Anticipation -> Action -> Resolution** loops operating across three distinct biological timescales:

```mermaid
flowchart LR
    subgraph Micro["Micro-Loop (0.1 s – 3 s): Kinesthetic Juice"]
        M1["Player Input (Step / Strike / Ping)"] --> M2["< 8 ms Multi-Sensory Response"]
        M2 --> M3["Modal Impact Audio + Surface Ripple + Specular Spark"]
    end
    subgraph Meso["Meso-Loop (15 s – 3 min): Systemic 'Aha!'"]
        S1["Observe Environmental Affordances"] --> S2["Form Causal Hypothesis"]
        S2 --> S3["Trigger Chain Across 2–4 Primitives"]
        S3 --> S4["Positive Prediction Error ('Wait, that actually worked!')"]
    end
    subgraph Macro["Macro-Loop (15 min – 4 hr): Epistemic Mastery"]
        L1["Internalize New Physical Law"] --> L2["Re-contextualize Earlier Worlds"]
        L2 --> L3["Permanent Geomorphic / Homomorphic World Evolution"]
    end
    Micro --> Meso --> Macro
```

1. **Micro-Cycle (`0.1 s – 3.0 s` — Sensorimotor Agency):** Every footstep (`FOOTSTEP_STONE` / `METAL` / `SNOW`), sonar ping (`[F]`), weather shift (`[M]`), or tool strike produces immediate physical confirmation: surface stamps, specular clearcoat response, 3D modal resonance, and subtle camera weight.
2. **Meso-Cycle (`15 s – 3 min` — Hypothesis & Positive Surprise):** Dopamine phasic bursts peak not on predictable rewards, but on **positive reward prediction error**—when a player combines two rules (*"If I quench that `920 K` tempered glass skylight with rainwater..."*) and the engine honors it cleanly without a cutscene.
3. **Macro-Cycle (`15 min – 4 hr` — Knowledge Upgrades & World Scars):** Instead of `+3%` damage inflation, progression unlocks **new perceptual & causal verbs** (e.g., learning how to read `ForensicCausalGraph` cooling curves or `TriboelectricChargeField` grounding), transforming how the player sees every room from the opening hour.

---

## 2. Spatial & Architectural Level-Design Doctrine

Every showcase scene, flagship game vertical slice, and runnable primitive example (`prim_01`–`prim_65` in `SamKeightley/monorok-examples`, spanning primitives `#01`–`#73`) follows five spatial design rules:

1. **Prospect–Refuge Spawn Framing (Appleton):** Always spawn the player in a grounded **Refuge** (vaulted threshold, overlook terrace, laboratory observation bay) looking slightly downward or inward toward an open **Prospect** anchored by a vertical **Focal Landmark ("Weenie")** lit at a `3:1` luminance contrast ratio against its backdrop.
2. **Kishōtenketsu 4-Beat Spatial Teaching (Nintendo EAD Standard):** Arrange interactive spaces left-to-right or front-to-back in four legible beats without tutorial walls of text:
   - **Beat 1 — *Ki* (Safe Control Baseline):** Show the passive/safe state immediately in front of the player (e.g., dry oak plank across `240 V` rails—nothing trips).
   - **Beat 2 — *Shō* (Active Physical Contrast):** Adjacent comparison isolating the primitive's core variable (steel crowbar across `240 V` rails—sparks, brownout, $I^2 t$ trip).
   - **Beat 3 — *Ten* (Cross-Primitive Twist):** Introduce a second coupled law (water flood, temperature spike, portal scale shift, or NPC acoustic sensor).
   - **Beat 4 — *Ketsu* (Interactive Toybox):** Give the player a live `[E]` / `[F]` interactive trigger and full `360°` walk-around space to experiment freely.
3. **Material-Driven Acoustic & Visual Wayfinding:** Transitions between zones use `512×512` normal-mapped material shifts (`coursed_slate` -> `timber` -> `diamond_plate_steel`) that simultaneously guide the eye via specular roughness contrast and shift 3D footstep timbre + `ReverbZone3D` tail length.
4. **360° Silhouette & Backside Integrity:** Because players can walk and fly anywhere (`[V]` Walk / Free-Fly), every apparatus must have structural supports, rear lighting rims, and perimeter reference stanchions so no angle ever looks hollow or flat.
5. **Calibrated Human Anthropometrics:** Eye height `1.70–1.80 m`, waist-high observation rails `0.95 m`, crouch clearance `1.15 m`, doorway height `2.60 m`, comfortable walkable slope `<= 32°` (`min_slope_ny >= 0.84`).

---

## 3. Specifications for 10 Original Flagship Games (`Primitives #01` – `#41`)

### Game 01 — *CHRONOCLAST: THE GLASS-CLOCK CITADEL*
- **Genre:** Tactical Time-Forking Heist & Epistemic Stealth Puzzle
- **Core Primitives:** `MultiverseEngine` (`#01`), `InverseTimelineSolver` (`#04`), `EpistemicBeliefWorld` (`#20`), `MemeticGossipNetwork` (`#36`), `ForensicCausalGraph` (`#35`), `PhotoelasticStressOptics` (`#39`)
- **Psychological Hook:** *Omniscient chessmaster fantasy without trial-and-error reload frustration.* Players hold up to **3 simultaneous coexisting timelines** visible as translucent phase ghosts and collapse into the winning branch at will.
- **Core Loop & Reward Cycle:**
  - *Micro:* Fork a timeline (`0 ms` CoW) -> sprint past a sentry to test their sightline -> collapse back to the stealth branch while keeping your *own* epistemic map of the room.
  - *Meso:* In Branch A, toss a brass coin (`InverseTimelineSolver` arc) to lure Guard 1; before Guard 1 radios Guard 2 (`MemeticGossipNetwork`), jam the `450 MHz` repeater in Branch B and commit!
  - *Macro:* Steal relics from vaults guarded by forensic clockwork inquisitors who scan `ForensicCausalGraph` thermal footprints and `PhotoelasticStressOptics` floor-tile stress history—forcing you to leave *zero physical trace* in the timeline you choose to make real.
- **Signature Level Setpiece:** *The Triptych Gallery*—three concentric glass bridges suspended over an acoustic atrium. Walking on any bridge imprints photoelastic rainbow fringes; you must split into 3 timelines to hold counterweights simultaneously, then collapse onto the center vault island right before the inquisitor's lantern sweeps across.

---

### Game 02 — *IGNIS FEROX: SUB-KELVIN FOUNDRY*
- **Genre:** First-Person Thermodynamic Immersive Sim & Structural Sabotage
- **Core Primitives:** `PhaseChangeContinuum` (`#30`), `EntropySharcGrid` (`#09`), `StructuralEquilibriumGraph` (`#10`), `KirchhoffGridSolver` (`#13`), `ChronoSurfaceHistory` (`#11`), `GalvanicCorrosionCell` (`#31`), `ChemosensoryPlumeField` (`#22`)
- **Psychological Hook:** *Pure physical alchemy.* Every pipe, cable, girder, and puddle obeys continuous `40 K – 1,800 K` SI thermodynamics.
- **Core Loop & Reward Cycle:**
  - *Micro:* Vent liquid nitrogen (`77 K`) onto flooded diamond-plate decking -> watch `PhaseChangeContinuum` crystallize a glossy ice ramp under your boots (`clearcoat = 0.96`).
  - *Meso:* An armored turret blocks a corridor. Instead of shooting bullet-sponge HP, route saltwater onto its copper/steel power mount (`GalvanicCorrosionCell`), drop a steel bar across its `240 V` feeder (`KirchhoffGridSolver`) to trip its breaker, or superheat one load-bearing column (`1,480 K`) until `StructuralEquilibriumGraph` collapses the catwalk onto it!
  - *Macro:* Descend from frozen cryo-turbines (`SnowBlizzard` + brittle fracture) down to the `1,360 K` Draper-point magma core, mastering heat-transfer, pressure-relief, and electrical isolation across interconnected sectors.
- **Signature Level Setpiece:** *The Flooded Slag Lock*—release molten slag into a flooded canal: `PhaseChangeContinuum` flash-boils the surface into buoyant ceiling steam (`ChemosensoryPlumeField`, blinding high-mounted cameras while keeping crawl-level air breathable!) and solidifies a walkable obsidian causeway across the canal.

---

### Game 03 — *ABYSSAL ECHO (`9,000 METERS`)*
- **Genre:** Hadal-Trench Submersible Engineering, Biosonar Exploration & Tension Survival
- **Core Primitives:** `ChronoAcousticEchoTomography` (`#40`), `PhotoelasticStressOptics` (`#39`), `LithicWaveNetwork` (`#19`), `GalvanicCorrosionCell` (`#31`), `CausalWaveBus` (`#17`), `SparseBrickCsg` (`#12`)
- **Psychological Hook:** *Claustrophobic cozy-refuge inside a creaking iron hull surrounded by `90 MPa` pitch-black ocean.* Zero artificial hull-HP bar—you *read* and *hear* your vessel's structural physics directly.
- **Core Loop & Reward Cycle:**
  - *Micro:* Fire a `CausalWaveBus` active sonar pulse into `0 lux` water -> `ChronoAcousticEchoTomography` sweeps out at `1,500 m/s`, painting hydrothermal basalt chimneys in crisp high-impedance gold and soft biological silhouettes in eerie low-impedance crimson.
  - *Meso:* As depth increases, acrylic viewports develop `PhotoelasticStressOptics` rainbow fringes and hull ribs emit Kaiser-effect `LithicWaveNetwork` groans; walk to the breaker bay, weld a bulkhead brace (`SparseBrickCsg`), and replace depleted sacrificial zinc anodes (`GalvanicCorrosionCell`) before seawater corrodes the ballast valves.
  - *Macro:* Map a `12 km` abyssal rift while managing acoustic discipline—active sonar gives crystal navigation but alerts blind Hadal leviathans using the exact same `ChronoAcousticEchoTomography` field!
- **Signature Level Setpiece:** *The Black Smoker Trench*—silent-running with engines off, navigating solely by the passive acoustic illumination of erupting hydrothermal vents hitting canyon walls around you.

---

### Game 04 — *ASHEN STEPPE: THE LIVING WATERSHED*
- **Genre:** Co-Op Terraforming, Hydraulic Engineering & Wildfire Ecology Sandbox
- **Core Primitives:** `GeomorphicErosionField` (`#37`), `PhototropicBiomeField` (`#38`), `PhaseChangeContinuum` (`#30`), `TriboelectricChargeField` (`#32`), `AeroAcousticSynth` (`#18`), `IsomorphicComputeField` (`#27`)
- **Psychological Hook:** *Watching a barren volcanic wasteland bloom into a self-sustaining alpine paradise sculpted by your own hands.*
- **Core Loop & Reward Cycle:**
  - *Micro:* Carve a sluice trench (`SparseBrickCsg` / terrain tool) during `HeavyRain` -> watch `GeomorphicErosionField` carry silt downstream and pool clear meltwater in dry basins.
  - *Meso:* Irrigated basins + `SHARC` sunlight awaken `PhototropicBiomeField`—meadows, moss, and timber sprout organically where light and moisture meet! When volcanic ash storms roll in, `TriboelectricChargeField` charges ungrounded windmills until lightning arcs threaten dry grass—rewarding players who wire copper lightning rods into `KirchhoffGridSolver` battery banks!
  - *Macro:* Up to 8 co-op engineers build terraced aqueduct towns across seasons (`SnowBlizzard` snowpack -> spring thaw flood -> golden summer harvest) with zero desync via `IsomorphicComputeField` `Q16.16` lockstep.
- **Signature Level Setpiece:** *The Caldera Monsoon*—surviving a century-storm by opening emergency spillway gates so floodwaters carve a new canyon bypass instead of undermining town foundations.

---

### Game 05 — *COLD TRACE (`OBRA NOIR`)*
- **Genre:** Unscripted Physical-Forensics & Counterfactual Mystery Investigation
- **Core Primitives:** `ForensicCausalGraph` (`#35`), `ConfocalNlosScanner` (`#16`), `ChronoSurfaceHistory` (`#11`), `HolographicFlightRecorder` (`#02`), `InverseTimelineSolver` (`#04`), `ChemosensoryPlumeField` (`#22`)
- **Psychological Hook:** *Genuine Sherlockian deduction where clues aren't highlighted glowing icons—they are real physical laws.*
- **Core Loop & Reward Cycle:**
  - *Micro:* Scan a room with a thermographic lens and `ConfocalNlosScanner` picosecond laser (seeing around blind `90°` corners via 3-bounce wall transients!) to locate residual `EntropySHARC` heat signatures and lingering gun-smoke plumes (`ChemosensoryPlumeField`).
  - *Meso:* Query `ForensicCausalGraph`: Newton's cooling curve on a brass teacup proves it was dropped `110 s` ago; `ChronoSurfaceHistory` temper-blue oxide on a steel latch proves a `590 K` torch cut it; feed two ricochet craters into `InverseTimelineSolver` to reconstruct the shooter's exact 3D standing position!
  - *Macro:* Test competing suspect hypotheses inside diegetic `HolographicFlightRecorder` reconstructions until every physical trace in the room is accounted for—catching procedural culprits whose crimes were actually simulated in the engine minutes before you arrived.
- **Signature Level Setpiece:** *The Cathedral Belltower Case*—proving a sniper shot came through an open clerestory lancet during a thunderclap (`CausalWaveBus` acoustic masking!) by matching shattered stained-glass dispersion shards and bronze bell modal ring decay.

---

### Game 06 — *ESCHER'S BASTION (`SIM(3)`)*
- **Genre:** Non-Euclidean Scale-Shifting & Finite-Speed-of-Light Architectural Puzzle Adventure
- **Core Primitives:** `MetricPortalManifold` (`#33`), `CausalLightconeRelativity` (`#34`), `WaveFieldProbes` (`#14`), `PhysicalSubstance` (`#08`), `LandmarkSaveJournal` (`#29`)
- **Psychological Hook:** *Mind-expanding spatial epiphanies (*Portal* meets *Superliminal* meets *Outer Wilds*) with true hardware ray-traced reflections and physics continuity.*
- **Core Loop & Reward Cycle:**
  - *Micro:* Look through a `MetricPortalManifold` archway and see full `ReSTIR GI` sunlight and hear `RT60` cathedral choir acoustics streaming seamlessly through curved space; toss a `2 kg` basalt block through a `2.0×` conformal portal loop and catch a `16 kg` boulder (`m \propto s^3`)!
  - *Meso:* Enter the *Slow-Light Courtyard* ($c_{\text{eff}} = 18\text{ m/s}$ via `CausalLightconeRelativity`): sprint past a photonic pressure sensor *faster* than your own retarded optical image reaches the sensor, Doppler-shifting red laser barriers into harmless infrared!
  - *Macro:* Reconnect shifting architectural wings whose save states survive topological rotations seamlessly via `LandmarkSaveJournal`.
- **Signature Level Setpiece:** *The Recursive Bell Foundry*—ringing a tabletop bronze bell next to a `4×` scale portal so the acoustic wave emerges on the giant side as a sub-bass `LithicWaveNetwork` shockwave that shatters a pre-stressed crystal barrier.

---

### Game 07 — *SILENT SPECTRUM (`450 MHz`)*
- **Genre:** Tactical Electronic-Warfare Stealth & Extraction
- **Core Primitives:** `DiegeticSpectrumField` (`#15`), `MemeticGossipNetwork` (`#36`), `PerceptualSalienceCortex` (`#21`), `LithicWaveNetwork` (`#19`), `CausalIslandRollback` (`#26`), `PredictiveMotorCortex` (`#23`)
- **Psychological Hook:** *Every aspect of stealth—camo contrast, scope glint, floor vibration, radio diffraction, and guard rumor—is 100% physically real.*
- **Core Loop & Reward Cycle:**
  - *Micro:* Angle your rifle `12°` off-sun so `PerceptualSalienceCortex` suppresses `> 15,000 nit` Cook-Torrance GGX scope glint; step off bare `5,110 m/s` steel grating onto `FRESH_SNOW` drifts to decouple `LithicWaveNetwork` footstep vibrations.
  - *Meso:* Eliminate an isolated lookout inside a steel bunker (`8 mm` bulkhead acts as a `450 MHz` Faraday cage in `DiegeticSpectrumField`, blocking their distress call!), then key their captured radio outside a doorway so Fresnel diffraction carries a **spoofed `MemeticGossipNetwork` order** that marches the entire garrison to the wrong helipad!
  - *Macro:* Co-op tactical raids with `< 5%` subgraph `CausalIslandRollback` netcode where heavy loot (`28 kg` crate) visibly shifts your `PredictiveMotorCortex` spine lean and footstep seismic signature.
- **Signature Level Setpiece:** *The Radar Gorge*—advancing through canyon terrain during intermittent `Thunderstorm` lightning flashes while staying inside the geometric radar shadow (`WaveFieldProbes`) of basalt spires.

---

### Game 08 — *IRONWIND CORSAIRS*
- **Genre:** Storm-Sailing Airship Crew Action & Structural Broadside Combat
- **Core Primitives:** `TriboelectricChargeField` (`#32`), `AeroAcousticSynth` (`#18`), `StructuralEquilibriumGraph` (`#10`), `KirchhoffGridSolver` (`#13`), `CausalIslandRollback` (`#26`), `PredictiveMotorCortex` (`#23`)
- **Psychological Hook:** *Tactile, wind-howling shipboard mastery—reading the sky by sound and harvesting lightning to power railguns.*
- **Core Loop & Reward Cycle:**
  - *Micro:* Hear `AeroAcousticSynth` Strouhal rigging whistles rise in pitch (`f = St \cdot v / d`) -> trim sails `2 s` before a wind-shear gust heels the deck (`PredictiveMotorCortex` crew bracing!).
  - *Meso:* Fly deliberately into a volcanic ash squall so `TriboelectricChargeField` charges copper collector sails, routing megajoules through `KirchhoffGridSolver` busbars into arc-cannons—while chopping away boarded enemy grapple lines before Paschen arcs jump to your powder magazine!
  - *Macro:* Target specific load-bearing keel struts (`StructuralEquilibriumGraph`) on rival dreadnoughts to snap their tailfin cleanly in half rather than grinding down a hull-HP bar.
- **Signature Level Setpiece:** *The Eye of the Anvil*—dueling between towering basalt sky-monoliths while lightning arcs leap dynamically between ships that sail within Paschen breakdown distance!

---

### Game 09 — *BLIND LABYRINTH OF LITHOS*
- **Genre:** Acoustic-Impedance Biosonar & Scent-Discipline Atmospheric Horror
- **Core Primitives:** `ChronoAcousticEchoTomography` (`#40`), `LithicWaveNetwork` (`#19`), `WaveFieldProbes` (`#14`), `ChemosensoryPlumeField` (`#22`), `EpistemicBeliefWorld` (`#20`), `SpeculativeSectorStreamer` (`#28`)
- **Psychological Hook:** *Transforming terror of total darkness into heightened sensory mastery—using sound as your flashlight when your predator hears the same waves.*
- **Core Loop & Reward Cycle:**
  - *Micro:* Tap a tuning fork gently against stone (`LithicWaveNetwork`) for short-range silent floor sense, or clap (`ChronoAcousticEchoTomography`) to reveal a `25 m` cathedral cavern painted in acoustic-impedance colors (`amber` timber bridge, `cobalt` water pool, `slate` granite, `crimson` chitinous stalker).
  - *Meso:* Watch faint bioluminescent spores drift to read air currents (`ChemosensoryPlumeField`), staying strictly **downwind** of the blind hunter while tossing a stone across a flooded gallery so `EpistemicBeliefWorld` updates its belief ghost `20 m` away from you!
  - *Macro:* Seamless zero-hitch labyrinth traversal (`SpeculativeSectorStreamer` prefetches `90°` tunnel branches ahead of sprints) ascending toward surface twilight (`Volcanic Basalt Monoliths` vista payoff!).
- **Signature Level Setpiece:** *The Whispering Colonnade*—crossing a shallow ankle-deep pool where every step emits both `SurfaceInteractionStamp` ripples and acoustic pings, timing your steps strictly inside rhythmic waterfall bursts.

---

### Game 10 — *ARCHITECT'S GAUNTLET*
- **Genre:** Asymmetric Physics Trap-Vault Builder vs Autonomous Speedrunner Swarm
- **Core Primitives:** `AdversarialSceneCompiler` (`#25`), `SymplecticContractSynthesizer` (`#41`), `InvariantSwarmProver` (`#06`), `TransactionalTickSandbox` (`#07`), `TemporalHotReload` (`#03`), `SparseBrickCsg` (`#12`)
- **Psychological Hook:** *Creative "Dungeon Master" joy paired with instant, ego-free playtesting feedback.*
- **Core Loop & Reward Cycle:**
  - *Micro:* Carve a `SparseBrickCsg` pitfall, wire a `KirchhoffGridSolver` tripwire, tweak pendulum mass, and watch `TemporalHotReload` (`< 1 ms`) re-project trajectories live in the viewport!
  - *Meso:* Hit **[Prove Vault]** -> `SymplecticContractSynthesizer` unleashes `1,024` parallel `MultiverseEngine` agents (Speedrunners, Rocket-Jumpers, Stealth Crawlers) across `JobPool` in `< 2 s` and renders glowing `.mrkflight` ghost trails showing the **exact sneaky ledge-skip** 3 agents used to bypass your trap!
  - *Macro:* Patch the exploit, achieve a certified `> 0%` fair-solvability + `0` cheese-skip badge, and publish deterministic `< 8 KiB` vaults guarded against mod crashes by `TransactionalTickSandbox`.
- **Signature Level Setpiece:** *The 60-Second Counterfactual Duel*—two players alternately place one physical hazard and run the swarm prover live on stage!

---

## 3B. 5 Flagship Hard-Sci-Fi Space Game Specifications (`Primitives #42` – `#65`)

### Game 11 — *RADIATOR RED (`0.00 Pa`)*
- **Genre:** Hard-Sci-Fi Orbital Corvette Combat, Thermal Stealth & Decompression Boarding
- **Core Primitives:** `StefanBoltzmannRadiatorLoop` (`#58`), `CryoBolometricSpaceStealth` (`#59`), `ChokedBlowdownHullBreach` (`#57`), `RcsControlAllocationMatrix` (`#56`), `WhippleHypervelocitySpall` (`#61`), `NestedInertialFrameBridge` (`#55`)
- **Psychological Hook:** *Submarine-style tension in real orbital physics (`The Expanse` meets `FTL` in walkable first-person).*
- **Core Loop & Reward Cycle:**
  - *Micro:* Drift silent on `24 K` liquid-$H_2$ nosecone cryo-stealth (`#59`), rotating smoothly on silent reaction wheels (`#56`) until momentum saturates; retract `1,100 K` glowing radiator wings (`#58`) before combat and race your internal heat-sink countdown!
  - *Meso:* A `10.5 km/s` railgun slug vaporizes against outer Whipple bumpers (`#61`), but a follow-up shot punctures Cargo Bay 2—triggering sonic choked decompression (`#57`) that pushes your hull off-axis while airborne sound fades to `0 dB` vacuum silence, leaving only magnetic-boot `LithicWaveNetwork` hull thuds!
  - *Macro:* Salvage asymmetric enemy thrusters (`RcsControlAllocationMatrix` automatically recalibrates around your shifted Center of Mass!) while avoiding persistent `46-minute` Gabbard orbital debris pinch rings.

### Game 12 — *AEROCAPTURE (`MACH 24`)*
- **Genre:** Seamless Star-to-Canyon Survey, Reentry Survival & Planetary Terraforming
- **Core Primitives:** `SuttonGravesAerocaptureSheath` (`#60`), `FeistelStarField` (`#52`), `SymplecticOrbitalPropagator` (`#54`), `GeomorphicErosionField` (`#37`), `PhototropicBiomeField` (`#38`)
- **Core Loop:** Warp across `O(1)` zero-RAM Feistel star sectors (`#52`), plot a symplectic Oberth capture (`#54`), and pilot manual `7.8 km/s` atmospheric aerocaptures (`#60`)—riding ablative PICA-X shield wear through `90 s` of ionized plasma RF blackout before landing in a volcanic canyon to seed living watersheds!

### Game 13 — *JOVIAN TETHER (`IO TORUS`)*
- **Genre:** Magnetospheric Skyhook Engineering & Radiation-Storm Survival
- **Core Primitives:** `MagnetosphericRadiationBelt` (`#62`), `ElectrodynamicTetherGravityGrad` (`#63`), `LorentzEddyBrakeField` (`#42`), `KirchhoffGridSolver` (`#13`), `TransactionalTickSandbox` (`#07`)
- **Core Loop:** Operate a `5 km` orbital skyhook inside a gas giant's radiation belt—harvesting megawatts of propellantless $\mathbf{I}\times\mathbf{B}$ tether power (`#63`), braking incoming ore pods contactlessly via copper Lenz eddy-chutes (`#42`), sheltering behind `30 cm` drinking-water walls during solar CMEs, and watching 2-of-3 `TMR` avionics (`#62`) scrub live cosmic-ray bit-flips!

### Game 14 — *LIGHT-CONE ADMIRAL (`4.3 LIGHT-MINUTES`)*
- **Genre:** Relativistic Deep-Space Fleet Strategy & Photon-Sail Interdiction
- **Core Primitives:** `RelativisticDeepSpaceComms` (`#65`), `PhotonSailRadiationPressure` (`#64`), `CausalLightconeRelativity` (`#34`), `MemeticGossipNetwork` (`#36`), `TheoryOfMindDeceptionPlanner` (`#50`)
- **Core Loop:** Command fleets across real light-minute delays (`#65`) using un-interceptable `1,550 nm` tight-beam lasers, launching gigawatt-pushed dielectric photon sails (`#64`—guarding `99.8%` mirror reflectivity against dust pitting!) and authoring autonomous contingency doctrines that outwit 2nd-order Theory-of-Mind (`#50`) enemy task forces while out of light-speed contact.

### Game 15 — *SPIN-RING NOIR (`CORIOLIS STATION`)*
- **Genre:** O'Neill-Cylinder Systemic Detective & Bio-Optical Stealth Thriller
- **Core Primitives:** `NestedInertialFrameBridge` (`#55`), `ForensicCausalGraph` (`#35`), `ScotopicPhotopigmentRetina` (`#48`), `PavlovianThreatConditioner` (`#49`), `ErgodicInformationCamouflage` (`#53`)
- **Core Loop:** Solve unscripted crimes aboard a `3 RPM` spin-gravity habitat where thrown evidence curves spinward under `-2 omega x v` Coriolis (`#55`), preserve `98%` rod rhodopsin with a `655 nm` red detective lamp before cutting bulkhead lights (`#48`), condition guard patrols via Rescorla–Wagner trap bells (`#49`), and spot active-camo assassins by their sprint phase-lag shimmer across coursed deck tiles (`#53`)!

---

## 4. `Monorok v18.0` (`0.18.0`) Engineering & Example Specification (`#30` – `#41`)

Every new primitive in `v18.0` adheres strictly to `#![forbid(unsafe_code)]`, **zero external crate dependencies**, deterministic fixed-point or bounded-IEEE execution, and ships with a **walkable `1600×1000` Kishōtenketsu 3D Acoustic Lab example (`prim_30`..`prim_41`)** featuring `[E]` interactive live experimentation, `512×512` PBR normal maps, environmental controls, and 3D WASAPI spatial sound:

| # | Primitive Type | Crate & Spec ID | Governing Physical / Mathematical Law | Kishōtenketsu Interactive Example (`prim_30`..`prim_41`) |
|---:|---|---|---|---|
| `30` | `PhaseChangeContinuum` | `monorok-sim` (`PHY-017`) | Enthalpy-porosity Stefan moving boundary ($H = c_p T + f_L L_f$) + `IdealGas` sealed steam pressure ($\Delta P = nRT/V$). | **`prim_30_phase_change_continuum`**: Ice bridge -> molten water -> resolidified barrier + sealed steam hatch pop (`[E]` toggle torch/cryo). |
| `31` | `GalvanicCorrosionCell` | `monorok-sim` (`PHY-018`) | Standard electrode potential ($\Delta E^\circ$) + Faraday electrolysis mass loss ($\Delta m = \frac{I t M}{z F}$) + sacrificial Zn anode protection. | **`prim_31_galvanic_corrosion_cell`**: Copper-on-steel seawater bolt rusting to structural failure vs Zn-protected twin (`[E]` flood brine). |
| `32` | `TriboelectricChargeField` | `monorok-sim` (`PHY-019`) | Triboelectric surface charge $\sigma$ accumulation + Paschen's Law dielectric breakdown ($V_b = \frac{B p d}{\ln(A p d) + C}$). | **`prim_32_triboelectric_charge_field`**: Ash-wind rotor charging ungrounded sphere until 3D Paschen arc jumps to grounded rod (`[E]` ground switch). |
| `33` | `MetricPortalManifold` | `monorok-scene` (`PHY-020 · REN-H17`) | $\text{SIM}(3)$ conformal portal transition Jacobians ($x' = s R_{AB} x + t_{AB}$, mass $m' = s^3 m$) for rays, waves, and rigid bodies. | **`prim_33_metric_portal_manifold`**: Paired `2.0×` scale portals transforming raycasts, wave pulses, and rigid-body momentum (`[E]` launch sphere). |
| `34` | `CausalLightconeRelativity` | `monorok-sim` (`DET-012 · REN-H18`) | Retarded worldline intersection ($t_{\text{ret}} = t - r / c_{\text{eff}}$), Lorentz factor $\gamma$, relativistic Doppler $D$, and aberration. | **`prim_34_causal_lightcone_relativity`**: High-$\beta$ shuttle at $c_{\text{eff}} = 20\text{ m/s}$ showing retarded ghost vs true pose & spectral blue/redshift (`[E]` cycle $c_{\text{eff}}$). |
| `35` | `ForensicCausalGraph` | `monorok-ai` (`AI-011`) | Newton cooling inversion ($\Delta t = -\frac{1}{k}\ln\frac{T - T_{\text{env}}}{\Delta T_0}$), substance contact transfer, and Bayesian DAG trace query. | **`prim_35_forensic_causal_graph`**: Reconstructs exact sequence & timestamps of 3 unscripted room events from thermal & scuff traces (`[E]` scan). |
| `36` | `MemeticGossipNetwork` | `monorok-ai` (`AI-012`) | Signed epistemic belief packets over `CausalWaveBus` / `DiegeticSpectrumField` with covariance inflation ($\Sigma_{k+1} = \Sigma_k + \Sigma_{\text{hop}}$) & radio spoofing. | **`prim_36_memetic_gossip_network`**: Jammed bunker guard vs UHF radio relay vs spoofed decoy order luring patrol (`[E]` spoof radio). |
| `37` | `GeomorphicErosionField` | `monorok-scene` (`PHY-021 · REN-M12`) | Shallow-water hydraulic stream-power erosion ($E = K_e q^m S^n / H_{\text{rock}}$), sediment deposition, and talus angle-of-repose ($\tan \theta_r = \mu_s$). | **`prim_37_geomorphic_erosion_field`**: Live rainfall carving soft silt valley around resistant basalt spire into alluvial delta (`[E]` cloudburst). |
| `38` | `PhototropicBiomeField` | `monorok-scene` (`REN-H19 · AI-013`) | `SHARC`-irradiance PAR photosynthesis growth, roof-shade dieback, soil moisture, and Rothermel wind-driven wildfire spread. | **`prim_38_phototropic_biome_field`**: Sunlit meadow vs roof-shaded moss dieback + windward grassfire & ash regrowth (`[E]` spark/rain). |
| `39` | `PhotoelasticStressOptics` | `monorok-sim` (`REN-H20 · AUD-016`) | Brewster stress-optic law ($\Delta n = C (\sigma_1 - \sigma_2)$) phase retardation + Voight's law ($\dot{\Omega} = A \Omega^\alpha$) pre-collapse acoustic emission rate. | **`prim_39_photoelastic_stress_optics`**: Loaded tempered-glass span showing rising rainbow stress fringes + accelerating creaks before failure (`[E]` add load). |
| `40` | `ChronoAcousticEchoTomography` | `monorok-audio` (`AUD-017 · AI-014`) | Time-of-flight multi-ray spherical wavefront returns classified by acoustic reflection coefficient $R = \left(\frac{Z_2 - Z_1}{Z_2 + Z_1}\right)^2$. | **`prim_40_chrono_acoustic_echo_tomography`**: Pitch-dark vault revealed by impedance-colored biosonar rings (`oak` vs `basalt` vs `steel` vs `water`) (`[E]` sonar clap). |
| `41` | `SymplecticContractSynthesizer` | `monorok` (`DET-013 · TOOL-008`) | Parallel multi-archetype rollout tournament computing empirical Pareto solvability frontiers & minimal `.mrkflight` exploit witnesses. | **`prim_41_symplectic_contract_synthesizer`**: Discovers a speedrunner ledge-skip in a trap room, patches geometry, and re-proves fair balance (`[G]` run prover). |

---

## 5. `Monorok v19.0` (`#42` – `#53`) & `v20.0` Space Wave (`#54` – `#65`) Engineering & Example Matrix

| # | Primitive Type | Crate & Spec ID | Governing Physical / Mathematical Law | Kishōtenketsu Interactive Example (`prim_42`..`prim_65`) |
|---:|---|---|---|---|
| `42` | `LorentzEddyBrakeField` | `monorok-sim` (`PHY-022`) | Faraday–Lenz motional eddy drag ($\mathbf{F} \propto -\sigma V B^2 \mathbf{v}_\perp$) + Joule $I^2R$ induction heating without mechanical contact. | **`prim_42_lorentz_eddy_brake_field`**: Copper plate drops gently through magnetic yoke & heats up vs glass slab free-falling (`[G]` boost Tesla). |
| `43` | `PiezoMechanoElectricCoupler` | `monorok-sim` (`PHY-023`) | Direct & converse piezoelectric tensor ($V = g_{33} \sigma t$, $\varepsilon = d_{33} E$) coupling footstep stress to `KirchhoffGridSolver` voltage. | **`prim_43_piezo_mechano_electric_coupler`**: Quartz floor tiles harvest impact voltage to charge a capacitor gate & ultrasonic chime (`[G]` drop weight). |
| `44` | `BernoulliCavitationWake` | `monorok-sim` (`PHY-024 · AUD-018`) | Cavitation number $\sigma_c = \frac{P_\infty - P_v}{\frac{1}{2}\rho v^2}$ + Rayleigh–Plesset microbubble implosion broadband sonar shriek. | **`prim_44_bernoulli_cavitation_wake`**: Silent sub-threshold hydrofoil vs high-RPM cavitating blade lighting up passive sonar (`[G]` throttle RPM). |
| `45` | `MirageRefractiveGradient` | `monorok-sim` (`REN-H21`) | Edlén air refractive index $n(T, P)$ + Eikonal ray curvature $\frac{d\mathbf{t}}{ds} = \frac{\nabla_\perp n}{n}$ bending sightlines & mirages. | **`prim_45_mirage_refractive_gradient`**: Superheated basalt tarmac creating inferior sky mirage & shimmering laser deflection (`[G]` heat burner). |
| `46` | `GranularJammingVault` | `monorok-sim` (`PHY-025`) | Mohr–Coulomb confining stress $\tau_y = c + \mu_J \Delta P_{\text{vac}}$ locking deformable granular bags into rigid climbable rock on vacuum pull. | **`prim_46_granular_jamming_vault`**: Conformable sand membrane molds to ramp & vacuum-locks into rigid load-bearing bridge (`[G]` toggle vacuum). |
| `47` | `PhononicBandgapMetamaterial` | `monorok-audio` (`AUD-019`) | Periodic Bragg scattering ($f_B = c / 2a$) + Helmholtz stop-band attenuation cloaking machinery alarm bands while passing speech. | **`prim_47_phononic_bandgap_metamaterial`**: Sonic-crystal pillar array silencing `850 Hz` turbine shriek while letting voice pass (`[G]` slide lattice). |
| `48` | `ScotopicPhotopigmentRetina` | `monorok-ai` (`AI-015 · REN-H22`) | Wald–Rushton rhodopsin bleaching & regeneration ODE + Purkinje mesopic shift + `655 nm` deep-red night-vision preservation. | **`prim_48_scotopic_photopigment_retina`**: `655 nm` red map room keeps `98%` night vision vs `4,000 lux` white flashbang dazzle (`[G]` trigger flash). |
| `49` | `PavlovianThreatConditioner` | `monorok-ai` (`AI-016`) | Rescorla–Wagner associative learning ($\Delta V = \alpha \beta (\lambda - \sum V)$) conditioning AI phobias, blocking, and bell-only feints. | **`prim_49_pavlovian_threat_conditioner`**: Pair steam bell with hazard until AI flees the harmless bell feint alone (`[G]` ring feint bell). |
| `50` | `TheoryOfMindDeceptionPlanner` | `monorok-ai` (`AI-017`) | Depth-2 recursive belief modeling (*"I model what you think I saw"*) driving feigned ignorance, bait staging, and ambush flanks. | **`prim_50_theory_of_mind_deception_planner`**: Depth-2 sentinel feigns walking past player's hiding pillar to spring a flank trap (`[G]` reveal decoy). |
| `51` | `TuringMorphogenesisShader` | `monorok-scene` (`REN-H23`) | Gray–Scott reaction-diffusion PDE ($\partial_t u = D_u \nabla^2 u - uv^2 + F(1-u)$) growing coral/lichen heightfields & PBR masks. | **`prim_51_turing_morphogenesis_shader`**: Mitosis spots vs labyrinthine coral ridges morphing live under chemical feed shifts (`[G]` seed reagent). |
| `52` | `FeistelStarField` | `monorok-sim` (`DET-014 · AST-011`) | Bijective 64-bit Feistel permutation + constructive invariant projection guaranteeing `O(1)` zero-RAM solvable star sectors & vaults. | **`prim_52_kolmogorov_procedural_seed_oracle`**: Instant random-access warp across guaranteed-solvable Feistel star vaults (`[G]` jump galaxy coordinates). |
| `53` | `ErgodicInformationCamouflage` | `monorok-ai` (`AI-018 · REN-H24`) | Kullback–Leibler spatial-spectral divergence $D_{\text{KL}}(P_{\text{fg}} \parallel P_{\text{bg}})$ + cephalopod chromatophore adaptation lag. | **`prim_53_ergodic_information_camouflage`**: Active-camo stalker blends at `0 m/s` on basalt but shimmers on high-speed sprint (`[G]` pulse sprint). |
| `54` | `SymplecticOrbitalPropagator` | `monorok-sim` (`ASTRO-001 · PHY-026`) | Yoshida 4th-order symplectic N-body integrator ($|\Delta E / E_0| < 10^{-9}$), $J_2$ nodal precession, Lambert solver & $L_1..L_5$ points. | **`prim_54_symplectic_orbital_propagator`**: Multi-body planet + moons + $L_4/L_5$ Trojan beacons & live Hohmann/Lambert transfer (`[G]` fire Δv burn). |
| `55` | `NestedInertialFrameBridge` | `monorok-sim` (`ASTRO-002 · PHY-027`) | Exact `f64`/`f32` rotating-frame bridge injecting $-2\boldsymbol{\omega}\times\mathbf{v}$ Coriolis & centrifugal terms across EVA airlocks. | **`prim_55_nested_inertial_frame_bridge`**: `3 RPM` O'Neill spin-ring bay showing spinward Coriolis curve vs `0-g` inertial hub (`[G]` toss test sphere). |
| `56` | `RcsControlAllocationMatrix` | `monorok-sim` (`ASTRO-003 · PHY-028`) | $\mathbf{r}_i \times \mathbf{F}_i$ wrench allocation + reaction-wheel saturation & automatic thruster re-trim after pod damage or CoM shift. | **`prim_56_rcs_control_allocation_matrix`**: 12-thruster corvette re-solving pure translation after losing 2 thrusters & docking heavy ore (`[G]` sever pod). |
| `57` | `ChokedBlowdownHullBreach` | `monorok-sim` (`ASTRO-004 · PHY-029 · AUD-020`) | Isentropic choked orifice blowdown ($\gamma = 1.4$), breach reaction thrust, `IdealGas` flash-chill, and airborne `0 Pa` silence fade. | **`prim_57_choked_blowdown_hull_breach`**: Punctured `101.3 kPa` bay venting to vacuum as airborne alarm fades to hull-conducted rumble (`[G]` seal bulkhead). |
| `58` | `StefanBoltzmannRadiatorLoop` | `monorok-sim` (`ASTRO-005 · PHY-030`) | Vacuum $Q_{\text{rad}} = \varepsilon \sigma A (T^4 - T_{\text{space}}^4)$ coolant loop, solar $\cos\theta$ load, and combat retraction timer. | **`prim_58_stefan_boltzmann_radiator_loop`**: `40 MW` reactor heating retractable `1,100 K` cherry-red radiator wings (`[G]` retract for combat). |
| `59` | `CryoBolometricSpaceStealth` | `monorok-ai` (`ASTRO-006 · AI-019`) | Aspect-dependent IR radiant intensity ($I \propto \varepsilon A T^4$) + `24 K` liquid-$H_2$ cooled nosecone baffle vs `920 K` aft radiators. | **`prim_59_cryo_bolometric_space_stealth`**: Corvette invisible head-on (`< 165 km` IRST) via `24 K` cryo shield vs `240,000 km` broadside flare (`[G]` yaw ship). |
| `60` | `SuttonGravesAerocaptureSheath` | `monorok-sim` (`ASTRO-007 · PHY-031`) | Sutton–Graves stagnation heating ($q_c \propto \sqrt{\rho/R_n} v^3$), PICA-X char recession, and `2e18 m^-3` plasma RF blackout. | **`prim_60_sutton_graves_aerocapture_sheath`**: Mach-24 reentry capsule glowing in ionized plasma sheath with live telemetry blackout (`[G]` steepen entry). |
| `61` | `WhippleHypervelocitySpall` | `monorok-sim` (`ASTRO-008 · PHY-032`) | Cour–Palais hypervelocity (`> 3 km/s`) bumper vaporization & expanding debris cloud vs monolithic plate rear-wall spallation. | **`prim_61_whipple_hypervelocity_spall`**: `10 km/s` micrometeoroid defeated by light Whipple standoff shield while punching solid armor (`[G]` fire slug). |
| `62` | `MagnetosphericRadiationBelt` | `monorok-sim` (`ASTRO-009 · RES-004`) | Dipole $L$-shell trapped belt + solar CME flux, hydrogen-rich water shielding ($\text{g/cm}^2$), and `TMR` avionics SEU scrubbing. | **`prim_62_magnetospheric_radiation_belt`**: `30 cm` water storm-shelter slashing dose & cosmic-ray bit-flips vs unshielded bridge (`[G]` trigger CME flare). |
| `63` | `ElectrodynamicTetherGravityGrad` | `monorok-sim` (`ASTRO-010 · PHY-033`) | Motional EMF ($\mathcal{E} = (\mathbf{v}\times\mathbf{B})\cdot\mathbf{L}$), $\mathbf{I}\times\mathbf{B}$ drag/reboost, and tidal gravity-gradient torque. | **`prim_63_electrodynamic_tether_gravity_grad`**: `5 km` orbital tether switching between megawatt power harvest & propellantless reboost (`[G]` flip mode). |
| `64` | `PhotonSailRadiationPressure` | `monorok-sim` (`ASTRO-011 · PHY-034`) | Specular $2\cos^2\alpha$ + diffuse radiation pressure, gigawatt laser beamer push, and Poynting–Robertson dust drag. | **`prim_64_photon_sail_radiation_pressure`**: `99.8%` dielectric photon sail tacking inward/outward & riding laser beam push (`[G]` fire laser array). |
| `65` | `RelativisticDeepSpaceComms` | `monorok-ai` (`ASTRO-012 · NET-007`) | Finite-$c$ light-time delay ($t_{\text{rx}} = t_{\text{tx}} + d/c$), relativistic Doppler, `1/r^2` link margin, and planetary occultation. | **`prim_65_relativistic_deep_space_comms`**: Tight-beam `1,550 nm` laser vs wide-beam S-band telemetry across light-delay & moon occultation (`[G]` send command). |
