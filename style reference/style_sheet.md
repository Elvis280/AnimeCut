# Anime Edit Reel Style Sheet

Derived from the two reference edits in `reference/`:

| Reference | Duration | Resolution / FPS | Audio | Integrated Loudness / LRA / True Peak |
|---|---|---|---|---|
| **Orhun Dura** — *He Fight It Alone (MONTAGEM KURO)* | 29.08s | 720×760 @ 60 fps | AAC 44.1 kHz stereo | `-9.5 LUFS` / `12.5 LU` / `+0.7 dBFS` |
| **Naruto vs Pain** — *Montagem Coral × Vois Sur Ton Chemin × He's Back* | 59.45s | 720×800 @ 60 fps | AAC 44.1 kHz stereo | `-11.8 LUFS` / `12.6 LU` / `+0.9 dBFS` |

---

## 1. Narrative Structure & Pacing

Both edits share a **two-act "Dialogue Setup → Hard Beat Drop" structure**:

1. **Act 1 — Dialogue Buildup (~75–90% of runtime)**
   - *Orhun Dura*: `0.00s – 23.68s` (81% of video). Cuts every **1.5–3.3s** on speaker changes and reaction shots.
   - *Naruto*: `0.00s – 53.55s` (90% of video). Slower dramatic cuts every **2.3–12.0s**, accelerating into close-up reaction shots (`46.23s`, `47.20s`, `53.55s`).
   - **Pre-drop breath**: Brief audio dip + visual hold right before the climax line (*Orhun* dips to `-22.3 LUFS` momentary at ~`20.1s`; *Naruto* dips to `-27.5 LUFS` momentary at ~`48.1s` during Tsunade's isolated eye/lip shots).
   - **Hook line**: Short rhetorical question/reveal lands immediately before frame 0 of the drop (*"He fight it himself?"* / *"Naruto is... stronger than you know."*).

2. **Act 2 — Beat Drop Montage (~10–20% of runtime)**
   - *Orhun Dura*: `23.68s – 29.08s` (5.4s). **Exact 600 ms (36-frame @ 60 fps) beat grid**: `23.68, 24.18, 24.78, 25.38, 26.00, 26.60, 27.22, 27.83, 28.42s`.
   - *Naruto*: `53.55s – 59.45s` (5.9s). **Double-time bursts (310–660 ms / 18–40 frames @ 60 fps)**: `53.55, 54.30, 54.62, 54.93, 55.43, 55.95, 56.52, 57.18, 57.52, 58.15s`.
   - **Outro card**: Final ~1.3s (*Naruto* `58.15s – 59.45s`) cuts to a dark purple lightning 3D watermark card.

---

## 2. Transitions

### Buildup Transitions
- **Hard Dialogue Cuts**: Straight cuts synced to speech turn-taking and emotional beats.
- **Luma / Directional Motion Blur Cut**: Short 2–4 frame whip/blur transition into reveal shots (*Orhun* `14.1s–16.1s` sky/group pan; *Naruto* `46.2s` into Tsunade's close-up).
- **Double-Frame Flash Cut**: Quick 1–2 frame white/exposure spike used on dramatic emphasis (*Orhun* `20.02s–20.37s`, *Naruto* `34.07s–34.18s`).

### Drop Transitions
- **Beat-Locked Hard Cut + Impact Flash**: Pairs of scene-change spikes 1 frame (`0.017s`) apart (`24.18/24.20`, `24.78/24.80`, `26.60/26.62`, `27.22/27.25` in *Orhun*; `54.30/54.33`, `57.18/57.20`, `57.52/57.53` in *Naruto*) caused by **1–2 frame white exposure flashes / invert flashes** sitting on the cut point.
- **Contrast-Flip / Manga Panel Cut**: Alternates high-color glowing action shots with **desaturated black-and-white halftone/speedline manga frames** (*Orhun* `24.5s`, `27.5s`) and stark silhouette/red-glow frames (*Naruto* `54.5s`, `56.5s`).
- **Frame-Border Punch / Shake**: Torn/ragged black border vignette during aura shots (*Orhun* `23.7s`), slight black border inset on B&W speedline frames, and rapid directional shake/zoom-out on each beat.
- **Hard Cut to End Card**: Immediate snap from final impact frame to animated dark-neon logo card.

---

## 3. Sound Design & Mixing

- **Music Genre**: Phonk / Brazilian *Montagem* (*Montagem Kuro*, *Montagem Coral* remix) blended with emotional choral/cinematic beds in the buildup.
- **Dynamics & Loudness Contrast**:
  - **Buildup dialogue + bed**: Short-term loudness around `-13` to `-19 LUFS` (voice sits clearly on top of filtered/ducked music).
  - **Pre-drop dip**: Drop music/ambience `-8` to `-12 dB` momentarily (`-22` to `-27.5 LUFS`) to create tension.
  - **Drop impact**: Immediate **`+10` to `+12 dB` loudness slam** (*Orhun*: `-7.5` to `-6.2 LUFS` momentary; *Naruto*: `-4.0` to `-3.1 LUFS` momentary).
- **Master Target**: Aggressive social-media loudness (`-9.5` to `-11.8 LUFS` integrated, `LRA ~12.5 LU`). Keep limiter true peak at **`-0.5` to `-1.0 dBTP`** on exports to avoid inter-sample clipping (both reference files sit hot at `+0.7` to `+0.9 dBFS`).
- **Layering Rules**:
  - Keep spoken dialogue crisp and center-panned above the low-passed music bed in Act 1.
  - Trigger bass hit / Brazilian phonk kick + riser release on the exact frame of the first drop cut (`23.68s` / `53.55s`).
  - Sync visual impact flashes and shake peaks strictly to every kick/clap transient in Act 2.

---

## 4. Animations, VFX & Color

### Camera & Motion
- **60 fps Smoothness**: Native 60 fps output (with flow/interpolation for smooth slow pans during dialogue and crisp high-speed motion on the drop).
- **Subtle Continuous Drift**: Gentle push-in/zoom during dialogue holds so shots never feel static.
- **Impact Zoom + Directional Shake**: Fast ease-out scale punch (~115% → 100%) and micro X/Y shake on every beat drop frame.

### VFX Overlays
- **Chromatic Aberration (RGB Split)**: Heavy horizontal red/cyan split on hero typography (*"BLACK DRAGON"*, *"TAKE CARE OF IT"*) and high-energy drop hits.
- **Diagonal Halftone / Scanline Overlay**: Graphic poster feel layered over character pose frames (*Orhun* `25.3s`).
- **God Rays & Floating Particles**: Volumetric blue-white sky shafts (*Orhun* `14.1s`) and glowing embers/sparks on aura shots.
- **Color-Coded Glows**:
  - Soft white/gray feathered drop-shadow halo behind plain white captions for legibility on bright anime frames.
  - Saturated neon outer glow synced to line meaning (green upward arrows for *"HEAL YOU"*, golden/amber for power statements, cyan/blue for *"DONT TELL ME"* / *"WIND STYLE"*, crimson red for *"PAIN"* / *"AKATSUKI"*).

### Color Grading
- **Buildup**: Clean, slightly sharpened anime contrast with subtle vignette/edge darkening; brief high-key washed-out white grading for dramatic internal monologue (*Naruto* Tsunade close-up `41s–52s`).
- **Drop**: High-saturation, high-contrast pop with deep blacks, fiery orange/gold/crimson aura blooms, and alternating B&W monochrome impact cuts for maximum visual whiplash.

---

## 5. Typography & Captions

- **Two-Tier Contrast System**:
  - **Setup words**: Small, crisp uppercase geometric sans-serif (`Montserrat` / `Poppins` / `Inter`-style), clean white with soft dark radial backing blur for contrast.
  - **Emphasis / Power words**: Larger bold italic display or stylized serif/brush/script font (*"DEFEATED"*, *"HEAL YOU"*, *"BLACK DRAGON"*, *"SASUKE RIGHT NOW"*, *"STRONGER"*), styled with:
    - Outer neon glow matching context color (gold, red, blue, green).
    - RGB chromatic aberration fringe on shock/action words.
    - Occasional glassmorphic pill badge or horizontal accent rule (*Orhun* `10.0s` *"FLOCK CLEAN UP"*).
- **Word-by-Word Reveal Animation**:
  - Tight sync to spoken audio; words pop/scale/blur-in sequentially, with the previous phrase fading cleanly as the emphasis word lands.
  - Occasional contextual micro-motion (e.g., green upward arrows drifting past *"HEAL YOU"*, glowing `?` icon pulsing beside *"WHAT"*).
- **Watermark / Branding**:
  - Small subtle creator mark placed low-center during Act 1 (`JANiME` / `xUCHiHA` animated red-glow glitch bar).
  - Full-screen animated dark/purple 3D logo card at the end of the drop.

---

## 6. Quick Checklist for Building New Reels

- [ ] Export at **60 fps**, near-square vertical/feed aspect (`~720×760`–`1080×1140` or `1080×1920` for Reels/Shorts).
- [ ] Spend **75–90%** of runtime on dialogue/story buildup with `1.5–3.5s` cuts.
- [ ] Add a **pre-drop breath** (audio dip `-8` to `-12 dB`, close-up hold) right before the hook line.
- [ ] Drop straight into a **5–6s montage** locked to a **310–600 ms beat grid** (`18–36 frames @ 60 fps`).
- [ ] Layer **1–2 frame white/invert impact flashes** + **ease-out zoom punch** on every beat cut.
- [ ] Alternate **saturated glow frames** with **B&W manga/speedline frames** mid-drop for visual contrast.
- [ ] Pair **small clean uppercase sans-serif** setup captions with **large glowing/RGB-split emphasis words**.
- [ ] Target **`-10` to `-12 LUFS` integrated** with a **`+10` to `+12 dB` drop jump** (limit true peak to `-0.5` to `-1.0 dBTP`).
- [ ] Close with a **1.0–1.5s dark neon end card**.
