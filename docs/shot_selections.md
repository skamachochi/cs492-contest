# Highway to Hell - Shot Selections

## Selected Shots

### ✅ Shot 1: Wide Band on Stage
- **File:** `shot01_variations_v3.json` → keyframe `01b_refined`
- **Seed:** 2001
- **Status:** APPROVED
- **Notes:** First half has artifacts, second half excellent - nubjuki playing guitar looks great. Use second half or cut in after intro.
- **Settings:** guidance 6.3, frames 16
- **Observations:**
  - Lower guidance (6.0-6.2) creates "snowy" artifacts
  - Sweet spot seems to be guidance 6.3-6.5
  - Temporal coherence improves in second half of clips

---

### ✅ Shot 2: Convertible Freedom - Wide
- **File:** `shot02_variations.json` → keyframe `02d_wide`
- **Seed:** 3004
- **Status:** APPROVED
- **Notes:** Wide shot is perfect - stable, beautiful. Interior close-ups have color changing/jumping issues.
- **Settings:** guidance 6.3, frames 18
- **Observations:**
  - Wide shots >> close-ups for stability
  - 18 frames helps smooth motion
  - Accessories (sunglasses, scarf) difficult to maintain in close-ups

---

### ✅ Shot 4: Highway POV (Endless Road)
- **File:** `shot04_variations.json` → ALL VARIATIONS (04a, 04b, 04c, 04d, 04e)
- **Seeds:** 5001-5005
- **Status:** APPROVED - all 5 are great!
- **Notes:** Environment-only shots are rock solid. No character = no morphing issues.
- **Settings:** guidance 6.2-6.5, frames 18-22
- **Observations:**
  - Environment shots without characters: VERY STABLE
  - All variations usable - can pick based on color/mood needs
  - 20-22 frames work beautifully for motion

---

### ✅ Shot 6: Dashboard/Speedometer
- **File:** `shot06_variations.json` → 06a, 06b, 06d
- **Seeds:** 6001, 6002, 6004
- **Status:** APPROVED (3 out of 5)
- **Notes:** Bit unstable but "nice looking" - works for rock video energy. 06d is painterly (blue car but cool). 06c too unstable at extreme close-up. 06e failed (outside view).
- **Settings:** guidance 6.3-6.5, frames 18-20
- **Observations:**
  - Some instability acceptable for high-energy aesthetic
  - Extreme close-ups amplify instability problems
  - Wider/medium detail shots work better

---

### ✅ Shot 7: Highway to Hell (CENTERPIECE) 🔥
- **File:** `shot07_variations.json` → 07a, 07c
- **Seeds:** 8001, 8003
- **Status:** APPROVED (2 out of 5)
- **Notes:** 07a dark but flamey, good overall. 07c is epic - car driving toward camera with flames behind, well executed!
- **Settings:** guidance 6.2-6.4, frames 20-22
- **Observations:**
  - Wide shots with environment focus work well
  - Car as part of scene (not sole focus) = more stable
  - Dramatic lighting/effects are achievable at wide angles

---

## In Progress / Skipped

### ⚠️ Shot 9: Drummer Power - MOSTLY FAILED
- **Status:** Character + instrument interaction too complex, major morphing issues
- **Partial success:** 09e (elevated drums) - mostly coherent but doesn't look like drumming
- **Decision:** May use 09e or skip, move to Shot 7 centerpiece
- **Failed attempts:** 9a (merging), 9b (drums turn to guitar), 9c (no drums), 9d (drums barely visible)

### ⚠️ Shot 3: Lead Vocal Close-up - SKIPPED FOR NOW
- **Status:** Too much movement/dancing, microphone keeps disappearing, morphing issues
- **Decision:** Circle back later, try other shots first
- **Failed attempts:** 3a-3e (dancing too much), 3f-3j (still unstable)

### ⚠️ Shot 2b: Convertible Interior Angles - SKIPPED FOR NOW
- **Status:** Too unstable - morphing, scale issues, color shifts
- **Decision:** Use approved 2d_wide, can revisit interior angles later if needed
- **Failed attempts:** 2f (blue car), 2g (morphing), 2h (scale issues), 2i (morphing mess), 2j (bizarre)

---

## Lessons Learned

1. **Guidance sweet spot:** 6.3-6.5 (lower = snowy artifacts, higher = morphing/instability)
2. **LoRA scale:** 1.3 works well for nubjuki consistency
3. **Multiple characters:** Challenging for temporal coherence, expect some artifacts
4. **Prompt structure:** "nubjuki mascot" repeated + "blue plush" helps trigger LoRA
5. **Negative prompt:** Include "morphing, changing colors, flickering, unstable"
6. **Second half often better:** AnimateDiff stabilizes after initial frames
