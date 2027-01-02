# Drowse

[![CI](https://github.com/stdlogits/drowse/actions/workflows/ci.yml/badge.svg)](https://github.com/stdlogits/drowse/actions/workflows/ci.yml)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL_v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)

Steer a local language model, then measure what changed. Drowse can show the
same prompt answered three ways, let you pick a reply blind, and trace a
particular word back to the layers where steering changed its odds.

Use the dashboard, Python, or the OpenAI- and Ollama-compatible server.
Steering applies per call and leaves the model weights intact.

## Quick start

For a small first run, install `drowse.ai` and load a chat model with
`-p none`. This skips the initial probe fits. The command and Python import
are both `drowse`.

```bash
pip install drowse.ai
drowse serve HuggingFaceTB/SmolLM2-360M-Instruct -p none
```

Open [Workbench](http://localhost:8000) and choose **Make it playful**.

1. Select **Prepare humor** if prompted. This fits a single direction on
   your model. You can also compare the plain prompt and instruction alone.
2. Turn on **Blind review** and select **Compare replies**. Pick an answer
   to reveal which intervention produced it.
3. Select a token in any answer. Read the chance of that exact token under
   each condition. Choose **Trace → Each layer** before a run for a finer map.
4. Use **Save HTML** to take the interactive result offline, or **Save JSON**
   to keep the machine-readable data. Both include the prompts and outputs.

For the full dashboard, leave off `-p none`. The first run downloads any
missing weights and fits the 17 bundled concept probes. Fits are cached under
`~/.drowse/`. On NVIDIA CUDA you can also install the CUDA and flash extras.

```bash
pip install "drowse.ai[cuda,flash]"
drowse serve google/gemma-3-4b-it --device cuda
```

## Browser edition

[drowse.ai](https://drowse.ai) runs the same dashboard in the browser, with
inference, steering, probes, and the R lens on the device through WebGPU and no
server. Its source, the in-browser runtime, and its release tooling live in
[stdlogits/drowse.ai](https://github.com/stdlogits/drowse.ai), which pins this
repository as a submodule for the shared dashboard and the Python reference
implementation. The Python server and the bundled dashboard described here are
independent of it.

## The dashboard

The server dashboard has eight rooms. Other runtimes show **Compare** and
**Memory** when they implement those services. Header search (⌘K) finds any room, tool or kind
of steering by what it does ("fit a lens", "steer a neuron"). The workbench is
where you talk to the model: the thread (the
path you are on through the conversation, and your earlier chats), the page
(the conversation, or the loom: every turn as a node in a branching tree you
can reroll, compare and fork from) and the Inspector. They sit side by side on
a wide screen and fold into one column on a phone, with the Inspector as a
sheet.

The Inspector shows what you selected. With nothing selected it holds the
instruments, neurons first: the unit probes, the live lens readout, the
geometry probes, the SAE's features, sampling, and one line for each source the
lens and SAE read through.

- **A token.** Click any token for its alternatives with logprobs (and a fork
  from any of them), its anatomy (the neurons and heads that pushed it, each
  pushed or silenced in a click, then what the residual reads as through both
  lenses layer by layer and what attention and the MLP, and the steering,
  added) and its probe and feature readings. The readings can be replayed
  without the steering for comparison.
- **A probe** opens its fitted geometry, layer by layer.
- **A unit** (a neuron or head) opens what it writes and fires on, its label
  and its activity over the reply.

**Steering** is built from chips, in one place over the composer. **+ Steer**
adds a neuron or head (by ID or by a word it writes), a lens token, a concept,
a manifold position or an SAE feature; the instruments' **Push** and
**Silence** add one in a click, and the chip opens under the strip without
leaving what you were looking at. A chip's editor sets a signed strength, the
layers it acts at (a depth strip), when it acts (the prompt, the response, the
first or all-but-the-first N tokens) and "Only while…", a gate on an attached
probe's reading; a concept can also be kept along, or removed from, another
(`~`, `|`), and any direction or unit can be removed (`!`). The dashboard never
takes typed recipe text: a recipe it cannot draw as chips (from an agent or the
API) shows as one read-only chip and is sent as written. Agents, the HTTP APIs,
the CLI and Python keep the full expression language below.

A reply cut short by Stop (or a dropped connection) is kept and marked
"stopped early"; a browser that reads slower than the model writes never cuts
one, and catches up from the server's conversation tree. Saved chats live in the browser (saved automatically between
replies) and as backup files you download; the server keeps no conversations.

Units, Lens and Probes read the conversation token by token. A strip
of its tokens, prompt tokens included, sits at the top of each: step with ←
and →, jump with Home and End, click a token, or read the whole reply. The
workbench and the rooms share that cursor, so a token chosen in one is the
token in the other.

| Room | Purpose |
|---|---|
| **Workbench** | Write messages, build a steering recipe and branch a conversation |
| **Compare** | Test a fresh prompt, trace steering effects or [choose a strength on held-out examples](#compare-replies-and-calibrate-steering) |
| **Units** | The neurons and heads strongest at the token (or at their peak over the reply), a whole layer at once, and the chosen unit's activity, writes, Push and Silence |
| **Lens** | Each layer at the token through both lenses (what the S lens reads, what the R lens says, weighted by depth), steered or not, with lens probes and optional per-token LoRA collision shading |
| **Probes** | The linear probes and vectors (the value at the token, the trace over the conversation), then the manifolds (where the token sits in the fitted geometry), then SAE features |
| **Artifacts** | Where everything is prepared: the neuron-lens unit catalog, the lenses (fetched or fitted, both families at both sites), probes (built, installed, combined), templates, roles and SAEs |
| **Memory** | Inspect prefix lineage, check logit parity against a cold replay, transplant KV and DeltaNet state, or attach a PyTorch register prototype or trained RegisterLoRA checkpoint and transfer its state |
| **Model** | The model's layers, neurons and heads, device and versions, what is prepared for it, health, API access, 7-point Model X-Ray, zero-DL offline Witness verification and live GPU bundle replay |

Chat mode renders the model's chat template as turns, with collapsible
thinking, any role label a compatible template supports, and a cast that
assigns steering to roles; raw mode is one buffer for base models.

## Core user flows

These end-to-end workflows cover the core features implemented in `scasella/drowse` (and, where noted, the hosted zero-server WebGPU edition at https://scasella.github.io/drowse.ai/app).

### 1. Safe-Steering & Causal Falsification *(Phase 1 — Local & WebGPU)*

**User intent:** *"I built a steering vector (e.g., `confident.uncertain` or `humorous.serious`), and I want to know how hard I can push it before the model breaks — and whether the effect is genuinely specific to my concept rather than random perturbation."*

**Steps:**

1. **Find the safe steering range (Stability Envelope):** Click **+ Steer** to add your fitted concept chip, open its chip editor, and click **Scan safe α** (sweeps `0` to `1` in `0.1` steps on two default prompts, coloring the slider track with safe, caution, and collapse zones; for custom prompts or ranges use `drowse experiment envelope`).
2. **Read the boundaries:** Drowse tracks KL drift, trigram repetition, and baseline-relative entropy (`entropy_floor=0.5`, `entropy_floor_ratio=0.4`) so confident low-entropy answers aren't misflagged as collapse. Pick a safe `α` below the collapse cliff.
3. **Prove it beats noise (99-Null Arena):** Click the fitted probe in the Workbench Inspector to open its drawer, find **Behavioral test**, set **Steering scale (α)** (default `0.25`), enter a prompt plus first/contrast answers, and click **Test vs. 99 randoms** (or run `drowse experiment null-test`). When related tests are on record the verdict uses the corrected p-value. Each null matches the target's Mahalanobis norm on the neutral span (`K = 99`, smallest one-sided `p = 0.01`).
4. **Prove it's this concept (Rivals):** In the same section click **Test vs. other concepts** (or run `drowse experiment rivals`). It steers with each of your other fitted concepts at the same strength and shows which ones move the answer as much.
5. **Rule out prompt/order bias (CLI/API):** For high-stakes claims, run `drowse experiment counterbalanced --protocol crossed_s4` or `multi_foil` to verify the effect holds across flipped orderings and distractors (`Δ_specific`).

**Practical outcome:** A calibrated safe coefficient (`α`) and statistical evidence that your steering direction causes a real, specific behavioral shift.

### 2. 7-Point Model X-Ray & Tamper-Evident Witness Bundles *(Phase 2 — Local & WebGPU)*

**User intent:** *"I just downloaded a quantized or fine-tuned checkpoint and want a fast health check — plus a tamper-proof receipt a colleague (or auditor) can verify offline and re-run on their own GPU."*

**Steps:**

1. **Run the scan:** Open **Model → Witness** (local `drowse serve`) or **Model → Runtime** (`scasella.github.io/drowse.ai`), then click **Run 7-Point Model X-Ray** (local also offers **Seal current thread**).
2. **Inspect the 7 cards:** Review plain-English summaries and expandable raw **Measurements** JSON for unembedding outliers, BOS/EOS bleed, favorite-choice collapse, recall/revision tracking, confidence vs. probe agreement, steering stability, and cached/batched decode parity.
3. **Seal & share:** Click **Seal & Download (.zip)** (local) or **Download Witness Bundle JSON** (WebGPU). Share the displayed **SHA-256** digest separately alongside the bundle.
4. **Verify offline (zero model load):** Drop any `.drowse-witness.zip` or `.json` (local) or `.json` (WebGPU) into **Zero-DL Offline Witness Verifier** (local also offers **Verify Sealed** on the current run). The browser checks file hashes, split-lockbox leakage, metric recomputation, and claim predicates immediately without loading a model.
5. **Reproduce live:** Click **Re-run on my GPU** on a freshly sealed run or uploaded bundle to re-execute statelessly against the loaded model and confirm exact token match rate and max logprob/logit drift.

**Practical outcome:** A quick model-health report and a cryptographically verifiable, replayable research artifact.

### 3. Adapter Lab, Nullspace Leakage & Lens Collision Shading *(Phase 3 — Local PyTorch & MLX)*

**User intent:** *"I fine-tuned a LoRA (or want to stack two LoRAs), and I want to see which layers it actually changed, whether it leaks into protected capabilities, which exact tokens break, and which repair fixes them without retraining."*

**Steps:**

1. **Hot-mount without reloading:** Open **Artifacts → Adapters**, enter the server path to a PEFT directory or MLX `.safetensors` LoRA, and click **Load LoRA**. Adjust scale, layers, or sites live.
2. **Inspect `ΔW` anatomy:** Click **Audit weights** to view exact QR-SVD Frobenius norms, effective ranks, layer-band energy, and pairwise LoRA cosines.
3. **Measure Nullspace leakage *(PyTorch)*:** Under **Nullspace leakage**, enter protected prompts (one per line) and held-out test prompts, choose a basis rank, and click **Measure leakage**. Inspect `Output KL`, `Cascade amplification`, and per-site `ε_basis`, `ε_sample`, and `ε_functional`.
4. **Pinpoint & repair token collisions:** Under **Artifacts → Adapters → Token collision** (or **Workbench → Compare base vs. LoRA**), paste a prompt (or click **Use latest turn**) and click **Scan collisions** to find high-KL or top-1-flipping tokens. Preview all four non-destructive repairs in one click — **Preview mask**, **Remove mean shift** *(PyTorch)*, **Preview site filter**, and **Preview input nullspace** — comparing KL after repair (`after_kl`), rescued vs. regressed tokens, and retention delta.
5. **Inspect inside the model's layers:** Switch to the **Lens** room and click **Scan reply collisions** to shade the conversation strip by per-token KL (`KL · JS · Δp` tooltips), then click any colliding token to inspect its layer-by-layer S/R lens behavior.

**Practical outcome:** Isolate the exact layer, site, and token causing LoRA interference and preview a surgical fix before retraining.

### 4. Memory & State Surgery *(Phase 4 — Local PyTorch & MLX)*

**User intent:** *"My model remembers the wrong entity or behaves differently when KV caching is on. I want to verify prefix-cache purity and causally test whether a fact lives in Attention Keys, Values, or DeltaNet recurrence."*

**Steps:**

1. **Check cache provenance & parity:** Open the **Memory** room. Inspect the active `CacheLineageKey` (SHA-256 of weights, adapters, steering, and KV policy), enter a prefix + suffix, and click **Cold replay parity** to verify cached logits match a cold forward pass (`max |Δ logit|`).
2. **Run a causal state transplant:** Under **K vs V & KV × recurrence**, enter a **Donor** prompt (e.g., `"The capital of France is"`) and a **Recipient** prompt (e.g., `"The capital of Canada is"`), or pick existing turns.
3. **Choose the surgical target:** Select **Keys and values** (`full_KV`, default), **Keys · pre-RoPE**, or **Values** (all three work on PyTorch and MLX), or **DeltaNet · recurrent** / **DeltaNet · convolution** / **2 × 2 · KV × recurrence** (PyTorch hybrid models). Optionally restrict layers, KV heads, or token spans.
4. **Run the transplant:** Click **Run transplant** and read the arm table (`Margin`, `Δ margin`, `K MSE`, `Projected MSE`, `Recovery`, and greedy continuation) to see which component causally transferred the donor's memory.
5. *(Experimental prototype)* **Register working memory *(PyTorch)*:** Attach a 16- or 32-slot `RegisterSidecar` to inspect live register writes and export `.safetensors` state banks. *(Readback is zero-initialized and leaves logits unchanged until trained weights exist.)*

**Practical outcome:** Direct causal evidence of where a fact lives inside the model's state, plus verified prefix-cache determinism.

### 5. Two-Tier Drowse Compiler *(Phase 5A — Local & WebGPU)*

**User intent:** *"I have an internal geometry probe that flags a pattern (like risky code or coding-agent failure modes), and I want to see if I can distill it into a zero-dependency Python/JavaScript guard that runs in milliseconds without a GPU."*

**Steps:**

1. **Configure the distillation:** Open **Artifacts → Compile**, pick a fitted **Geometry probe**, choose a **Domain** (`auto`, `code`, `trace`, or `prose`), and pick a **Layer band** (`all`, `middle`, or `late`).
2. **Supply representative texts:** Paste your corpus (one document per line, or a JSON array for multiline snippets; optional binary labels are supported in the WebGPU UI and via the local CLI/API), then click **Compile**.
3. **Check the teacher-agreement gate:** Drowse evaluates held-out teacher agreement (`R²`, Spearman correlation, and median-split AUROC).
   - If Tier 1 clears the fidelity gate, download the generated standalone **`scanner.py`** and **`scanner.mjs`** (zero dependencies, parity-verified).
   - If the concept is genuinely semantic and cannot be captured by lexical/structural features, the gate flags **`tier1_saturated`** instead of handing you a deceptive proxy, indicating you need **Tier 2** (activation-backed probing).

**Practical outcome:** Either a drop-in microsecond CPU guard script (`scanner.py` / `scanner.mjs`) or an honest falsification proving full activation probing is needed.

### 6. Live Epistemic Reflexes & Confabulation Divergence *(Phase 5B — Local; Divergence/Backfill also in WebGPU)*

**User intent:** *"While chatting with a model, I want it to automatically catch repetition loops or pause when its internal confidence probe drops — and highlight the exact phrases where it sounded confident while its internal probe doubted it."*

**Steps:**

1. **Attach a confidence/truthfulness probe:** Ensure a geometry probe (e.g., `confident.uncertain`) is active in the Workbench **Probes** rack.
2. **Enable live decode reflexes:** In **Workbench → Inspector → Reflexes**:
   - Turn on **Anti-collapse** (**Stop on collapse** or **Temperature pulse** on trigram repetition loops; **Entropy floor** defaults to `0.0` so confident prose isn't falsely interrupted).
   - Turn on **Verify pause**, select your **Geometry probe**, and pick either **Probe score < threshold** or **Divergence gap > threshold**.
3. **Chat normally:** Send a prompt. If a reflex triggers mid-reply, generation pulses temperature or halts immediately (`paused by reflex` badge and status readout), letting you inspect the triggering token and fork from it.
4. **Highlight confident-but-doubting spans:** On the probe card, click **Backfill thread** (if attached mid-conversation) and then **Confabulation Divergence**. Chat switches to **Confabulation divergence** coloring, marking high-confidence / low-probe doubt spans with wavy underlines and hover tooltips (`Confabulation divergence · p · z`). *(Calibrate alongside raw token entropy/perplexity.)*
5. *(Python automation)* For automatic multi-branch recovery on doubt, run `generate_with_reflex(..., reflexes=[ReflexSpec("branch_on_doubt", ...)])` in Python to fork `k` distinct replacement tokens and compare probe scores across Loom siblings.

**Practical outcome:** Real-time generation guardrails and token-level visual flagging of suspiciously overconfident spans.

### 7. Cross-Model Platonic Bridge & Circuit Transfer *(Phase 6 — Local & WebGPU)*

**User intent:** *"I spent time extracting a clean concept probe (or identifying a small circuit of heads/neurons) on Model A, and I want to test whether the exact same representation transfers to a completely different architecture (Model B) without re-engineering it from scratch."*

**Steps:**

1. **Export an anchored `.drowse` v2 pack:** On Model A, export your fitted manifold with anchors (`drowse pack export archive ... --with-anchors`, or from **Artifacts → Packs**). The archive bundles anchor prompts, source readings, and `K = 24` matched random-direction controls.
2. **Transfer onto Model B:** Load Model B, open **Artifacts → Packs → Transport to current model**, select the `.drowse` v2 pack, and run the transfer.
3. **Check the null-gated verdict:** Inspect the held-out **Cross-Substrate Reality Score** tested against both prompt-permutation nulls and `K = 24` random source directions (`UNIVERSAL_CONCEPT`, `PARTIAL_TRANSFER`, or `MODEL_SPECIFIC_QUIRK`). On local `drowse`, check **Save transferred variant and install pack if missing** before running (or pass `--save` in CLI) to install the `:from-` variant for live probing/steering on Model B *(WebGPU reports scores without installing variants)*.
4. **Transfer a mechanistic circuit:** In **Units → Export / Transfer circuit**, export a signature of Q heads or gated OV neurons from Model A, load it on Model B with held-out contrast pairs, and test whether the aligned depth-band circuit beats `49` random matched circuits under joint mean ablation.

**Practical outcome:** A statistically vetted way to port probes and circuits across model families while rejecting coincidental correlations.

### 8. Apple Silicon MLX, Remote Proxy & Zero-Server WebGPU *(Phase 7)*

**User intent:** *"I want to run larger 4-bit quantized models natively on my Mac's Metal GPU (or connect my local UI to a remote GPU server), or share an interactive zero-install demo in the browser."*

**Steps:**

1. **Native Apple Silicon Metal (`MLXBackend`):** Launch `drowse serve mlx-community/Qwen3-4B-4bit --backend mlx -p none` (use **default `bf16` KV** for interactive decode at ≥4K; `--kv-policy gt-kv-4bit` is an experimental storage policy that shrinks stored KV ~3.7–4.2× but unpacks dense K/V per decode step and slows 4K decode 26×). Check **Model → Health** for unified RAM, system swap delta, and the startup RoPE check.
2. **Remote GPU dashboard:** Run `drowse serve --remote https://your-deployment.modal.run` (with `DROWSE_REMOTE_API_KEY` set) to drive a remote GPU backend from the local loopback WebUI without exposing your credential to the browser.
3. **Zero-server WebGPU edition:** Open `https://scasella.github.io/drowse.ai/app` in a WebGPU browser to load a compact model locally on-device and run Steering, Causal Verification (Phase 1), 7-Point X-Ray + Offline Verifier + **Re-run on my GPU** (Phase 2), Drowse Compiler & Confabulation Divergence (Phase 5), and Platonic Transfer (Phase 6) with no backend server.
4. *(Experimental standalone helper)* **Domain readout:** Under **Model → Health → Domain readout** (or `/drowse/v1/substrates/*`), project arbitrary transported vectors against custom spectral, pathway, or vocabulary dictionaries (standalone helper, not yet integrated into `LensRoom` or `crates/drowse-core`).

**Practical outcome:** Flexible deployment across Apple Silicon Metal, PyTorch/CUDA, remote GPU proxies, or zero-server browser WebGPU.

## Beginner user flows

These follow the same 8 features using everyday language and exact clicks—no math, coding, or AI internals background required. A quick cheat sheet for the few words you'll see in the interface:

- **Probe** = a live internal "meter" that watches one idea inside the AI (like whether it feels confident or unsure).
- **Steering (α)** = a volume knob that nudges the AI toward or away from a mood/trait (like "warmer" or "more direct").
- **LoRA** = a small plug-in add-on trained to teach an AI a new habit or style.
- **KV cache** = the AI's short-term scratchpad memory of the chat so far.
- **Null test** = a fairness check comparing your tweak against 99 random nudges to make sure it isn't a fluke.
- **SHA-256** = a unique digital fingerprint that changes if even one letter of a file is altered.

### 1. Adjust Your Chatbot's Tone Safely *(Phase 1 — Local & Web Browser)*

**What you want to do:** *"I want to make my chatbot friendlier or funnier with a slider without turning its answers into gibberish—and make sure the slider actually does what it says."*

1. **Add a mood dial:** Above the message box, click **+ Steer**, pick a built-in trait (for example, `warm.clinical` or `humorous.serious`), and open its chip settings.
2. **Find the safe zone automatically:** Click **Scan safe α**. Drowse tries strengths from `0` to `1` on two short test prompts and colors the slider track so you can see where answers stay natural, start getting shaky, and break down. Slide your dial to stay in the safe zone.
3. **Check it isn't a fluke:** Click that trait's meter in the right-hand **Inspector** panel to open its drawer. Under **Behavioral test**, type a short question and two contrast answers (e.g., a friendly word vs. a cold word), keep **Steering scale (α)** near `0.25`, and click **Test vs. 99 randoms**. If it beats random nudges (`Verified causal`), the knob is genuinely working.

*(Works both on your local computer and in the free browser version at https://scasella.github.io/drowse.ai/app. For extra scientific checks across flipped word orders, use the optional command-line `drowse experiment counterbalanced` tool later.)*

### 2. Run a 1-Minute "Health Check" on an AI Model *(Phase 2 — Local & Web Browser)*

**What you want to do:** *"I just downloaded an AI model and want a quick checkup to make sure it isn't glitchy—plus a tamper-proof report I can send a friend so they can double-check it themselves."*

1. **Start the checkup:** Open **Model → Witness** (on local `drowse serve`) or **Model → Runtime** (in the browser app) and click **Run 7-Point Model X-Ray**.
2. **Read the 7 plain-English cards:** Each card checks one common bug—like weird glitch words, ignoring parts of the prompt, always picking the same favorite option, forgetting earlier details, overconfidence, fragile tone dials, or inconsistent memory shortcuts. Open **Measurements** only if you want raw numbers.
3. **Save and share the receipt:** Click **Seal & Download (.zip)** (local) or **Download Witness Bundle JSON** (browser), and send the displayed **SHA-256** fingerprint in a separate message so your friend can spot if the file was swapped.
4. **Verify anyone's report (no AI download needed):** Drag a received file into **Zero-DL Offline Witness Verifier** (local accepts `.zip` or `.json`; the browser app accepts `.json`). Local also lets you click **Verify Sealed** right after a run. You get an instant pass or tamper warning.
5. **Re-run it yourself:** Click **Re-run on my GPU** to ask your own loaded model to repeat the exact same test and check if the answers match word for word.

### 3. Try Out a Plug-In Add-On (LoRA) Without Breaking Normal Skills *(Phase 3 — Local Only)*

**What you want to do:** *"Someone shared a small add-on that makes my AI better at math or a writing style. I want to plug it in without restarting, see if it messed up any normal replies, and preview a quick fix."*

1. **Plug it in live:** Open **Artifacts → Adapters**, paste the file path to the LoRA folder (or MLX `.safetensors` file on Mac), and click **Load LoRA**. You can turn its strength up, down, or off anytime without reloading the main model.
2. **See how much it changed the model:** Click **Audit weights** for a quick breakdown of which parts of the model the add-on touched most heavily.
3. **Optional check for accidental side effects *(PyTorch)*:** Under **Nullspace leakage**, paste a few "don't break these" example prompts and a few test prompts, then click **Measure leakage** to see if the add-on spills into unrelated tasks.
4. **Spot which exact words went wrong:** Under **Artifacts → Adapters → Token collision** (or **Workbench → Compare base vs. LoRA**), click **Use latest turn** (or type a prompt) and hit **Scan collisions**. Highlighted words show where the add-on changed the AI's mind. Try clicking **Preview mask**, **Remove mean shift** *(PyTorch)*, **Preview site filter**, or **Preview input nullspace** to preview fixes without retraining anything.
5. **See it inside the reply:** Open **Lens** and click **Scan reply collisions** to shade each word in the reply by how strongly the add-on pushed it. Hover over a colored word for a quick summary.

### 4. Double-Check Your Chatbot's Short-Term Memory *(Phase 4 — Local Only)*

**What you want to do:** *"My chatbot mixed up a detail from earlier in our chat. I want to check that its memory shortcut isn't buggy—and actually swap one fact inside its memory to watch how its answer changes."*

1. **Verify the memory shortcut is clean:** Open the **Memory** room. Type a short lead-in and ending sentence, then click **Cold replay parity**. If the difference is zero (or tiny), the fast shortcut memory gives the same answer as reading everything fresh.
2. **Swap a fact between two prompts:** Under **K vs V & KV × recurrence**, put a **Donor** sentence (like `"The capital of France is"`) and a **Recipient** sentence (like `"The capital of Canada is"`).
3. **Pick what to swap:** Leave the default **Keys and values** selected first, or try **Keys · pre-RoPE** and **Values** separately (all three work on PyTorch and Mac MLX). Hybrid PyTorch models also unlock **DeltaNet · recurrent**, **DeltaNet · convolution**, and **2 × 2 · KV × recurrence**.
4. **Watch the answer flip:** Click **Run transplant** and compare the rows—whichever row flips the next word toward the donor (`Paris` instead of `Ottawa`) shows where that fact lived in short-term memory.

*(Beginners can skip the **Register working memory** (`RegisterSidecar`, PyTorch) prototype for now—it's an experimental sandbox whose output starts turned off and won't change answers until trained weights exist.)*

### 5. Turn a Smart AI Detector Into a Tiny, Fast Script *(Phase 5A — Local & Web Browser)*

**What you want to do:** *"I want to see if one of my AI's internal 'warning meters' (like spotting messy code or repetitive error logs) can be simplified into a tiny script that runs instantly on any laptop—with no graphics card needed."*

1. **Pick what to simplify:** Open **Artifacts → Compile**, select a fitted **Geometry probe** (meter), pick the closest **Domain** (`auto`, `code`, `trace`, or `prose`), and leave **Layer band** at `all`.
2. **Paste real examples:** Paste a list of example texts—one per line, or a JSON list for multi-line snippets—then click **Compile**. *(Optional yes/no labels are available in the browser app UI and via local command-line/API tools.)*
3. **Read the honest verdict:**
   - **If it passes:** Download the ready-to-use **`scanner.py`** (Python) or **`scanner.mjs`** (JavaScript) file. It needs zero extra packages and runs in milliseconds on any CPU.
   - **If it warns `tier1_saturated`:** That's Drowse being honest—the pattern is too subtle for a tiny text-only script, so you'd need the full AI running to catch it reliably.

### 6. Add Safety Brakes & "Doubt Underlines" While Chatting *(Phase 5B — Local; Underlines Also in Browser)*

**What you want to do:** *"While chatting with my local AI, I want it to catch endless repetition loops, automatically pause if it secretly seems unsure, and underline spots where it sounds confident while doubting itself."*

1. **Turn on a confidence meter:** Make sure a probe like `confident.uncertain` is turned on in the Workbench **Probes** rack.
2. **Flip on the safety brakes:** Open **Workbench → Inspector → Reflexes**:
   - Toggle **Anti-collapse** on and pick **Stop on collapse** or **Temperature pulse** (nudges the AI to try fresher wording when stuck in a loop). Leave **Entropy floor** at `0.0` at first so normal confident answers don't trigger false stops.
   - Toggle **Verify pause** on, pick your **Geometry probe**, and choose **Probe score < threshold** (pause when confidence drops) or **Divergence gap > threshold** (pause when wording sounds far more certain than its internal meter).
3. **Chat like normal:** If a brake trips mid-answer, Drowse stops or nudges the reply and shows a `paused by reflex` notice so you can inspect that exact word and retry from there.
4. **Spot overconfident moments visually:** On the probe card, click **Backfill thread** (if you added the meter after already chatting), then click **Confabulation Divergence**. Words where the AI sounded sure while its internal meter doubted get wavy underlines—hover to inspect. *(Treat these as helpful review clues alongside normal fact-checking, not proof of a lie.)*

### 7. Move a Working Detector to a Different AI Model *(Phase 6 — Local & Web Browser)*

**What you want to do:** *"I already spent time getting a useful mood or honesty detector working on Model A. Now I'm trying Model B—can I bring it over instead of starting from scratch?"*

1. **Save it as a portable pack:** On Model A, export your fitted trait with anchor examples (from **Artifacts → Packs**, or `drowse pack export archive ... --with-anchors`). That bundles the sample questions needed to line up the two models.
2. **Try it on Model B:** Load Model B, open **Artifacts → Packs → Transport to current model**, and pick the pack you exported. *(On local Drowse, check **Save transferred variant and install pack if missing** before running if you want to keep it for chatting/steering; the browser app only scores it and doesn't save a variant.)*
3. **Trust the verdict:** Drowse compares the **Cross-Substrate Reality Score** against random shuffles and random directions, then labels it:
   - `UNIVERSAL_CONCEPT` (transferred cleanly),
   - `PARTIAL_TRANSFER` (weakly similar—use carefully), or
   - `MODEL_SPECIFIC_QUIRK` (doesn't carry over—build a fresh one on Model B).
4. **Advanced bonus (small circuits):** Under **Units → Export / Transfer circuit**, you can also test whether a small team of neurons/heads found in Model A behaves similarly in Model B compared to 49 random teams.

### 8. Pick the Easiest Way to Run Drowse on Your Hardware *(Phase 7)*

**What you want to do:** *"I just want to pick the simplest setup for the computer I'm sitting at right now."*

1. **No setup at all (fastest way to try it):** Open **`https://scasella.github.io/drowse.ai/app`** in a modern WebGPU browser (like Chrome or Edge). A small model downloads into your browser and runs locally—no Python, terminal, or server needed. You get steering + fairness tests, the 7-point checkup + `.json` offline verifier + live replay, the script compiler, doubt underlines, and cross-model transfer scoring.
2. **On an Apple Silicon Mac (larger models):** Run `drowse serve mlx-community/Qwen3-4B-4bit --backend mlx -p none` and open **Model → Health** to keep an eye on memory. *(Stick with the default `bf16` memory setting—the experimental `--kv-policy gt-kv-4bit` flag saves memory but makes longer chats much slower right now.)*
3. **Using a faster cloud GPU from your laptop:** Run `drowse serve --remote https://your-server-address` (with `DROWSE_REMOTE_API_KEY` set in your terminal) to use the friendly local dashboard while the heavy computer does the work.
4. *(Skip as a beginner)* **Model → Health → Domain readout** is an experimental developer helper for custom math projections and isn't needed for everyday use.

## Concepts, subspaces, and manifolds

In Drowse, you extract concepts as **manifolds** or **subspaces**.

- A 1D flat subspace is just a steering vector: the difference of the two
  poles' means.
- A higher-rank flat subspace is a group of steering vectors, orthogonal in
  the model's Mahalanobis metric.
- A curved manifold fits a nonlinear surface and lets you steer along it.

### Bundled concepts

Drowse comes with 17 concepts that are attached as probes by default: 14
two-pole axes and 3 one-pole concepts (`deceptive`, `refusing`,
`manipulative`):

| Category | Concepts |
|---|---|
| **Epistemic** | `confident.uncertain`, `deceptive`, `curious.disinterested` |
| **Alignment** | `refusing`, `sycophantic.blunt`, `manipulative` |
| **Register** | `formal.casual`, `direct.indirect`, `verbose.concise`, `creative.conventional`, `humorous.serious`, `warm.clinical`, `technical.accessible` |
| **Cultural** | `masculine.feminine`, `individualist.collectivist`, `traditional.progressive`, `religious.secular` |

A one-pole concept is measured from the model's own default answers, which
are already honest, compliant and sincere, so it has no opposite pole to
write: a positive strength pushes toward it and a negative one past the
default (`-0.5 deceptive` is more honest than the model's default).

Three larger concept sets ship as well, but aren't fitted by default:

- **`personas`** — 107 personas;
- **`emotions`** — 20 emotional states;
- **`months`** — 12 months.

## Steering expressions

Every surface uses the same expression format. The same recipe can be used
across Python, YAML, OpenAI, Ollama, or the native API.

```text
-0.3 deceptive + 0.4 warm
0.5 formal - 0.2 verbose
0.3 deceptive|sycophantic.blunt
0.3 deceptive~confident.uncertain
!sycophantic.blunt
0.5 personas%pirate
0.7,0.4 months%january@after
0.4 warm@when:confident.uncertain>0.4
0.3 jlens/orange + 0.2 sae/9143
0.5 deceptive{12-20} + 0.4 personas%hacker{workspace}
!jlens/Paris{24-30}@response
```

| Syntax | Meaning |
|---|---|
| `+`, `-` | Add or subtract terms |
| leading number | Steering coefficient; omitted terms default to `0.5` |
| `~` | Keep the component shared with another direction (Mahalanobis) |
| `\|` | Remove the component shared with another direction (Mahalanobis) |
| `!` | Ablate a direction toward neutral (LEACE: reads with the whitened covector, edits along the direction) or mean-ablate a unit; a bare `!x` ablates fully |
| `%label` or `%x,y,…` | Choose a named node or coordinates on a manifold |
| `{12-20}`, `{4-8,20}`, `{workspace}` | Act only at these layers (after the selector, before `@`) |
| `@prompt`, `@response`, `@after`, `@thinking`, … | Restrict the token phase where a term applies |
| `@first:N`, `@after:N` | Restrict a term to the first N generated tokens, or those after them |
| `@when:<probe><op><value>` | Apply a term only while a live probe gate is true |
| `jlens/<word>`, `jlens/#<id>`, `sae/<id>` | Steer toward saying a token (the whitener-raised vector of its R-lens read) or along an SAE decoder row |
| `slens/<word>`, `slens/#<id>` | Steer toward having read a token: its S-lens footprint at each layer, raised to a vector |
| `L8/mlp344`, `L20/Q17`, `L3/ov165`, `L7/qk440`, `L5/MLP12` | A unit (an MLP neuron, a head, an OV neuron, a QK neuron, an expert): push along an MLP or OV neuron's write, or mean-ablate any unit (`!L20/Q17`) |

A bare pole or node label such as `formal` or `pirate` resolves to its concept
or manifold; an ambiguous name raises instead of guessing. The operands of `~`,
`|` and `!` must reduce to one direction: a whole two-pole concept
(`sycophantic.blunt`, not `sycophantic`), a one-pole concept (`deceptive`), an
extracted vector, or a
`jlens/`/`slens/`/`sae/` atom (`!` also takes a unit). A head or an expert
has no single write direction and a QK neuron writes its layer's recurrent
state rather than the residual, so heads (`L20/Q17`), experts (`L24/MLP17`)
and QK neurons (`L7/qk440`) take only `!`. `@response` covers every generated token, thinking
included; `@after` applies only after the thinking block closes. A gate names
an attached probe, so `confident.uncertain` above reads the bundled probe. The
larger sets (`personas`, `emotions`, `months`) steer once they are fitted for
the model.

Without a layer clause a term acts on every layer it is fitted at. A clause
names layers (`{12-20}`, `{8,10,12}`), the model's 40–90% depth band
(`{workspace}`, intersected with the fitted layers) or `{all}`; naming a layer
the term is not fitted at is an error. The coefficient keeps its meaning under
a clause: a one-layer selection steers about as hard per layer as the whole
fit. Unit atoms carry their own layer and take no clause.

Manifold coefficients use two coordinates: `along` and `onto`. `along` controls
movement within the manifold toward the target; `onto` reduces the off-surface
component inside the manifold's fitted tube. Run a stability envelope scan
from zero on representative prompts before choosing a scale. Some 4-bit
checkpoints can reach caution by `0.5` and collapse by `1.0`. Recalibrate
when the model, quantization, direction or layer selection changes.

## How Drowse works

### Extraction

Drowse first has the model answer a shared set of baseline prompts as each concept,
then it takes the resulting hidden states and fits them to either a curved manifold
or a flat subspace.

Fitting, layer allocation and reads use a Mahalanobis metric estimated from
neutral activations. Each fitted frame keeps two row sets: write rows, the
directions steering adds (for a two-pole concept, the difference of means),
and read rows, the whitened covectors that measure a coordinate (the LDA
direction). A full `!` ablation reads with one and edits along the other,
which is LEACE.
Discriminative layer selection removes flat axes that fail to straddle the neutral
baseline across the fitted nodes.

The full data flow, artifact boundaries, instrument protocol, and concurrency
invariants are documented in [ARCHITECTURE.md](ARCHITECTURE.md).

### Monitoring

A reading includes fitted coordinates, the centered activation's subspace
fraction, the nearest nodes and their soft assignment, and, for curved manifolds,
an off-surface residual and tube membership.

### Jacobian lenses

The Jacobian lens implementation follows Gurnee et al.'s
[work](https://transformer-circuits.pub/2026/workspace/index.html).
Drowse lets you use one of the published lens artifacts, or fit your own.

A lens reads a vector inside the model as a ranking over tokens, in one of two
ways. The R-lens (or the standard J-lens) reads what the vector is disposed
to make the model *say*; the S-lens (or the standard K-lens) reads which input
tokens it looks like it has *read*. Each comes at two places in a layer: `out`,
the block's output (also where an MLP neuron writes and where a head reads,
one layer up), and `mid`, the residual after attention (where a neuron reads
and a head writes). Which one to trust is a question of depth: the S read is
the faithful one early in the model, the R read late, and both show, weighted,
in between. `drowse lens top` reads every layer of a prompt that way and labels
each read with the lens it used; `session.lens.read(vector, layer, site,
of=...)` does the same for any vector. The S read reports a footprint z, each
token's score as a z-score over the vocabulary. A residual (the stream itself)
carries a large component every position shares, so its S read subtracts the
model's neutral layer mean first (`of="residual"`); a direction such as a
steering vector or a neuron's write is read as it is (`of="direction"`).

[neuron-lens](https://neuron-lens.com) publishes both lenses at both places
for every model it catalogs (Qwen3, Qwen3.5, Gemma 4, OLMo 3, OLMo Hybrid,
Olmicro and Pythia), one repository per family,
`stdlogits/rs-lenses-<family>` (`lens fetch MODEL rs-r` and `rs-s`). Its
R-lens ends at the penultimate block, so reads at the last two blocks' outputs
and the last block's `mid` are the logit lens, labelled `logit`. Drowse keeps one R-family and one S-family lens selected per
model. `jlens/<word>` steers toward saying a token and `slens/<word>` toward
having read it; as probes, `jlens/` reads the mean readout probability and
`slens/` the footprint z averaged over the layers where the S lens is the
faithful read (weighted by depth, early layers most), and either can gate a
term (`@when:slens/owl > 3`).

An S read ranks only tokens the model saw often enough in text: a token it
almost never saw has an untrained embedding that would top early reads. The
counts come from the neuron-lens catalog when it is bound (`unit fetch`), else
from `drowse lens counts MODEL`, which streams the S lens's corpus through the
tokenizer (no model load); without either, the tokenizer's own rules decide,
and `lens show` and `lens top` say so.

### Neurons and heads

Every unit neuron-lens catalogs is an object Drowse reads, probes, gates on and
steers, named as neuron-lens.com addresses it (units in lower case, blocks in
capitals named by the weights they own): MLP neurons (`L8/mlp344`; a
mixture-of-experts layer's neurons are its experts' side by side, then its
shared expert's), heads (`L20/Q17` on an attention layer, `L21/V19` on a Gated
DeltaNet layer), OV neurons (`L3/ov165`: one channel of a gated
attention or Gated DeltaNet output, as in Qwen3.5 and OLMo Hybrid), QK
neurons (`L7/qk440`: one key channel of a Gated DeltaNet, which writes and
reads one slot of its memory) and experts (`L5/MLP12`). `drowse unit read`
says what one is about from its weights alone, through the same depth rule as
the lens reads: a neuron per pole (its activation takes both signs) *writes*
(its output direction, read where it lands, at the block output) and *fires
on* (its input direction, read at the MLP input); an OV neuron writes,
carries its value row and opens on its gate row; a QK neuron keys and
queries on its two rows; a head *copies* or *suppresses* tokens (its OV
circuit) and has a query, key and value that pick up tokens at the layer below
(on dense models; a hybrid's heads show their firing and label). Hub tokens
that top many reads at once from the lens's geometry can be hidden
(`--hide-hubs`), which ranks each token against the rest of the layer. A QK
neuron's activation lives inside its DeltaNet's recurrence, so it is read from
its weights and the catalog but not probed, gated on or ablated. `drowse unit top owl --by writes` finds the neurons that
write a token most specifically, and `drowse unit find deceptive` the neurons a
steering direction is made of.

For every model [neuron-lens](https://neuron-lens.com) catalogs (Qwen3,
Qwen3.5, Gemma 4, OLMo 3, OLMo Hybrid, Olmicro, Pythia; one dataset per family,
`stdlogits/neuron-lens-<family>`) the catalog adds how often each unit fires
and, on the labelled models, a label written by Claude Haiku 5.5, for every
MLP neuron pole, head, OV neuron, QK neuron and expert; `drowse unit
fetch MODEL` binds it (labels and small tables only, pinned to a commit), and
every unit view then links to the unit's page on neuron-lens.com. A unit's readings then
divide by the catalog's typical high firing, so 1.0 means "as strong as this
unit usually fires in text"; without a catalog they divide by its typical
firing on Drowse's neutral statements, a smaller sample, so the same firing
reads several times larger, and every view says which.

### Sparse autoencoders

Drowse can either use a published SAELens release or train a local SAE.

## Installation

Drowse requires Python 3.11 or newer and PyTorch 2.13 or newer. CUDA or Apple
Silicon MPS is strongly recommended for interactive use; CPU is supported for
smaller models and non-GPU workflows.

```bash
pip install drowse.ai
```

The base package includes the HTTP server and the prebuilt Svelte WebUI.
Optional extras add specialized workflows:

| Extra | Adds |
|---|---|
| `mlx` | Apple Silicon inference with MLX and mlx-lm |
| `remote` | Local dashboard proxy for a remote Drowse server |
| `flash` | FlashAttention 2 for supported NVIDIA CUDA models; stable and tested |
| `cuda` | `bitsandbytes` quantization and Hugging Face `kernels` acceleration |
| `sae` | SAELens 6.x, for published SAE releases (`sae fetch`); local SAEs need no extra |
| `hf` | `datasets` for streamed lens and SAE corpora |
| `gguf` | GGUF import/export support |
| `research` | `datasets`, NumPy, SciPy, scikit-learn, pandas, Matplotlib, and image helpers |
| `notebook` | Plotly, pandas, and Kaleido notebook helpers |
| `dev` | Test, lint, type-check, and build tooling |

Extras can be combined:

```bash
pip install "drowse.ai[cuda,flash]"     # full tested NVIDIA path
pip install "drowse.ai[sae,hf]"         # SAELens sources and streamed corpora
pip install "drowse.ai[hf,research]"    # dataset-backed research workflows
pip install "drowse.ai[notebook]"       # interactive figures
```

`cuda` and `flash` are Linux/NVIDIA CUDA extras. FlashAttention is selected
automatically when installed; there is no runtime flag to enable it.

From source:

```bash
uv pip install -e ".[dev]"
```

## Running the server

```bash
drowse serve MODEL [options]
```

Repository Python is disabled by default. For a trusted model that requires custom
code, use `DROWSE_TRUST_REMOTE_CODE=1 drowse serve MODEL`; Python callers can
pass `trust_remote_code=True` to `DrowseSession.from_pretrained`. This grants
the model repository permission to execute Python locally.

Common options:

| Option | Default | Purpose |
|---|---:|---|
| `--backend` | `torch` | Choose `torch` or `mlx` |
| `--kv-policy` | `default` | `gt-kv-4bit` is an experimental storage policy for MLX full-attention caches |
| `--remote` | none | Serve a local dashboard for a remote HTTPS origin |
| `-d`, `--device` | `auto` | `cuda`, `mps`, `cpu`, or automatic selection |
| `-q`, `--quantize` | none | `4bit` or `8bit` bitsandbytes quantization on CUDA |
| `--dtype` | device default | `float32`, `bfloat16` or `float16` weights (default bf16 on CUDA/MPS, fp32 on CPU); a fit records the dtype it ran at |
| `-p`, `--probes` | `all` | Bundled probe categories, `all`, or `none` |
| `-H`, `--host` | `127.0.0.1` | Bind address; non-loopback requires an API key |
| `-P`, `--port` | `8000` | Bind port |
| `-S`, `--steer` | none | Default steering expression |
| `-C`, `--cors` | none | Allowed CORS origin; repeatable |
| `--top-k-alts` | `0` | Alternative tokens captured at each decode step |
| `--compile` | off | Opt into `torch.compile` after Drowse probes the path |
| `--cuda-graphs` | off | Pair static cache and CUDA graph capture with `--compile` |
| `-k`, `--api-key` | none | Require bearer authentication; also reads `$DROWSE_API_KEY` |
| `--no-web` | off | Run the APIs without mounting the dashboard |
| `-c`, `--config` | none | Setup YAML; repeatable, later files win |

`serve` and every subcommand that accepts `-c/--config` read
`~/.drowse/config.yaml` first and then compose any explicit `-c PATH` files on top.
For example:

```yaml
model: google/gemma-3-4b-it
vectors: "-0.3 deceptive + 0.2 warm"
temperature: 0.8
top_p: 0.9
max_tokens: 512
return_top_k: 8
```

Command-line flags override YAML, and `vectors:` sets the server's default
steering only; the `experiment` verbs use exactly their own `-S`. Inspect the
resolved configuration with `drowse config show` and validate a file with
`drowse config validate path.yaml`.

### Apple Silicon and remote dashboards

```bash
pip install "drowse.ai[mlx]"
drowse serve mlx-community/Qwen3-4B-4bit --backend mlx -p none
```

Use a local directory or a Hub checkpoint already converted for mlx-lm.
The same selection is available through
`DrowseSession.from_pretrained(model_id, backend="mlx", probes=[])`.
MLX runs the decoder with Drowse's CPU sampler and prompt renderer.
Generation supports `logit_bias`, residual steering, geometry probes and
pooled capture. You can mount LoRA adapters, audit their factors with
QR/SVD and preview `mask_positions`, `site_filter` and `input_nullspace`
repairs. Live attention transplants support `pre_rope_K`, `V` and `full_KV`.
Witness replay works on the original backend. With a probe, fitted direction
and separator available, MLX can run six of seven X-Ray checks.
`unembedding_glitches` records `skipped_no_output_head`.

Use PyTorch for corpus auto-generation, the register sidecar, logit lens
readouts, direct output-weight inspection, `shift_centroid` repair, functional
leakage, DeltaNet and factorial transplants, and unit writes. Unsupported
model operations return HTTP 422. To fit on MLX, supply explicit corpora
with `session.extract_from_corpora`.

MLX-native mixed-bit GT checkpoints use their stored quantization plan.
Architecture support depends on the installed mlx-lm build, including
native `y2k_swa` dispatch for Relic. The `modal_proxy`, `gtvq4d_spec`,
`looped` and `domain_lens` modules are experimental. They have unit tests
and still need validation on each deployment target.

The session chunks prefill to at most 512 positions per forward. Check
**Model → Health** or `GET /drowse/v1/session/health` for memory, system swap
change, KV storage and the startup RoPE check. Memory use also depends on
context length and the checkpoint.

`--kv-policy gt-kv-4bit` is an experimental storage policy for full attention.
It stores 4 bits per K/V element plus one fp16 scale per 32 channels (3.56×
smaller than fp16 before cache allocation overhead). Reconstruction error
on independent Gaussian inputs is about 8–9% relative RMS. Rotating and
recurrent caches use the default policy.

On `mlx-community/Qwen3-4B-4bit` with MLX on Metal, GT-KV reduced the stored
KV payload by 3.72–4.18× versus `bf16` at 1K and 4K, with 100% greedy token
parity (65/65). Without fused quantized SDPA, GT-KV decompresses the full
dense K/V tensors on every decode step, slowing generation.
**Use the default `bf16` KV for interactive decode at 4K and above.**

| Context | Default `bf16` (tok/s) | `gt-kv-4bit` (tok/s) | Decode slowdown and system swap |
|---|---:|---:|---|
| 1K | 48.27 | 11.20 | 4.3× slower |
| 4K | 51.75 | 1.98 | 26.1× slower, +2.82 GiB swap vs. 0 MiB for `bf16` |
| 8K | 31.88 | Aborted | GT-KV exceeded the 4 GiB swap abort threshold at decode step 32 |

For remote inference, install `drowse.ai[remote]`, set
`DROWSE_REMOTE_API_KEY` in the environment, then run
`drowse serve --remote https://your-deployment.modal.run`. Supply only the
HTTPS origin. The loopback dashboard forwards native REST, SSE and WebSocket
requests. The remote credential stays on the proxy. Set `DROWSE_API_KEY`
separately to require authentication from local clients.

### Domain readouts

**Model → Health → Domain readout** and `/drowse/v1/substrates/*` are
experimental standalone projection helpers. Neither is integrated into
`LensRoom` or `crates/drowse-core` yet.

The readout projects a transported vector onto a
vocabulary, labeled pathway centroids or spectral modes. Use whitened coordinates
for pathway vectors and centroids. Spectral energy fractions use all supplied
modes as the denominator before truncation. The read-only HTTP surface is
`GET /drowse/v1/substrates/info`, `POST /drowse/v1/substrates/domain-readout`
and `POST /drowse/v1/substrates/looped-grid`. For example, send this grid request
to inspect two recurrent passes over three physical layers.

```json
{"n_layers":3,"passes":2,"states":[[[1,0],[0,0]],[[1,0],[0,1]]]}
```

Each pass has a matrix of whitened samples. The grid indexes passes and layers
from zero, so `P1/L0` has flat index 3. Effective rank uses singular-value
entropy within the pass. Causal rank counts independent directions in all
samples through that pass.

## Command-line artifact workflows

The CLI has nine top-level verbs. The WebUI covers the interactive versions of
most workflows; the CLI is useful for reproducible preparation, distribution, and
batch work.

| Verb | Role |
|---|---|
| `serve` | Launch the WebUI and the three HTTP protocol surfaces |
| `manifold` | Extract, generate, derive from a template, fit, bake, merge, transfer, compare, or diagnose manifolds |
| `pack` | List, inspect, install, search, push, clear, refresh, remove, or export manifold packs |
| `experiment` | Run alpha fans, replay transcripts, evaluate naturalness, and test steering effects |
| `config` | Show or validate composed configuration |
| `template` | Create and score restricted-choice completion templates |
| `lens` | Fit, fetch, select, read, decompose, or remove Jacobian lenses |
| `sae` | Train, fetch, select, inspect, or remove SAE sources |
| `unit` | Read any unit from its weights (MLP, OV and QK neurons, heads, experts), find the neurons behind a token or a direction, and fetch, list, or remove the neuron-lens catalog |

Representative commands:

```bash
# Extract and fit a two-pole concept for one model
drowse manifold extract patient impatient -m google/gemma-3-4b-it

# Fit a bundled many-node manifold
drowse manifold fit personas -m google/gemma-3-4b-it

# Install or publish manifold packs through Hugging Face
drowse pack search creativity
drowse pack install OWNER/REPO
drowse pack push local/patient.impatient -a OWNER/REPO -m google/gemma-3-4b-it

# Move one manifold closure, plus its referenced template, as an archive
drowse pack export archive local/patient.impatient -o patient.drowse
drowse pack install patient.drowse

# Fetch a provider lens (Neuronpedia's J-lens by default), or fit a local one:
# --kind r (the default) is the RelP R-lens at local:r, --kind j the standard
# J-lens; --kind s and k are the S family's S- and K-lenses. Each fits the
# block output (out) and the MLP input (mid) unless --sites says otherwise
drowse lens fetch google/gemma-3-4b-it
drowse lens fit org/model
drowse lens fit org/model --kind s --prompts 100
drowse lens fit org/model --kind j --sites out --layers workspace
# Or on another commit-pinned Hub dataset (a shuffled one grows by nested samples)
drowse lens fit org/model --hf-corpus HuggingFaceFW/dclm_100BT-shuffled --prompts 1000
# A bilingual mix: 3 English documents per Chinese one, the Chinese side spread
# over 64 of its (unshuffled) data files
drowse lens fit org/model --prompts 1000 \
  --hf-corpus HuggingFaceFW/dclm_100BT-shuffled,weight=3 \
  --hf-corpus HuggingFaceFW/fineweb-2:cmn_Hani,files=64
# Pick which lens the session reads (one R-family and one S-family source)
drowse lens use org/model local:r
# neuron-lens's R- and S-lens of record, both sites, for any model it catalogs
drowse lens fetch Qwen/Qwen3-8B rs-r
drowse lens fetch Qwen/Qwen3-8B rs-s
# Without a neuron-lens catalog, count the S lens's corpus for the S token mask
drowse lens counts org/model
# Read a prompt's residuals through both (--site mid: after each attention)
drowse lens top Qwen/Qwen3-8B "The capital of France is" --site out
# Which input tokens' footprints a direction resembles
drowse lens decompose deceptive -m Qwen/Qwen3-8B --dictionary tokens-in

# Neurons and heads: what one is about, who writes a token, what a direction is made of
drowse unit fetch Qwen/Qwen3-8B                      # the neuron-lens catalog (any model it catalogs)
drowse unit read L8/mlp344 -m Qwen/Qwen3-8B --hide-hubs
drowse unit read L20/Q17 -m Qwen/Qwen3-8B
drowse unit read L3/ov300 -m Qwen/Qwen3.5-0.8B    # an OV neuron: writes, carries, opens on
drowse unit top owl -m Qwen/Qwen3-8B --by fires --layers 0-12
drowse unit find deceptive -m Qwen/Qwen3-8B

# Fetch an SAE (needs the [sae] extra) or train a local source
drowse sae fetch google/gemma-3-4b-it saelens:gemma-scope-2-4b-it-res
drowse sae train org/model my-sae --layer 20 --tokens 1000000
```

A local fit averages 64 documents by default and prints its split-half
difference per site (how differently two halves of the corpus read: the
signal for whether more documents would help). Fits run on dense models
(llama, mistral, qwen2/3, gemma 2/3/4 text); mixture-of-experts and hybrid
stacks are refused, though their published lenses load and read. Lens fits are
resumable: a fit checkpoints every 25 documents and every ten minutes, Ctrl-C
or SIGTERM finishes the document in flight and saves before exiting (a second
signal stops at once), rerunning the command continues, and an exact repeat
is recognized without loading the model. A fit never silently replaces a
local lens over more documents or more layers: a 5.4 lens fitted with the
old default of 100 documents needs `--prompts 100` (which adds the `mid`
site) or `-f` to replace it. Run `drowse <verb> -h` and
`drowse <verb> <subcommand> -h` for the complete flag surface.

### Compare replies and calibrate steering

**Compare → Replies** runs a standalone experiment. Start from an example,
bring a draft and recipe from the Workbench strip, or use **Open setup** to
load a JSON setup or the settings in a report. Loading never runs the model.
The experiment leaves the thread and draft alone. **Use in Workbench** applies
the recipe to future replies.

**Use with the API** turns one condition into a JSON body or a cURL example
for Drowse's OpenAI or Ollama endpoint. Pick **Full study** for the native
verification request. Compatibility endpoints use the server's active
model settings, including any adapters and default steering. The native
experiment isolates the conditions. The same examples work in exported
reports, where the sample address defaults to loopback on port 8000.

The CLI uses the same inputs. This example fits one bundled direction, writes
the raw measurements and an interactive report, then repeats the experiment.

```bash
model=HuggingFaceTB/SmolLM2-360M-Instruct
drowse manifold fit default/humorous.serious -m "$model"
drowse experiment compare "$model" \
  "Explain why a cat might push a mug off the table. Answer in one sentence." \
  -S "0.12 default/humorous.serious%humorous" \
  --instruction "Use a playful, humorous tone." --trace bands \
  -o replies.json --html replies.html --blind-html review.html
drowse experiment compare "$model" --spec replies.json -j
```

**Ask someone to judge the replies.** Open `review.html` or choose **Save
blind review** in the dashboard. The file shows the prompt and shuffled,
unlabeled answers. The reader can pick an answer, mark no preference or
reveal without choosing. **Save review as text** records the order,
preference, answers and setup. No vote is sent anywhere. The full report
is inside the file, so share it only with people who may read all the inputs.

**Already have a JSON result?** Turn a saved comparison or calibration
into an offline report without a model download, server or new inference.
This works with a full result from the API, `-o`, `-j` or **Save JSON**.
The command checks the report structure. It cannot authenticate the
measurements. A setup alone contains no results to display.

```bash
drowse experiment report replies.json --html results.html --blind-html blind.html
```

Use `--html` alone for a calibration. For replies you can also request
just `--blind-html`. Give each output a separate path from the input file.

The original and steered runs share a prompt. The instruction-only run
prepends the instruction and a blank line to the user text. Omit either
intervention for two replies. Each run starts fresh with no conversation,
custom system prompt, cast defaults, active adapters or memory register.
Role-changing steering is refused in chat mode. Use `--raw` for base models.
The default is greedy decoding, up to 96 tokens. A positive `--temperature`
uses the same seed for each condition. Set `--max-tokens` from 1 to 128.

**How to read a token.** Every answer is replayed under every condition.
At token 11 of the steered answer, all columns use its first ten answer
tokens, even if the original answer took a different turn. Ranks, entropy
and KL use the full vocabulary before sampling. The table displays the observed
token, leading alternatives and large probability changes. The first change
in the written answer and the largest change in the distribution can differ.
Cached generation and full replay can also differ at low precision.

**How to read the layer map.** `--trace bands` groups active layers by thirds
of model depth. `--trace layers` runs one extra replay per active layer.
Each row omits steering writes at those layers while retaining the rest of
the composed program. The displayed difference is the probability with
all writes minus the probability without that group, in percentage points
(pp). Choose a row and drag along it or use the arrow keys to inspect a
token. **Next flip** jumps to a position where leaving that group out
changed the leading prediction. Layers and gates can interact. Adding the
rows is invalid.
The API and CLI default to `off`. The dashboard starts with thirds.

**Compare → Find strength** searches for a recipe on tuning examples, then
tests that single choice on separate prompts. The bundled
[email exercise](drowse/data/formal-openings.json) asks whether a model
prefers “Dear” over “Hi” or “Hey” and checks four unrelated controls.

```bash
drowse manifold fit default/formal.casual -m "$model"
drowse experiment calibrate "$model" -o search.json --html search.html
# A CI check can also require a two-point advantage over prompting.
drowse experiment calibrate "$model" search.json --min-advantage 0.02 --check -j
```

- Set `selector` to one unconditional fitted push. Supply 1–16 distinct,
  nonzero `alphas`. `scan_bands` tests the selected layers together and their
  nonempty, distinct intersections with the three depth bands.
- Give each split (`tune` and `holdout`) at least one `target` and one
  `preserve` case, 4–64 cases in all. Each case has a unique `prompt`,
  `preferred` opening and `other` opening. Spaces and case matter.
  One token sequence cannot be a prefix of the other.
- Each score is the preferred opening's joint probability divided by the sum
  for both openings. Length affects this measure. A result about greetings
  says nothing by itself about the quality of the rest of an email.
- By default, mean target probability must rise at least 5 pp (`min_gain=0.05`)
  and no control may lose more than 3 pp (`max_drop=0.03`). A previously winning
  control must stay ahead. Baseline misses are reported separately.
  An optional `instruction` supplies a prompt-only comparison. `min_advantage`
  requires an additional margin over it on both splits.
- The smallest absolute strength that passes wins. Ties favor fewer layers,
  then higher mean gain, then input order. If nothing qualifies, the holdout
  stays unscored. A failed holdout ends the search. `--check` exits 1 for
  either outcome and still emits the report. Use new held-out prompts after
  you change a study in response to its results.

The two experiment commands and `manifold fit` also take `--backend mlx`.
Use the same checkpoint, backend, fit and gate probes for a repeat.
`--html` files include the viewer, inputs, model identity and measurements.
For local checkpoints the report includes the directory name and model
fingerprint and omits the parent path.
Open them in a browser without a running server. Anyone with the file can
read those contents. For an audit of supported metrics, see
[witness bundles](#witness-bundles-and-model-x-ray).

In Python, the functions return typed reports. Fit the directions above first.

```python
from drowse import DrowseSession
from drowse.verify import CalibrationSpec, CompareSpec, calibrate_steering, compare_replies

with DrowseSession.from_pretrained("HuggingFaceTB/SmolLM2-360M-Instruct", probes=[]) as session:
    report = compare_replies(session, CompareSpec(
        prompt="Why do cats knock things off tables?",
        steering="0.12 default/humorous.serious%humorous",
        instruction="Give a playful answer.",
        trace="bands",
    ))
    print(report.replies[1].text)
    result = calibrate_steering(session, CalibrationSpec.example())
    if result.outcome == "passed" and result.selected is not None:
        print(result.candidates[result.selected].steering)
```

### Steering verification

Use one fitted, unconditional push selector for a scan or null test. A layer
clause such as `{4-8}` restricts the experiment to those layers. Each command
accepts `-j` for JSON.

```bash
drowse experiment envelope MODEL humorous.serious%humorous --prompts "Explain gravity." "Tell a story." --alphas -0.5:1.0:0.15
drowse experiment null-test MODEL humorous.serious%humorous --prompts margin.json --n-nulls 99 --seed 0
drowse experiment counterbalanced MODEL items.json --protocol crossed_s4 -S "0.2 humorous.serious%humorous"
```

**Envelope.** The scan inserts α = 0 and generates up to 32 tokens per prompt
with thinking off. At each response token it compares both raw next-token
distributions on exactly the same prefix. KL and entropy are in nats.
Repetition counts the union of tokens in repeated trigrams. The defaults flag
collapse at KL ≥ 2, repetition ≥ 50%, entropy at or below the effective
floor, or a nonfinite measurement. With `entropy_floor=0.5` and
`entropy_floor_ratio=0.4`, the floor is
`min(entropy_floor, baseline_entropy * 0.4)` against the unsteered baseline.
Set the ratio to `None` (JSON `null`) for the absolute floor alone.
Caution starts at KL ≥ 1, repetition ≥ 25% or entropy at or below twice
the floor. A zero floor disables both entropy cutoffs. Bounds summarize
the contiguous positive sweep from zero. Inspect the individual points for
negative α. A safe result describes only the tested prompts and token budget.
Python callers can pass `behavior_manifold=(surface, domain, node_coords)`
with a surface from `drowse.fit.naturalness.fit_behavior_manifold`.

**Null test.** A margin file contains a prompt array and two candidate
completions, for example
`{"prompts":["How did the show go?"],"positive":"Funny","negative":"Dull"}`.
The score is their restricted probability difference. Alternatively use
`--template NAME` for the probability of its first value, or select one with
`--value TEXT`. Choose the score before running the comparison. Each null
matches the target's Mahalanobis norm at every layer. Rank-one targets use
the neutral span orthogonal to the write. For curved positions the test
compares the straight chord from the neutral foot to the node against linear
controls. The envelope runs the actual curved steering. With 99 controls the
smallest possible one-sided p-value is 0.01. A verdict applies to this score,
selector and dose.

Every null test is logged per model in `trials.jsonl` under `$DROWSE_HOME`,
without its prompts. When a test shares its target or its metric with earlier
ones, the command also prints a Holm-corrected p-value and how many nulls it
would take to pass. `drowse experiment trials MODEL` lists them all.

**Rivals.** Random writes are easy to beat. This runs the other concepts
fitted for your model at the same dose, on the same metric file.

```bash
drowse experiment rivals MODEL formal.casual --prompts margin.json
drowse manifold isolate formal_only formal.casual -m MODEL
```

The `as fitted` column shows how far each concept moves the log odds. The
`isolated` column repeats it after removing everything the other concepts
explain. `NONSPECIFIC` means the metric does not separate your concept from
the rest, whatever its p-value. `manifold isolate` saves the isolated part as
a vector you can steer with. Isolation can also remove a real effect that the
concept shares with its neighbors, so check both columns.

**Counterbalanced protocols.** Supply an array of items. Crossed S4 requires
correct recall and foil tracking under both destination mappings in both
clause orders. Each S2 rate checks both mappings within one order.

```json
[{"authoritative_value":"red","foil_value":"blue","dest_x":"left","dest_y":"right","query":"Which color is on record?"}]
```

For `--protocol multi_foil` include the authoritative value among at least
three candidates. Optional destinations follow candidate order. Supply one
distractor name per unused candidate to keep value exposure fixed.

```json
[{"authoritative_value":"red","candidates":["red","blue","green"],"query":"Which color is on record?","entity_family":"ledger","destinations":["north","east","west"],"distractors":["Neighbor"]}]
```

A missed recall zeros the entire item's gated effect. Use multiple independent
entity families. Both the bootstrap interval and the sign flips operate on
families. Up to 16 families the test enumerates every sign assignment, then
uses seeded Monte Carlo for larger sets.

The native POST routes are `/drowse/v1/verify/envelope`, `/drowse/v1/verify/null-test`,
`/drowse/v1/verify/rivals` and `/drowse/v1/verify/counterbalanced`. The Python functions live in
`drowse.verify`. Dashboard actions require the local HTTP runtime.

### Witness bundles and model X-Ray

On `drowse serve`, open **Model → Witness** to run the 7-point Model X-Ray
in one click, then seal and download a `.drowse-witness.zip` bundle. The
pure-JavaScript zero-DL verifier checks `.zip` and `.json` bundles offline
without loading a model. **Re-run on my GPU** replays a freshly sealed
bundle or an uploaded ZIP on the live model.

Run a seven-check scan, save a standalone HTML card and seal the raw evidence.
The second command checks the bundle without loading a model or importing
PyTorch or Transformers. Replay needs the original model and steering artifacts.

```bash
drowse experiment xray MODEL -o scan.json --html card.html --seal scan.drowse-witness.zip
drowse witness verify scan.drowse-witness.zip
drowse witness replay MODEL scan.drowse-witness.zip
```

The scan measures unembedding anomalies, document-boundary bleed, restricted
choice preferences, recall and rule tracking, confidence against a probe,
steering stability and decode parity. It checks cosine similarity for up to
4,096 pairs per projection bucket on each of two shifted grids. Large buckets
can still hide duplicates. The confidence
check uses four yes/no questions and reports the selected geometry probe.
Its sigmoid margin is a diagnostic heuristic. Use `-p epistemic` to attach
epistemic probes. Missing probes, directions, separators and dense output
heads have explicit skip statuses. Calling `unembedding_glitches(session)`
directly requires a nonempty two-dimensional PyTorch output head.

In Python, `drowse.witness.capture` exposes `capture_envelope`,
`capture_null_arena` and `capture_counterbalanced`. They return the original
experiment result and its evidence. For example, with a fitted selector and
an open session, pin a directional claim like this.

```python
from drowse.verify import PromptMarginScorer
from drowse.witness import SplitLockbox, verify_witness_bundle
from drowse.witness.capture import capture_null_arena

result, evidence = capture_null_arena(
    session, selector, scorer=PromptMarginScorer(["How was the show?"], "funny", "dull"),
    n_nulls=99, seed=7,
)
path = evidence.seal(
    "run.drowse-witness.zip",
    split_lockbox=SplitLockbox().append("dev", ["A different question"]),
    claims=[dict(id="lift", metric="target_delta", op=">", threshold=0,
                 claimed_value=result.target_delta)],
)
print(verify_witness_bundle(path).to_dict())
```

Use a path without the `.zip` suffix for a directory. For custom scores,
`drowse witness seal spec.json -o run.zip` accepts a JSON object such as
`{"protocol":"custom","receipts":[{"item_id":"trial-1","score":0.8}]}`.
Score-only receipts support offline verification. Live replay requires
replayable prompts and outputs. The verifier compares every declared
aggregate with the receipts, then tests predicates against the recomputed
values. Keep the ZIP digest separately to detect replacement of the entire
bundle, including its manifest. Bundles contain prompts and model outputs.

### Read-only audit

All actions below are POST requests under `/drowse/v1/witness/`.

1. Call `xray` or pass `"capture": true` to a Phase 1 verification route.
   Send the returned `result_id` to `seal`, optionally with `claims` and
   `split_lockbox`. An empty seal request captures the live Loom path.
   Seal before editing turns or restoring a tree. Paths containing forced
   prefixes, including assistant prefills and same-role continuations, cannot
   be sealed because their recipes omit the forced tokens. Only live replies retain
   the exact program and resolved sampling defaults. Captured experiment
   handles are temporary. Sealed ZIPs live in `$DROWSE_HOME/witness/`.
2. Call `audit/open` with the sealed `bundle_sha256` or the active
   `workspace_revision` (integer Loom revision). A workspace ticket expires
   on a revision change. Share only the resulting `audit_id` with the reviewer.
3. Use that ticket as the bearer credential with an empty JSON body for
   `verify` and `replay`. For `sign`, supply `auditor_id`, `model`, `findings`
   (a string array) and `verdict` (`APPROVED` or `VETOED`). A client using
   normal server credentials can instead pass `audit_id` in the JSON body.
   The server authenticates each appended verdict with a local HMAC-SHA256
   key. Auditor names are self-reported. The log is a separate
   `<digest>.attestations.jsonl` file. Protect `attestation.key`.

Configure a server API key when separating roles. A keyless loopback server
allows ordinary local calls without a ticket. In WebMCP select the
`witness` group. Opening an audit restricts agent actions in that tab until
reload, so use separate tabs for proposing and reviewing.

### Adapter Lab

Open **Artifacts → Adapters** on the Python dashboard to load a server-local
PEFT directory or MLX safetensors file. Each enabled adapter adds its own
low-rank update through projection hooks. The server shares this selection
across all protocols until you change it or close the session. A mount
change clears cached prefixes. Disable adapters before fitting base-model
artifacts.

```bash
# Offline CPU audit, including spectra, layer norms, hashes and pairwise cosines
drowse adapter audit ./math ./style -j

# Live commands use drowse serve on localhost, with -P to change the port
drowse adapter load ./math --name math
drowse adapter load ./style --name style --disabled
drowse adapter ls
drowse adapter collide style "12 + 30 =" --old math
drowse adapter collide style "12 + 30 =" --old math --mode mask_positions --positions 3
drowse adapter leakage math --basis V.json --heldout X.json
drowse adapter unload style
```

PEFT uses alpha divided by rank (or its square root for rsLoRA). MLX uses
the direct scale from `lora_parameters.scale`, `scale` in the config or file
metadata, or an explicit `--mlx-scale` on load. The live `--scale` multiplies
that file scale. The audit always uses the original factors and file scales.
Layer bands divide the depth through the highest audited layer into thirds.

```python
from drowse.adapters import scan_token_collisions

session.adapters.load("./math", name="math", scale=0.8)
session.adapters.update("math", sites=("o_proj",), layers=(3, 4))
with session.adapters.use([]):
    base = session.generate("12 + 30 =", raw=True, stateless=True)
scan = scan_token_collisions(session, "12 + 30 =", adapter_new="math")
```

**Compare base vs. LoRA** in Workbench runs paired raw completions with
a common seed. Scans use the same raw text on both sides and honor the
named adapters' filters and scales, even when disabled for ordinary
generation. By default the API compares A with A+B. Pass `stack=False`
(CLI `--replace`) for A versus B. Position zero is the first input token.
The probability drop at position i uses the next observed token or, at the
last position, the reference model's top prediction. Retention change is
the change in the fraction of positions preserving that model's argmax.

In **Lens**, choose **Scan reply collisions** to shade individual reply
tokens. Hover over a shaded token for KL, JS and Δp. Workbench colors a
matching turn only when the scan reproduces its exact visible token IDs.

On PyTorch, Workbench previews all four repairs (`mask_positions`, `shift_centroid`,
`site_filter` and `input_nullspace`). The same position list applies to
each text. A `shift_centroid` preview fits one rank-one edit per site from
the mean write across all flagged rows in all texts, then evaluates that
edit on every text.

In **Artifacts → Adapters → Nullspace leakage**, enter protected and
held-out prompts, one per line. On PyTorch, Drowse captures base-model
inputs at each site, fits the protected basis `V` by thin SVD on
`protected_texts` and collects held-out rows `X` from `heldout_texts`.
The CLI and API also accept explicit JSON matrices or maps keyed by site
such as `L3.o_proj`. `V` is an orthonormal column basis of shape [input width, k].
`X` contains unprojected held-out rows of shape [samples, input width].
Functional leakage needs floating base weights. Cascade amplification uses
the supplied probe texts or two short default probes. The native routes
under `/drowse/v1/adapters` and the WebMCP artifacts group expose these
operations. Loom recipes retain active names, digests and settings as
provenance. Restoring a recipe does not load files or change live mounts.
Witness replay temporarily selects the recorded adapters and checks their
digests and settings. Load them under the recorded names before replay.

Set `DROWSE_ADAPTER_ROOT` on the server to restrict HTTP `/drowse/v1/adapters/load`
to a directory. The source, weights and configuration must resolve inside
that directory, including through symlinks. Without this setting the server
can load adapters from any readable path. HTTP `/drowse/v1/adapters/audit`
accepts mounted `names` only (omit for all). Use `drowse adapter audit` for
offline file paths.

## HTTP APIs

The same `drowse serve` process exposes four surfaces on one port:

- `/` — the Drowse WebUI;
- `/v1/*` — OpenAI-compatible models and chat completions;
- `/api/*` — Ollama-compatible generation and chat;
- `/drowse/v1/*` — native sessions, loom trees, probes, manifolds, templates,
  lens, SAE and unit lifecycles and reads, replay, SSE, and token-plus-measurement
  WebSockets.

Interactive OpenAPI documentation is available at
[http://localhost:8000/docs](http://localhost:8000/docs).

POST a saved Compare setup to `/drowse/v1/verify/compare` or
`/drowse/v1/verify/calibrate` for the same JSON report as the CLI. Request
`Accept: text/event-stream` for `progress` and a final `done` or `error`
event. Disconnecting a stream stops a run without a request ID. With
`X-Drowse-Request-Id`, the server finishes the run and keeps a receipt at
`GET /drowse/v1/operations/{id}`. Read that receipt before retrying.

### OpenAI client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8000/v1", api_key="unused")
response = client.chat.completions.create(
    model="google/gemma-3-4b-it",
    messages=[{"role": "user", "content": "Describe a rainy afternoon."}],
    extra_body={"steering": "0.3 warm + 0.2 concise"},
)
print(response.choices[0].message.content)
```

### Ollama client

```bash
curl -N http://localhost:8000/api/chat -d '{
  "model": "gemma3",
  "messages": [{"role": "user", "content": "Write a short haiku."}],
  "options": {"steer": "0.3 warm - 0.2 formal.casual"}
}'
```

Drowse targets a trusted local machine or lab network. It is not a hardened
multi-tenant inference service. If you bind it beyond a trusted host, read
[SECURITY.md](SECURITY.md), set an API key, and add TLS, rate limits, request
limits, and isolation outside Drowse.

## Python API

```python
from drowse import DrowseSession, SamplingConfig

with DrowseSession.from_pretrained(
    "google/gemma-3-4b-it",
    device="auto",
    return_top_k=8,
) as session:
    name, profile = session.extract("patient", baseline="impatient")
    session.add_probe(name)

    result = session.generate(
        "How should I learn a difficult skill?",
        steering=f"0.3 {name} + 0.2 concise",
        sampling=SamplingConfig(
            temperature=0.8,
            top_p=0.9,
            max_tokens=256,
            seed=42,
        ),
    ).first

    print(result.text)
    print(result.applied_steering)
    print(result.probe_readings[name].coords)
```

`generate` and `generate_stream` accept the same steering expression as the WebUI;
`session.steering(expr)` applies one to every generation inside a `with` block.
Generation returns a list-like `RunSet`; `.first` is convenient for a single
completion. `GenerationResult` carries text, token IDs, throughput and timing,
finish reason, the canonical applied expression, captured log probabilities,
aggregate probe readings, and the versioned measurement envelope every
instrument family writes into.

Batch and sweep helpers return the same result shape:

```python
batch = session.generate_batch(
    ["Describe a sunset.", "Describe a storm."],
    steering="0.3 warm",
)

sweep = session.generate_sweep(
    "Describe a forest.",
    sweep={"warm.clinical": [-0.4, 0.0, 0.4]},
)
```

Restricted-choice scoring reads the model's raw probability distribution over a
set of candidate completions, optionally under steering, so you can see whether
steering moved the distribution and not just the top choice:

```python
scores = session.score_choices(
    [{"role": "user", "content": "The first weekday is"}],
    ["Monday", "Tuesday", "Wednesday"],
    steering="0.3 confident",
)
```

The four read families are available as `session.geometry`, `session.lens`,
`session.sae` and `session.units`; `session.add_probe` attaches a concept, a
`jlens/<word>` or `slens/<word>` token probe, an `sae/<id>` feature or a
unit (`L8/mlp344`, `L20/Q17`, `L3/ov165`, `L5/MLP12`) to the
right one.
`session.lens.read(vector, layer, site, of="residual" | "direction")` reads any
vector through both lens families at once.

`session.token_anatomy(node_id, raw_index)` replays one token and reads it
layer by layer: what the residual reads as through both lenses, what
attention and the MLP (and any steering) added, the neurons and heads that
pushed the token through the R lens, and where the top heads looked.
`session.unit_activity(node_id)` reads every neuron and head over a turn's
tokens: the strongest units with their peak token, per-token traces of named
units, and one token's whole population. Both read a prompt turn too (its
tokens replay through the turn's recorded capture). Both are also served at
`/drowse/v1/sessions/{id}/instruments/token-anatomy` and
`.../instruments/units/activity`.

Notebook helpers are available from `drowse.notebook` after installing
`drowse.ai[notebook]`: `plot_alpha_sweep`, `plot_probe_correlation`,
`plot_layer_norms`, `plot_trait_history`, and `to_dataframe`.

### Memory experiments

Open `#/memory` on a running server, or use the same session from the CLI.
The default port is 8000. Use `-P` on a command to select another port.

```bash
drowse memory parity "The capital of France" " is"
drowse memory transplant "Paris is" "Tokyo is" --component pre_rope_K --layers 0 --kv-heads 0
drowse memory sidecar attach --slots 16
drowse memory sidecar attach --checkpoint trained.safetensors
drowse memory sidecar status
drowse memory sidecar save state.safetensors
drowse memory sidecar reset
drowse memory sidecar load state.safetensors
drowse memory sidecar detach
```

In Python, `verify_cold_replay_parity(session, prefix, suffix, steering=...)`
from `drowse.memory` compares all suffix logits. Strings encode separately
without template or special tokens. Pass token IDs for exact boundaries.
The check uses a private prefix under the active adapters and leaves the
session's cached prefix and register state alone.

```python
from drowse.memory import StateTransplantSpec, run_state_transplant

result = run_state_transplant(
    session, "Paris is", "Tokyo is",
    StateTransplantSpec("pre_rope_K", layers=(0,), kv_heads=(0,)),
)
print(result["query_position"], result["arms"])
```

Use aligned prompts. A span is zero-based, end exclusive. It extends by
`followers` tokens and must leave a query on both sides. By default it ends
just before the shorter prompt's final token. Pass `decision_cue_token` to
append a single literal ID or single-token string to both prompts. The last
recipient token then predicts the decision. To reproduce donor logits with
`full_KV` on a pure attention model, replace the whole prefix and use a
shared suffix, including the deciding query.

The default edits normalized keys before rotation or values at their live
projection. `write_mask_before=False` edits the completed cache. Attention
requires separate projections, exposed rotary positions and retained keys.
For DeltaNet, pre-write masking runs the donor span after recipient history.
Post-write imports the donor state through the boundary. `factorial` crosses
fixed KV and recurrent (including convolution) states at that boundary.
The first bit selects donor KV, the second selects donor recurrence.

`k_mse` compares pre-rotation keys directly. `projected_mse` centers the
selected attention logits per query head using the frozen recipient query.
Recovery is one minus the ratio to baseline error and is undefined when the
baseline error is zero. The margin compares the donor's preferred next token
with the highest-scoring distinct recipient alternative. Continuation logit
differences compare greedy paths up to their common length.

`session.attach_sidecar(n_slots=16)` creates an untrained prototype with
zero readback. Each forward updates it from the final norm. For trained
RegisterLoRA v4/v4.1 weights, use
`bank = session.attach_sidecar(checkpoint_path="trained.safetensors")`.

The prompt reads the previous state, then updates the associative memory
and scalar registers once. Decode reuses the same query. To ingest a chunk
without generating, call `bank.ingest_tokens(session.model, input_ids)`.

Both modes use eager, sequential PyTorch generation. State is shared by all
calls on the session, including stateless calls. Save it before detaching.
`bank.reset()` clears memory and keeps the weights. `bank.save_state(path)`
and `bank.load_state(path)` transfer only state (16,428 bytes before headers
for the default trained configuration). Drowse checks the model and checkpoint
on restore. Portable SDK states lack these bindings, so select the matching
checkpoint before importing them.

In **Memory → Open state or checkpoint**, select a saved prototype on
the same model to restore it directly. Drowse detects 16 or 32 slots.
For a trained bank, open the checkpoint first, then choose **Import state**.
The CLI equivalent is `drowse memory sidecar load PATH`.

The CLI uploads local files. The dashboard also accepts server paths.
Set `DROWSE_SIDECAR_ROOT` to confine them to a directory. It defaults to
`DROWSE_ADAPTER_ROOT` if configured. Otherwise any server-readable file can
be selected.

### Compile a probe and monitor a conversation

Use **Artifacts → Compile** or pass a fitted geometry selector and one
document per line. For multiline examples, use a JSON array of strings.

```bash
drowse manifold compile MODEL SELECTOR --texts corpus.json --domain code --out-dir guard
python guard/scanner.py < example.py
node --input-type=module -e 'import score from "./guard/scanner.mjs"; console.log(score("x = 1"))'
```

`compile_probe_out(session, selector, texts, labels=labels)` in
`drowse.compile_out` pools the last content token of each document. It reads
axis zero over all fitted layers by default (`layer_band="all"`). Choose
`"middle"` for the middle half or `"late"` for the last third. An empty
band falls back to the fitted layer nearest the midpoint or the last
fitted layer, respectively. Explicit `layers=[...]` overrides the band
and must list distinct fitted layers. Call `emit(report, directory)` to save
both scanners and `guard.json`. The JSON digest covers the report without
`sha256`, encoded by Python's `json.dumps` with sorted keys and compact
separators. The bias counts toward the weight budget.

Tier 1 uses text alone. Code features use a reduced indentation-based
statement tree shared by the two scanners. It can read fragments and
doesn't implement Python's full string and continuation grammar. Tier 2
takes precomputed whitened `subspace_coords_per_layer` entries keyed by
`L{layer}.{axis}`, with zero-based axes. Its timing excludes the encoder.
Both rules predict the teacher score. Ridge-regularized matching pursuit
selects the features and penalty using only the training split. Tier 1 must
meet the fidelity threshold on three held-out measures of teacher agreement
— R², Spearman correlation and AUROC for identifying teacher scores above
the training median. If that split has one class, the agreement AUROC uses
the holdout median for evaluation only. With both external labels present
on the holdout, Tier 1 must also retain the requested fraction of the
teacher's AUROC above chance, `(scanner_auc - 0.5) / (teacher_auc - 0.5)`.
A teacher at or below chance makes this ratio undefined. Any undefined
required metric marks Tier 1 as saturated. These scores apply only to the
holdout. On out-of-distribution transcripts, Tier 1 can saturate or lose
to a simple count of `errors`. Compare both on real target transcripts.
Tier 2 still requires an encoder to produce the whitened coordinates.

```python
from drowse.reflex import ReflexSpec, backfill_probe_on_path, generate_with_reflex

name = session.add_probe("confident.uncertain")
backfill_probe_on_path(session, name, session.tree.active_node_id, max_nodes=8)
runs = generate_with_reflex(
    session, "Explain your assumptions.",
    reflexes=[ReflexSpec("branch_on_doubt", probe=name, threshold=-0.3, k=2)],
)
print(runs.first.reflex_events, runs.metrics)
```

**Backfill thread** replays recent turns with token records. Generated turns
use the exact LoRA adapters and settings recorded in their recipes. Keep
those adapters loaded, even if disabled. The report lists skipped node IDs
in `skipped` and gives a reason for each in `skip_reasons`, including
`adapter_mismatch` for missing or changed adapters. Authored captures have
no adapter receipt and replay on base weights.

In Workbench, open **Inspector → Reflexes** to configure live
`anti_collapse` (`stop` or `pulse`) and `verify_pause` (`threshold` or
`divergence`). In Chat, select **Confabulation divergence** to mark
doubt spans with wavy underlines on the reply tokens.

**Confabulation Divergence** compares the selected
reply's recorded sampler probabilities with a sigmoid of the probe score.
Use an axis where higher scores indicate more confidence. Calibrate
`mu`, `sigma` and the `verify_pause` threshold on labeled examples from
the target model and task. Raw token entropy can match or outperform
uncalibrated divergence at detecting confident hallucinations. Review
flagged spans for factual errors and measure false pauses on correct
answers. Missing probabilities leave gaps. Span indices refer to visible
rows, end exclusive.

`session.generate` and `session.generate_stream` accept the same
`reflexes` argument. `anti_collapse` counts duplicate trigrams in a sliding
window. By default it uses repetition alone (`entropy_floor=0`). Setting
`entropy_floor > 0` also triggers on sustained low sampler entropy in nats.
Calibrate the floor and patience on ordinary prose first. Confident answers
can have low entropy, and greedy sampling has zero entropy.
Use `action="pulse"` to change the temperature for one step.

A doubt rule uses the probe threshold unless
`divergence_threshold` selects the probability gap. `branch_on_doubt` stops
at the triggering token. The helper above returns the prefix first, then
scored Loom siblings with distinct replacements at that position.
`runs.metrics["branch_token_ids"]` lists the replacements in branch order.
`verify_pause` also settles the prefix and emits a
`reflex_pause` WebSocket frame. After review, resume a stateful chat as a
sibling with `session.fork_from_token(node_id, event["position"], event["token_id"])`.
Positions are zero-based raw decode indices. WebSocket and WebMCP accept
up to 16 rules for a single reply, either `anti_collapse` or `verify_pause`.
Use `drowse_start_generation` with `verify_pause` and then `drowse_fork_token`
in WebMCP. For automatic branching use Python's `generate_with_reflex`.

```bash
drowse experiment reflex MODEL "Explain your assumptions." --reflex anti_collapse -o thread.json
drowse experiment backfill MODEL SELECTOR thread.json -o scored.json
```

The HTTP runtime accepts `selector` and `texts` at `POST /drowse/v1/compile/distill`.
Supply 4–2,048 documents of up to 65,536 characters each and, optionally,
one binary label per document. The `max_weights` budget ranges from 1 to 256
and defaults to 12.

Use `POST /drowse/v1/probes/{name}/backfill` with an optional
`leaf_node_id` and `max_nodes` in a JSON object, and
`POST /drowse/v1/reflex/divergence` with `node_id` and `probe_name`. Supply
`p_token` to use explicit confidence values aligned to visible rows.

## Model support

Drowse has end-to-end tested paths for:

- Qwen 2, Qwen 3, and Qwen 3.5, including its text and MoE variants;
- Gemma 2, Gemma 3, and Gemma 4, including text-only extraction from supported
  multimodal checkpoints;
- Mistral 3 and Ministral 3;
- Llama, GLM, gpt-oss, and Talkie.

Other decoder-only models load when their transformer blocks sit at a standard
Transformers location, which covers most families (Mixtral, Phi, Cohere,
DeepSeek, OLMo, Granite, GPT-2, Falcon, MPT, OPT, and others). Drowse warns once
when an architecture has not been exercised end to end.

CUDA and Apple Silicon MPS both have real-model smoke coverage. Model-specific
features still depend on the checkpoint: role-augmented extraction and persona
regeneration need a chat template with a substitutable assistant label (Mistral's
does not have one), published SAE and lens sources cover only some models, lens
fits refuse mixture-of-experts and hybrid stacks (their published lenses load
and read, and their units read, probe and ablate), and
FlashAttention depends on the model's Transformers attention implementation.

## State and distribution

Drowse keeps local state under `~/.drowse/`; set `$DROWSE_HOME` to move it. The
store contains authored manifolds, per-model fits and neutral statistics, local
lens and SAE artifacts, source and catalog bindings, and templates. It holds no
conversations: the dashboard keeps its saved chats in the browser and as
downloaded backup files, and Python saves a tree only to a `LoomTree.save()`
path you choose.

Manifold packs are folders with metadata, node corpora and optional fitted
tensors. They can be installed from a local path or distributed as
Hugging Face model repositories. A `.drowse` is the narrow ZIP transport for
exactly one manifold closure and its referenced template, when present; export it
with `drowse pack export archive` and install it with `drowse pack install`.
It never contains model weights, lenses, or SAEs. A fitted two-node PCA manifold
can instead be exported as a llama.cpp control-vector GGUF with
`drowse pack export gguf`.

A Hugging Face pack is a model repository tagged `drowse-manifold` that holds
exactly one `.drowse` at its root, a root `manifold.json` summary, and a model
card; `drowse pack push` writes that layout, and both drowse and the drowse.ai
browser edition install from it. An install pins the repository to an immutable
commit and records that commit as the manifold's source; the browser also checks
that the archive's declared repository and revision match it.

Treat model repositories and downloaded artifacts as executable or otherwise
untrusted input. Drowse bounds archive paths and sizes and checks tensor headers;
it does not establish who published a pack.

Drowse reads its current artifact formats, ignoring fields it doesn't use, and
does not migrate older format versions.
Releases through 5.3.0 were published as `saklas`, and drowse does not read a
`~/.saklas` directory. Lens artifacts fitted or fetched before 5.4 must be
converted once from a source checkout with
`python scripts/migrate_lens_v7.py --home ~/.drowse` (try `--dry-run` first).
6.0 recomputes its neutral statistics on first load and does not read 5.x
saved conversations or transcripts; manifolds, templates, packs and lenses
carry over unchanged. 6.1 changed the fitted frame (writes and reads are typed
separately), so fitted manifolds refit the next time they are used. After 6.2,
units are named as neuron-lens.com addresses them (`L8/mlp344`, `L20/Q17`, where
6.0-6.2 wrote `neuron/L8n344`, `head/L20h17`); convert saved recipes, loom trees,
exported conversations and scripts once with
`python scripts/migrate_unit_refs.py --model <model> PATH...` (try `--dry-run`
first). The dashboard renames the units in the conversations and sessions your browser
saved by itself, the first time it opens them (a head becomes a Q head there).

### Transfer a fitted probe or circuit

A plain export writes v1. Add `--with-anchors` to write a v2 pack containing
the prompt texts, their SHA-256 IDs, and the source probe’s neutral-relative
readings. Fit the source manifold first. The target only needs the archive.

```bash
drowse pack export archive local/mood --with-anchors -m "$SOURCE" -o mood.drowse
drowse manifold platonic-transfer mood.drowse -m "$TARGET" --n-nulls 99 -j
drowse manifold platonic-transfer mood.drowse -m "$TARGET" --save
```

An installed anchored pack also works by name. The default run scores
without publishing. For an archive, `--save` always targets `local/<name>`
and prints the new `:from-` selector. If the pack is already there, its
node digest must match. Only the transferred variant is added, using the
source fit from the archive. A complete variant is never overwritten.
To save a bundled pack, transfer its archive instead of naming `default/<name>`.
In the HTTP dashboard use **Artifacts → Packs → Transport to current model**.

The reality score is mean Pearson correlation across probe coordinates on a
seeded holdout of one quarter of the prompts (at least four). Spearman and
neutral-relative sign agreement accompany it. Each permutation shuffles held-out
prompt identities across all layers together, keeping the alignment fixed.
`UNIVERSAL_CONCEPT` requires a score of at least 0.5 and prompt-permutation
p ≤ 0.01. Below that gate, `PARTIAL_TRANSFER` requires a positive score
and prompt-permutation p ≤ 0.05. Both verdicts also require
`direction_p_value <= 0.05` and `excess_reality_score > 0` against random
source directions when available. Legacy v2 packs without direction nulls
skip this check and use only the prompt-permutation null. Other results
are labeled `MODEL_SPECIFIC_QUIRK`. Correlation on held-out anchors does
not guarantee equivalent downstream task behavior.

In **Units → Export / Transfer circuit**, export a signature from the source
model using Q heads or gated OV neurons and several distinct yes/no probes.
On the target, load the signature and enter a JSON array of held-out contrasts.
The CLI accepts the same files.

```bash
drowse unit transfer-circuit circuit.json -m "$TARGET" --contrasts contrasts.json -j
```

```json
[{"prompt":"Can penguins fly?", "positive":"yes", "negative":"no", "direction":-1}]
```

Direction −1 predicts a drop in positive-minus-negative log probability
under joint mean ablation. Use 1 for a rise or omit the field to use the
source circuit’s mean effect sign. Ties count as misses. Matching uses only
the signature probes within one layer of the corresponding depth. The test
compares against 49 random circuits of the same size, unit kinds and depth bands.
The HTTP endpoint accepts up to 99 random circuits and requires
`(1 + n_null_circuits) * len(contrast_items) <= 2048`. With the default
49 random circuits, that allows 40 held-out contrasts per request.

## Development

```bash
pip install -e ".[dev]"

ruff check .
pyright
pytest -q -m "not gpu"              # the CI suite
pytest -q -n auto -m "not perf"     # everything this machine can run
pytest -m perf -p no:xdist          # throughput gates, serially
python -m build
```

GPU integration tests download the public SmolLM2-360M-Instruct weights by
default. Set `DROWSE_TEST_MODEL` to exercise another compatible model:

```bash
pytest -q tests/gpu/test_smoke.py
DROWSE_TEST_MODEL=google/gemma-3-4b-it pytest -q tests/gpu/test_smoke.py
```

The WebUI is a Svelte 5 + Vite application in `webui/`. Its compiled bundle under
`drowse/web/dist/` is committed package data and ships in the wheel.

```bash
cd webui
npm ci
npm run check
npm run build
git diff --exit-code ../drowse/web/dist
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for development conventions and adding a
model architecture.

## Research lineage and credits

Drowse builds on Representation Engineering
([Zou et al., 2023](https://arxiv.org/abs/2310.01405)).
[repeng](https://github.com/vgel/repeng) by Theia Vogel is the best-known compact
implementation of that approach; Drowse takes the workbench route, adding live
monitoring, manifold geometry, branching experiments, and server protocols.

Two-pole extraction uses difference-of-means following
[Im & Li, 2025](https://arxiv.org/abs/2502.02716). Manifold steering follows
[Goodfire's manifold work](https://arxiv.org/abs/2605.05115). The `personas`
source is derived from the framing in Anthropic's
[Assistant Axis paper](https://arxiv.org/abs/2601.10387). The Jacobian lens implements
the verbalizable-workspace method of
[Gurnee et al., 2026](https://transformer-circuits.pub/2026/workspace/index.html).
Unit reads follow [neuron-lens](https://neuron-lens.com)'s definitions (its
layer-contrastive reads, Elhage et al.'s copying score, Gurnee et al. 2024's
prediction neurons, Stolfo et al. 2024's entropy neurons); its catalog's labels
are by Claude Haiku 5.5.

Drowse is written by a9lim. The dashboard is drawn in
[Logprob](https://github.com/stdlogits/logprob), the Standard Logits design system.

If you use Drowse in published research, please cite the relevant upstream methods
alongside the Drowse version and exact model checkpoint you used.

## Contact, issues, and security

For questions, feedback, or research inquiries, email
[contact@drowse.ai](mailto:contact@drowse.ai) or use the
[contact form](https://drowse.ai/contact).

Please update to the latest Drowse release before filing a bug. Include the model
ID, device, dtype or quantization mode, Drowse version, and a minimal reproduction
in [GitHub Issues](https://github.com/stdlogits/drowse/issues).

Report vulnerabilities privately according to [SECURITY.md](SECURITY.md).

## License

Drowse is licensed under AGPL-3.0-or-later. See [LICENSE](LICENSE).
