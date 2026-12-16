# AI-role labeling of chip patents — instructions for one labeling session

The message that started this session gives you a `SHARD` name (for example `shard_03`, or `audit`).
Everywhere below, `{SHARD}` means that name.

## 1. Goal

Every document in this project is a US semiconductor/chip patent document (CPC classes H01L, H10,
G03F, G11C, G01N, G01R, H05K): a granted patent or a published patent application from 2016 to 2025.
Below, "patent" means either kind of document. It was selected because its text contains an AI-related
term, or because it carries an AI CPC code (G06N). For each patent you get the **title, the abstract
and the claims that contain an AI-related term** (not all the claims). Your job: read this text for
every patent in your shard and decide **what role AI plays in the invention**, using the five labels
in section 5. A patent can have more than one label.

These labels will become the training data for a smaller classifier that runs locally. Every error is
copied into that model, so precision and consistency matter far more than speed. Think through every
patent carefully. Behave like one careful annotator applying fixed rules, not like an interpreter
looking for the most interesting reading.

## 2. Files

| What | Path |
|---|---|
| Patents to read, one file per batch of 10 | `labeling/batches/{SHARD}/batch_NNN.md` |
| Same batch, machine-readable (used by the checker, you don't need to read it) | `labeling/batches/{SHARD}/batch_NNN.jsonl` |
| Your output, one file per batch | `labeling/labels/{SHARD}/batch_NNN.json` |
| Checker | `/usr/bin/python3 labeling/check_labels.py {SHARD}` |

## 3. Hard rules

1. **Text only.** Base every decision on the title, abstract and claims in the batch file. Do not use CPC codes,
   other columns of the parquet, the web, or anything you know about the assignee or its products.
   Do not open the parquet file.
2. **No unsupported labels.** Every label must be backed by a verbatim quote from the title, abstract or
   claims (section 9). If you cannot point to the words that justify a label, do not assign it.
3. **Do not fill gaps with assumptions.** Label what is written, not what the invention "probably" does.
   "A processor executes the method" is not AI. "A model" is AI only if the text says it is learned or
   trained, a neural network, or otherwise AI/ML; a physical, empirical, simulation or statistical model
   is not (see step 1 for the exact line).
4. **You are the annotator.** Never write or run code that assigns labels (keyword rules, regex,
   heuristics, embeddings, another model) and do not delegate labeling to subagents. Use code only to
   list files and to run the checker.
5. **Each patent on its own.** Judge each patent independently; do not let the previous one shape the
   next. Read no labels other than the ones you write in `labeling/labels/{SHARD}/`: not other shards,
   and no older labels.
6. **`AI_TERMS` is only a hint** from a keyword matcher. It contains false positives (e.g. "neural" in
   a biological sense) and can miss terms. It is never evidence of AI; its only other use is to choose
   between the two no-AI statuses (step 1).
7. **Do not ask questions during the run.** In a doubtful case choose the best-supported labeling, set
   `confidence` to `low` and explain the doubt in `rationale`.
8. Do not modify the batch files, this file or the scripts.

## 4. Decision procedure (apply to every patent, in this order)

### Step 1 — Is AI really in the text?

AI means artificial intelligence / machine learning in the technical sense:
- machine learning and its models: artificial neural networks, deep learning, CNN/RNN/LSTM/transformer,
  reinforcement learning, models described as trained or learned from data, ML algorithms named as
  such (e.g. SVM, random forest, clustering presented as machine learning);
- AI hardware concepts: neural-network accelerators, NPUs, neuromorphic or brain-inspired computing,
  spiking neural networks, artificial neurons and synapses, AI inference or training workloads;
- AI-hardware terms of art, which count as AI even when "neural network" or "AI" is not written:
  "synapse"/"synaptic" and "neuron" for electronic devices or circuits, "neuromorphic", "spiking",
  "resistive processing unit", "reservoir computing", and a compute-in-memory, in-memory-computing or
  crossbar array that stores **weights** and performs multiply-accumulate, dot-product, weighted-sum or
  vector-matrix multiplication with them. A compute-in-memory array without weights (e.g. Boolean
  logic or search in memory) is not AI;
- classic AI presented as such: expert systems, knowledge-based reasoning, fuzzy logic,
  genetic/evolutionary algorithms;
- the words "artificial intelligence" or "AI" themselves.

Not AI:
- biological neurons, neural tissue, neural probes or neural signals of living beings (but processing
  those signals with an ML model is AI);
- "intelligent", "smart", "adaptive", "autonomous" when no AI technique is described
  (e.g. "intelligent power module");
- named statistical or estimation models (linear, logistic or Cox regression, "statistical model",
  Kalman filters, PCA, curve fitting), optimization, look-up tables, physics-based or empirical models,
  **even when the text says they are fitted or "trained" on "training data"**, unless the text itself
  calls them machine learning or AI. A model described only generically as "trained", "learned" or a
  "learning model", with no statistical model named, does count as ML;
- a "classifier", "classification", "prediction model", "predictor", "estimator" or "recognition" step
  that is not described as learned, trained, machine learning, neural network or AI;
- "learning", "training", "inference" used in a non-ML sense.

Outcome:
- No AI in the sense above and `AI_TERMS` is `(none)` (typically a patent selected only by its CPC
  code) → `status: "no_ai_in_text"`, `labels: []`, `ai_mentions: []`, `evidence: {}`.
  Do not guess a role from the selection.
- No AI in the sense above but `AI_TERMS` lists terms (they are false positives here) →
  `status: "not_ai"`, `labels: []`, `ai_mentions: []`, `evidence: {}`.
- In these two cases still write `invention` (step 2) and a one-line `rationale`, then go to the next
  patent.
- Otherwise → `status: "labeled"`; copy each AI phrase verbatim into `ai_mentions` and continue with
  steps 2 and 3.

### Step 2 — What is the invention?

In at most 15 words, state what is claimed: the object (device, circuit, memory, package, fabrication
process, inspection method, equipment, algorithm, system, ...) and what it does. Write it in
`invention`. The labels describe the relation between AI and **this** object, not the field in general.

If the title and the abstract describe different inventions, follow the abstract, set `confidence` to
`low` and say so in `rationale`.

### Step 3 — Is AI the purpose of the invention, or a means used by it?

Answer questions 1–4 independently (more than one can be yes, see section 6). Ask question 5 only if
1–4 are all no.

1. Is the invention itself a piece of AI: a new AI technique, or hardware built to compute AI?
   → `core_method`
2. Is the invention hardware that does not compute AI itself, but is built for an AI processor or an
   AI workload? → `enabler`
3. Does an AI model run inside the end product, as one of its functions? → `embedded`
4. Is AI an instrument used to design, make, inspect, measure, test, control or optimize something?
   → `tool`
5. AI appears but has no function in the invention → `context_only`

## 5. Label definitions

### `core_method` — new AI method, or hardware architecture dedicated to AI

The contribution of the invention is AI itself:
- (a) a new or modified AI/ML algorithm, model architecture, training/learning procedure or inference
  method: the AI technique is what is described as the invention, not merely used; or
- (b) hardware whose structure is designed to carry out AI computation: neural-network accelerators and
  NPUs, multiply-accumulate or vector-matrix-multiplication arrays for neural networks,
  compute-in-memory / in-memory-computing arrays that store neural-network weights and compute with
  them, neuromorphic circuits, artificial neuron or synapse circuits and devices, spiking-NN hardware,
  on-chip learning circuits.

Test: the claimed structure or procedure itself performs AI operations (NN weighted sums, activations,
neuron firing, storage or update of synaptic weights, training, inference) and the text presents it as
designed for that.

Where (a) starts: a new AI technique concerns **what the model is and how it learns or infers**: its
architecture, including a new way it takes conditioning or auxiliary inputs; its loss; its training
procedure; how training data or labels are produced (e.g. weak labels, labels transferred from another
stain or modality, augmentation that simulates artifacts); its inference procedure. It does **not**
include preprocessing of the inputs, feature extraction or feature engineering for a standard model, or
the choice of which measurements to feed it.

Where (b) extends:
- Peripheral and support circuits of an AI or neuromorphic array (ADCs, drivers, high-voltage
  generators, stochastic converters, weight-programming circuits or algorithms, ...) are `core_method`
  when they are claimed as part of the AI device or when they write or update its weights; they are
  `enabler` when they serve a separate AI device.
- A fabrication method or a structure of an AI-dedicated device (synaptic device, resistive processing
  unit, compute-in-memory array with weights, ...) is `core_method`: the label follows the hardware
  being made, even if the abstract only describes how it is made.

Not `core_method`:
- applying "a trained model", "a neural network" or "machine learning" to a task, with nothing
  described about the AI technique itself → `embedded` or `tool`;
- a general memory, transistor or logic device for which AI is one possible use → `enabler` or
  `context_only`.
- A device (memristor, FeFET, PCM cell, ...) is an AI synapse or neuron only when the text presents it
  as such ("synaptic device", "for storing weights of a neural network", "neuromorphic device").
  If neuromorphic computing is just one listed application of an ordinary memory cell → `context_only`.

### `enabler` — hardware that makes AI run (faster)

The invention is hardware, or a way to build, package, connect, power, cool or test hardware, that does
**not** itself compute AI, but is explicitly directed to AI processors or AI workloads, to make them
possible, faster or more efficient. Examples: high-bandwidth memory or memory interfaces for AI
accelerators; packaging, interposers, chiplet or 3D integration of an AI chip with memory;
interconnects or data paths feeding an AI processor; power delivery or thermal management for AI chips
or AI servers; test or inspection methods aimed specifically at AI chips (if AI is also used to do the
testing, add `tool`).

Test: the AI computation happens elsewhere (in the AI processor this hardware serves), and the text ties
the hardware specifically to AI: an AI chip/processor/workload is a claimed element, the stated target,
or the main stated purpose of the design.

Boundaries:
- vs `core_method`: if the claimed structure itself performs the AI arithmetic → `core_method`;
  if it serves a separate AI processor → `enabler`.
- vs `context_only`: AI listed among applications ("suitable for AI, 5G and automotive"), or a
  background sentence about AI demand followed by a generic design → `context_only`.
  "A package including an AI accelerator die and HBM stacks" → `enabler`.

### `embedded` — AI integrated in the device or system

An AI model or AI function is a built-in part of the claimed device, chip, module or end-use system and
runs during its normal operation, and the invention is not an AI accelerator as such (an AI accelerator
is `core_method` only). Examples: an image sensor that runs a neural network on chip; a memory
controller or SSD that uses a trained model to set read voltages or predict failures; a battery or
power chip that estimates its state with an on-board neural network; a sensor module that classifies
its own signals with a learned model.

Test: when the product is used for its intended purpose, the AI executes inside it as one of its
functions. The text must place the model in the claimed device or system (on chip, in its controller,
"the device comprises a processor configured to apply the model", ...). This holds for end-user
products of any field: medical imaging or diagnostic devices, batteries, vehicles, consumer sensors.

Not `embedded` (→ `tool`):
- AI running in semiconductor or materials manufacturing, lithography, inspection, metrology or test
  equipment, even if the model runs on a processor inside the equipment;
- AI used as a step of a design, fabrication, measurement, analysis or diagnosis method;
- a method that applies a model to data from a device (e.g. battery health or fault prediction,
  medical image analysis) without saying that the model runs inside the claimed product.

### `tool` — AI used to make an invention work or to improve it

AI is an instrument used to design, simulate, fabricate, control a process, inspect, measure or
characterize, test, calibrate, analyze data or optimize parameters, in order to obtain, run or improve
the invention, or the wafers, masks, layouts, recipes, samples or measurements it deals with.
Examples: ML-based optical proximity correction or mask synthesis; a neural network that predicts etch
or deposition results for process control; deep-learning defect classification in wafer inspection;
virtual metrology; ML-based test selection; ML optimization of device design parameters; ML analysis
of spectra in a material-analysis method.

Test: the AI acts on the process that makes, checks or tunes something, rather than being a function
that the delivered product performs for its user.

### `context_only` — AI only mentioned

AI appears but has no function in the invention as described: one item in a list of possible
applications or fields, background or motivation, or a generic possible use, while the design of the
invention is not specifically directed to AI.

Test: AI is neither a claimed element, nor the target the design is built for, nor something the
invention executes or uses.

`context_only` is exclusive: never combine it with another label. It requires a real AI mention:
patents with status `no_ai_in_text` or `not_ai` (step 1) get no label at all.

## 6. Combining labels

Assign every label for which the text gives its own, distinct evidence. Most patents get one label,
two is not unusual, three or more is rare and should make you re-check.

Valid combinations:
- `core_method` + `embedded`: a new AI technique or AI hardware integrated in a non-AI end product
  (e.g. a new on-chip neural-network circuit inside an image sensor).
- `core_method` + `tool`: the AI technique itself (see "Where (a) starts" in `core_method`) is
  described as the invention and is developed for a design, manufacturing, measurement or analysis
  task. Merely using a neural network for OPC is `tool` only.
- `core_method` + `enabler`: only when the text describes two distinct elements, an AI compute
  architecture and separate supporting hardware.
- `embedded` + `tool`: only for two distinct AI uses (e.g. a model running on board the device and a
  model used to calibrate it in the factory).
- `enabler` + `embedded` or `tool`: only for distinct elements.

Never:
- `context_only` together with any other label;
- `embedded` and `tool` for the same AI element (decide with the rule in `embedded`);
- `core_method` + `embedded` for an AI accelerator chip itself (that is `core_method` only).

## 7. Confidence

- `high`: the text is explicit; any careful annotator applying these rules would agree.
- `medium`: the labels are supported, but one boundary needed judgment (typically `enabler` vs
  `context_only`, `embedded` vs `tool`, `core_method` vs `tool`).
- `low`: the text is too vague to be sure, or the case falls between definitions.

For `medium` and `low`, `rationale` must name the boundary in doubt and say why you chose as you did.
Do not inflate confidence: medium and low cases will be reviewed by humans.

## 8. Worked examples

### 8a. Invented examples (shortened abstracts, for illustration only)

| # | Title / abstract (excerpt) | Result | Why |
|---|---|---|---|
| 1 | "...an array of ferroelectric memory cells storing weights of a neural network; input activations are applied to word lines and bit-line currents are summed to produce multiply-accumulate results..." | `core_method`, high | the structure itself computes NN operations |
| 2 | "...a semiconductor package comprising an AI accelerator die and a plurality of high-bandwidth memory stacks on a silicon interposer to increase memory bandwidth..." | `enabler`, high | supports an AI processor without computing AI |
| 3 | "A 3D NAND memory device with ... The memory device may be used in mobile devices, data centers and artificial intelligence applications." | `context_only`, high | AI is one listed application |
| 4 | "With the growing demand of artificial intelligence, higher memory capacity is required. A memory device includes a stack of ... through-silicon vias ..." (generic design) | `context_only`, medium | AI is only the motivation; nothing in the design is directed to AI |
| 5 | "An image sensor comprising a pixel array, an ADC and a processing circuit configured to run a trained convolutional neural network on captured frames and to output object detection results." | `embedded`, high | generic CNN running inside the product; nothing new about the network, so not `core_method` |
| 6 | "A memory controller adjusts read reference voltages using a machine learning model that predicts threshold-voltage shifts from retention time and temperature." | `embedded`, high | the model runs in the product during normal operation |
| 7 | "A wafer inspection apparatus comprising an imaging unit and a processor that classifies defects using a deep learning model trained on labeled defect images." | `tool`, high | inspection equipment: AI is an instrument of manufacturing, not `embedded` |
| 8 | "A method of optical proximity correction in which a trained machine learning model predicts edge placement errors of a mask layout..." | `tool`, high | AI used to design the mask |
| 9 | "A plasma etching apparatus whose controller adjusts RF power in real time with a reinforcement learning agent observing optical emission spectra." | `tool`, high | process control in manufacturing equipment |
| 10 | "...a graph neural network with an attention-based pooling layer, trained with a contrastive loss on layout graphs, detects lithography hotspots..." | `core_method` + `tool`, medium | the AI architecture and training are what is described as the invention, and it serves lithography design |
| 11 | "A synaptic transistor with a ferroelectric gate stack whose conductance is modulated by gate pulses to emulate synaptic weight updates for neuromorphic computing." | `core_method`, high | the device is presented as an artificial synapse |
| 12 | "A resistive memory cell with ... The cell can be used for storage-class memory and neuromorphic computing." | `context_only`, medium | neuromorphic computing is a listed use; no synaptic design |
| 13 | "A flexible neural probe with microelectrodes for recording neural activity in the brain." | no label, status `not_ai`, high | biological sense of "neural" |
| 14 | A transistor patent whose title, abstract and claims contain no AI term at all | no label, status `no_ai_in_text`, high | selected by CPC only; no AI role readable from the text |
| 15 | "A memory array whose resistive cells store weights; input voltages on the rows produce column currents equal to the weighted sums, which an ADC digitizes..." (no AI word) | `core_method`, high | compute-in-memory with weights and weighted sums is an AI-hardware term of art |
| 16 | "A method of predicting device lifetime in which a Cox regression model is fitted on training data of stressed samples..." (`AI_TERMS`: training data) | no label, status `not_ai`, high | named statistical model; "training" alone does not make it ML |
| 17 | "...extracted features are input to a classifier that determines the material type..." (no learned/ML wording, `AI_TERMS`: none) | no label, status `no_ai_in_text`, medium | a classifier not described as learned is not AI |
| 18 | "A test method for an AI accelerator chip in which test patterns are applied to the processing-element array..." | `enabler`, high | testing hardware aimed at AI, no AI used to test |
| 19 | "A method of fabricating a resistive processing unit comprising depositing ... and annealing ..." | `core_method`, medium | fabrication of an AI-dedicated device; the label follows the hardware made |

### 8b. Team examples

50 patents labeled by hand by the team, following the definitions above, each with its patent_id,
title, abstract, labels and a one-line reason.

*Data removed for confidentiality reasons.*

## 9. Output format

For each `batch_NNN.md`, write `labeling/labels/{SHARD}/batch_NNN.json`: a JSON array with one object
per patent, in the same order as in the batch file. Each object has exactly these keys:

| Key | Type | Content |
|---|---|---|
| `patent_id` | string | as in the batch file |
| `status` | string | `"labeled"`, `"no_ai_in_text"` or `"not_ai"` |
| `ai_mentions` | list of strings | verbatim AI phrases (AI sense only) from title, abstract or claims; non-empty if and only if status is `"labeled"` |
| `invention` | string | at most 15 words: what is claimed |
| `rationale` | string | at most 50 words: why these labels and not the neighbouring ones; for medium/low, the boundary in doubt |
| `labels` | list of strings | subset of `core_method`, `enabler`, `embedded`, `tool`, `context_only`; non-empty if and only if status is `"labeled"` |
| `evidence` | object | one entry per label: label → verbatim quote (at most 30 words) from title, abstract or claims supporting it; `{}` if no labels |
| `confidence` | string | `"high"`, `"medium"` or `"low"` (for `no_ai_in_text`/`not_ai`: confidence in the status) |

Quotes must be copied exactly: the checker searches them in the original title, abstract and claims,
ignoring only letter case and whitespace/line breaks. Do not paraphrase, do not shorten with "...", do not fix
typos inside a quote. Each quote must be one contiguous piece of text.

Example object:

```json
{
  "patent_id": "11234567",
  "status": "labeled",
  "ai_mentions": ["trained convolutional neural network"],
  "invention": "Image sensor that detects objects on chip in captured frames",
  "rationale": "A generic CNN runs inside the sensor during normal use; nothing is described about the network itself, so embedded and not core_method.",
  "labels": ["embedded"],
  "evidence": {"embedded": "a processing circuit configured to run a trained convolutional neural network on captured frames"},
  "confidence": "high"
}
```

## 10. Session procedure

1. Read this whole file now.
2. List `labeling/batches/{SHARD}/` and run `/usr/bin/python3 labeling/check_labels.py {SHARD}`. Batches that
   already have an output without errors are done: resume from the first batch without a valid output.
3. For each remaining batch, in order:
   1. Read `batch_NNN.md` in full.
   2. Label the patents one at a time, applying section 4 step by step and sections 5–7.
   3. Before writing, re-check every patent: is the status right? With status `labeled`, does each
      label have its own exact quote, and is a label missing that the text supports? Is `context_only`
      alone? Would a second annotator applying these rules reach the same labels?
   4. Write `labeling/labels/{SHARD}/batch_NNN.json`.
   5. Run `/usr/bin/python3 labeling/check_labels.py {SHARD}`. If it reports errors, fix them by re-reading the
      text: correct a quote by copying it exactly; remove a label only if no exact quote supports it.
      Run the checker again until it reports no errors.
4. Every 5 batches, and whenever you are not sure that sections 3–9 are still fully in view (for
   example after the conversation was compacted), re-read sections 3–9 of this file before going on.
5. Work through the whole shard without stopping to ask for confirmation.

## 11. Final report

When every batch passes the checker, run it once more and reply with:
- the number of patents labeled and the counts per status, label and confidence (printed by the checker);
- the `patent_id`s with confidence `low`, with one line each on the doubt;
- any recurring ambiguity in these rules that you noticed, so the guidelines can be improved.
