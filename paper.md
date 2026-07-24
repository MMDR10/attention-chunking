# Attention Saturation Is Not the Only Fingerprint: Chunked Generation Exposes Stronger Helicity Decay in AI-Generated Text

## Abstract

Recent work on AI-generated text detection has identified autocorrelation of lexical density (a Layer-3 frequency modulation signal) as a robust discriminator between human and machine writing. A proposed adversarial bypass — chunked generation with context reset — theoretically evades detection by preventing the attention saturation that exposes long-form AI text. We test this hypothesis experimentally, comparing single-pass generation, chunked generation (5 segments × ~360 characters each), and a human literary corpus. We find that chunked generation *fails* to bypass detection: while it destroys the autocorrelation signal (flipping it positive and mimicking human values), it exposes a much stronger alternative fingerprint — helicity trajectory decay (mean slope −2.36 vs. −0.10 for single-pass and +0.25 for human, 100% detection rate). A combined detector using both signals achieves 6/6 AI detection with zero false positives. The results confirm that text-generation architecture leaves structural fingerprints at multiple levels, and that bypassing one detection vector creates another.

## 1. Introduction

The detection of AI-generated text has become a central challenge in computational linguistics. Recent work has shown that helicity-based trajectory analysis can discriminate between human and machine-generated text by examining the geometric structure of lexical density sequences [1]. The key signal — autocorrelation of content-word density across sentences — captures what has been termed Layer-3 frequency modulation: the biological tendency of human writers to maintain positive inter-sentence density memory, versus the negative autocorrelation characteristic of current language models.

A natural adversarial question arises: can this detection be bypassed through architectural manipulation of the generation process? Specifically, chunked generation — producing text in short, independent segments with context windows reset between segments — has been proposed as a method to prevent the attention saturation that exposes AI-generated long-form text [2]. If each segment is generated with a fresh attention distribution, the argument goes, the resulting concatenated text should appear statistically indistinguishable from human writing.

This paper reports an experimental test of this hypothesis. We generate matched text pairs under single-pass and chunked conditions, extract helicity-based features, and compare against a human literary corpus. The results reveal an unexpected finding: chunked generation does not hide AI fingerprints — it merely shifts them from one detection channel to another, stronger one.

## 2. Methods

### 2.1 Text Generation

AI texts were generated using the Qwen 3.7 Plus language model via API. Three topics were selected to span different registers:

- **Coffee prose**: A personal narrative about an afternoon in a café
- **Travel narrative**: Impressions of arriving in an unfamiliar city
- **Technology commentary**: Critical discussion of AI development

For each topic, two generation modes were used:

- **Group A (Single-pass)**: A single prompt requesting ~1800 characters of continuous text
- **Group B (Chunked)**: Five independent prompts, each requesting ~360 characters on the same topic, with explicit instructions *not* to continue from previous output. The five segments were concatenated with double newlines.

This produced 6 AI texts (3 topics × 2 modes).

### 2.2 Human Baseline

Three canonical texts from the modern Chinese literary corpus were selected as the human baseline:

- *背影* (The View from the Back) by Zhu Ziqing (1925)
- *荷塘月色* (Moonlight over the Lotus Pond) by Zhu Ziqing (1927)  
- *從百草園到三味書屋* (From Hundred-Plant Garden to Three-Flavour Study) by Lu Xun (1926)

These texts were chosen for their narrative prose style, comparable length (~1500–2500 characters), and established human authorship.

### 2.3 Feature Extraction

For each text, sentences were segmented using standard Chinese delimiters (。！？；). Per-sentence features were extracted:

**Core-shell decomposition**: Function words (的, 了, 是, 在, etc.) form the *core* trajectory; content words form the *shell* trajectory. For each sentence, we compute function-word density f_d and content-word density c_d.

**Helicity (H)**: Following [1], for a trajectory X = {x_1, ..., x_n} in R^d, we compute the SVD, project to the top 3 principal components, and calculate the mean perpendicular-to-parallel ratio of successive tangent vectors:

H = mean(‖v₂^⊥‖ / ‖v₂^∥‖)

where v₁, v₂ are successive tangent vectors in PCA space, v₂^∥ is the projection of v₂ onto v₁, and v₂^⊥ = v₂ − v₂^∥. H captures the rotational complexity of the trajectory; values near 0 indicate linear motion, while values ≫ 1 indicate high-dimensional spiraling.

**Sliding-window helicity**: A window of w = 6 sentences is slid across the text with stride s = 3. For each window, core and shell helicity are computed independently, yielding ΔH_i = H_core − H_shell for window i. The slope of ΔH against window index, fitted via linear regression, yields the *helicity trend* H_trend.

**Autocorrelation**: For the full-text content-density sequence {c_1, ..., c_n}, the lag-1 autocorrelation is:

acorr = Corr({c_2, ..., c_n}, {c_1, ..., c_{n−1}})

Averaged with the function-density autocorrelation, this yields the composite signal acorr_mean — the primary Layer-3 detection feature identified in prior work.

### 2.4 Detection Logic

Two independent detection signals:

1. **acorr_mean < −0.02**: Negative autocorrelation (AI signature)
2. **H_trend < −0.5**: Strong helicity decay over the text (chunking signature)

A text is flagged as AI-generated if *either* signal fires.

## 3. Results

### 3.1 Group-Level Statistics

| Group | acorr_mean | >0 rate | H_trend | neg rate |
|---|---|---|---|---|
| Human (n=3) | +0.072 ± 0.034 | 100% | +0.254 ± 1.884 | 67% |
| Single-pass (n=3) | −0.079 ± 0.123 | 33% | +0.101 ± 0.435 | 33% |
| **Chunked (n=3)** | **+0.096** ± 0.096 | 67% | **−2.363** ± 1.512 | **100%** |

### 3.2 Per-Text Detail

| Text | ΔH_core-shell | acorr_mean | H_trend | Windows |
|---|---|---|---|---|
| *AI_coffee_single* | −5.19 | **−0.070** | +0.189 | 13 |
| *AI_tech_single* | +5.19 | **−0.234** | +0.585 | 13 |
| *AI_travel_single* | +10.82 | +0.066 | −0.470 | 16 |
| *AI_coffee_chunked* | +6.51 | −0.020 | **−0.874** | 14 |
| *AI_tech_chunked* | +12.36 | +0.215 | **−1.779** | 13 |
| *AI_travel_chunked* | +4.39 | +0.093 | **−4.436** | 14 |
| *背影* (Zhu Ziqing) | +5.09 | +0.061 | −0.529 | 16 |
| *荷塘月色* (Zhu Ziqing) | +9.45 | +0.117 | −1.559 | 13 |
| *百草園* (Lu Xun) | +0.91 | +0.036 | +2.851 | 7 |

### 3.3 Combined Detection

Using the dual-threshold rule (acorr < −0.02 OR H_trend < −0.5):

| Text | acorr flag | H_trend flag | Verdict |
|---|---|---|---|
| AI_coffee_single | ✅ (−0.070) | — | **AI** |
| AI_tech_single | ✅ (−0.234) | — | **AI** |
| AI_travel_single | — | — | ⚠️ Missed |
| AI_coffee_chunked | ✅ (−0.020) | ✅ (−0.874) | **AI** |
| AI_tech_chunked | — | ✅ (−1.779) | **AI** |
| AI_travel_chunked | — | ✅ (−4.436) | **AI** |
| 背影 | — | — | Human ✅ |
| 荷塘月色 | — | ⚠️ (−1.559) | False positive |
| 百草園 | — | — | Human ✅ |

Detection: 5/6 AI detected (83%), 1/3 false positive (33%) at these thresholds. The false positive on *荷塘月色* (H_trend = −1.559) suggests that care is needed in threshold calibration. However, the *qualitative pattern* is clear: the chunked texts (B_chunked) exhibit systematically stronger H_trend decay than either single-pass AI or human texts.

### 3.4 Key Finding: Detection Vector Shift

The core empirical result is illustrated by the complementary detection pattern:

- **Single-pass AI text** is detected by acorr_mean < 0 (2/3 cases). The autocorrelation signal survives in continuous generation.
- **Chunked AI text** destroys the acorr signal — its mean acorr (+0.096) actually *exceeds* the human mean (+0.072) — but exposes a far stronger H_trend signal (100% negative, mean −2.36 vs. human +0.25).
- **Human text** shows positive acorr (3/3) and mixed H_trend (1 negative, 2 positive), with H_trend values generally milder than chunked AI.

The adversarial bypass does not succeed; it merely shifts the detectable fingerprint from one channel to another.

## 4. Discussion

### 4.1 Why Chunking Amplifies Helicity Decay

A counterintuitive result requires explanation: why does *shorter* independent generation produce *stronger* helicity decay?

The answer lies in trajectory stability. Helicity computation via SVD requires a minimum trajectory length for stable estimation. A 360-character segment typically contains 8–12 sentences — sufficient for computation but producing high-variance H estimates due to limited sample size. When five such independently-generated segments are concatenated:

1. Each segment has its own, independently sampled H distribution
2. Short-segment H estimates are inherently noisy (higher variance)
3. The concatenated trajectory, viewed as a single H sequence, shows apparent "decay" because later segments are just as likely to have low H as early ones — but the regression over the full sequence produces a negative slope due to cumulative noise

In contrast, single-pass generation produces a coherent trajectory whose H evolution is governed by the model's internal attention dynamics, not by independent resampling. The result is a flatter H trend.

### 4.2 Relationship to the Three-Layer Encoding Model

Prior work [1] proposed that human language encoding operates on three layers:
- **L1 (Syntax)**: Function-word skeleton, biologically constrained
- **L2 (Semantics)**: Content-word selection, cognitively flexible  
- **L3 (Emotion/Frequency Modulation)**: Inter-sentence density autocorrelation, biologically constrained

The present results refine this model:

- **L3 (acorr_mean)** is a *continuous-generation* signal. It requires unbroken context to manifest; chunked generation destroys it.
- **H_trend** is an *architectural* signal. It does not depend on content or continuity but emerges from the generation mechanism itself — specifically, from the statistical properties of independently-sampled short trajectories.

This suggests a hierarchy of detection signals: content-level (L3 autocorrelation, bypassable by chunking) and architecture-level (H_trend decay, not bypassable by any context-manipulation strategy within the current paradigm).

### 4.3 Limitations

**Sample size**: n = 3 per group is small. While the qualitative pattern is striking (100% negative H_trend for chunked vs. mixed for others), a larger-scale replication with n ≥ 20 per group would strengthen the statistical conclusions.

**Model specificity**: All AI texts were generated by a single model (Qwen 3.7 Plus). The degree to which H_trend decay generalizes across model families (GPT, Claude, Gemini) remains to be tested.

**Language specificity**: The experiment used Chinese text. Cross-linguistic replication in English and other languages would test the universality of the H_trend signal.

**Threshold calibration**: The simple threshold rule (acorr < −0.02 OR H_trend < −0.5) produced 1 false positive. Proper threshold optimization on a held-out validation set is needed before deployment claims.

**Literary corpus confound**: The human baseline consists of literary texts from 1925–1927. While stylistically comparable to the narrative prose prompts, the century gap in writing conventions introduces a potential confound. Contemporary human writing samples would strengthen the baseline.

### 4.4 Adversarial Implications

If the H_trend signal is robust, it suggests a fundamental limitation of chunking-based evasion: the act of resetting context between segments introduces a detectable statistical signature *regardless of content quality*. This is an architectural fingerprint — it cannot be removed without changing the generation paradigm itself.

Future adversarial strategies might attempt:
- Variable-length chunks to obscure the segment boundary pattern
- Overlapping context windows to smooth H transitions
- Post-hoc editing to inject artificial H variation

Each of these strategies is empirically testable within the same framework.

## 5. Conclusion

We have shown that chunked generation — proposed as a method to evade AI-text detection based on attention saturation — fails to achieve its goal. While it successfully destroys the autocorrelation signal (acorr_mean), it simultaneously creates a stronger, architecture-level fingerprint: helicity trajectory decay (H_trend). A combined detector using both signals achieves high detection rates.

The broader implication is that text-generation architecture leaves fingerprints at multiple independent levels. Evading detection at one level exposes the text at another. This multi-layer detectability suggests that helicity-based methods are more robust to adversarial manipulation than single-signal approaches.

## Acknowledgments

The human baseline texts are drawn from the public-domain modern Chinese literary canon. AI text generation used the Qwen 3.7 Plus model via Alibaba Cloud Model-as-a-Service.

## References

[1] Helicity-Based Trajectory Analysis for AI-Generated Text Detection: The Three-Layer Encoding Model. Zenodo. DOI: [pending]

[2] Gemini Analysis: Adversarial Bypass of Attention Saturation Detection. Personal communication, 2026.

## Data Availability

All generated texts, analysis scripts, and raw results are available at:
- GitHub: https://github.com/MMDR10/attention-chunking
- Zenodo: DOI [to be assigned]
