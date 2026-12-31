# LM25 — Project Plan

Goal: compare **watermark** vs **automatic** detection of LLM-generated text (following Uchendu, 2026),
extend it to **Vietnamese**, and propose improvements that make detection **robust to obfuscation**.

## Research questions
| RQ | Question | Paper? |
|----|----------|--------|
| RQ1 | Does watermarking hurt text quality (Vietnamese + English)? | yes |
| RQ2 | How well do watermark detectors work on short vs long texts? | yes |
| RQ3 | How well do automatic detectors (zero-shot + supervised) work? | yes (zero-shot only) |
| RQ4 | How robust are both to obfuscation (homoglyph, misspelling, paraphrase, **diacritic removal**)? | partly (no Vietnamese attacks) |
| RQ5 | Do our proposed defenses recover detection under attack? | **new** |
| RQ6 | How does generator size (0.5B-7B) change detection? | **new** |
| RQ7 | Do detectors generalize to unseen LLMs / external Vietnamese data? | **new** |

## Data (all from HuggingFace)
| Split name | Source | Human text | Prompt for LLM |
|---|---|---|---|
| vi_short | harouzie/vietnews | abstract (~40 words) | "summarize article with title ..." |
| vi_long | harouzie/vietnews | article, truncated (~200 words) | "write a news article with title ..." |
| en_short | asuender/motivational-quotes (quotes_extended) | quote | prompt column |
| en_long | Dans-DiscountModels/RUCAIBox-Story-Generation-Alpaca | output | instruction |
| ood_sailor | trieunh/vietnamese.human.ai.news.sets (test) | text | — (Sailor2-8B outputs given) |
| ood_iccies | ICCIES-2025-DetectAI/vietnamese_news_human_ai | Label 0 | — (Label 1 = AI) |

Train/dev/test = 70/15/15, split **by source article/prompt** so no prompt appears in two splits.

## Generators & watermarks
- Qwen2.5-0.5B/1.5B-Instruct (local, 6 GB), Qwen2.5-3B/7B-Instruct (Colab/Kaggle, optional).
- Watermarks via MarkLLM: **KGW, Unbiased, EWD, SWEET** (UPV ships without trained nets).
- Each prompt → 1 plain + 4 watermarked generations.

## Attacks (src/attacks)
homoglyph (char) · misspelling / Telex typos (word) · paraphrase with an LLM (sentence) · **diacritic removal** (Vietnamese-specific, new).

## Detectors (src/detectors)
| Detector | Type | Role |
|---|---|---|
| MarkLLM detectors (z-score / p-value) | watermark | paper |
| Binoculars with Qwen2.5 base/instruct pair | zero-shot | paper (adapted to Vietnamese-capable LM) |
| Log-likelihood / log-rank / Fast-DetectGPT | zero-shot | extra baselines |
| TF-IDF + Logistic Regression | supervised | simple baseline |
| PhoBERT / XLM-R fine-tuned | supervised | strong baseline |

## Proposed improvements (Section 8 of report)
1. **NormGuard** — preprocessing defense before any detector: Unicode NFKC + homoglyph→Latin
   confusable mapping, zero-width char removal, Vietnamese **diacritic restoration**
   (peterhung/vietnamese-accent-marker-xlm-roberta), optional spelling correction.
2. **Attack-aware training** — fine-tune the PhoBERT/XLM-R detector with attack-augmented data.
3. **Hybrid fusion detector** — calibrated logistic regression over
   [watermark score, Binoculars score, classifier prob, length features]; works whether or not text is watermarked.
4. Analysis of **length** (truncate to 25/50/100/200 tokens) and **watermark strength δ** trade-offs.

## Metrics
Accuracy (per class, as in paper), F1, AUROC, TPR@1%FPR; quality: BERTScore, perplexity (oracle LM), distinct-n.

## Phases
0 env ✅ · 1 data ✅ · 2 generation · 3 attacks · 4 detectors · 5 improvements · 6 evaluation/analysis · 7 report
