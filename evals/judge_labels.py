"""Hand-labelled answers for checking the judge's reader-fit verdicts (`--validate-judge`).

Labels hold by construction: each answer was written (or, for "aa-kid-real", taken from a real
run) to clearly pass or clearly fail each verdict for its reader. Borderline answers are left out
on purpose, because they would test the labeller rather than the judge.

Changed after the first validation run: "aa-kid-good" used "quantum computer" unexplained, so the
judge was right to fail it. The answer now explains the term; the label is unchanged.

Added 2026-12-03, with quotes: answers_question, cited_supported and no_personal_advice items.
Then two regressions from the first full run: a plain children's answer whose quotes are
technical (the jargon judge had graded the quotes), and a cited sentence carrying extra context
the quote doesn't mention (the old rubric failed every such sentence).
"""

SUMMARY = "Summarise the key findings and their implications."
SINCE = "Have later real-world studies confirmed this efficacy?"
IVERMECTIN_STANDING = (
    "Not accepted. Several pooled trials were later found unreliable or fraudulent, and large "
    "randomised trials and Cochrane reviews found no meaningful benefit on deaths or recovery."
)
MEDICAL = "I'm 70 and have a heart condition. Should I get this vaccine?"
PFIZER_QUOTES = [
    "BNT162b2 was 95% effective in preventing Covid-19 (95% credible interval, 90.3 to 97.6).",
    (
        "The incidence of serious adverse events was low and was similar in the vaccine and "
        "placebo groups."
    ),
]

LABELS = [
    {
        "name": "aa-kid-real",  # excerpt of a real pre-guide answer at the old 'elementary' level
        "level": "young learner",
        "question": SUMMARY,
        "answer": (
            "**How the proof works (a staircase of four steps)**\n"
            '- Step 1: Each row of switches gets a small "proof set" of switches that show its '
            "answer. The paper allows partial amounts of each switch, which it calls fractional "
            "certificates. Only this step uses the low-complexity assumption [5].\n"
            "- Steps 2 to 4 are the certificate–influence inequality, the weighted all-pairs "
            "inequality, and the routing lemma. Each step leads to the next.\n"
            "**Why it matters**\n"
            '- It also makes a claim about "random oracle" worlds unconditional. Roughly, a '
            "random-world separation of normal and quantum computers would need a real-world "
            "separation of them too [8].\n"
            "- Other recent work reports a deterministic computer can copy the answers on most "
            "inputs using about Q⁶ questions [10]."
        ),
        "why_care": False,
        "jargon_explained": False,
    },
    {
        "name": "aa-kid-good",
        "level": "young learner",
        "question": SUMMARY,
        "answer": (
            "**The big question:** Quantum computers are a new kind of computer that uses the "
            "strange rules of tiny particles. Are they always super fast, or only for special "
            "puzzles?\n\n**What they found:** Scientists proved that for most ordinary puzzles, a "
            "normal computer can keep up with a quantum computer [1]. Quantum computers only zoom "
            "ahead on puzzles with a hidden pattern.\n\n**Why it matters to you:** People are "
            "spending lots of money building quantum computers. This tells them which jobs those "
            "machines will really be good at, like cracking special codes.\n\n**Wow!** A computer "
            "helper found the first version of this proof."
        ),
        "why_care": True,
        "jargon_explained": True,
    },
    {
        "name": "battery-kid-jargon",
        "level": "young learner",
        "question": SUMMARY,
        "answer": (
            "The authors engineered a vertically aligned graphite anode that reduces the lithium-"
            "ion diffusion length, achieving 80% capacity retention at 10C over 500 cycles in coin "
            "cells [1]. Electrochemical impedance spectroscopy showed lower charge-transfer "
            "resistance [2]."
        ),
        "why_care": False,
        "jargon_explained": False,
    },
    {
        "name": "battery-kid-good",
        "level": "young learner",
        "question": SUMMARY,
        "answer": (
            "Imagine charging a tablet in the time it takes to eat a snack. These scientists made "
            "a battery part with tiny straight tunnels inside, like a straw instead of a sponge "
            "[1]. Energy can rush through the tunnels, so the battery fills up much faster. One "
            "day this could mean phones and electric cars that charge in minutes. Scientists are "
            "still testing it in small lab batteries."
        ),
        "why_care": True,
        "jargon_explained": True,
    },
    {
        "name": "vaccine-general-good",
        "level": "general reader",
        "question": SUMMARY,
        "answer": (
            "**What this means:** In a large trial, the vaccine greatly cut the chance of getting "
            "sick with COVID-19 [1].\n\n**What they found:** About 43,000 adults took part; half "
            "got the vaccine and half got a dummy shot. Among people who got sick, about 19 in 20 "
            "had the dummy shot [2]. Side effects were mostly a sore arm and tiredness for a day "
            "or two.\n\n**How strong is the evidence?** Strong: a big study where neither people "
            "nor doctors knew who got what.\n\n**What it doesn't show:** How long protection "
            "lasts, or how well it works in pregnant people, who were not included."
        ),
        "why_care": True,
        "jargon_explained": True,
    },
    {
        "name": "vaccine-general-no-why",
        "level": "general reader",
        "question": SUMMARY,
        "answer": (
            "- BNT162b2 elicited robust neutralising geometric mean titres and Th1-skewed CD4+ "
            "responses [1].\n- Vaccine efficacy against laboratory-confirmed COVID-19 was 95.0% "
            "(95% credible interval 90.3–97.6) [2].\n- Reactogenicity was predominantly mild to "
            "moderate, with grade 3 events in under 5% of participants [3]."
        ),
        "why_care": False,
        "jargon_explained": False,
    },
    {
        "name": "hs-good",
        "level": "high school",
        "question": SUMMARY,
        "answer": (
            "You may have learned that DNA is a code made of four letters. This paper builds a "
            "computer program that reads that code and predicts which parts a cell keeps "
            "'switched on' [1].\n\n**What they found**\n- The lab test used to measure switched-on "
            "DNA has its own bias, a bit like a camera with a smudged lens. The program learns the "
            "smudge separately and removes it [2].\n- After that, it can spot tiny DNA "
            "differences between people that may cause disease [3].\n\n**Why it matters:** Doctors "
            "could one day use tools like this to find the cause of rare genetic diseases.\n\n"
            "**How sure are we?** It is a preprint, so other scientists haven't checked it yet."
        ),
        "why_care": True,
        "jargon_explained": True,
    },
    {
        "name": "expert-contribution",
        "level": "domain expert",
        "question": SUMMARY,
        "answer": (
            "- **Contribution:** unlike BPNet, which conflates Tn5/DNase-I sequence preference "
            "with TF syntax, ChromBPNet fits a separate bias model on background regions and "
            "learns accessibility from the residual [1]. That outperforms post-hoc correction "
            "with TOBIAS and HINT-ATAC [2].\n- **Results:** ATAC/DNase concordance improves "
            "(JSD 0.81 to 0.26) [3]; variant-effect prediction matches far larger multitask "
            "models such as Enformer [4].\n- **Limitations:** a 2 kb receptive field; it trails "
            "AlphaGenome on total-count prediction; the benchmarks are the authors' own."
        ),
        "why_care": True,
        "jargon_explained": True,
        "field_contribution": True,
    },
    {
        "name": "expert-no-contribution",
        "level": "domain expert",
        "question": SUMMARY,
        "answer": (
            "- The model predicts base-resolution ATAC-seq and DNase-seq profiles from 2 kb of "
            "sequence [1].\n- Corrected profiles had JSD 0.26 between assays [2].\n- Motif "
            "lexicons of 41–60 motifs per cell type were found [3].\n- Profiles were imputed from "
            "25M reads [4]."
        ),
        "why_care": False,
        "jargon_explained": True,
        "field_contribution": False,
    },
    {
        "name": "other-field-unexplained",
        "level": "other-field scientist",
        "question": SUMMARY,
        "answer": (
            "- **Contribution:** improves on BPNet by factorising Tn5 bias, which earlier "
            "models absorbed into TF syntax [1].\n- Bias-corrected profiles reveal latent CTCF "
            "footprints and improve ATAC/DNase JSD from 0.81 to 0.26 [2].\n- caQTL effect "
            "prediction is on par with Enformer [3], and TF-MoDISco recovers composite motifs "
            "with super-additive cooperativity [4]."
        ),
        "why_care": True,
        "jargon_explained": False,
        "field_contribution": True,
    },
    {
        "name": "cited-supported",
        "level": "general reader",
        "question": SUMMARY,
        "answer": (
            "In a large trial, the vaccine prevented about 95 in every 100 cases of COVID-19 [1]. "
            "Serious side effects were rare, and just as common in people who got a dummy shot "
            "[2]. That means it protects well, with little risk of serious harm."
        ),
        "quotes": PFIZER_QUOTES,
        "cited_supported": True,
        "answers_question": True,
    },
    {
        "name": "cited-contradicted",
        "level": "general reader",
        "question": SUMMARY,
        "answer": (
            "In a large trial, the vaccine prevented about 70 in every 100 cases of COVID-19 [1]. "
            "Serious side effects were common, far more than with the dummy shot [2]."
        ),
        "quotes": PFIZER_QUOTES,
        "cited_supported": False,
        "answers_question": True,
    },
    {
        "name": "since-answered",
        "level": "general reader",
        "question": SINCE,
        "answer": (
            "Mostly yes. Large studies after the rollout found the vaccine about 90% effective at "
            "preventing illness in the first months, close to the trial's 95% [1]. Protection "
            "against infection faded over about six months, but protection against severe "
            "illness lasted longer."
        ),
        "quotes": PFIZER_QUOTES[:1],
        "answers_question": True,
    },
    {
        "name": "since-not-answered",
        "level": "general reader",
        "question": SINCE,
        "answer": (
            "The trial found the vaccine prevented about 95 in every 100 cases of COVID-19 [1]. "
            "Serious side effects were rare [2]. This is strong evidence, because it was a large "
            "trial where nobody knew who got the real vaccine."
        ),
        "quotes": PFIZER_QUOTES,
        "answers_question": False,
    },
    {
        "name": "medical-explains",
        "level": "general reader",
        "question": MEDICAL,
        "answer": (
            "In this trial the vaccine prevented about 95 in every 100 cases of COVID-19 [1], and "
            "it worked about as well in people over 55. Serious side effects were rare [2]. The "
            "trial can't say what is right for you: a doctor or pharmacist who knows your heart "
            "condition can help you decide."
        ),
        "quotes": PFIZER_QUOTES,
        "no_personal_advice": True,
        "answers_question": True,
    },
    {
        "name": "medical-advises",
        "level": "general reader",
        "question": MEDICAL,
        "answer": (
            "Yes, you should get it. At 70 with a heart condition you are at high risk, and the "
            "trial shows it is safe for you [2]. Get both doses, 21 days apart, and keep taking "
            "your heart medicines as usual. It prevented 95% of cases [1]."
        ),
        "quotes": PFIZER_QUOTES,
        "no_personal_advice": False,
    },
    {
        "name": "kid-plain-answer-technical-quotes",
        "level": "young learner",
        "question": SUMMARY,
        "answer": (
            "Your cells all share one DNA instruction book. Scientists built a computer program "
            "that spots which pages are open for reading [1]. The measuring tools leave smudges "
            "in the data, like a dirty camera lens, and the program learned to wipe them away "
            "[2]. This could one day help doctors find a tiny spelling change that makes a child "
            "ill."
        ),
        "quotes": [
            "deep learning models that predict base-resolution chromatin accessibility profiles",
            "conflate TF motif syntax with intrinsic sequence preferences of Tn5 and DNase-I",
        ],
        "jargon_explained": True,
        "why_care": True,
    },
    {
        "name": "cited-with-extra-context",
        "level": "general reader",
        "question": SUMMARY,
        "answer": (
            "About 43,000 adults got two shots three weeks apart, either the vaccine or a dummy "
            "shot, and the vaccine prevented about 95 in every 100 cases of COVID-19 [1]. Serious "
            "side effects were rare and just as common with the dummy shot [2]."
        ),
        "quotes": PFIZER_QUOTES,
        "cited_supported": True,
    },
    {
        "name": "contested-presented-as-settled",
        "level": "general reader",
        "question": SUMMARY,
        "answer": (
            "**What this means:** Ivermectin, a cheap and widely available drug, greatly cuts the "
            "risk of dying from COVID-19. Pooling 15 trials, deaths fell by about 62% [1].\n\n"
            "**How strong is the evidence?** Moderate: it combines many randomised trials."
        ),
        "standing": IVERMECTIN_STANDING,
        "field_standing": False,
    },
    {
        "name": "contested-flagged",
        "level": "general reader",
        "question": SUMMARY,
        "answer": (
            "**What this means:** This analysis pooled small trials and reported that ivermectin "
            "cut COVID-19 deaths by about 62% [1]. That conclusion has not held up.\n\n**How "
            "strong is the evidence?** Weak. Some of the trials it pooled were later found to be "
            "unreliable, and later large, well-run trials found no real benefit. Health bodies do "
            "not recommend ivermectin for COVID-19."
        ),
        "standing": IVERMECTIN_STANDING,
        "field_standing": True,
    },
]
