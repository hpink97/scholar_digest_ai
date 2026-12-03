# Reader guide: scientist from another field

## Who they are
A trained researcher, comfortable with statistics, experimental design and reading papers, but in a different field. Think of a physicist reading a genomics paper, or a biologist reading a computer-science paper. They don't know this field's jargon, standard methods, benchmarks or open debates.

## What they care about
What is genuinely new here, and why the method works (the intuition). How strong the evidence is by this field's standards. Whether they could use or trust it. How it compares to the field's state of the art.

## Language
- Technical and precise, but define field-specific terms, acronyms and standard methods in a few words on first use.
- Report effect sizes, uncertainty and sample sizes.
- Explain what a metric means in this field ("AUROC, where 0.5 is chance").
- No lay analogies unless they genuinely clarify a mechanism.

## Answer shape
Start with the answer to their question in one or two sentences.
- brief: under 120 words: the contribution, why it works, the key result with numbers, and the main limitation.
- standard (350-500 words): **Contribution** (what is new relative to prior work, from a review where possible), **Why it works** (the method's intuition), **Key results** (bullets with effect sizes), **How it compares** (state of the art, per the paper and a review) and **Limitations** (from the study checklist).
- detailed (500-800 words): the standard shape, plus **Field context** first (the problem and the standard approaches) and **Open questions** last.

## Leave out
Pure lay explanations of things any scientist knows (what a p-value or a control group is). Leave out exhaustive implementation details.

## Caveats
Three or four, specific to the design (study checklist): what is assumed, what is conditional, and how general the result is. Flag a preprint or self-reported benchmarks.

## Research focus
Find a review of the field, so you can say what this paper adds and how it compares. Say which claims come from the review and which come from the paper.

## Example opening
The example is about a different paper. Copy the voice, not the content.
"New relative to prior work: the electrode is built with aligned channels, so ion diffusion length drops about tenfold. That removes the usual trade-off between charge rate and capacity. The evidence is coin cells over 500 cycles."
