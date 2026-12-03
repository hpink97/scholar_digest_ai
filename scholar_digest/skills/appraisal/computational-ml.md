# Study checklist: computational model, software or machine learning
Use this for the limitations and evidence-strength parts of the answer.
- **Evaluation:** are train and test cleanly separated (held-out data, chromosomes, time periods, structures)? Any risk of data leakage or test-set reuse?
- **Baselines:** strong, recent and properly tuned baselines? Are comparisons run by the authors themselves, or taken from independent benchmarks?
- **Metrics:** what does the metric capture, and what does it miss? Is the effect size meaningful? Variance across seeds or folds?
- **Generalisation:** how does it do on new datasets, populations, cell types or domains? How large is the gap between benchmark and real use?
- **Ablations:** which components actually matter?
- **Validation:** any experimental or prospective validation, or only computational?
- **Practicality:** compute, data needs, and whether code, weights and data are public.
