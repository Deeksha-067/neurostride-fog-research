# Background and design decisions

## The problem
People with Parkinson's disease can suddenly become unable to step forward. Sounds, vibrations or visual lines can help them restart, so a wearable that recognises a freeze, or anticipates one, could deliver such a cue. To be useful it has to work for a new person and must not raise alarms constantly.

## Design decisions
- **Unseen people.** Every test participant is left out of training, because a system would meet new users.
- **Separate datasets.** Daphnet and FoG-STAR differ in sensors, tasks and labels, so they are never merged.
- **Events as well as windows.** A score averaged over short windows does not say how many freezes would be caught, so freezes are also counted one by one against a false-alarm limit.
- **Controls.** Alarms are compared with chance, and pre-freeze scores with stretches of similar movement, to avoid crediting a model for noticing that someone is walking.
- **Rules before results.** For the main later experiments the pass rule was written in the script before it ran.

## The work, in order
1. **Prediction benchmark.** Seven models on Daphnet and three on FoG-STAR, 1–3 s ahead. Window scores exceeded chance, but at one false alarm per hour at most 2 of 197 Daphnet freezes and 1 of about 90 FoG-STAR freezes were warned of.
2. **Diagnosis.** A finer threshold search did not explain the misses. Part of the pre-freeze score rise was movement.
3. **Reliability.** Abstention discarded many pre-freeze windows. A rule-based sensor check caught injected faults but also flagged about a quarter of clean windows. Models transferred poorly between datasets.
4. **Improvement attempts.** Richer features, longer history, movement context and a ConvNeXt did not beat the original models. Alarm rescaling, tried without a pre-set rule, did not help either.
5. **Risk period.** Asking whether a freeze will start within 10–30 s gave a gain over a movement-only baseline on Daphnet. It failed the corrected significance rule with eight participants.
6. **Detection.** Recognising a freeze as it starts worked considerably better than predicting it: window AUROC 0.91 and 0.87, and about 30% of freezes caught within 2 s, roughly five times the classic freeze index. The pre-set target was 70%.

## Why the results matter
Published window-level figures can suggest that a warning system is close. Measured by freezes caught and false alarms raised, these data do not yet support one. Knowing where the gap lies (event detection, movement confounding, and what abstention discards) is useful for anyone building such a system.

## Next steps
- Test the risk-period idea on a much larger dataset.
- Improve the detector, for example by adapting it to each person, with a new pass rule fixed first.
- Complete a systematic literature review and the ethics statements before submitting the manuscript.

## The name
NeuroStride combines the neurological origin of the condition with the stride that freezing interrupts. It is a working name.
