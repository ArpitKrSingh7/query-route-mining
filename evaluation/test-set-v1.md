# Test set v1

Frozen 17 October 2026: 3,000 examples, with 1,000 each for `direct`, `internet`
and `rag`, under the project's initial-route policy. Inputs are `prompt` and
`user_context`; `route` is the target. Reasons and origins are recorded locally.

Independent source questions and individually authored cases cover varied wording,
topics, supplied evidence and routing boundaries. Construction checks cover known
source groups, repeated questions and lexical paraphrases against the training
pool. These checks cannot establish exhaustive semantic independence. Labels are
model/policy-reviewed, not independently human-verified.

Keep the examples, labels and construction decisions outside development.
Fit features and models on training; select settings on validation. Evaluate the
preselected approaches once development is frozen, reporting per-route results
and errors. The balanced composition does not estimate real traffic prevalence.

The adjacent manifest pins the local frozen files without publishing examples.
