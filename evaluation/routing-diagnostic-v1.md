# Development routing check

120 examples in 30 families: 15 document questions, 10 public-information tasks
and 5 misleading-keyword tasks. Variants change supplied information or wording.
Policy labels were recorded before predictions; they are assistant-reviewed,
not human-verified. Examples and reports stay local.

| Saved router | Correct examples | Entire families correct |
|---|---:|---:|
| Text SVM | 104/120 | 17/30 |
| Text and shape SVM | 97/120 | 13/30 |
| Text and 1,000 mined patterns SVM | 95/120 | 15/30 |
| ARM rule classifier | 81/120 | 5/30 |

Errors include retrieving despite a supplied answer and answering directly despite
an incomplete passage. These synthetic development results support further
coverage checks; they do not estimate independent final-test performance.
The separate frozen test set was not used.
