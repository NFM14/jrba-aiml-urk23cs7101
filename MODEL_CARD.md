# MODEL_CARD – Malligai Fibernet churn model

## 1. What the model does
It predicts whether a broadband customer of Malligai Fibernet (MFN) is likely to disconnect next month (`churned` = 1). The support team uses the list to phone likely leavers with a retention offer. The chosen model is **logistic_balanced**: `LogisticRegression(max_iter=1000, class_weight="balanced")` inside a scikit-learn Pipeline (median imputer + StandardScaler for numbers, OneHotEncoder for text).

## 2. Data
- `data/customers.csv`: 621 raw rows → 600 clean rows after rules R1–R8 in `prep.py` (5 unknown outcomes, 12 repeated ids and 4 bad tenures removed). Churn rate 26.3%.
- Features (8): tenure_months, monthly_fee, avg_speed_mbps, outages_last_3m, support_calls_last_3m, late_payments_last_6m, plan, payment_mode.
- Not used: customer_id (an id), area and area_type (MFN policy: offers must not depend on where a customer lives) and final_bill_raised (leakage – the final bill is raised when a customer is already leaving).
- Split: 75/25 stratified, random_state=42 → 450 training and 150 test rows (40 churners in test). The 31 missing speeds are filled with the training-row median inside the pipeline.

## 3. Results (test set, 150 customers)

| Model | Accuracy | Precision | Recall | F1 | Confusion [[TN, FP], [FN, TP]] |
|---|---|---|---|---|---|
| baseline (most frequent) | 0.733 | 0.000 | 0.000 | 0.000 | [[110, 0], [40, 0]] |
| logistic | 0.800 | 0.750 | 0.375 | 0.500 | [[105, 5], [25, 15]] |
| **logistic_balanced** | 0.680 | 0.429 | 0.600 | 0.500 | [[78, 32], [16, 24]] |
| tree (max_depth=4) | 0.747 | 0.571 | 0.200 | 0.296 | [[104, 6], [32, 8]] |
| leakage run (logistic + final_bill_raised) | 0.993 | 1.000 | 0.975 | 0.987 | [[110, 0], [1, 39]] |

5-fold cross-validation F1 of logistic_balanced on the training rows: **0.527 ± 0.055**.

Why logistic_balanced: a missed leaver costs about ₹8,388 a year (₹699 × 12); an extra call costs about ₹50. logistic_balanced finds 24 of 40 leavers (logistic finds only 15). It flags 56 customers instead of 20, so 36 more calls cost about ₹1,800, while the 9 extra leavers it catches are worth about ₹75,500 a year (9 × ₹8,388) – if the offer keeps them. Both models have F1 0.500, so F1 alone hides this difference; recall matters most here.

## 4. Fairness check (area_type, test set, logistic_balanced)

| Group | Customers | Actual churn % | Predicted churn % | Recall |
|---|---|---|---|---|
| Rural | 68 | 26.5 | 36.8 | 0.500 |
| Urban | 82 | 26.8 | 37.8 | 0.682 |

Rural and urban customers leave at almost the same rate, but the model finds only half of the rural leavers. area_type is not a feature, so the gap must come through other columns that differ by area – for example speed, outages or payment mode – which may tell the story of rural leavers less well. The rural test group is also small (18 churners), so the gap may be partly chance. MFN should check recall by area every month, collect more rural examples, and consider a separate threshold review for rural customers before relying on the list.

## 5. Limitations and safe use
- Trained on only 450 customers from one company in one region; numbers can change a lot with new data.
- Precision is 0.429: more than half of the customers flagged will not leave. Use the list to decide **who to call with an offer**, nothing more.
- Must **not** be used to cut service, raise prices, refuse connections, or treat a customer worse because of a prediction, and must not use area to decide who gets offers.
- final_bill_raised must never be added as a feature – it is only known after the customer has decided to leave.
- Retrain and re-check fairness when plans, prices or areas change.
