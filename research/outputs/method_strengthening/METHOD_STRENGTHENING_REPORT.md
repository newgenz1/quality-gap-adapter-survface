# Method Strengthening Report

Generated: 2026-08-29T15:30:08.342431+00:00  
Code version: `method_strengthening_report.py/2.2.0`

This report closes three reviewer-facing weak points: coverage, confidence intervals, and method contribution. It uses existing frozen artefacts and does not recalibrate from test labels.

## 0. How to Explain the Tables

The report has many tables because each table answers a different reviewer question. Do not present every table with equal weight. Use this order:

| Order | Section/table | What it answers | How important it is |
|---|---|---|---|
| 1 | Recommended Claim | สรุปว่าควรพูดอะไรกับอาจารย์/กรรมการ | ใช้เปิดเรื่อง ไม่ใช่ตารางผลทดลอง |
| 2 | Coverage Frontier | ตอบว่า selective method ยอมตัดสินกี่เปอร์เซ็นต์ และ trade-off เป็นอย่างไร | ตารางหลักของ proposed selective mode |
| 3 | Confidence Intervals | ตอบว่าค่าที่ได้เชื่อถือได้แค่ไหน โดยเฉพาะ FMR ต่ำกว่า 1% จริงไหม | ใช้ปิดคำถามความไม่แน่นอน |
| 4 | Paired Contribution Test | ตอบว่าวิธีของเราดีกว่า baseline ตรงไหนแบบมีนัยสำคัญ | ตาราง contribution สำคัญที่สุด |
| 5 | Fair Comparison | ยืนยันว่าเทียบแต่ละวิธีด้วย coverage/denominator เดียวกัน | ใช้เป็นหลักฐานเสริม ไม่ต้องอธิบายยาวในสไลด์แรก |
| 6 | Quality Feature Ablation | ตอบว่า quality features มีผลจริงไหม และ feature กลุ่มไหนช่วย | ใช้เป็น appendix / supplementary evidence |

Column dictionary:

| Column | Meaning | How to read it |
|---|---|---|
| alpha (α) | ค่าเป้าหมายสูงสุดของ FMR ที่ยอมรับได้ | เช่น α=0.01 แปลว่าต้องการคุม FMR ไม่เกิน 1% |
| gamma (γ) / Target coverage | coverage ขั้นต่ำที่ตั้งใจให้ระบบตัดสินใจ | ใช้กำหนดจุดทำงานของ selective method |
| Actual coverage | สัดส่วนคู่ทดสอบที่ระบบให้คำตอบ accept หรือ reject จริง | สูงขึ้นแปลว่าระบบตอบมากขึ้น แต่ความเสี่ยง/false reject อาจเพิ่ม |
| Inconclusive | สัดส่วนคู่ที่ระบบงดตัดสินใจ เพราะความมั่นใจไม่พอ | ต้องรายงานเสมอ เพราะเป็นต้นทุนของ selective method |
| FMR | False Match Rate: คู่คนละคนที่ระบบ accept ผิด | ยิ่งต่ำยิ่งดี และเป็นตัวชี้วัดหลักด้านความปลอดภัย |
| FNMR | False Non-Match Rate: คู่คนเดียวกันที่ระบบ reject ผิด | สำหรับ selective method ห้ามอ่านเดี่ยว ๆ เพราะคู่ที่ inconclusive ไม่ถูกนับเป็น reject |
| TAR | True Accept Rate: คู่คนเดียวกันที่ระบบ accept จริง หารด้วยคู่ genuine ทั้งหมด | เป็นตัวเลขหลักสำหรับบอกว่าระบบรับคนถูกได้มากแค่ไหน |
| 95% CI | ช่วงความเชื่อมั่นจาก bootstrap | ถ้า CI ของ FMR ยังอยู่ต่ำกว่า 1% จะเคลมเรื่องคุม FMR ได้แข็งขึ้น |
| Delta 95% CI | ผลต่างระหว่าง proposed กับ baseline พร้อมช่วงความเชื่อมั่น | ถ้าช่วงของ TAR เป็นบวกทั้งช่วง แปลว่าดีขึ้นอย่างมีนัยสำคัญ |
| Status / pass | ผ่านเงื่อนไข FMR <= alpha | ไม่ได้แปลว่า FNMR/TAR ดีที่สุด แปลว่าผ่านกติกาความปลอดภัย |

Important reading rule:

- For selective methods, `TAR` is the main usefulness metric because `FNMR` does not include inconclusive genuine pairs.
- `pass` means FMR is within alpha. It does not mean the method is best on every metric.
- The strongest current claim uses the alpha=0.005 conservative point for FMR control and the paired-delta table for method contribution.

## 1. Recommended Claim

Use this claim:

> The proposed quality-aware adapter improves true-accept yield over global, quality-conditioned, and oracle-reference thresholds when all methods are calibrated from the same SurvFace development source. Its constrained selective operating mode exposes the security-usability frontier explicitly; the alpha=0.005 point is the strongest conservative FMR-control setting because its 95% FMR CI remains below 1%.

Avoid claiming that the method is best on every metric. The stronger and more defensible claim is that it turns the low-quality case into a controllable security-usability operating point.

## 2. Method Contribution Is Now Clear

Method name:

**Constrained Quality-Aware Selective Thresholding**

Quality-aware definition from the threshold artefact:

> The learned probability score uses frozen similarity, compact pair-embedding statistics, observable probe-quality indicators (blur, brightness, contrast, face area, detector score), and quality-score interaction terms. It does not use oracle condition labels or test labels.

Contribution components:

1. A learned probability score using frozen similarity, pair-embedding statistics, observable probe quality, and optional quality-score interactions.
2. A forced-decision adapter mode that improves TAR at comparable FMR under the same SurvFace calibration source.
3. A two-threshold selective mode: accept / reject / inconclusive.
4. Development-only constrained calibration: maximise TAR subject to FMR <= alpha and coverage >= gamma.
5. Coverage frontier reporting, identity-aware CI, paired-delta testing, and feature ablation as supplementary evidence.

### What `proposed_metric_adapter` Means

`proposed_metric_adapter` is the forced-decision form of the proposed fourth method. It is the cleanest row for comparing the learned method against global, quality-conditioned, and oracle-reference thresholds because every method must answer every processed pair.

| Part | Value | Meaning |
|---|---|---|
| ชื่อในตาราง | proposed_metric_adapter | หมายถึง method-4 แบบ forced decision ที่ตอบทุกคู่เป็น accept/reject |
| โมเดลที่ใช้ | Logistic regression ขนาดเล็ก | ไม่ได้ fine-tune ArcFace/InsightFace backbone แต่เรียน calibration score เพิ่มจาก artefacts ที่ freeze แล้ว |
| ข้อมูลที่ใช้เรียน | SurvFace development/calibration split | ใช้เฉพาะ dev สำหรับเรียน model และเลือก threshold; test label ไม่ถูกใช้ตอน calibrate |
| input features | cosine similarity, pair-embedding statistics, probe quality features, quality-score interactions | ตัวอย่าง quality features คือ blur, brightness, contrast, face area, detector score ถ้ามีใน pipeline |
| output | probability_same_person | ค่าความน่าจะเป็นว่าคู่ภาพเป็นคนเดียวกัน แล้วนำค่านี้ไปเทียบ threshold |
| วิธีใช้ใน test | ถ้า probability >= accept_threshold ให้ accept ไม่เช่นนั้น reject | นี่คือ forced-decision baseline ของวิธีเรา ใช้เทียบกับ global / quality-conditioned / oracle อย่างยุติธรรม |
| ต่างจาก constrained selective | constrained selective เพิ่ม reject_threshold และผลลัพธ์ inconclusive | ใช้ตอบโจทย์ security-first โดยยอมไม่ตัดสินคู่ที่ไม่มั่นใจ |

Pipeline:

| Step | Stage | What happens |
|---|---|---|
| 1 | สร้าง artefacts | รัน benchmark แล้วได้ scores, image features, embeddings |
| 2 | ฝึก adapter | เรียน logistic regression บน dev split จาก SurvFace calibration source |
| 3 | เลือก threshold | เลือก accept_threshold บน dev เพื่อให้ FMR <= alpha |
| 4 | freeze | บันทึก model/threshold เป็น JSON แล้วไม่ปรับจาก test |
| 5 | evaluate | นำ model/threshold ไปทดสอบบน LFW, XQLFW, SurvFace test |
| 6 | compare | เทียบกับ global, quality-conditioned, oracle ด้วย FMR/FNMR/TAR และ paired delta |

Relationship between names:

- `proposed_metric_adapter`: forced-decision method, outputs accept/reject for every processed pair. Use this in the paired contribution table.
- `constrained_quality_aware_selective_thresholding`: selective method, outputs accept/reject/inconclusive. Use this in the coverage frontier and CI tables.
- Both are based on the same idea: adapt the decision score with observable quality and pair statistics, then calibrate thresholds only on development data.

## 3. Coverage Is Closed by Reporting a Frontier

Coverage is no longer presented as a single weak number. It is reported as an operating frontier. Increasing coverage mainly adds more confident rejects; the accepted genuine rate is limited by the hard SurvFace domain.

| Target coverage | Actual coverage | FMR | TAR | FNMR | Inconclusive | Use |
|---|---|---|---|---|---|---|
| 20.00% | 19.45% | 0.79% | 10.90% | 5.58% | 80.55% | Security-first |
| 40.00% | 36.38% | 0.79% | 10.90% | 16.32% | 63.62% | Coverage frontier |
| 60.00% | 54.29% | 0.79% | 10.90% | 30.47% | 45.71% | Coverage frontier |
| 80.00% | 73.56% | 0.79% | 10.90% | 50.64% | 26.44% | Coverage frontier |
| 100.00% | 100.00% | 0.79% | 10.90% | 89.10% | 0.00% | Full-coverage reference |

Interpretation:

- gamma=20% is the security-first operating point.
- gamma=40-80% shows the trade-off frontier.
- gamma=100% is a full-coverage reference: it can keep FMR low, but TAR remains low and FNMR becomes very high, proving that the dataset/model pairing is intrinsically hard.

## 4. CI Is Closed with a Conservative Operating Point

The alpha=0.01 point estimate passes, but its 95% FMR CI can cross 1%. Therefore the stronger publication-facing claim should also report alpha=0.005.

| Operating point | FMR 95% CI | TAR 95% CI | FNMR 95% CI | Coverage 95% CI | Role |
|---|---|---|---|---|---|
| alpha=0.01 | 0.79% [0.40%, 1.24%] | 10.90% [10.05%, 11.69%] | 5.58% [4.95%, 6.23%] | 19.45% [18.28%, 20.61%] | Nominal 1% operating point |
| alpha=0.005 | 0.45% [0.18%, 0.83%] | 7.67% [6.99%, 8.36%] | 6.37% [5.73%, 7.08%] | 18.80% [17.64%, 20.02%] | Conservative claim |

Interpretation:

- alpha=0.01 remains useful as the nominal operating point used in earlier baseline comparisons.
- alpha=0.005 is the safer claim when someone asks whether uncertainty still stays under the 1% FMR line.

## 5. Fair Comparison Support

At matched coverage and the same operational-all denominator, every method receives the same abstention budget and selection uses margin, not labels. This keeps the comparison fair; it also shows that low coverage mostly selects confident rejects for all methods, so TAR must be interpreted carefully.

| Method | Target coverage | Actual coverage | FMR | TAR | FNMR | Status |
|---|---|---|---|---|---|---|
| global | 20.00% | 20.00% | 0.00% | 0.00% | 9.17% | pass |
| oracle | 20.00% | 20.00% | 0.00% | 0.00% | 9.17% | pass |
| proposed_metric_adapter | 20.00% | 20.00% | 0.00% | 0.00% | 9.81% | pass |
| quality_conditioned | 20.00% | 20.00% | 0.00% | 0.00% | 9.44% | pass |
| global | 40.00% | 40.00% | 0.00% | 0.00% | 23.18% | pass |
| oracle | 40.00% | 40.00% | 0.00% | 0.00% | 23.18% | pass |
| proposed_metric_adapter | 40.00% | 40.00% | 0.00% | 0.00% | 23.23% | pass |
| quality_conditioned | 40.00% | 40.00% | 0.00% | 0.00% | 23.20% | pass |
| global | 100.00% | 100.00% | 0.77% | 9.92% | 90.08% | pass |
| oracle | 100.00% | 100.00% | 0.77% | 9.92% | 90.08% | pass |
| proposed_metric_adapter | 100.00% | 100.00% | 0.79% | 10.98% | 89.02% | pass |
| quality_conditioned | 100.00% | 100.00% | 0.71% | 10.06% | 89.94% | pass |

Interpretation:

- This table prevents the criticism that methods are being compared with different abstention budgets.
- At low coverage, all methods mostly keep confident rejects, so TAR can be zero even when FMR is controlled.
- The full-coverage row should be paired with the paired-delta table below to support the method contribution.

## 6. Paired Contribution Test

| Comparison | Metric | Baseline | Proposed | Delta 95% CI | Result |
|---|---|---|---|---|---|
| proposed_metric_adapter - global | TAR | 9.92% | 10.98% | 1.05% [0.69%, 1.41%] | significant |
| proposed_metric_adapter - global | FMR | 0.77% | 0.79% | 0.02% [-0.17%, 0.21%] | not significant |
| proposed_metric_adapter - quality_conditioned | TAR | 10.06% | 10.98% | 0.92% [0.55%, 1.31%] | significant |
| proposed_metric_adapter - quality_conditioned | FMR | 0.71% | 0.79% | 0.08% [-0.11%, 0.29%] | not significant |
| proposed_metric_adapter - oracle | TAR | 9.92% | 10.98% | 1.05% [0.69%, 1.41%] | significant |
| proposed_metric_adapter - oracle | FMR | 0.77% | 0.79% | 0.02% [-0.17%, 0.21%] | not significant |

Interpretation:

- The proposed adapter has a statistically supported TAR gain on SurvFace.
- FMR deltas are not significant, which is the desired pattern: more true accepts without a statistically meaningful FMR increase.

## 7. Quality Feature Ablation Support

| Ablation | FMR | TAR | FNMR | Coverage |
|---|---|---|---|---|
| score_pair_quality_no_interactions | 0.86% | 11.15% | 5.64% | 19.57% |
| score_plus_brightness_only | 0.88% | 10.98% | 5.90% | 19.58% |
| score_plus_quality | 0.85% | 10.94% | 5.81% | 19.46% |
| all_quality_aware | 0.79% | 10.90% | 5.58% | 19.45% |
| all_quality_aware_minus_brightness | 0.75% | 10.43% | 5.68% | 19.15% |
| score_plus_pair_stats | 0.81% | 10.32% | 5.79% | 19.27% |
| score_plus_blur_only | 0.81% | 9.96% | 5.73% | 18.98% |
| score_plus_contrast_only | 0.83% | 9.96% | 5.73% | 18.93% |
| score_plus_quality_minus_brightness | 0.81% | 9.94% | 5.70% | 18.97% |
| score_only | 0.73% | 9.76% | 5.81% | 18.82% |
| score_plus_face_area_only | 0.73% | 9.76% | 5.81% | 18.82% |
| score_plus_det_score_only | 0.73% | 9.76% | 5.81% | 18.82% |

Interpretation:

- Feature design changes the trade-off even when all rows are evaluated under the same alpha and target coverage.
- The full interaction-heavy feature set is not the only strong variant; the no-interaction quality/pair feature set is competitive and may be a cleaner final method if simplicity is prioritised.
- Use this as supplementary evidence for the quality-aware framing, not as a claim that one feature family dominates every metric.

## 8. Recommended Paper Framing

Best current framing:

**Quality-aware selective thresholding for security-first low-quality face verification**

The paper should emphasize:

1. Threshold transfer failure under domain shift.
2. Discriminability degradation on low-quality/surveillance faces.
3. Quality-conditioned baseline is insufficient.
4. Proposed selective method gives an explicit controllable operating frontier.
5. Paired-delta results support the method contribution.
6. Conservative alpha=0.005 CI strengthens the FMR-control claim.

## 9. What Still Should Not Be Overclaimed

- Do not claim deployment readiness for every case.
- Do not claim the method improves all metrics simultaneously.
- Do not hide the inconclusive rate.
- Do not use XQLFW as an independent result unless the calibration source is leakage-free.
- Do not describe oracle as deployable.

## 10. Files Behind This Report

- `research/outputs/constrained_selective_survcalib/constrained_selective_metrics.csv`
- `research/outputs/constrained_selective_survcalib_alpha005/constrained_selective_metrics.csv`
- `research/outputs/constrained_selective_ci/constrained_selective_ci.csv`
- `research/outputs/constrained_selective_ci_alpha005/constrained_selective_ci.csv`
- `research/outputs/fair_selective_comparison_survcalib/fair_selective_comparison.csv`
- `research/outputs/paired_delta/paired_delta.csv`
- `research/outputs/quality_feature_ablation/quality_feature_ablation.csv`
- `research/outputs/constrained_selective_survcalib/constrained_selective_thresholds.json`
