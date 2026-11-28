# QMagFace comparison: interpretation and manuscript guidance

## ขอบเขต

การทดลองนี้เป็นการเปรียบเทียบเสริมของงาน face verification แบบ 1:1 โดยคงหัวข้อ backbone และวิธีหลักเดิมไว้ ใช้ identity ใหม่ 600 identities จาก QMUL-SurvFace training source สร้าง 1,500 genuine และ 5,000 impostor pairs ชุด threshold calibration และชุด evaluation ไม่ใช้ identities ร่วมกัน ผลนี้เป็น post-selection validation เพราะเลือก feature-gap candidate จากการวิเคราะห์ก่อนหน้าแล้ว แม้ cohort ใหม่นี้ยังไม่เคยใช้ดูคะแนนก็ตาม

เปรียบเทียบ 5 ระบบบน pair list เดียวกัน: buffalo_l cosine, buffalo_l pair-mean adapter, buffalo_l quality-gap adapter, MagFace-iResNet50 cosine และ QMagFace-iResNet50 ตามวิธี/พารามิเตอร์ที่ตีพิมพ์ [8], [10]. ทุกระบบใช้ threshold ของตัวเองที่เลือกจาก calibration identities เดิม และ freeze ก่อนสร้างคะแนนของ cohort ใหม่นี้

## ผลลัพธ์

ค่าในแต่ละ operating point เรียงเป็น TAR / FMR / ขอบบน FMR แบบ one-sided 95% (หน่วย %):

| วิธี | เป้า dev FMR 1.00% | เป้า dev FMR 0.50% | AUC |
|---|---:|---:|---:|
| buffalo_l global cosine | 16.20 / 1.80 / 2.47 | 9.27 / 0.62 / 0.99 | 0.7599 |
| buffalo_l pair-mean adapter | 16.33 / 1.52 / 2.12 | 10.27 / 0.58 / 0.94 | 0.7650 |
| buffalo_l quality-gap adapter | 22.87 / 1.36 / 1.90 | 17.33 / 0.56 / 0.90 | 0.8082 |
| MagFace-iResNet50 cosine | 9.33 / 1.20 / 1.70 | 7.27 / 0.60 / 0.94 | 0.6837 |
| QMagFace-iResNet50 | 9.33 / 1.20 / 1.70 | 7.27 / 0.60 / 0.94 | 0.6841 |

The thresholds were selected at the development FMR targets; the evaluation FMR is not forced to equal those targets. Each row uses 1,500 genuine and 5,000 impostor evaluation pairs.

At the 1.00% development target, the quality-gap adapter's TAR exceeds QMagFace by 13.53 percentage points (paired 95% identity-cluster CI: +11.02 to +15.98 pp). This is a system-level contrast because the methods use different recognition backbones and training data. The more direct, same-backbone contrast is quality-gap adapter versus pair-mean adapter: +6.53 pp TAR (95% CI: +4.93 to +8.18 pp) at the 1.00% target, and +7.07 pp (+5.62 to +8.48 pp) at the 0.50% target.

The frozen 1.00% operating point does not transfer within the stated FMR criterion: the quality-gap adapter measures 1.36% FMR and a 1.90% one-sided upper bound. At the stricter 0.50% candidate, it measures 0.56% FMR with a 0.90% upper bound. Thus the new cohort supports an upper-bound below 1.00% at the stricter candidate, but does not meet the stricter 0.50% point target. It does not justify claiming that a 1.00% target is met at the 1.00% operating point.

The MagFace-cosine and QMagFace decisions are identical on all 6,500 evaluation pairs at both operating points. With the published parameters, QMagFace leaves cosine scores unchanged when cosine is at least alpha/beta = 0.63569, and lowers scores below that value. Both frozen thresholds are above 0.63569, so no pair can change its accept/reject outcome. QMagFace changes some below-threshold rankings, which explains the small AUC difference, but it provides no TAR/FMR decision change at these two operating points. This result is specific to the evaluated score range and operating points; it is not evidence that QMagFace is ineffective generally.

## ข้อสรุปเชิงวิจัย

- ผลนี้ทำให้มี **การเปรียบเทียบเชิงตัวเลขบน cohort และ pair protocol เดียวกัน** กับวิธีคุณภาพที่ตีพิมพ์ ไม่ต้องนำตัวเลขจาก benchmark คนละ protocol มาเทียบตรง ๆ
- หลักฐานที่ใช้ชี้ incremental contribution ของ feature gap ได้ตรงที่สุดคือ quality-gap เทียบ pair-mean บน buffalo_l backbone เดียวกัน ไม่ใช่ quality-gap เทียบ QMagFace ซึ่งเป็น system-level comparison
- TAR ของ quality-gap สูงขึ้น แต่ห้ามสรุปว่าได้ยืนยัน FMR เป้า 1.00% ที่ operating point 1.00%; ค่า evaluation FMR และขอบบนเกินเป้า
- ยังเป็น validation ภายในแหล่งข้อมูล SurvFace เดิม ไม่ใช่ external camera/site validation และเป็น post-selection validation ไม่ใช่ study-wide preregistered confirmation
- ไม่แก้หรือแทนที่ draft v2.2 และไม่เปลี่ยนหัวข้อ 1:1; ข้อความเสนอเพิ่มใน draft v2.3 แยกต่างหาก

## Files

- `protocol_lock.json` and `threshold_lock.json`: identity/pair protocol and frozen thresholds.
- `frozen_thresholds.csv`: method-specific calibration thresholds.
- `head_to_head_metrics.csv`: TAR, FMR, AUC and confidence bounds.
- `paired_comparisons.csv`: paired TAR contrasts and confidence intervals.
- `pair_predictions.csv`: pair-level scores and frozen decisions for all methods.
- `results_manifest.json`: input/output hashes and evaluation settings.
