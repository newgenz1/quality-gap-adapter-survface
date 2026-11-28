# ข้อความปรับ proposal: ผล LFW + XQLFW + QMUL-SurvFace

## ส่วนที่ควรเพิ่มในขอบเขตการวิจัย

งานวิจัยนี้ประเมินการกำหนด threshold สำหรับการยืนยันใบหน้าแบบ 1:1 ภายใต้สามบริบทของข้อมูล ได้แก่ (1) LFW แบบลดความละเอียดสังเคราะห์ ซึ่งใช้เป็น baseline ในสภาวะที่ควบคุม degradation ได้ (2) XQLFW ซึ่งเป็น benchmark cross-quality ที่เผยแพร่โดยกลุ่มวิจัยอื่น และ (3) QMUL-SurvFace ซึ่งเป็น benchmark ภาพใบหน้าความละเอียดต่ำจากกล้อง surveillance จริง โดยผลบน LFW และ XQLFW ใช้การประเมินแบบ end-to-end ส่วนผลบน QMUL-SurvFace ใช้การประเมินแบบ recognition-only/no-detect เนื่องจากชุดข้อมูลดังกล่าวจัดเตรียมภาพใบหน้าที่ crop มาแล้วและมีความละเอียดต่ำมาก

## ส่วนที่ควรเพิ่มในวิธีการวิจัย

หลังจาก calibrate threshold จาก LFW development split แล้ว งานวิจัยนำ threshold เดิมไปประเมินบนชุดทดสอบโดยไม่ปรับค่าใหม่ เพื่อวัดความสามารถในการ generalize ของ threshold strategy โดย XQLFW ใช้คำสั่ง `--clean-only` เพื่อไม่เพิ่ม degradation ซ้ำ ส่วน SurvFace ใช้คำสั่ง `--clean-only --no-detect` เพื่อหลีกเลี่ยงการลดคุณภาพซ้ำและเพื่อให้สอดคล้องกับ verification protocol ของ benchmark ซึ่งนิยามงานเป็นการเปรียบเทียบคู่ภาพใบหน้าที่เตรียมไว้แล้ว ผลลัพธ์ของ SurvFace จึงถูกรายงานเป็น recognition-only benchmark ไม่ใช่ end-to-end detection benchmark

## ตารางที่ 1 ผลการเปรียบเทียบวิธีกำหนด threshold บนชุดทดสอบ LFW, XQLFW และ QMUL-SurvFace

| ชุดข้อมูล | รูปแบบการประเมิน | วิธี threshold | FMR | FNMR | TAR | สถานะ alpha=0.01 |
| --- | --- | --- | --- | --- | --- | --- |
| LFW แบบลดความละเอียดสังเคราะห์ | end-to-end: ตรวจจับใบหน้า + จัดแนว + ยืนยัน | global (ใช้ threshold ค่าเดียวกับทุกภาพ) | 0.83% | 6.43% | 93.57% | ผ่าน |
| LFW แบบลดความละเอียดสังเคราะห์ | end-to-end: ตรวจจับใบหน้า + จัดแนว + ยืนยัน | quality-conditioned (เลือก threshold ตามระดับคุณภาพของภาพ) | 0.57% | 6.23% | 93.77% | ผ่าน |
| LFW แบบลดความละเอียดสังเคราะห์ | end-to-end: ตรวจจับใบหน้า + จัดแนว + ยืนยัน | oracle (ค่าอ้างอิงเชิงวิเคราะห์ ยังไม่ใช่วิธี deploy จริง) | 0.60% | 6.10% | 93.90% | ผ่าน |
| XQLFW cross-quality (diagnostic) | end-to-end / clean-only: ใช้ degradation ของ XQLFW | global (ใช้ threshold ค่าเดียวกับทุกภาพ) | 1.49% | 17.43% | 82.57% | ไม่ผ่าน |
| XQLFW cross-quality (diagnostic) | end-to-end / clean-only: ใช้ degradation ของ XQLFW | quality-conditioned (เลือก threshold ตามระดับคุณภาพของภาพ) | 1.45% | 19.20% | 80.80% | ไม่ผ่าน |
| XQLFW cross-quality (diagnostic) | end-to-end / clean-only: ใช้ degradation ของ XQLFW | oracle (ค่าอ้างอิงเชิงวิเคราะห์ ยังไม่ใช่วิธี deploy จริง) | 1.05% | 19.60% | 80.40% | ไม่ผ่าน |
| QMUL-SurvFace ภาพความละเอียดต่ำจริง | recognition-only / no-detect: ใช้ภาพใบหน้า crop | global (ใช้ threshold ค่าเดียวกับทุกภาพ) | 44.76% | 22.05% | 77.95% | ไม่ผ่าน |
| QMUL-SurvFace ภาพความละเอียดต่ำจริง | recognition-only / no-detect: ใช้ภาพใบหน้า crop | quality-conditioned (เลือก threshold ตามระดับคุณภาพของภาพ) | 34.12% | 30.08% | 69.92% | ไม่ผ่าน |
| QMUL-SurvFace ภาพความละเอียดต่ำจริง | recognition-only / no-detect: ใช้ภาพใบหน้า crop | oracle (ค่าอ้างอิงเชิงวิเคราะห์ ยังไม่ใช่วิธี deploy จริง) | 40.14% | 25.13% | 74.87% | ไม่ผ่าน |

หมายเหตุ: FMR คืออัตราการยอมรับผิด, FNMR คืออัตราการปฏิเสธผิด และ TAR = 1 − FNMR. ผล XQLFW เป็น diagnostic only เนื่องจากพบ identity overlap กับ LFW development split

## ตารางที่ 2 ช่วงความเชื่อมั่น 95% ของผลต่าง quality-conditioned − global

| ชุดข้อมูล | ตัวชี้วัด | นิยามผลต่าง | 95% CI | ความหมาย |
| --- | --- | --- | --- | --- |
| LFW | delta FMR | quality-conditioned − global | -0.48% ถึง -0.07% | ลด FMR เล็กน้อย และช่วง CI ไม่คร่อม 0 |
| LFW | delta FNMR | quality-conditioned − global | -0.40% ถึง -0.03% | ลด FNMR เล็กน้อย และช่วง CI ไม่คร่อม 0 |
| QMUL-SurvFace | delta FMR | quality-conditioned − global | -12.22% ถึง -9.20% | ลด false accept ได้ชัดเจน |
| QMUL-SurvFace | delta FNMR | quality-conditioned − global | 7.35% ถึง 8.78% | เพิ่ม false reject จึงเป็น trade-off สำคัญ |
| XQLFW diagnostic | delta FMR | quality-conditioned − global | -0.44% ถึง 0.35% | ช่วง CI คร่อม 0 จึงยังไม่ชัดว่าลด FMR จริงใน run นี้ |
| XQLFW diagnostic | delta FNMR | quality-conditioned − global | 1.28% ถึง 2.35% | เพิ่ม false reject ชัดเจน แต่ผลนี้เป็น diagnostic only |

หมายเหตุ: ช่วง CI ที่ไม่คร่อม 0 แสดงว่าผลต่างมีทิศทางชัดเจนในการทดลองนี้

## สรุปผลการทดลองเบื้องต้น

ผลบน LFW แสดงให้เห็นว่า quality-conditioned threshold สามารถลดทั้ง FMR และ FNMR ได้เล็กน้อยเมื่อเทียบกับ global threshold ภายใต้การทดลองแบบ end-to-end ที่ควบคุม degradation เอง อย่างไรก็ตาม เมื่อประเมินบน QMUL-SurvFace ซึ่งเป็นภาพใบหน้าความละเอียดต่ำจริงจาก surveillance พบว่า quality-conditioned threshold ลด FMR จาก 44.76% เหลือ 34.12% แต่เพิ่ม FNMR จาก 22.05% เป็น 30.08% แสดงให้เห็น trade-off ระหว่างการลด false accept และการเพิ่ม false reject ในสภาวะภาพ CCTV จริง

นอกจากนี้มีการรัน XQLFW แบบ diagnostic เพื่อให้อาจารย์ตรวจสอบแนวทาง benchmark ที่ 3 โดยใช้ pipeline end-to-end และ `--clean-only` เนื่องจาก XQLFW มี cross-quality degradation อยู่ในตัวข้อมูลแล้ว ผล diagnostic พบว่า global threshold ได้ FMR 1.49%, FNMR 17.43% ขณะที่ quality-conditioned ได้ FMR 1.45%, FNMR 19.20% อย่างไรก็ตาม XQLFW run นี้พบ identity overlap กับ LFW development split จำนวน 824 identities จึงใช้เป็นผลสำหรับตรวจ protocol เท่านั้น ยังไม่ควรใช้เป็นผล benchmark หลักหรือผลสำหรับตีพิมพ์

## จุดต่างจากงานวิจัยที่เกี่ยวข้อง

งานนี้ไม่ควรนำเสนอว่าเป็นวิธีที่ดีกว่างาน quality-aware face recognition ทุกด้าน แต่ควรวางตำแหน่งเป็นงานที่ศึกษา threshold calibration ตามคุณภาพภาพบนระบบ face verification เดิม โดยไม่ต้อง train model ใหม่ จุดแข็งคือมีขั้นตอนทดลองที่อธิบายได้ ตรวจสอบย้อนกลับได้ และแสดง trade-off ระหว่าง FMR กับ FNMR ได้ชัดเจน

| กลุ่มงานที่เกี่ยวข้อง | เขาเน้นอะไร | งานเราเติมอะไร | ข้อจำกัดของงานเรา |
| --- | --- | --- | --- |
| Adaptive threshold | ปรับ threshold ตามข้อมูลหรือสถานการณ์ของระบบ | งานนี้เจาะเฉพาะคุณภาพภาพในงาน 1:1 low-resolution face verification | แนวคิด adaptive threshold ไม่ใช่ของใหม่ จึงต้องขายที่ขอบเขตและ protocol |
| QMagFace / AdaFace | นำคุณภาพภาพเข้าไปเกี่ยวกับ score, loss หรือ model training | งานนี้ไม่ train model ใหม่ ใช้เป็น threshold calibration layer บนระบบเดิมได้ | อาจให้ performance ไม่สูงเท่าวิธีที่ออกแบบระดับโมเดลโดยตรง |
| FIQA / SER-FIQ | ประเมินคุณภาพภาพใบหน้าเพื่อ reject หรือวิเคราะห์ความเหมาะสมของภาพ | งานนี้นำคุณภาพภาพไปใช้ตัดสิน threshold โดยตรง ไม่ใช่แค่คัดภาพทิ้ง | quality score ตอนนี้ยังเป็นตัวชี้วัดพื้นฐาน เช่น blur, brightness, contrast |
| Low-resolution FR / super-resolution | ปรับปรุงภาพหรือ train model ให้ทนต่อภาพความละเอียดต่ำ | งานนี้เบากว่าและอธิบายได้ง่าย เพราะศึกษา decision threshold หลัง embedding | ไม่ได้แก้ embedding ที่เสียจากภาพความละเอียดต่ำโดยตรง |
| QMUL-SurvFace benchmark | ชี้ว่าภาพ surveillance จริงยากกว่า synthetic low-resolution มาก | งานนี้ใช้ SurvFace เพื่อวัดว่า threshold จาก LFW generalize ไปภาพจริงได้แค่ไหน | รายงานเป็น recognition-only/no-detect ไม่ใช่ end-to-end detection benchmark |

## การศึกษาที่เกี่ยวข้อง

งานวิจัยด้านการยืนยันใบหน้าแบบ 1:1 มักใช้ชุดข้อมูล Labeled Faces in the Wild (LFW) เป็น benchmark พื้นฐานสำหรับประเมินระบบรู้จำใบหน้าในสภาวะที่ไม่ถูกควบคุมอย่างสมบูรณ์ [1] ขณะที่โมเดลรู้จำใบหน้าสมัยใหม่ เช่น ArcFace ใช้แนวคิด additive angular margin loss เพื่อให้ embedding ของบุคคลเดียวกันอยู่ใกล้กันและบุคคลต่างกันแยกออกจากกันได้ดีขึ้น [2] งานวิจัยนี้จึงใช้แนวคิด face embedding และ cosine similarity เป็นฐานในการเปรียบเทียบคู่ใบหน้า
ในด้านการกำหนด threshold มีงานที่ศึกษาการใช้ค่า threshold แบบปรับตามข้อมูลเฉพาะของระบบ แทนการใช้ค่าเดียวตายตัวกับทุกสถานการณ์ [3] อย่างไรก็ตาม งานดังกล่าวไม่ได้เน้นเฉพาะผลของคุณภาพภาพต่อ threshold ในบริบทภาพความละเอียดต่ำ ดังนั้นงานวิจัยนี้จึงมุ่งศึกษา quality-conditioned threshold calibration เพื่อดูว่าการแบ่ง threshold ตามคุณภาพภาพช่วยควบคุม FMR และ FNMR ได้อย่างไร
งานด้าน face image quality assessment เช่น SER-FIQ และงานสำรวจ FIQA ชี้ให้เห็นว่าคุณภาพของภาพใบหน้ามีผลต่อความน่าเชื่อถือของการรู้จำใบหน้า [4], [5] แนวคิดนี้สอดคล้องกับงานวิจัยนี้ที่นำค่าคุณภาพภาพ เช่น blur, brightness และ contrast มาใช้ประกอบการกำหนด threshold แทนการใช้คุณภาพภาพเพื่อวิเคราะห์หรือคัดภาพเพียงอย่างเดียว
นอกจากนี้ยังมีงาน quality-aware face recognition เช่น AdaFace และ QMagFace ที่นำคุณภาพภาพเข้าไปเกี่ยวข้องกับขั้นตอนการเรียนรู้ของโมเดลหรือการคำนวณคะแนนความคล้ายคลึง [6], [7] ความแตกต่างสำคัญของงานวิจัยนี้คือไม่ได้เสนอโมเดลรู้จำใบหน้าใหม่หรือ train model ใหม่ แต่ศึกษา threshold calibration layer ที่สามารถนำไปวางบนระบบ face verification เดิมได้ง่ายกว่า
สำหรับภาพความละเอียดต่ำและภาพจากกล้องวงจรปิด งาน SurvFace และ low-resolution face recognition แสดงให้เห็นว่าการรู้จำใบหน้าจาก surveillance image มีความยากสูงกว่าภาพใบหน้าทั่วไปมาก [8], [9] งานวิจัยนี้จึงใช้ QMUL-SurvFace เป็น benchmark ภาพความละเอียดต่ำจริง เพื่อประเมินว่า threshold ที่ calibrate จาก LFW สามารถ generalize ไปยังภาพ surveillance จริงได้มากน้อยเพียงใด
ชุดข้อมูล XQLFW ถูกเสนอเพื่อวิเคราะห์การรู้จำใบหน้าแบบ cross-resolution บน LFW [10] ซึ่งเกี่ยวข้องกับโจทย์ภาพคุณภาพต่างกันหรือความละเอียดต่างกันโดยตรง อย่างไรก็ตาม ในการทดลองเบื้องต้นของงานนี้พบ identity overlap ระหว่าง XQLFW กับ LFW split ที่ใช้ calibrate threshold จึงยังไม่ใช้ XQLFW เป็นผลหลักจนกว่าจะออกแบบ protocol ที่ป้องกันข้อมูลรั่วไหลได้
ในด้านการตรวจจับและจัดแนวใบหน้า งาน RetinaFace เป็นหนึ่งในแนวทางตรวจจับใบหน้าที่ใช้กันอย่างแพร่หลายสำหรับ pipeline แบบ end-to-end [11] งานวิจัยนี้จึงแยกการประเมินเป็นสองลักษณะ ได้แก่ LFW แบบ end-to-end ที่รวม detection และ alignment กับ QMUL-SurvFace แบบ recognition-only/no-detect เนื่องจาก SurvFace ให้ภาพใบหน้า crop ความละเอียดต่ำมาแล้ว

## ข้อจำกัดที่ควรเขียนกำกับ

1. ผลบน QMUL-SurvFace เป็น recognition-only/no-detect benchmark เนื่องจาก benchmark ให้ภาพใบหน้า crop มาแล้ว ไม่ใช่ภาพฉากที่ต้องตรวจจับใบหน้าใหม่
2. การข้าม detection ทำให้ไม่สามารถรายงานผล SurvFace เป็น end-to-end detection pipeline ได้ แต่เหมาะสำหรับวัด embedding และ threshold strategy บนภาพใบหน้าความละเอียดต่ำจริง
3. threshold ที่ calibrate จาก LFW ยังไม่สามารถคุม FMR ที่ alpha=0.01 บน QMUL-SurvFace ได้ แสดงถึง domain shift ระหว่าง LFW และภาพ surveillance จริง
4. XQLFW มีผล diagnostic แล้ว แต่พบ identity overlap กับ LFW development split เดิม จึงยังไม่ใช้เป็นผล benchmark หลักจนกว่าจะออกแบบ calibration split ใหม่ที่ไม่เกิด leakage

## ไฟล์ผลลัพธ์ที่ใช้อ้างอิง

- HTML report: `research/outputs/lfw_survface_benchmark_report.html`
- เอกสารที่อ้างอิง: `research/outputs/references_ieee.md`
- การศึกษาที่เกี่ยวข้อง: `research/outputs/related_studies.md`
- LFW metrics: `research/outputs/main_experiment/test_metrics.csv`
- LFW CI: `research/outputs/main_experiment/statistical_summary.csv`
- SurvFace metrics: `research/outputs/survface_experiment/test_metrics.csv`
- SurvFace CI: `research/outputs/survface_experiment/statistical_summary.csv`
- SurvFace lock: `research/outputs/survface_experiment/experiment_lock.json`

- XQLFW diagnostic metrics: `research/outputs/xqlfw_experiment/test_metrics.csv`
- XQLFW diagnostic CI: `research/outputs/xqlfw_experiment/statistical_summary.csv`
- XQLFW manifest: `research/outputs/xqlfw_experiment/xqlfw_manifest.json`
- XQLFW lock: `research/outputs/xqlfw_experiment/experiment_lock.json`

## เอกสารที่อ้างอิง

[1] G. B. Huang, M. Ramesh, T. Berg, and E. Learned-Miller, “Labeled Faces in the Wild: A Database for Studying Face Recognition in Unconstrained Environments,” University of Massachusetts Amherst, Technical Report 07-49, 2007.
[2] J. Deng, J. Guo, N. Xue, and S. Zafeiriou, “ArcFace: Additive Angular Margin Loss for Deep Face Recognition,” in 2019 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2019, pp. 4690-4699.
[3] H.-R. Chou, J.-H. Lee, Y.-M. Chan, and C.-S. Chen, “Data-specific Adaptive Threshold for Face Recognition and Authentication,” in 2019 IEEE Conference on Multimedia Information Processing and Retrieval (MIPR), 2019, pp. 153-156.
[4] P. Terhörst, J. N. Kolf, N. Damer, F. Kirchbuchner, and A. Kuijper, “SER-FIQ: Unsupervised Estimation of Face Image Quality Based on Stochastic Embedding Robustness,” in 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020, pp. 5651-5660.
[5] T. Schlett, C. Rathgeb, O. Henniger, J. Galbally, J. Fierrez, and C. Busch, “Face Image Quality Assessment: A Literature Survey,” ACM Computing Surveys, vol. 54, no. 10s, Article 210, pp. 1-49, 2022.
[6] M. Kim, A. K. Jain, and X. Liu, “AdaFace: Quality Adaptive Margin for Face Recognition,” in 2022 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2022, pp. 18729-18738.
[7] P. Terhörst, M. Ihlefeld, M. Huber, N. Damer, F. Kirchbuchner, K. Raja, and A. Kuijper, “QMagFace: Simple and Accurate Quality-Aware Face Recognition,” in 2023 IEEE/CVF Winter Conference on Applications of Computer Vision (WACV), 2023, pp. 3484-3494.
[8] Z. Cheng, X. Zhu, and S. Gong, “Surveillance Face Recognition Challenge,” arXiv:1804.09691, 2018.
[9] Z. Cheng, X. Zhu, and S. Gong, “Low-Resolution Face Recognition,” in Computer Vision – ACCV 2018 Workshops, 2019, pp. 605-621.
[10] M. Knoche, S. Hörmann, and G. Rigoll, “Cross-Quality LFW: A Database for Analyzing Cross-Resolution Image Face Recognition in Unconstrained Environments,” in 2021 16th IEEE International Conference on Automatic Face and Gesture Recognition (FG 2021), 2021, pp. 1-5.
[11] J. Deng, J. Guo, Y. Zhou, J. Yu, I. Kotsia, and S. Zafeiriou, “RetinaFace: Single-Shot Multi-Level Face Localisation in the Wild,” in 2020 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), 2020.
