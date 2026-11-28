# การศึกษาที่เกี่ยวข้อง



งานวิจัยด้านการยืนยันใบหน้าแบบ 1:1 มักใช้ชุดข้อมูล Labeled Faces in the Wild (LFW) เป็น benchmark พื้นฐานสำหรับประเมินระบบรู้จำใบหน้าในสภาวะที่ไม่ถูกควบคุมอย่างสมบูรณ์ [1] ขณะที่โมเดลรู้จำใบหน้าสมัยใหม่ เช่น ArcFace ใช้แนวคิด additive angular margin loss เพื่อให้ embedding ของบุคคลเดียวกันอยู่ใกล้กันและบุคคลต่างกันแยกออกจากกันได้ดีขึ้น [2] งานวิจัยนี้จึงใช้แนวคิด face embedding และ cosine similarity เป็นฐานในการเปรียบเทียบคู่ใบหน้า

ในด้านการกำหนด threshold มีงานที่ศึกษาการใช้ค่า threshold แบบปรับตามข้อมูลเฉพาะของระบบ แทนการใช้ค่าเดียวตายตัวกับทุกสถานการณ์ [3] อย่างไรก็ตาม งานดังกล่าวไม่ได้เน้นเฉพาะผลของคุณภาพภาพต่อ threshold ในบริบทภาพความละเอียดต่ำ ดังนั้นงานวิจัยนี้จึงมุ่งศึกษา quality-conditioned threshold calibration เพื่อดูว่าการแบ่ง threshold ตามคุณภาพภาพช่วยควบคุม FMR และ FNMR ได้อย่างไร

งานด้าน face image quality assessment เช่น SER-FIQ และงานสำรวจ FIQA ชี้ให้เห็นว่าคุณภาพของภาพใบหน้ามีผลต่อความน่าเชื่อถือของการรู้จำใบหน้า [4], [5] แนวคิดนี้สอดคล้องกับงานวิจัยนี้ที่นำค่าคุณภาพภาพ เช่น blur, brightness และ contrast มาใช้ประกอบการกำหนด threshold แทนการใช้คุณภาพภาพเพื่อวิเคราะห์หรือคัดภาพเพียงอย่างเดียว

นอกจากนี้ยังมีงาน quality-aware face recognition เช่น AdaFace และ QMagFace ที่นำคุณภาพภาพเข้าไปเกี่ยวข้องกับขั้นตอนการเรียนรู้ของโมเดลหรือการคำนวณคะแนนความคล้ายคลึง [6], [7] ความแตกต่างสำคัญของงานวิจัยนี้คือไม่ได้เสนอโมเดลรู้จำใบหน้าใหม่หรือ train model ใหม่ แต่ศึกษา threshold calibration layer ที่สามารถนำไปวางบนระบบ face verification เดิมได้ง่ายกว่า

สำหรับภาพความละเอียดต่ำและภาพจากกล้องวงจรปิด งาน SurvFace และ low-resolution face recognition แสดงให้เห็นว่าการรู้จำใบหน้าจาก surveillance image มีความยากสูงกว่าภาพใบหน้าทั่วไปมาก [8], [9] งานวิจัยนี้จึงใช้ QMUL-SurvFace เป็น benchmark ภาพความละเอียดต่ำจริง เพื่อประเมินว่า threshold ที่ calibrate จาก LFW สามารถ generalize ไปยังภาพ surveillance จริงได้มากน้อยเพียงใด

ชุดข้อมูล XQLFW ถูกเสนอเพื่อวิเคราะห์การรู้จำใบหน้าแบบ cross-resolution บน LFW [10] ซึ่งเกี่ยวข้องกับโจทย์ภาพคุณภาพต่างกันหรือความละเอียดต่างกันโดยตรง อย่างไรก็ตาม ในการทดลองเบื้องต้นของงานนี้พบ identity overlap ระหว่าง XQLFW กับ LFW split ที่ใช้ calibrate threshold จึงยังไม่ใช้ XQLFW เป็นผลหลักจนกว่าจะออกแบบ protocol ที่ป้องกันข้อมูลรั่วไหลได้

ในด้านการตรวจจับและจัดแนวใบหน้า งาน RetinaFace เป็นหนึ่งในแนวทางตรวจจับใบหน้าที่ใช้กันอย่างแพร่หลายสำหรับ pipeline แบบ end-to-end [11] งานวิจัยนี้จึงแยกการประเมินเป็นสองลักษณะ ได้แก่ LFW แบบ end-to-end ที่รวม detection และ alignment กับ QMUL-SurvFace แบบ recognition-only/no-detect เนื่องจาก SurvFace ให้ภาพใบหน้า crop ความละเอียดต่ำมาแล้ว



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

