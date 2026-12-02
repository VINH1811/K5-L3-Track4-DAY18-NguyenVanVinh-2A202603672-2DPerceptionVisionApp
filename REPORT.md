# TìmNgười — lọc người theo đặc điểm trong video camera trường

## 1. Ý tưởng

Người dùng là bảo vệ hoặc phòng công tác sinh viên. Họ cần tìm lại một người trong video camera của khuôn viên trường theo mô tả, ví dụ "người **đeo balo**, áo **đen**". App nhận một đoạn video và một truy vấn (`--balo 1 --ao den`). Kết quả trả về là danh sách người khớp truy vấn, kèm thời điểm xuất hiện, ảnh người (đã làm mờ đầu) và video có vẽ box.

Bài toán gồm 3 phần:
- **Phát hiện và theo dõi người:** detection + tracking.
- **Thuộc tính "đeo balo":** phát hiện vật thể trên ảnh của từng người.
- **Thuộc tính "màu áo":** dùng keypoint vai và hông để xác định vùng thân áo, rồi đọc màu.

Mục tiêu đặt ra trước khi đo: trên địa điểm test (app chưa thấy lúc train), **recall "đeo balo" ≥ 0.6 với precision ≥ 0.8**. Bỏ sót một phần thì vẫn chấp nhận được, vì người dùng sẽ xem lại video. Nhưng nếu báo nhầm nhiều thì danh sách kết quả mất tác dụng lọc.

Liên hệ với bài N18 (2D perception):

| Kiến thức trong bài | Dùng ở đâu trong app |
|---|---|
| Dense detection, IoU, NMS (YOLO) | YOLO26n phát hiện người; IoU để ghép người với pose |
| Auto-label bằng model lớn, người soát lại | YOLO26x gán nhãn nháp cho frame; YOLO-World tìm vị trí balo, lọc lại bằng nhãn tay |
| Open-vocabulary (CLIP + detection) | YOLO-World (prompt "backpack") là phương án chính cho balo; CLIP ViT-B/32 + linear probe là một phương án để so |
| Keypoint (pose) | YOLO26n-pose: vai + hông để lấy vùng áo; mũi, mắt, tai để làm mờ đầu |
| Đo detection P / R / AP, chọn ngưỡng | mAP lúc train; precision / recall / F1 theo người; ngưỡng chọn trên val |
| Tracking | ByteTrack gán ID, rồi gộp thuộc tính theo từng người |

## 2. Dữ liệu (data card)

**Nguồn.** Toàn bộ dữ liệu lấy từ đề tài nghiên cứu khoa học sinh viên "tìm người qua camera". Tôi là chủ nhiệm đề tài; dữ liệu được dùng cho mục đích học tập. Dữ liệu gốc do **nhóm đề tài (4 người)** tự làm, không tải từ nguồn public nào, gồm:
- 9 video điện thoại quay tại 5 địa điểm trong khuôn viên trường, khoảng tháng 1/2026 (theo dấu thời gian trên video): Sân trường (3 video), Sân canteen (3 video), Đường giảng viên, Sảnh giảng đường 1, Sảnh giảng đường 2;
- ảnh người đã cắt sẵn từ các video đó;
- **câu mô tả viết tay** cho từng người, ví dụ "nam, áo khoác đen, đeo balo xám, quần jean". Câu mô tả do 4 thành viên nhóm viết.

Day 18 chỉ dùng **một phần nhỏ** của bộ dữ liệu này.

**Phần làm mới cho Day 18** (bằng các script trong `src/`):

1. **Frame cho detector người** (`prepare_data.py`). Lấy 1 frame mỗi 15 giây, chọn frame có ≥ 2 người, các frame cách nhau ≥ 20 giây. Nhãn nháp lấy từ YOLO26x (COCO person → `nguoi`, backpack → `balo`, conf ≥ 0.35). Kết quả: train 157 ảnh (1541 người, 56 balo), val 56 ảnh (576 / 35), test 37 ảnh (392 / 58). Danh sách ảnh nằm trong `dataset/manifest.json`, nhãn trong `dataset/labels/`.
2. **Nhãn thuộc tính theo người** (`build_attr_sets.py`). Chuyển câu mô tả thành nhãn:
   - `co_balo`: regex tìm "balo / ba lô / đeo cặp / cặp sách";
   - `mau_ao`: lấy màu trong cụm "áo …", gom thành 6 nhóm: trắng, đen, xám, đỏ/hồng, xanh, vàng/nâu/be.

   Mỗi người lấy 1 ảnh, là ảnh rõ nhất. Val có 163 người (31 người đeo balo); test có 122 người (55 người đeo balo). Bảng nhãn ở `dataset/attr_val.csv` và `dataset/attr_test.csv`.
3. **Ảnh người cho bộ phân loại** (`build_cls_dataset.py`). Train: 97 người đeo balo (399 ảnh) và 422 người không đeo (1750 ảnh). Val: 31 người đeo (101 ảnh) và 132 người không đeo (455 ảnh).
4. **Dataset detection balo trên ảnh người** (`build_balo_det.py`). Đặt ảnh người lên nền xám 640×640.
   - **Ảnh dương:** người có nhãn tay "đeo balo" **và** YOLO-World thấy box balo đủ chắc (conf ≥ 0.25), nằm giữa người, cao ≥ 12% chiều cao người. 290 ảnh không đạt bị bỏ: phần lớn là người quay mặt về camera nên không thấy balo. Tôi đã xem lại bằng mắt: 32/32 ảnh dương lấy mẫu đều thấy rõ balo.
   - **Ảnh âm:** người có nhãn "không balo". Ảnh nào YOLO-World rất chắc là có balo (≥ 0.5) thì bị bỏ, vì nghi nhãn tay bị sót.
   - Tập train được cân bằng còn 109 ảnh dương và 218 ảnh âm. Lần đầu tôi để tỉ lệ 16:1 thì mAP50 trên val chỉ khoảng 0.01. Tập val giữ tỉ lệ thật: 40 ảnh dương, 449 ảnh âm.

**Chia tập theo địa điểm, không rò rỉ:**
- **train:** Sân trường + Sân canteen (6 video);
- **val:** Đường giảng viên + Sảnh giảng đường 2;
- **test:** Sảnh giảng đường 1.

Không có người, frame hay video nào nằm ở hai tập. Test là một địa điểm mới hoàn toàn với app. Ngưỡng và phương án đều được chọn trên val; test chỉ chạy **một lần** sau khi đã chốt.

**Giới hạn của nhãn.** Câu mô tả viết để tìm người, không phải để đánh nhãn đầy đủ. Vì vậy người viết đôi khi **không nhắc** đến balo dù người đó có đeo (xem lỗi 04 ở mục 4). Nhãn "không balo" vì thế có nhiễu, và precision đo được có thể thấp hơn thật.

**Riêng tư.**
- Repo **không chứa** ảnh hay video gốc. Các thư mục `dataset/images/`, `dataset/attr_crops/`, `dataset/cls/`, `dataset_balo/images/` và file `.mp4` gốc đều nằm trong `.gitignore`. Repo chỉ có nhãn `.txt` và `.csv`.
- Mọi ảnh và video xuất ra (`docs/errors/`, `docs/demo/`) đều **đã làm mờ đầu** theo keypoint. Video demo còn làm mờ thêm chữ ngày giờ và địa chỉ ở góc dưới.
- Video được quay ở nơi công cộng trong trường, phục vụ đề tài nghiên cứu.

## 3. Model và train

Tất cả được train trên GPU NVIDIA A30, seed 0. Ultralytics tự chọn `best.pt` theo kết quả trên **val**.

| Model | Bài toán | Cấu hình | Thời gian | Log |
|---|---|---|---|---|
| **YOLO26n detection** → `models/final.pt` | phát hiện `nguoi` (+ `balo`) trên cả frame | 80 epoch, imgsz 640, batch 16, mosaic, lật ngang | 3.5 phút | `docs/train-log.csv`, `docs/train-config.txt` |
| YOLO26n detection → `models/balo_det.pt` | phát hiện `balo` trên ảnh người | 80 epoch (dừng sớm ở 72, best 47), imgsz 640 | 11.2 phút | `docs/train-log-balo.csv`, `docs/train-config-balo.txt` |
| YOLO26n-cls → `models/balo_cls.pt` | co_balo / khong_balo | 40 epoch (dừng sớm ở 16), imgsz 224 | 3.4 phút | `docs/train-log-cls.csv` |
| Linear probe trên CLIP ViT-B/32 → `models/balo_clip_probe.pt` | co_balo / khong_balo | CLIP đóng băng, 1 lớp tuyến tính, 25 epoch (chọn trên val) | < 1 phút | `docs/train-log-clip-probe.csv` |
| YOLO-World v2-s (không train) | balo, prompt "backpack" | zero-shot | — | — |
| YOLO26n-pose (không train) | 17 keypoint | dùng sẵn | — | — |

**Lý do chọn:**
- **YOLO26n** nhỏ (5MB), chạy được trên laptop và đủ nhanh cho video.
- **Phát hiện người**, trên val: `nguoi` đạt mAP50 = 0.912 (P 0.833, R 0.881). Model này dùng cho bước tracking trong app.
- **Balo trên cả frame thì kém:** mAP50 chỉ 0.168, vì balo nhỏ và YOLO26x (model gán nhãn nháp) cũng bỏ sót nhiều. Vì vậy tôi chuyển sang chấm balo **trên ảnh từng người**, và thử 4 cách (xem mục 6).
- **Balo trên ảnh người:** detector `balo_det` đạt mAP50 = 0.375 (P 0.396, R 0.45) trên val.

**Phương án chính cho "đeo balo"** được chọn bằng F1 theo người trên **val**. Kết quả là **YOLO-World zero-shot** (F1 val 0.643, ngưỡng 0.17), vượt mọi phương án tự train. Xem `docs/val-metrics.txt`.

**Màu áo** không cần train:
- keypoint vai + hông → vùng thân áo → gán màu từng pixel theo HSV → lấy màu đa số;
- accuracy trên val = 0.561.

## 4. Đo trung thực

Kết quả test: Recall đeo balo = 0.618

- **Tập test:** 122 người ở Sảnh giảng đường 1 (địa điểm không dùng để train hay chọn gì), trong đó 55 người đeo balo theo nhãn tay.
- **Đơn vị đo:** mỗi người một ảnh.
- **Ngưỡng:** 0.17, chọn trên val (F1 lớn nhất).
- **Đầy đủ:** precision = 0.850, F1 = 0.716, accuracy = 0.779 (TP 34, FP 6, FN 21, TN 61).
- **Màu áo trên test:** accuracy = 0.636 (121 người có nhãn màu).
- **Log:** `docs/test-metrics.txt` (bảng đủ 5 phương án), `docs/test-predictions.csv` (điểm từng người), `docs/errors.json`.

So với mục tiêu ở mục 1, precision đạt (0.85 ≥ 0.8). Recall 0.618 chỉ vừa qua mức 0.6.

**Lỗi thật trên test.** Ảnh đã làm mờ đầu. Tổng cộng có 21 lần bỏ sót và 6 lần báo nhầm.

| # | Ảnh | Loại | Điểm balo | Vì sao sai |
|---|---|---|---|---|
| 00 | ![](docs/errors/00_bo_sot_balo_nguoi7133.jpg) | bỏ sót balo | 0.00 | Người quay mặt về camera, áo khoác dài; chỉ thấy quai balo, thân balo bị che hoàn toàn. Chỉ nhìn ảnh này thì khó biết có balo. |
| 01 | ![](docs/errors/01_bo_sot_balo_nguoi36355.jpg) | bỏ sót balo | 0.00 | Cũng quay mặt về camera, lại có khăn quàng che phần vai. Balo ở sau lưng nên không lọt vào ảnh. |
| 02 | ![](docs/errors/02_bo_sot_balo_nguoi36405.jpg) | bỏ sót balo | 0.00 | Ảnh tối, người mặc đồ tối, balo tối lẫn vào thân. Ở đây độ sáng là nguyên nhân chính. |
| 03 | ![](docs/errors/03_bo_sot_balo_nguoi36463.jpg) | bỏ sót balo | 0.02 | Người ở xa, ảnh nhỏ, nền sáng chói từ cửa kính; balo chỉ còn vài pixel. |
| 04 | ![](docs/errors/04_bao_nham_balo_nguoi7053.jpg) | báo nhầm balo | 0.86 | **Model đúng, nhãn sai:** người này đeo balo cam rất rõ nhưng câu mô tả không nhắc. Đây là ví dụ cho nhiễu nhãn đã nêu ở mục 2. |
| 05 | ![](docs/errors/05_bao_nham_balo_nguoi8380.jpg) | báo nhầm balo | 0.64 | Áo khoác bomber có phần lưng và tay phồng, cộng thêm người đứng sát phía sau; model nhầm phần này là balo. |
| 06 | ![](docs/errors/06_bao_nham_balo_nguoi7071.jpg) | báo nhầm balo | 0.33 | Túi tote đeo vai: YOLO-World với prompt "backpack" chưa tách được balo và túi xách. |
| 07 | ![](docs/errors/07_sai_mau_ao_nguoi6726.jpg) | sai màu áo (xám → đen) | — | Người quay lưng, balo đen che gần hết vùng thân, nên màu đọc ra là màu **balo**. |
| 08 | ![](docs/errors/08_sai_mau_ao_nguoi6748.jpg) | sai màu áo (trắng → đen) | — | Áo gile đen khoác ngoài áo trắng: nhãn ghi màu áo trong, còn vùng thân thì chủ yếu là màu gile. |

Các lỗi bỏ sót chủ yếu do **góc nhìn** (người quay mặt về camera nên balo bị che). Theo dõi người qua nhiều frame giúp được phần nào, vì người đó có thể quay lưng ở frame khác. Đó là lý do app gộp kết quả theo ID.

## 5. App

Chạy `src/app.py`. Luồng xử lý trên mỗi frame (xử lý 1 frame trên 3):

1. **YOLO26n tự train** (`models/final.pt`) phát hiện người, rồi **ByteTrack** gán ID cho từng người. Cấu hình ở `src/tracker.yaml`: giữ track bị mất 60 frame để bớt tách ID khi người bị che.
2. Mỗi người được cắt ra (mở rộng 10%) và đặt lên nền xám. **YOLO-World** chấm điểm balo; điểm ≥ ngưỡng 0.17 (`models/conf.txt`, chọn trên val) thì frame đó tính là "thấy balo".
3. **YOLO26n-pose** cho vai + hông, từ đó đọc màu áo. Keypoint mũi, mắt, tai dùng để làm mờ đầu.
4. **Gộp theo ID:**
   - một người chỉ được tính khi xuất hiện ở ≥ 5 frame;
   - "đeo balo" nếu tổng thời gian thấy balo ≥ 0.5 giây (5 frame) **hoặc** ≥ 30% số frame. Lúc đầu app chỉ dùng luật 30%. Khi xem demo, nhiều người có box cam hàng chục frame vẫn không được đếm: đi về phía camera thì balo bị che phần lớn thời gian, ví dụ người #99 thấy balo 46 frame nhưng chỉ là 24%. Vì vậy tôi thêm luật theo thời gian. Luật này chỉ ảnh hưởng app; số đo test ở mục 4 tính theo từng ảnh người nên không đổi;
   - màu áo là màu xuất hiện nhiều nhất.

   Nhờ gộp như vậy, kết quả không nhảy theo từng frame và bù được những frame balo bị che.
5. **Ảnh trọn người:** với mỗi ID, app chọn frame thấy trọn người để cắt ảnh. Một frame đạt khi:
   - box không chạm mép khung;
   - keypoint đầu, vai và cả hai mắt cá chân đều được nhận diện, mắt cá nằm ở đáy box;
   - người đó bị người khác che dưới 25%.

   Ảnh được cắt từ frame sạch (chưa vẽ box), có lề, vùng cắt nới thêm theo keypoint, đầu đã làm mờ. Tên file ghi phút:giây của frame cắt, ví dụ `nguoi_19_05m02s.jpg`. ID nào không có frame đạt thì trang web ghi "chưa có frame thấy trọn người".
6. **Trang web** `docs/demo/index.html`:
   - **Ô nhập câu tìm kiếm** tiếng Việt, ví dụ "người đeo balo áo đen" hay "không balo, áo trắng". Trang tách câu thành điều kiện lọc (balo có / không, nhóm màu áo) và hiện ảnh những người khớp. Màu chỉ đọc sau chữ "áo", nên "balo đen" không bị hiểu thành áo đen.
   - **Không ghi trước tổng số:** khi video phát, bộ đếm "người đang trong khung", "người đã xuất hiện" và "người khớp câu tìm" tăng dần. Ảnh người khớp hiện ra đúng lúc app phát hiện người đó; có thể chuyển sang xem kết quả của cả đoạn.
   - Bấm vào ảnh để tua video tới thời điểm cắt ảnh.
   - Đi kèm `docs/demo/ket_qua.json` (thuộc tính từng người) và `docs/demo/demo.mp4` (H.264, box cam là đeo balo, xanh lá là không).

Demo: `docs/demo/index.html`, `docs/demo/demo.mp4`. Đoạn demo là 05:00–06:00 của video ở **Sảnh giảng đường 1** (địa điểm test), truy vấn mặc định "người đeo balo". Kết quả: 116 ID được xác nhận, 75 ID có ảnh trọn người, 23 người đeo balo. Xem tay ảnh của 23 người này: phần lớn thấy rõ balo, vài người đi về phía camera nên chỉ nhìn ảnh thì khó kết luận.

Lệnh tạo demo: `python src/app.py --video <thư mục video>/SanhGiangDuongMot.mp4 --balo 1 --start 300 --seconds 60`. Mở trang: `cd docs/demo && python -m http.server 8018`, rồi vào http://localhost:8018.

Trong demo, ByteTrack vẫn tách một người thành nhiều ID khi người đó bị che hoặc đi ra khỏi khung, nên có 116 ID trong 60 giây; với cấu hình mặc định là 160 ID. Xem mục 7.

## 6. Thử nghiệm thêm (tuỳ chọn)

So sánh 5 cách chấm "đeo balo". Cả 5 dùng cùng tập người, cùng cách chọn ngưỡng (F1 lớn nhất trên **val**), và đo **một lần** trên cùng tập **test**.

| Phương án | Train? | Ngưỡng (val) | F1 val | P / R test | F1 test |
|---|---|---|---|---|---|
| `det_v1`: lớp balo của YOLO26n 2 lớp trên cả frame (`final.pt`) | có | 0.02 | 0.259 | 0.629 / 0.400 | 0.489 |
| `cls`: YOLO26n-cls co/không balo | có | 0.13 | 0.429 | 0.413 / 0.473 | 0.441 |
| `clip_probe`: CLIP ViT-B/32 đóng băng + 1 lớp tuyến tính | có | 0.66 | 0.459 | 0.815 / 0.400 | 0.537 |
| `balo_det`: YOLO26n phát hiện balo trên ảnh người | có | 0.03 | 0.361 | 0.622 / 0.509 | 0.560 |
| **`world_zs`: YOLO-World zero-shot "backpack"** ← chọn | không | 0.17 | **0.643** | **0.850 / 0.618** | **0.716** |

Nguồn số liệu: `docs/val-metrics.txt` và `docs/test-metrics.txt`.

Thay đổi đã thử trên `balo_det` (đo trên val):
1. **Bỏ ảnh dương không thấy balo.** Người quay mặt về camera vẫn có nhãn "đeo balo" nhưng ảnh không cho thấy balo. Bỏ các ảnh này (290 ảnh) để model không học nhầm.
2. **Cân bằng tỉ lệ âm : dương** từ 16:1 xuống 2:1. Sau 23 epoch, mAP50 trên val tăng từ khoảng 0.01 lên 0.375 ở lần train mới.

**Nhận xét:**
- Với khoảng 100 người đeo balo để train, mọi phương án tự train đều thua model open-vocabulary đã học trên dữ liệu rất lớn.
- Fine-tune YOLO26n cho thấy rõ cái lợi khi phát hiện **người** (mAP50 0.91, dùng cho tracking), nhưng với **balo** thì chưa thấy lợi.
- Thứ tự các phương án tự train trên val và test khác nhau (val chỉ có 31 người đeo balo nên dao động lớn), nhưng `world_zs` đứng đầu ở cả hai tập.

## 7. Hạn chế và bước tiếp

**App sẽ hỏng ở đâu ngoài đời:**
- **Người quay mặt về camera:** balo bị che hoàn toàn. Phần lớn 21 lần bỏ sót trên test thuộc loại này.
- **Ban đêm, ngược sáng, người ở xa:** ảnh người còn dưới khoảng 60 px.
- **Túi xách, túi tote:** có thể bị báo là balo.
- **Áo khoác ngoài, balo che lưng:** đọc sai màu áo.
- **ID bị tách:** ByteTrack tách ID khi người bị che hoặc khi đám đông dày, nên một người có thể xuất hiện nhiều lần trong danh sách.
- **Màu áo theo HSV:** nhạy với ánh sáng; đèn vàng trong sảnh dễ đẩy màu sang nhóm vàng/nâu.
- **Nhãn test:** lấy từ câu mô tả nên có nhiễu (lỗi 04 ở mục 4), số đo chỉ mang tính gần đúng.
- **Phạm vi:** chỉ có 5 địa điểm trong một trường, quay một mùa.

**Nếu có thêm một tuần:**
1. Gán lại nhãn balo bằng tay cho tập test, đánh dấu cả trường hợp "có nhưng bị che", để đo chính xác hơn.
2. Thêm prompt âm như "handbag" và "tote bag" cho YOLO-World. Chỉ giữ thay đổi này nếu nó cải thiện kết quả trên val.
3. Train lại `balo_det`: lấy box YOLO-World làm nhãn nháp trên nhiều frame hơn và có người soát lại, nhắm tới khoảng 500 ảnh dương.
4. Thay ByteTrack bằng BoT-SORT có ReID để giảm tách ID.
5. Đọc màu áo bằng CLIP zero-shot ("a person wearing a black shirt") thay cho luật HSV, và so trên val.

## 8. Cách chạy lại

Mọi lệnh chạy từ gốc repo.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt   # torch GPU: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# model pretrained (Ultralytics tự tải theo tên) -> models/pretrained/
mkdir -p models/pretrained && cd models/pretrained && python -c "
from ultralytics import YOLO
for m in ['yolo26n.pt','yolo26x.pt','yolo26n-cls.pt','yolo26n-pose.pt','yolov8s-worldv2.pt']: YOLO(m)" && cd ../..
```

Dữ liệu gốc **không có trong repo** vì đây là ảnh người thật. Ai có quyền truy cập đề tài thì đặt thư mục `mvp/` của đề tài ở đâu cũng được, rồi truyền đường dẫn qua `--project` hoặc `--videos`:

```bash
# 1. dữ liệu
python src/prepare_data.py     --videos  /duong/dan/mvp/web_videos   # frame + nhãn nháp YOLO26x -> dataset/
python src/build_attr_sets.py  --project /duong/dan/mvp              # nhãn balo/màu áo val, test -> dataset/attr_*.csv
python src/build_cls_dataset.py --project /duong/dan/mvp             # ảnh người train/val -> dataset/cls/
python src/build_balo_det.py                                         # -> dataset_balo/

# 2. train (GPU nếu có)
python src/train.py                                                  # -> models/final.pt, docs/train-log.csv
python src/train.py --data dataset_balo/data.yaml --name yolo26n_balo_tren_anh_nguoi \
       --out-weights models/balo_det.pt --out-log docs/train-log-balo.csv --out-config docs/train-config-balo.txt
python src/train_cls.py                                              # -> models/balo_cls.pt
python src/train_clip_probe.py                                       # -> models/balo_clip_probe.pt

# 3. đo: chọn ngưỡng trên val, rồi test MỘT lần
python src/evaluate.py --split val
python src/evaluate.py --split test
#    -> models/thresholds.json, models/conf.txt, docs/val-metrics.txt, docs/test-metrics.txt, docs/errors/

# 4. app
python src/app.py --video /duong/dan/mvp/web_videos/SanhGiangDuongMot.mp4 --balo 1 --start 300 --seconds 60
python src/app.py --video <video> --balo 1 --ao den                  # đeo balo + áo đen
```

**File trong repo:**
- **Trọng số:** `models/final.pt` (detector người), `models/balo_det.pt`, `models/balo_cls.pt`, `models/balo_clip_probe.pt`.
- **Ngưỡng:** `models/thresholds.json` (ngưỡng của cả 5 phương án); `models/conf.txt` (ngưỡng app dùng, 0.17).
