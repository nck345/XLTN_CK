# Bài thi cuối kỳ: Phân tích phổ và nhận dạng tiếng nói

- **Tên học phần**: Xử lý tiếng nói
- **Tên đề tài**: Nhận dạng tín hiệu nguyên âm và tiếng nói rời rạc không phụ thuộc người nói
- **Danh sách thành viên nhóm**:
  - Phan Công Tuấn Anh - MSSV: `102230280` - Lớp: `23T_DT3`
  - Nguyễn Chánh Khiêm - MSSV: `102230299` - Lớp: `23T_DT3`
  - Nguyễn Thị Thùy Linh - MSSV: `102230303` - Lớp: `23T_DT3`

## Cấu trúc thư mục

```text
XLTN_CK/
├── README.md
├── requirements.txt
├── datasets/
│   ├── Dataset_vowels/
│   │   ├── NguyenAmHuanLuyen-16k/
│   │   └── NguyenAmKiemThu-16k/
│   └── Dataset_NhanDangTuRoiRac/
│       ├── train/
│       ├── test/
│       ├── BaiBao_2017_Hoa_ĐiềuKhiểnBằngGiọngNói.pdf
│       └── TextLabels.docx
├── src/
│   ├── common/
│   │   ├── vad_utils.py
│   │   ├── feature_utils.py
│   │   └── plot_utils.py
│   ├── bt1/
│   ├── bt2/
│   ├── bt3/
│   └── bt4/
├── models/
│   ├── bt3/
│   └── bt4/
├── outputs/
│   ├── bt1/
│   ├── bt2/
│   ├── bt3/
│   └── bt4/
└── report/
    ├── docs/
    └── slides/
```

## Hướng dẫn cài đặt môi trường

```bash
pip install -r requirements.txt
```

## Mô tả dữ liệu

- `datasets/Dataset_vowels`: gồm 42 người nói cho 5 nguyên âm `/a/`, `/e/`, `/i/`, `/o/`, `/u/` ở tần số lấy mẫu 16 kHz, chia thành tập huấn luyện `NguyenAmHuanLuyen-16k` gồm 28 người với 140 file và tập kiểm thử `NguyenAmKiemThu-16k` gồm 14 người với 70 file.
- `datasets/Dataset_NhanDangTuRoiRac`: gồm tập huấn luyện `train` của 20 người nói từ `A` đến `T`, mỗi người 52 từ đơn, tổng 1040 file `.wav` 16 kHz kèm bảng nhãn tại `TextLabels.docx`.

## Hướng dẫn chạy từng bài

- **Thư mục dùng chung `src/common`**: cung cấp hàm đọc file `.wav`, phân đoạn tiếng nói và khoảng lặng, trích xuất FFT/MFCC và xuất ma trận nhầm lẫn cùng biểu đồ 2D.
- **Bài 1** trong `src/bt1`: đang chờ triển khai.
- **Bài 2** trong `src/bt2`: đang chờ triển khai.
- **Bài 3** trong `src/bt3`:
  - Huấn luyện, chạy 4-fold Cross-Validation qua 27 cấu hình và re-train mô hình tối ưu:
    ```bash
    python src/bt3/bt3_train_cv.py
    ```
  - Đánh giá trên 70 file kiểm thử, xuất ma trận nhầm lẫn và trực quan hóa chuỗi trạng thái Viterbi trên 5 mẫu ngẫu nhiên:
    ```bash
    python src/bt3/bt3_eval_viterbi.py
    ```
  - Kết quả đạt được với cấu hình tối ưu `N_MFCC = 26, nStates = 4, nMixes = 1`: độ chính xác 4-fold Cross-Validation đạt `91.43%`, sau khi re-train trên đủ 28 người huấn luyện đạt `97.14%` trên tập kiểm thử `NguyenAmKiemThu-16k` với 68 trên 70 mẫu đúng. Toàn bộ bảng số liệu và hình ảnh được lưu tại `outputs/bt3/`.
- **Bài 4** trong `src/bt4`: đang chờ triển khai.
