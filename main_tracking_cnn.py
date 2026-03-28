import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from tensorflow.keras.models import load_model

# 1. TẢI MÔ HÌNH CNN (BỘ NÃO)
try:
    model = load_model('marker_model.h5')
    print("--- Kết nối bộ não CNN thành công! ---")
except Exception as e:
    print(f"--- LỖI: Không tải được file .h5. Chi tiết: {e} ---")

cap = cv2.VideoCapture(0)
cap.set(cv2.CAP_PROP_EXPOSURE, -6)  # Làm tối ảnh để rõ Marker
data_log = []

print("Hệ thống đang chạy... Nhấn 'q' để thoát và lưu Excel.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # BƯỚC A: OpenCV tìm các "Ứng viên" (Candidates)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 240, 255, cv2.THRESH_BINARY)

    circles = cv2.HoughCircles(thresh, cv2.HOUGH_GRADIENT, 1, 50, param1=30, param2=10, minRadius=10, maxRadius=100)

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            cX, cY, r = i[0], i[1], i[2]  # Đây chính là tọa độ tâm pixel

            # BƯỚC B: Cắt vùng ảnh (ROI) đưa vào CNN kiểm tra
            y1, y2 = max(0, cY - 32), min(frame.shape[0], cY + 32)
            x1, x2 = max(0, cX - 32), min(frame.shape[1], cX + 32)
            roi = frame[y1:y2, x1:x2]

            if roi.shape[0] == 64 and roi.shape[1] == 64:
                # Chuẩn hóa ảnh cho CNN
                roi_input = roi.astype('float32') / 255.0
                roi_input = np.expand_dims(roi_input, axis=0)

                # CNN ra quyết định:
                prediction = model.predict(roi_input, verbose=0)
                score = prediction[0][0]  # 1.0 là Marker, 0.0 là Nhiễu

                if score > 0.8:  # Nếu độ tin tưởng trên 80%
                    # --- PHẦN BỔ SUNG: XÁC ĐỊNH VÀ HIỂN THỊ TÂM ---
                    # Vẽ vòng tròn bao quanh (màu xanh lá)
                    cv2.circle(frame, (cX, cY), r, (0, 255, 0), 2)

                    # Vẽ chấm tròn nhỏ tại TÂM vật thể (màu đỏ)
                    cv2.circle(frame, (cX, cY), 2, (0, 0, 255), -1)

                    # Hiển thị độ tin tưởng và Tọa độ tâm ngay trên Frame
                    label = f"Marker: {int(score * 100)}%"
                    coords = f"Center: {cX}, {cY}"
                    cv2.putText(frame, label, (cX - 40, cY - r - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                    cv2.putText(frame, coords, (cX - 40, cY - r - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

                    # Ghi lại tọa độ tâm vào danh sách
                    data_log.append({
                        "Time": datetime.now().strftime("%H:%M:%S.%f")[:-3],
                        "Center_X": int(cX),
                        "Center_Y": int(cY),
                        "Confidence": round(float(score), 2)
                    })
                else:
                    # Vẽ chấm ĐỎ nhỏ (CNN đã loại bỏ vì là nhiễu)
                    cv2.circle(frame, (cX, cY), 5, (0, 0, 255), -1)

    cv2.imshow("HUST - Hybrid Passive Marker Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'): break

# Kết thúc và lưu file Excel chuyên nghiệp
if data_log:
    df = pd.DataFrame(data_log)
    df.to_excel("Ket_qua_dinh_vi_tam_sach.xlsx", index=False)
    print("--- Dữ liệu tọa độ tâm đã được lưu thành công vào Excel! ---")

cap.release()
cv2.destroyAllWindows()