import cv2
import numpy as np
import os
import time

# --- BƯỚC 1: CẤU HÌNH ĐƯỜNG DẪN ---#
save_path = "dataset/noise/"
# save_path = "dataset/marker/"

if not os.path.exists(save_path):
    os.makedirs(save_path)

cap = cv2.VideoCapture(0)
count = 0

print(f"Đang lưu vào: {save_path}")
print("Hướng dẫn: Đưa vật thể lên. Nhấn 's' để LƯU, nhấn 'q' để THOÁT.")

while True:
    ret, frame = cap.read()
    if not ret: break

    # Tiền xử lý để tìm ứng viên hình tròn sáng nhất
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (7, 7), 0)
    _, thresh = cv2.threshold(blurred, 250, 255, cv2.THRESH_BINARY)

    # Tìm vòng tròn
    circles = cv2.HoughCircles(thresh, cv2.HOUGH_GRADIENT, dp=1, minDist=50,
                               param1=30, param2=10, minRadius=10, maxRadius=100)

    if circles is not None:
        circles = np.uint16(np.around(circles))
        for i in circles[0, :]:
            cX, cY, r = i[0], i[1], i[2]

            # Cắt vùng ảnh vuông 64x64 xung quanh tâm
            y1, y2 = max(0, cY - 32), min(frame.shape[0], cY + 32)
            x1, x2 = max(0, cX - 32), min(frame.shape[1], cX + 32)
            roi = frame[y1:y2, x1:x2]

            # Kiểm tra nếu đủ kích thước 64x64 mới cho lưu
            if roi.shape[0] == 64 and roi.shape[1] == 64:
                cv2.imshow("Vung anh se luu (ROI)", roi)

                # Vẽ khung xanh để bạn biết máy đang nhắm vào đâu
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    cv2.imshow("Data Collector - Nhan 's' de luu", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('s') and circles is not None:
        # Lưu ảnh với tên là thời gian để không trùng lặp
        img_name = f"{save_path}img_{int(time.time() * 1000)}.jpg"
        cv2.imwrite(img_name, roi)
        count += 1
        print(f"Đã lưu ảnh thứ {count}")

    elif key == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()