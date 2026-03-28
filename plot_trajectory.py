import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# --- CẤU HÌNH ---
K_FACTOR = 0.5  # Thay bằng hệ số mm/pixel thực tế của bạn

# 1. Tự động tìm file Excel mới nhất (có tên Position_Log_... hoặc Ket_qua_...)
list_of_files = glob.glob('*.xlsx')
if not list_of_files:
    print("LỖI: Không tìm thấy file Excel nào trong thư mục!")
    exit()

latest_file = max(list_of_files, key=os.path.getctime)
print(f"--- Đang vẽ quỹ đạo từ file: {latest_file} ---")

# 2. Đọc dữ liệu
df = pd.read_excel(latest_file)

# Kiểm tra tên cột để tránh lỗi (tự động nhận diện Center_X hoặc X)
col_x = 'Center_X' if 'Center_X' in df.columns else 'X'
col_y = 'Center_Y' if 'Center_Y' in df.columns else 'Y'

# 3. Vẽ biểu đồ
plt.figure(figsize=(12, 7))

# Vẽ quỹ đạo bằng Pixel (Trục chính)
plt.plot(df[col_x], df[col_y], color='#2ecc71', marker='o', markersize=3,
         linestyle='-', linewidth=1.5, alpha=0.7, label='Quỹ đạo di chuyển (Tâm vật thể)')

# Đánh dấu điểm Bắt đầu và Kết thúc
plt.scatter(df[col_x].iloc[0], df[df.columns[2]].iloc[0] if col_y not in df else df[col_y].iloc[0],
            color='#3498db', s=120, label='Bắt đầu (Start)', edgecolors='black', zorder=5)
plt.scatter(df[col_x].iloc[-1], df[col_y].iloc[-1],
            color='#e74c3c', s=120, label='Kết thúc (End)', edgecolors='black', zorder=5)

# Cấu hình hiển thị
plt.gca().invert_yaxis() # Đảo ngược trục Y theo chuẩn Camera
plt.title(f"BIỂU ĐỒ QUỸ ĐẠO PASSIVE MARKER\nFile: {latest_file}", fontsize=14, fontweight='bold')
plt.xlabel(f"Tọa độ X (Pixel)", fontsize=12)
plt.ylabel(f"Tọa độ Y (Pixel)", fontsize=12)

# Thêm lưới phụ cho chuyên nghiệp
plt.grid(True, linestyle=':', alpha=0.6)
plt.legend(loc='best')

# Thêm ghi chú về tọa độ thực (Nếu bạn muốn báo cáo mm)
total_dist_px = ((df[col_x].diff()**2 + df[col_y].diff()**2)**0.5).sum()
total_dist_mm = round(total_dist_px * K_FACTOR, 2)
plt.text(0.02, 0.02, f"Tổng quãng đường ước tính: {total_dist_mm} mm",
         transform=plt.gca().transAxes, fontsize=10, bbox=dict(facecolor='white', alpha=0.8))

# Lưu ảnh chất lượng cao để chèn vào Word/Báo cáo
output_name = "Trajectory_Analysis.png"
plt.savefig(output_name, dpi=300, bbox_inches='tight')
print(f"--- Đã lưu ảnh quỹ đạo tại: {output_name} ---")
plt.show()