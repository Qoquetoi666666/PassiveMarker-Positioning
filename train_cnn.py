import tensorflow as tf
from tensorflow.keras import layers, models
from tensorflow.keras.preprocessing.image import ImageDataGenerator
import matplotlib.pyplot as plt
import os

# --- BƯỚC 1: CẤU HÌNH DỮ LIỆU ---
base_dir = 'dataset'
img_size = (64, 64)
batch_size = 32

# Tiền xử lý ảnh: Chia dữ liệu thành 80% để học (Train) và 20% để kiểm tra (Val)
datagen = ImageDataGenerator(
    rescale=1./255,           # Chuẩn hóa pixel về [0, 1]
    validation_split=0.2      # Chia 20% cho validation
)

train_generator = datagen.flow_from_directory(
    base_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',      # Phân loại 2 lớp: marker vs noise
    subset='training'
)

validation_generator = datagen.flow_from_directory(
    base_dir,
    target_size=img_size,
    batch_size=batch_size,
    class_mode='binary',
    subset='validation'
)

print(f"Lớp 0: {train_generator.class_indices}") # Xem máy gán nhãn nào cho Marker/Noise

# --- BƯỚC 2: XÂY DỰNG KIẾN TRÚC CNN ---
model = models.Sequential([
    # Lớp tích chập 1: Tìm các cạnh, góc cơ bản
    layers.Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
    layers.MaxPooling2D((2, 2)),

    # Lớp tích chập 2: Tìm các cấu trúc phức tạp hơn (hình tròn, quầng sáng)
    layers.Conv2D(64, (3, 3), activation='relu'),
    layers.MaxPooling2D((2, 2)),

    # Chuyển thành mảng 1 chiều để đưa vào lớp phân loại
    layers.Flatten(),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5), # Chống học vẹt
    layers.Dense(1, activation='sigmoid') # Đầu ra 0 hoặc 1
])

model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['accuracy'])

# --- BƯỚC 3: HUẤN LUYỆN (TRAINING) ---
print("\n--- Đang bắt đầu huấn luyện... ---")
history = model.fit(
    train_generator,
    epochs=10, # Chạy 10 vòng lặp qua dữ liệu
    validation_data=validation_generator
)

# --- BƯỚC 4: LƯU MÔ HÌNH ---
model.save('marker_model.h5')
print("\n--- ĐÃ XONG! Mô hình được lưu thành: marker_model.h5 ---")

# --- BƯỚC 5: VẼ BIỂU ĐỒ KẾT QUẢ ---
plt.plot(history.history['accuracy'], label='Accuracy (Train)')
plt.plot(history.history['val_accuracy'], label='Accuracy (Val)')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.show()