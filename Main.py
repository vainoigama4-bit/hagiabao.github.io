from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import keras
import cv2
import numpy as np
import os
from datetime import datetime
from processing import PlateProcessor

app = Flask(__name__)
CORS(app) # Cho phép Website gọi vào API

# Cấu hình thư mục lưu trữ
CLASS_NAMES = ['0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','K','L','M','N','P','R','S','T','U','V','W','X','Y','Z']
ENTRY_FOLDER = "imgcar/entry"
EXIT_FOLDER = "imgcar/exit"
os.makedirs(ENTRY_FOLDER, exist_ok=True)
os.makedirs(EXIT_FOLDER, exist_ok=True)

# Khởi tạo models
print("--- Đang tải Models AI... ---")
yolo = YOLO("best.pt")
cnn = keras.models.load_model("model_cnn_v2.keras")
processor = PlateProcessor(yolo, cnn, CLASS_NAMES)
print("--- Models đã sẵn sàng! ---")

@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    try:
        gate = request.form.get('gate', 'entry')
        save_folder = ENTRY_FOLDER if gate == 'entry' else EXIT_FOLDER
        
        if 'file' not in request.files:
            return jsonify({"success": False, "error": "Không tìm thấy file gửi lên"}), 400
        
        file = request.files['file']
        filename = file.filename
        img_array = None
        plate_text, confidence = "", 0

        # TRƯỜNG HỢP: FILE LÀ VIDEO
        if filename.lower().endswith(('.mp4', '.avi', '.mov')):
            temp_path = "temp_video.mp4"
            file.save(temp_path)
            cap = cv2.VideoCapture(temp_path)
            
            found_plate = False
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret: break
                
                # Quét từng khung hình để tìm biển số
                p_text, conf, err = processor.recognize(frame)
                if not err and conf > 0.7: # Nếu tìm thấy biển số với độ tin cậy > 70%
                    plate_text, confidence, img_array = p_text, conf, frame
                    found_plate = True
                    break 
            cap.release()
            if os.path.exists(temp_path): os.remove(temp_path)
            
            if not found_plate:
                return jsonify({"success": False, "error": "Không tìm thấy biển số trong video"}), 400

        # TRƯỜNG HỢP: FILE LÀ ẢNH
        else:
            npimg = np.frombuffer(file.read(), np.uint8)
            img_array = cv2.imdecode(npimg, cv2.IMREAD_COLOR)
            plate_text, confidence, error = processor.recognize(img_array)
            if error:
                return jsonify({"success": False, "error": error}), 400

        # LƯU KẾT QUẢ VÀ TRẢ VỀ
        fname = f"{plate_text}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
        save_path = os.path.join(save_folder, fname)
        cv2.imwrite(save_path, img_array)

        return jsonify({
            "success": True,
            "license_plate": plate_text,
            "confidence": float(confidence),
            "image_path": save_path
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500

# Lệnh chạy Server quan trọng nhất
if __name__ == '__main__':
    print("Server đang khởi chạy tại http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)