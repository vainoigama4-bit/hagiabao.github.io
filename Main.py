from flask import Flask, request, jsonify
from flask_cors import CORS
from ultralytics import YOLO
import keras
import cv2
import numpy as np
import os
import base64
from datetime import datetime
from processing import PlateProcessor

app = Flask(__name__)
CORS(app)

CLASS_NAMES = ['0','1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','K','L','M','N','P','R','S','T','U','V','W','X','Y','Z']
ENTRY_FOLDER = "imgcar/entry"
EXIT_FOLDER = "imgcar/exit"
os.makedirs(ENTRY_FOLDER, exist_ok=True)
os.makedirs(EXIT_FOLDER, exist_ok=True)

print("--- ĐANG TẢI MODELS AI... ---")
yolo = YOLO("best.pt")
cnn = keras.models.load_model("model_cnn_v2.keras")
processor = PlateProcessor(yolo, cnn, CLASS_NAMES)
print("--- MODELS ĐÃ SẴN SÀNG! ---")


def draw_plate_annotation(frame, plate_text, confidence, box=None):
    """Vẽ bounding box và chú thích biển số lên frame."""
    h, w = frame.shape[:2]

    if box is not None:
        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
    else:
        # Fallback: vẽ khung ở giữa-dưới ảnh
        x1, y1 = int(w * 0.3), int(h * 0.7)
        x2, y2 = int(w * 0.7), int(h * 0.9)

    # Vẽ bounding box
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 3)

    # Nhãn nền
    label = f"{plate_text}  {confidence*100:.1f}%"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.2
    thickness = 2
    (tw, th), baseline = cv2.getTextSize(label, font, font_scale, thickness)

    label_y = y1 - 10 if y1 - 10 > th + 10 else y2 + th + 10
    cv2.rectangle(frame, (x1, label_y - th - baseline - 4), (x1 + tw + 8, label_y + 4), (0, 255, 0), -1)
    cv2.putText(frame, label, (x1 + 4, label_y), font, font_scale, (0, 0, 0), thickness, cv2.LINE_AA)

    return frame


def frame_to_base64(frame):
    """Chuyển frame OpenCV sang base64 JPEG."""
    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode('utf-8')


def get_plate_box(frame, yolo_model):
    """Lấy bounding box của biển số đầu tiên tìm được."""
    results = yolo_model(frame, verbose=False)
    for r in results:
        if r.boxes is not None and len(r.boxes) > 0:
            box = r.boxes.xyxy[0].cpu().numpy()
            return box
    return None


@app.route('/api/recognize', methods=['POST'])
def api_recognize():
    try:
        gate = request.form.get('gate', 'entry')
        save_folder = ENTRY_FOLDER if gate == 'entry' else EXIT_FOLDER

        if 'file' not in request.files:
            return jsonify({"success": False, "error": "KHÔNG TÌM THẤY FILE GỬI LÊN"}), 400

        file = request.files['file']
        filename = file.filename.lower()

        # ========== XỬ LÝ VIDEO ==========
        if filename.endswith(('.mp4', '.avi', '.mov', '.mkv', '.webm')):
            temp_path = f"temp_video_{datetime.now().strftime('%H%M%S%f')}.mp4"
            file.save(temp_path)

            cap = cv2.VideoCapture(temp_path)
            if not cap.isOpened():
                os.remove(temp_path)
                return jsonify({"success": False, "error": "KHÔNG MỞ ĐƯỢC FILE VIDEO"}), 400

            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 25

            # Lấy mẫu tối đa 300 frame để tránh xử lý quá lâu
            sample_every = max(1, total_frames // 300)

            plates_found = {}   # {plate_text: {"confidence": float, "frame": ndarray, "box": ...}}
            frame_idx = 0

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                if frame_idx % sample_every == 0:
                    try:
                        p_text, conf, err = processor.recognize(frame)
                        if not err and p_text and conf > 0.65:
                            p_text = p_text.upper().strip()
                            # Giữ lại kết quả có độ tin cậy cao nhất cho mỗi biển số
                            if p_text not in plates_found or conf > plates_found[p_text]['confidence']:
                                box = get_plate_box(frame, yolo)
                                annotated = draw_plate_annotation(frame.copy(), p_text, conf, box)
                                plates_found[p_text] = {
                                    "confidence": float(conf),
                                    "frame": annotated,
                                    "raw_frame": frame.copy()
                                }
                    except Exception:
                        pass

                frame_idx += 1

            cap.release()
            if os.path.exists(temp_path):
                os.remove(temp_path)

            if not plates_found:
                return jsonify({"success": False, "error": "KHÔNG TÌM THẤY BIỂN SỐ TRONG VIDEO"}), 400

            # Xây danh sách kết quả trả về
            results_list = []
            for p_text, data in plates_found.items():
                # Lưu ảnh frame tốt nhất
                fname = f"{p_text}_{datetime.now().strftime('%Y%m%d_%H%M%S%f')}.jpg"
                save_path = os.path.join(save_folder, fname)
                cv2.imwrite(save_path, data['raw_frame'])

                results_list.append({
                    "license_plate": p_text,
                    "confidence": data['confidence'],
                    "image_base64": frame_to_base64(data['frame']),
                    "image_path": save_path
                })

            # Sắp xếp theo độ tin cậy giảm dần
            results_list.sort(key=lambda x: x['confidence'], reverse=True)

            return jsonify({
                "success": True,
                "type": "video",
                "total_plates": len(results_list),
                "results": results_list
            })

        # ========== XỬ LÝ ẢNH ==========
        else:
            npimg = np.frombuffer(file.read(), np.uint8)
            img_array = cv2.imdecode(npimg, cv2.IMREAD_COLOR)

            if img_array is None:
                return jsonify({"success": False, "error": "KHÔNG ĐỌC ĐƯỢC FILE ẢNH"}), 400

            plate_text, confidence, error = processor.recognize(img_array)
            if error:
                return jsonify({"success": False, "error": error.upper()}), 400

            plate_text = plate_text.upper().strip()
            box = get_plate_box(img_array, yolo)
            annotated = draw_plate_annotation(img_array.copy(), plate_text, confidence, box)

            fname = f"{plate_text}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            save_path = os.path.join(save_folder, fname)
            cv2.imwrite(save_path, img_array)

            return jsonify({
                "success": True,
                "type": "image",
                "total_plates": 1,
                "results": [{
                    "license_plate": plate_text,
                    "confidence": float(confidence),
                    "image_base64": frame_to_base64(annotated),
                    "image_path": save_path
                }]
            })

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({"success": False, "error": str(e).upper()}), 500


if __name__ == '__main__':
    print("SERVER ĐANG KHỞI CHẠY TẠI http://127.0.0.1:5000")
    app.run(host='0.0.0.0', port=5000, debug=False)