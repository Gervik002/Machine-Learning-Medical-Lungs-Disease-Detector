import os
import io
import base64
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2
from flask import Flask, request, jsonify, render_template

# --- Konfigurasi dan Setup ---
app = Flask(__name__)
UPLOAD_FOLDER = 'static/uploads'
MODEL_PATH = "lungsdesease.pth"  
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# --- Device & Transform ---
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["NORMAL", "PNEUMONIA", "LUNG CANCER"]

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# --- Model Loading (Global) ---
model = None
try:
    # load DenseNet121 and set classifier for 3 classes
    model = models.densenet121(weights=None)
    for m in model.modules():
        if isinstance(m, nn.ReLU):
            m.inplace = False
    num_features = model.classifier.in_features
    model.classifier = nn.Linear(num_features, len(CLASSES))
    state = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(state)
    model.to(DEVICE)
    model.eval()
    print(f"✅ Model '{MODEL_PATH}' berhasil dimuat pada {DEVICE}.")
except Exception as e:
    print(f"❌ Gagal memuat model: {e}")
    model = None

# --- Forward Hook Global (cari layer target terakhir untuk Grad-CAM) ---
activation = None
def forward_hook(module, inp, out):
    global activation
    activation = out

hook_handle = None
if model is not None:
    # Preferensi untuk norm5 jika ada, jika tidak cari BatchNorm2d terakhir di features
    target_layer = None
    if hasattr(model, 'features') and hasattr(model.features, 'norm5'):
        target_layer = model.features.norm5
    else:
        # cari layer terakhir yang cocok (BatchNorm2d atau ReLU/conv)
        for m in reversed(list(model.features.children())):
            if isinstance(m, (nn.BatchNorm2d, nn.ReLU, nn.Conv2d)):
                target_layer = m
                break
    if target_layer is not None:
        hook_handle = target_layer.register_forward_hook(forward_hook)

# ----------------------------------------------------
#  UTILITY FUNCTIONS (Grad-CAM & Bounding Box Logic)
# ----------------------------------------------------

def cam_to_bbox(cam_2d, thresh_val=None, min_area=100):
    """Mengubah CAM menjadi bounding box menggunakan Contours."""
    if cam_2d is None:
        return None

    cam = cam_2d.astype(np.float32)
    cam = cv2.resize(cam, (224, 224), interpolation=cv2.INTER_LINEAR)

    cam = cam - cam.min()
    if cam.max() > 0:
        cam = cam / (cam.max() + 1e-8)
    cam_uint8 = (cam * 255).astype(np.uint8)

    # Threshold (Otsu)
    _, thresh = cv2.threshold(cam_uint8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if thresh.ndim == 3:
        thresh = cv2.cvtColor(thresh, cv2.COLOR_BGR2GRAY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None

    x, y, w, h = cv2.boundingRect(c)
    return int(x), int(y), int(w), int(h)

def detect_pneumonia_features(img_bgr, cam_2d):
    """
    Deteksi lokasi kemungkinan fitur-fitur pneumonia di paru-paru:
    - Infiltrat (bercak putih) -> bulatan putih
    - Bronchogram (saluran gelap) -> bulatan hitam
    - Efusi pleura (cairan tepi) -> bulatan merah
    
    Returns: list of fitur dengan lokasi di paru-paru
    """
    if cam_2d is None:
        return []
    
    # Resize CAM ke ukuran gambar
    cam_resized = cv2.resize(cam_2d, (224, 224), interpolation=cv2.INTER_LINEAR)
    
    # Normalisasi CAM
    cam_norm = cam_resized - cam_resized.min()
    if cam_norm.max() > 0:
        cam_norm = cam_norm / (cam_norm.max() + 1e-8)
    cam_uint8 = (cam_norm * 255).astype(np.uint8)
    
    height, width = 224, 224
    features = []
    
    # 1. INFILTRAT (putih) - area dengan CAM intensity TINGGI (terang di aktivasi)
    infiltrat_mask = cv2.threshold(cam_uint8, 160, 255, cv2.THRESH_BINARY)[1]
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    infiltrat_mask = cv2.morphologyEx(infiltrat_mask, cv2.MORPH_CLOSE, kernel)
    
    infiltrat_contours, _ = cv2.findContours(infiltrat_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in infiltrat_contours:
        area = cv2.contourArea(contour)
        if area > 50:
            x, y, w, h = cv2.boundingRect(contour)
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            radius = int(max(w, h) / 2) + 3
            features.append({
                'center': (cx, cy),
                'radius': radius,
                'color': (255, 255, 255),  # Putih - infiltrat
                'label': 'INFILTRAT',
                'type': 'infiltrat'
            })
    
    # 2. BRONCHOGRAM (hitam) - area dengan CAM intensity MEDIUM (saluran gelap)
    # Invert untuk cari area dengan nilai medium di CAM original
    broncho_mask = cv2.threshold(cam_uint8, 90, 255, cv2.THRESH_BINARY_INV)[1]
    broncho_mask2 = cv2.threshold(cam_uint8, 180, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    broncho_mask = cv2.bitwise_and(broncho_mask, 255 - broncho_mask2)
    broncho_mask = cv2.morphologyEx(broncho_mask, cv2.MORPH_CLOSE, kernel)
    
    broncho_contours, _ = cv2.findContours(broncho_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in broncho_contours:
        area = cv2.contourArea(contour)
        if 100 < area < 8000:
            x, y, w, h = cv2.boundingRect(contour)
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            radius = int(max(w, h) / 2) + 2
            features.append({
                'center': (cx, cy),
                'radius': radius,
                'color': (0, 0, 0),  # Hitam - bronchogram
                'label': 'BRONCHOGRAM',
                'type': 'bronchogram'
            })
    
    # 3. EFUSI PLEURA (merah) - area di tepi/edge paru dengan CAM intensity moderate
    # Fokus pada region tepi
    edge_region = np.zeros_like(cam_uint8)
    edge_region[max(0, height-80):height, :] = 255           # bottom edge
    edge_region[:, max(0, width-50):width] = 255             # right edge
    edge_region[:, :50] = 255                                # left edge
    
    efusi_mask = cv2.threshold(cam_uint8, 80, 255, cv2.THRESH_BINARY)[1]
    efusi_mask = cv2.bitwise_and(efusi_mask, edge_region)
    efusi_mask = cv2.morphologyEx(efusi_mask, cv2.MORPH_CLOSE, kernel)
    
    efusi_contours, _ = cv2.findContours(efusi_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in efusi_contours:
        area = cv2.contourArea(contour)
        if area > 100:
            x, y, w, h = cv2.boundingRect(contour)
            cx = int(x + w / 2)
            cy = int(y + h / 2)
            radius = int(max(w, h) / 2) + 3
            features.append({
                'center': (cx, cy),
                'radius': radius,
                'color': (0, 0, 255),  # Merah - efusi pleura
                'label': 'EFUSI PLEURA',
                'type': 'efusi'
            })
    
    return features

def compute_gradcam_from_activation(out, pred_idx, retain_graph=False):
    """Hitung CAM dari global `activation` dan grad dgn respect to score."""
    global activation
    if activation is None:
        return None
    # pastikan grad tersedia
    model.zero_grad()
    score = out[0, pred_idx]
    grads = torch.autograd.grad(score, activation, retain_graph=retain_graph, create_graph=False)[0]  # shape: (N, C, H, W)
    weights = grads.mean(dim=(2, 3), keepdim=True)  # global average pooling
    cam_tensor = (weights * activation).sum(dim=1, keepdim=False)  # (N, H, W)
    cam = cam_tensor[0].cpu().detach().numpy()
    cam = np.maximum(cam, 0.0)
    if cam.max() > 0:
        cam = cam / (cam.max() + 1e-8)
    else:
        cam = np.zeros_like(cam)
    return cam

def generate_gradcam_and_detect(img_pil):
    """
    Menjalankan Grad-CAM dan deteksi untuk 3 kelas.
    Mengembalikan (base64_image, results_dict)
    """
    global activation
    if model is None:
        return None, "Model tidak dimuat"

    img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
    img_bgr = cv2.cvtColor(np.array(img_pil.resize((224, 224))), cv2.COLOR_RGB2BGR)

    # Forward pass
    out = model(img_tensor)
    probs = F.softmax(out, dim=1)[0].detach().cpu().numpy()
    pred_idx = int(probs.argmax())
    result_class = CLASSES[pred_idx]

    # Default final image = original
    final_img = img_bgr.copy()

    # Normal -> overlay hijau lembut
    if pred_idx == 0:
        green = np.zeros_like(img_bgr)
        green[:] = (0, 200, 0)
        final_img = cv2.addWeighted(img_bgr, 0.6, green, 0.4, 0)

        # Label
        label = "NORMAL"
        text_w, text_h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
        cv2.rectangle(final_img, (5, 5), (10 + text_w, 10 + text_h), (0, 200, 0), -1)
        cv2.putText(final_img, label, (8, 10 + text_h - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 2, cv2.LINE_AA)

    # Pneumonia atau Lung Cancer -> buat Grad-CAM dan lingkaran outline
    else:
        # Untuk pneumonia, kita perlu compute gradcam dua kali jadi set retain_graph=True
        retain_graph_flag = (pred_idx == 1)
        cam = compute_gradcam_from_activation(out, pred_idx, retain_graph=retain_graph_flag)
        bbox = cam_to_bbox(cam)
        
        if pred_idx == 1:  # Pneumonia -> tampilkan lingkaran merah sederhana saja
            label = "PNEUMONIA"
            
            if bbox is not None:
                x, y, w, h = bbox
                center_x = int(x + w / 2)
                center_y = int(y + h / 2)
                radius = int(max(w, h) / 2) + 6
                
                # Lingkaran merah untuk pneumonia
                outline_thickness = 4
                cv2.circle(final_img, (center_x, center_y), radius, (0, 0, 255), outline_thickness)
                
                # Label background dan text
                text_w, text_h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0]
                text_x = max(5, center_x - radius)
                text_y = max(text_h + 5, center_y - radius - 10)
                cv2.rectangle(final_img, (text_x - 2, text_y - text_h - 4),
                              (text_x + text_w + 2, text_y + 4), (0, 0, 255), -1)
                cv2.putText(final_img, label, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
            
        else:  # pred_idx == 2 -> Lung Cancer -> biru outline only
            color = (255, 0, 0)
            label = "LUNG CANCER"
            
            if bbox is not None:
                x, y, w, h = bbox
                center_x = int(x + w / 2)
                center_y = int(y + h / 2)
                radius = int(max(w, h) / 2) + 6

            # outline circle (tanpa fill)
                outline_thickness = 4
                cv2.circle(final_img, (center_x, center_y), radius, color, outline_thickness)

            # Label background and text
                text_w, text_h = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                text_x = max(5, center_x - radius)
                text_y = max(text_h + 5, center_y - radius - 10)
                cv2.rectangle(final_img, (text_x - 2, text_y - text_h - 4),
                              (text_x + text_w + 2, text_y + 4), color, -1)
                cv2.putText(final_img, label, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)

    # Encode ke PNG base64
    _, buffer = cv2.imencode('.png', final_img)
    img_b64 = base64.b64encode(buffer).decode('utf-8')

    results = {
        "Normal": f"{probs[0]*100:.2f}%",
        "Pneumonia": f"{probs[1]*100:.2f}%",
        "Lung Cancer": f"{probs[2]*100:.2f}%",
        "Prediction": result_class
    }

    # Untuk pneumonia, tambahkan flag bahwa ada fitur yang bisa di-explore
    if pred_idx == 1:  # Pneumonia
        results["has_pneumonia_features"] = True
    
    return img_b64, results

# ----------------------------------------------------
#  FLASK ROUTES
# ----------------------------------------------------

def visualize_feature(img_pil, feature_type):
    """
    Visualisasi fitur spesifik pneumonia
    feature_type: 'bronchogram', 'infiltrat', 'pleural_effusion'
    """
    if model is None:
        return None, "Model tidak dimuat"
    
    img_tensor = transform(img_pil).unsqueeze(0).to(DEVICE)
    img_bgr = cv2.cvtColor(np.array(img_pil.resize((224, 224))), cv2.COLOR_RGB2BGR)
    
    # Forward pass
    out = model(img_tensor)
    probs = F.softmax(out, dim=1)[0].detach().cpu().numpy()
    pred_idx = int(probs.argmax())
    
    final_img = img_bgr.copy()
    
    # Jika pneumonia, deteksi fitur spesifik
    if pred_idx == 1:
        cam = compute_gradcam_from_activation(out, pred_idx)
        features = detect_pneumonia_features(img_bgr, cam)
        
        # Filter fitur sesuai tipe yang diminta
        feature_map = {
            'bronchogram': 'bronchogram',
            'infiltrat': 'infiltrat',
            'pleural_effusion': 'efusi'
        }
        target_type = feature_map.get(feature_type, None)
        
        if target_type:
            filtered_features = [f for f in features if f['type'] == target_type]
            
            for feature in filtered_features:
                center = feature['center']
                radius = feature['radius']
                color = feature['color']
                feature_label = feature['label']
                
                # Outline circle
                outline_thickness = 4
                cv2.circle(final_img, center, radius, color, outline_thickness)
                
                # Label untuk fitur
                text_w, text_h = cv2.getTextSize(feature_label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
                text_x = max(5, center[0] - text_w // 2)
                text_y = max(text_h + 10, center[1] - radius - 15)
                
                text_x = min(text_x, 224 - text_w - 5)
                text_y = min(text_y, 224 - 5)
                
                cv2.rectangle(final_img, (text_x - 3, text_y - text_h - 5),
                              (text_x + text_w + 3, text_y + 3), color, -1)
                cv2.putText(final_img, feature_label, (text_x, text_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    
    # Encode ke PNG base64
    _, buffer = cv2.imencode('.png', final_img)
    img_b64 = base64.b64encode(buffer).decode('utf-8')
    
    return img_b64, None

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400

    try:
        img_stream = file.read()
        img_pil = Image.open(io.BytesIO(img_stream)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot open image: {e}"}), 400

    img_b64, results = generate_gradcam_and_detect(img_pil)
    if img_b64 is None:
        return jsonify({"error": results}), 500

    return jsonify({
        "success": True,
        "image": img_b64,
        "results": results
    })

@app.route('/analyze_feature', methods=['POST'])
def analyze_feature():
    """Deteksi fitur pneumonia spesifik"""
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    
    if 'feature_type' not in request.form:
        return jsonify({"error": "No feature type specified"}), 400
    
    file = request.files['file']
    feature_type = request.form['feature_type']  # 'bronchogram', 'infiltrat', 'pleural_effusion'
    
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    
    try:
        img_stream = file.read()
        img_pil = Image.open(io.BytesIO(img_stream)).convert("RGB")
    except Exception as e:
        return jsonify({"error": f"Cannot open image: {e}"}), 400
    
    img_b64, error = visualize_feature(img_pil, feature_type)
    if error:
        return jsonify({"error": error}), 500
    
    # Map feature type ke label untuk display
    feature_labels = {
        'bronchogram': 'BRONCHOGRAM',
        'infiltrat': 'INFILTRAT',
        'pleural_effusion': 'PLEURAL EFFUSION'
    }
    
    return jsonify({
        "success": True,
        "image": img_b64,
        "feature_type": feature_labels.get(feature_type, feature_type)
    })

@app.route('/analyze_multiple', methods=['POST'])
def analyze_multiple():
    """Deteksi 3 gambar sekaligus"""
    results_output = {
        "success": False,
        "results": {}
    }
    
    try:
        # Proses file1, file2, file3
        for i in range(1, 4):
            file_key = f'file{i}'
            if file_key in request.files:
                file = request.files[file_key]
                if file and file.filename != '':
                    try:
                        img_stream = file.read()
                        img_pil = Image.open(io.BytesIO(img_stream)).convert("RGB")
                        
                        # Dapatkan gambar original dalam base64
                        img_original_bgr = cv2.cvtColor(np.array(img_pil.resize((224, 224))), cv2.COLOR_RGB2BGR)
                        _, buffer_original = cv2.imencode('.png', img_original_bgr)
                        img_original_b64 = base64.b64encode(buffer_original).decode('utf-8')
                        
                        # Generate gradcam dan deteksi
                        img_b64, analysis_results = generate_gradcam_and_detect(img_pil)
                        if img_b64 is None:
                            results_output["results"][f"image{i}"] = None
                        else:
                            results_output["results"][f"image{i}"] = {
                                "original_image": img_original_b64,
                                "image": img_b64,
                                "results": analysis_results
                            }
                    except Exception as e:
                        results_output["results"][f"image{i}"] = None
        
        results_output["success"] = True
        return jsonify(results_output)
    
    except Exception as e:
        return jsonify({"error": str(e), "success": False}), 500

if __name__ == '__main__':
    app.run(debug=True)