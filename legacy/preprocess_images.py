import os
from PIL import Image
from tqdm import tqdm

def resize_images(base_dir, size=(224, 224)):
    for folder in ["train", "test"]:
        for cls in ["NORMAL", "PNEUMONIA"]:
            path = os.path.join(base_dir, folder, cls)
            for img_file in tqdm(os.listdir(path), desc=f"Resizing {folder}/{cls}"):
                img_path = os.path.join(path, img_file)
                try:
                    img = Image.open(img_path).convert('RGB')
                    img = img.resize(size)
                    img.save(img_path)
                except:
                    print(f"❌ Error resizing {img_path}")

if __name__ == "__main__":
    base_dir = "."
    resize_images(base_dir)
    print("✅ Semua gambar telah diresize ke 224x224.")
