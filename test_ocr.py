import easyocr
import cv2
import urllib.request
import os
from PIL import Image, ImageDraw, ImageFont
import numpy as np

def download_image(url, save_path):
    if not os.path.exists(save_path):
        print(f"Downloading image from {url}...")
        urllib.request.urlretrieve(url, save_path)
        print("Download complete.")
    else:
        print("Image already exists.")

def draw_ocr_results(image_path, results, save_path):
    # Read image using cv2
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Convert to PIL Image for drawing Korean text properly
    pil_img = Image.fromarray(img_rgb)
    draw = ImageDraw.Draw(pil_img)
    
    # Try to load a font that supports Korean (Windows default: Malgun Gothic)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/malgun.ttf", 20)
    except IOError:
        # Fallback to default if malgun gothic is not available
        font = ImageFont.load_default()
        print("Warning: Malgun Gothic font not found. Korean characters might not display correctly on the image.")

    print("\n--- OCR Results ---")
    with open("ocr_results.txt", "w", encoding="utf-8") as f:
        for (bbox, text, prob) in results:
            # Unpack bounding box
            (tl, tr, br, bl) = bbox
            tl = (int(tl[0]), int(tl[1]))
            br = (int(br[0]), int(br[1]))
            
            # Draw bounding box
            draw.rectangle([tl, br], outline="green", width=2)
            
            # Draw text at top-left
            draw.text((tl[0], tl[1] - 25), f"{text} ({prob:.2f})", font=font, fill=(255, 0, 0))
            
            # Safe print and write to file
            print(f"Detected text: {text.encode('utf-8', 'replace').decode('utf-8')} | Confidence: {prob:.4f}")
            f.write(f"Detected text: {text} | Confidence: {prob:.4f}\n")
    print("-------------------\n")

    # Convert back to OpenCV format and save
    result_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    cv2.imwrite(save_path, result_img)
    print(f"Visualized result image saved to: {os.path.abspath(save_path)}")

def main():
    # Example Korean text image from EasyOCR repository
    image_url = "https://raw.githubusercontent.com/JaidedAI/EasyOCR/master/examples/korean.png"
    image_path = "korean_sample.png"
    result_path = "ocr_result.png"

    # 1. Download image
    download_image(image_url, image_path)

    # 2. Initialize EasyOCR reader (Korean and English)
    # It will automatically use GPU if available. 
    print("Initialize EasyOCR reader (ko, en)...")
    reader = easyocr.Reader(['ko', 'en'])

    # 3. Process image
    print("Performing OCR...")
    results = reader.readtext(image_path)
    print("OCR completed.")

    # 4. Visualize and save results
    draw_ocr_results(image_path, results, result_path)

if __name__ == "__main__":
    main()
