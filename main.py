import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model


def preprocess_image(image_path):

    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    image = cv2.equalizeHist(image)
    thresh = cv2.adaptiveThreshold(
        image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV, 11, 2
    )

    kernel = np.ones((2, 2), np.uint8)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    thresh = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return thresh


def extract_digits_contours(thresh):

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    digits_info = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < 10 or h < 10 or w * h < 100:
            continue
        if w > thresh.shape[1] * 0.8 or h > thresh.shape[0] * 0.8:
            continue

        digit = thresh[y:y + h, x:x + w]

        pad = 4
        digit = cv2.copyMakeBorder(digit, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=0)
        digit = resize_with_padding(digit, (28, 28))

        digits_info.append({
            'bbox': (x, y, w, h),
            'digit_img': digit
        })

    digits_info = sorted(digits_info, key=lambda d: d['bbox'][0])

    return digits_info


def resize_with_padding(img, target_size):
    h, w = img.shape
    scale = min(target_size[0] / h, target_size[1] / w)
    new_h = int(h * scale)
    new_w = int(w * scale)

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)

    result = np.zeros(target_size, dtype=np.uint8)
    y_offset = (target_size[0] - new_h) // 2
    x_offset = (target_size[1] - new_w) // 2
    result[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return result


def recognize_digits(digits_info, model):
    recognized = []
    for info in digits_info:
        digit = info['digit_img']
        digit = digit.astype('float32') / 255.0
        digit = np.reshape(digit, (1, 28, 28, 1))

        prediction = model.predict(digit, verbose=0)
        recognized_digit = np.argmax(prediction)
        recognized.append(recognized_digit)

    return recognized


def main(image_path, model_path):

    model = load_model(model_path)
    thresh = preprocess_image(image_path)
    digits_info = extract_digits_contours(thresh)

    if not digits_info:
        print("Цифры не найдены!")
        return

    recognized = recognize_digits(digits_info, model)

    print(f"Распознанные цифры: {recognized}")
    print(f"Число: {''.join(map(str, recognized))}")

    fig, axes = plt.subplots(1, len(digits_info), figsize=(12, 4))
    if len(digits_info) == 1:
        axes = [axes]

    for i, (info, digit) in enumerate(zip(digits_info, recognized)):
        axes[i].imshow(info['digit_img'], cmap='gray')
        axes[i].set_title(f'{digit}', fontsize=14)
        axes[i].axis('off')

    plt.tight_layout()
    plt.show()


if __name__ == '__main__':
    image_path = '2.png'
    model_path = 'mnist_model.h5'
    main(image_path, model_path)