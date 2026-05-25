# core/enhancer.py

import cv2

def enhance_image(path):
    img = cv2.imread(path)

    # 提升亮度+对比度
    alpha = 1.3   # 对比度
    beta = 25     # 亮度

    enhanced = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)

    return enhanced