# core/barcode_decoder.py
# 增强版条码解码器 v3
# 图像处理: 多角度旋转 / 仿射变换矫正 / 灰度化变体 / 反色 / 形态学修复

import cv2
import numpy as np
from pyzbar import pyzbar
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# 中文文本渲染
# ---------------------------------------------------------------------------
def put_chinese_text(img, text, pos, font_size=12, color=(0, 255, 0)):
    img_pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    font = None
    for fp in ["C:/Windows/Fonts/simsun.ttc", "C:/Windows/Fonts/msyh.ttc",
               "C:/Windows/Fonts/simhei.ttf"]:
        try:
            font = ImageFont.truetype(fp, font_size)
            break
        except (IOError, OSError):
            pass
    if font is None:
        font = ImageFont.load_default()
    draw = ImageDraw.Draw(img_pil)
    draw.text(pos, text, font=font, fill=color)
    return cv2.cvtColor(np.array(img_pil), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# 灰度化变体（多种加权方式）
# ---------------------------------------------------------------------------
def _grayscale_variants(bgr):
    """生成多种灰度图变体"""
    variants = []
    # OpenCV 标准灰度
    variants.append(("cv2灰阶", cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)))
    # 仅取绿色通道（条码扫描常用）
    variants.append(("G通道", bgr[:, :, 1].copy()))
    # 仅取红色通道
    variants.append(("R通道", bgr[:, :, 2].copy()))
    # 最大值灰度
    variants.append(("Max灰阶", np.max(bgr, axis=2)))
    return variants


# ---------------------------------------------------------------------------
# 多角度旋转解码
# ---------------------------------------------------------------------------
def _rotate_image(img, angle):
    """旋转图像并返回旋转后的图像和逆变换矩阵"""
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
    return rotated, M, (w, h)


# ---------------------------------------------------------------------------
# 仿射变换矫正 — 检测条码四边形并矫正为正矩形
# ---------------------------------------------------------------------------
def _perspective_correct(gray):
    """尝试检测条码区域的四边形并进行透视矫正"""
    # 二值化
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    # 找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return [("original", gray)]

    results = [("original", gray)]
    # 对面积前3的轮廓尝试矫正
    large_contours = sorted(contours, key=cv2.contourArea, reverse=True)[:3]
    for contour in large_contours:
        area = cv2.contourArea(contour)
        if area < 500:
            continue
        peri = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * peri, True)
        if len(approx) == 4 and area > 1000:
            # 四边形矫正
            pts = approx.reshape(4, 2).astype(np.float32)
            # 排序: 左上, 右上, 右下, 左下
            s = pts.sum(axis=1)
            diff = np.diff(pts, axis=1)
            ordered = np.zeros((4, 2), dtype=np.float32)
            ordered[0] = pts[np.argmin(s)]      # 左上
            ordered[2] = pts[np.argmax(s)]      # 右下
            ordered[1] = pts[np.argmin(diff)]   # 右上
            ordered[3] = pts[np.argmax(diff)]   # 左下
            # 计算目标尺寸
            w_top = np.linalg.norm(ordered[1] - ordered[0])
            w_bot = np.linalg.norm(ordered[2] - ordered[3])
            h_left = np.linalg.norm(ordered[3] - ordered[0])
            h_right = np.linalg.norm(ordered[2] - ordered[1])
            max_w = int(max(w_top, w_bot))
            max_h = int(max(h_left, h_right))
            if max_w > 20 and max_h > 20:
                dst = np.array([[0, 0], [max_w - 1, 0],
                                [max_w - 1, max_h - 1], [0, max_h - 1]], dtype=np.float32)
                M = cv2.getPerspectiveTransform(ordered, dst)
                warped = cv2.warpPerspective(gray, M, (max_w, max_h))
                results.append(("透视矫正", warped))
    return results


# ---------------------------------------------------------------------------
# 图像预处理管线
# ---------------------------------------------------------------------------
def preprocess_for_decode(gray):
    """全面预处理 — 灰度/二值化/形态学/锐化"""
    versions = [("原始", gray)]

    # 反色处理（白底黑条 vs 黑底白条）
    versions.append(("反色", cv2.bitwise_not(gray)))

    # CLAHE
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    versions.append(("CLAHE", clahe.apply(gray)))

    # 直方图均衡化
    versions.append(("HE", cv2.equalizeHist(gray)))

    blur = cv2.GaussianBlur(gray, (3, 3), 0)

    # 多尺度自适应阈值
    for bs, c_val in [(9, 3), (11, 2), (15, 3), (21, 4), (31, 5)]:
        versions.append((f"AdpThresh-{bs}",
                         cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                               cv2.THRESH_BINARY, bs, c_val)))

    # Otsu 二值化
    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    versions.append(("Otsu", otsu))

    # 多种二值化阈值
    for th in [80, 100, 127, 150, 180]:
        _, b = cv2.threshold(blur, th, 255, cv2.THRESH_BINARY)
        versions.append((f"Thresh-{th}", b))

    # 形态学操作
    for ksize in [3, 5]:
        kernel = np.ones((ksize, ksize), np.uint8)
        versions.append((f"MorphClose-{ksize}", cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, kernel)))
        versions.append((f"MorphDilate-{ksize}", cv2.dilate(bin11 := cv2.adaptiveThreshold(
            blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2), kernel)))

    # 形态学开运算去噪
    versions.append(("MorphOpen-3", cv2.morphologyEx(otsu, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))))

    # 锐化
    blur_g = cv2.GaussianBlur(gray, (0, 0), 1.5)
    versions.append(("USM", cv2.addWeighted(gray, 2.5, blur_g, -1.5, 0)))
    versions.append(("Laplacian", cv2.filter2D(gray, -1,
                    np.array([[-1, -1, -1], [-1, 9, -1], [-1, -1, -1]]))))

    # 对比度拉伸
    p5, p95 = np.percentile(gray, (5, 95))
    if p95 > p5:
        versions.append(("ContrastStretch",
                         np.clip((gray.astype(np.float32) - p5) * 255.0 / (p95 - p5),
                                 0, 255).astype(np.uint8)))

    # 双边滤波（保边去噪）
    versions.append(("Bilateral", cv2.bilateralFilter(gray, 9, 75, 75)))

    return versions


# ---------------------------------------------------------------------------
# ROI 快速预处理
# ---------------------------------------------------------------------------
def _preprocess_roi_fast(gray):
    """ROI 轻量级预处理 — 最高成功率方法优先"""
    results = [("原图", gray), ("反色", cv2.bitwise_not(gray))]

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    results.append(("CLAHE", clahe.apply(gray)))
    results.append(("HE", cv2.equalizeHist(gray)))

    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    for bs, c_val in [(9, 3), (11, 2), (15, 3), (21, 4)]:
        results.append((f"AdpThresh-{bs}",
                        cv2.adaptiveThreshold(blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                              cv2.THRESH_BINARY, bs, c_val)))

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    results.append(("Otsu", otsu))
    results.append(("Thresh-127", cv2.threshold(blur, 127, 255, cv2.THRESH_BINARY)[1]))
    results.append(("Thresh-100", cv2.threshold(blur, 100, 255, cv2.THRESH_BINARY)[1]))

    results.append(("USM", cv2.addWeighted(gray, 2.5, cv2.GaussianBlur(gray, (0, 0), 1.5), -1.5, 0)))
    results.append(("Bilateral", cv2.bilateralFilter(gray, 9, 75, 75)))

    # 形态学闭运算修复断裂
    results.append(("Close-3", cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))))
    results.append(("Close-5", cv2.morphologyEx(otsu, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))))

    return results


# ---------------------------------------------------------------------------
# ROI 增强
# ---------------------------------------------------------------------------
def _upscale_roi(roi_bgr, min_dim=120):
    h, w = roi_bgr.shape[:2]
    if h < min_dim or w < min_dim:
        s = max(min_dim / h, min_dim / w, 1.0)
        if s > 1.0:
            return cv2.resize(roi_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
    return roi_bgr


# ---------------------------------------------------------------------------
# 多角度 + 单张图全方法解码 ROI
# ---------------------------------------------------------------------------
def _decode_roi_multi(roi_bgr):
    """ROI 多策略解码：多角度旋转 + 灰度变体 + 多种预处理"""
    # 超分放大
    roi = _upscale_roi(roi_bgr, min_dim=120)

    # 旋转角度
    angles = [0, -10, 10, -20, 20, -30, 30]

    for angle in angles:
        if angle == 0:
            roi_rot = roi
        else:
            h, w = roi.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            roi_rot = cv2.warpAffine(roi, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 多种灰度变体
        for gname, gray in _grayscale_variants(roi_rot):
            # 在每种灰度上尝试解码（先试原图再试预处理）
            try:
                decoded = pyzbar.decode(gray)
                if decoded:
                    return decoded[0].data.decode("utf-8", errors="ignore")
            except Exception:
                pass

            # 反色也试
            try:
                decoded = pyzbar.decode(cv2.bitwise_not(gray))
                if decoded:
                    return decoded[0].data.decode("utf-8", errors="ignore")
            except Exception:
                pass

        # 透视矫正变体
        gray_cv2 = cv2.cvtColor(roi_rot, cv2.COLOR_BGR2GRAY)
        persp_results = _perspective_correct(gray_cv2)
        for pname, pimg in persp_results:
            try:
                decoded = pyzbar.decode(pimg)
                if decoded:
                    return decoded[0].data.decode("utf-8", errors="ignore")
            except Exception:
                pass

            if isinstance(pimg, np.ndarray):
                try:
                    decoded = pyzbar.decode(cv2.bitwise_not(pimg))
                    if decoded:
                        return decoded[0].data.decode("utf-8", errors="ignore")
                except Exception:
                    pass

        # 全预处理管线
        gray_std = cv2.cvtColor(roi_rot, cv2.COLOR_BGR2GRAY)
        for mname, proc in _preprocess_roi_fast(gray_std):
            try:
                decoded = pyzbar.decode(proc)
                if decoded:
                    return decoded[0].data.decode("utf-8", errors="ignore")
            except Exception:
                pass

    return None


# ---------------------------------------------------------------------------
# 主解码入口
# ---------------------------------------------------------------------------
def decode_barcodes(image_bgr, yolo_bboxes=None, draw_result=True):
    """多策略条码解码 — ROI外扩 + 多角度旋转 + 透视矫正 + 全图兜底"""
    results = []
    found_data = set()
    frame = image_bgr.copy()
    h_img, w_img = frame.shape[:2]

    # ---- 策略 A: YOLO ROI 解码 ----
    if yolo_bboxes:
        for bbox in yolo_bboxes:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            # 外扩 20%
            bw, bh = x2 - x1, y2 - y1
            mx, my = max(1, int(bw * 0.2)), max(1, int(bh * 0.2))
            x1e, y1e = max(0, x1 - mx), max(0, y1 - my)
            x2e, y2e = min(w_img, x2 + mx), min(h_img, y2 + my)

            roi = frame[y1e:y2e, x1e:x2e]
            if roi.size == 0:
                continue

            data = _decode_roi_multi(roi)
            if data and data not in found_data:
                found_data.add(data)
                results.append((data, "barcode",
                                (x1e, y1e, x2e - x1e, y2e - y1e), 1.0))
                if draw_result:
                    cv2.rectangle(frame, (x1e, y1e), (x2e, y2e), (0, 255, 0), 3)
                    frame = put_chinese_text(frame, data, (x1e, max(0, y1e - 22)),
                                             13, (0, 255, 0))

    # ---- 策略 B: 全图多策略解码 ----
    # 对整张图也做多角度旋转尝试
    for angle in [0, -15, 15, -30, 30]:
        if angle == 0:
            img_rot = frame
        else:
            h, w = frame.shape[:2]
            M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
            img_rot = cv2.warpAffine(frame, M, (w, h), borderMode=cv2.BORDER_REPLICATE)

        # 灰度变体 + 预处理 + pyzbar
        for gname, gray in _grayscale_variants(img_rot):
            for mname, proc in preprocess_for_decode(gray):
                try:
                    for barcode in pyzbar.decode(proc):
                        x, y, w, h = barcode.rect
                        data = barcode.data.decode("utf-8", errors="ignore")
                        btype = barcode.type

                        if data in found_data:
                            continue
                        too_close = any(
                            abs(x - ex) < 40 and abs(y - ey) < 40
                            for _, _, (ex, ey, ew, eh), _ in results
                        )
                        if too_close:
                            continue

                        found_data.add(data)
                        results.append((data, btype, (x, y, w, h), 1.0))
                        if draw_result:
                            cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 100, 0), 2)
                            frame = put_chinese_text(frame, f"{btype}:{data}",
                                                     (x, max(0, y - 18)), 11, (255, 100, 0))
                except Exception:
                    continue

        if angle == 0 and results:
            break  # 0°已找到结果就不再旋转

    return frame, results


# ---------------------------------------------------------------------------
# 兼容旧接口
# ---------------------------------------------------------------------------
def _decode_roi_with_preprocessing(roi_bgr):
    roi = _upscale_roi(roi_bgr, min_dim=120)
    return _decode_roi_multi(roi)


def decode_image_file(image_path, bboxes=None):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法读取图片: {image_path}")
    return decode_barcodes(img, yolo_bboxes=bboxes, draw_result=True)


def decode_simple(image_bgr_or_path):
    if isinstance(image_bgr_or_path, str):
        img = cv2.imread(image_bgr_or_path)
        if img is None:
            return []
    else:
        img = image_bgr_or_path
    _, results = decode_barcodes(img, yolo_bboxes=None, draw_result=False)
    return [{"data": r[0], "type": r[1], "rect": r[2]} for r in results]
