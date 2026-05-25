# core/pipeline.py
from .barcode_detector import recognize_barcode_single_image
from .metadata_extractor import extract_metadata
from .config_manager import get_config

def process_image(image_path: str, use_config: bool = True) -> tuple:
    """
    处理单张图像
    use_config: 是否使用配置文件中的参数（用于批量处理）
    """
    try:
        # 获取当前配置
        config = get_config()
        conf_thresh = config['detection']['confidence_threshold']
        
        # 在 barcode_detector 中传递置信度阈值（需修改 detector）
        success, result, is_fallback, bbox = recognize_barcode_single_image(image_path, conf_thresh)
        metadata = extract_metadata(image_path)
        return success, result, is_fallback, bbox, metadata
    except Exception as e:
        return False, f"处理异常: {e}", True, None, {}

def batch_annotate_folder(input_folder: str, output_folder: str = None):
    """
    批量标注文件夹中的图像
    """
    import glob
    from .metadata_extractor import save_metadata_with_annotation
    
    config = get_config()
    if not config['detection']['enable_auto_annotate']:
        return {"status": "error", "message": "自动标注未启用，请在设置中开启"}
    
    if output_folder is None:
        output_folder = os.path.join(input_folder, "annotated")
    
    os.makedirs(output_folder, exist_ok=True)
    
    supported_exts = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
    image_paths = []
    for ext in supported_exts:
        image_paths.extend(glob.glob(os.path.join(input_folder, ext)))
        image_paths.extend(glob.glob(os.path.join(input_folder, ext.upper())))
    
    results = {"processed": 0, "success": 0, "failed": 0, "details": []}
    
    for img_path in image_paths:
        try:
            success, result, is_fallback, bbox, metadata = process_image(img_path, use_config=True)
            
            # 根据配置过滤标签
            filtered_meta = filter_metadata_by_config(metadata, config)
            
            # 保存带标签的图像（如果启用）
            if config['annotation']['save_annotated_images']:
                annotated_img_path = save_annotated_image(img_path, bbox, filtered_meta, output_folder)
            
            # 保存标注文件（如果启用）
            if config['annotation']['save_annotations_json']:
                annotation_file = save_metadata_with_annotation(img_path, {
                    "success": success,
                    "result": result,
                    "is_fallback": is_fallback,
                    "bbox": bbox
                }, output_dir=output_folder)
            
            results["processed"] += 1
            if success:
                results["success"] += 1
            else:
                results["failed"] += 1
                
        except Exception as e:
            results["failed"] += 1
            results["details"].append({"file": os.path.basename(img_path), "error": str(e)})
    
    results["status"] = "completed"
    return results

def filter_metadata_by_config(metadata: dict, config: dict) -> dict:
    """根据配置过滤要保留的元数据标签"""
    labels_config = config['labels']
    filtered = {}
    
    if labels_config.get('device_model', False):
        filtered['device_model'] = metadata.get('device_model')
    if labels_config.get('resolution', False):
        filtered['resolution'] = metadata.get('resolution')
    if labels_config.get('exposure_time', False):
        filtered['exposure_time'] = metadata.get('exposure')
    if labels_config.get('iso_speed', False):
        filtered['iso_speed'] = metadata.get('iso')
    if labels_config.get('focal_length', False):
        filtered['focal_length'] = metadata.get('focal_length')
    if labels_config.get('capture_time', False):
        filtered['capture_time'] = metadata.get('capture_time')
    if labels_config.get('file_size', False):
        filtered['file_size'] = metadata.get('file_size_mb')
    if labels_config.get('custom_fields', False):
        filtered['custom_fields'] = metadata.get('custom_fields', {})
    
    return {k: v for k, v in filtered.items() if v is not None}

def save_annotated_image(image_path: str, bbox, metadata: dict, output_folder: str):
    """保存带标注信息的图像"""
    from PIL import Image, ImageDraw, ImageFont
    import os
    
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # 绘制检测框
    if bbox:
        x1, y1, x2, y2 = bbox
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
    
    # 添加元数据文本（左上角）
    meta_text = "\n".join([f"{k}: {v}" for k, v in metadata.items() if v is not None])
    if meta_text:
        try:
            # 尝试使用系统字体
            font = ImageFont.load_default()
        except:
            font = ImageFont.load_default()
        
        # 绘制背景矩形
        text_bbox = draw.textbbox((10, 10), meta_text, font=font)
        draw.rectangle(text_bbox, fill="black")
        draw.text((10, 10), meta_text, fill="white", font=font)
    
    # 保存
    filename = os.path.basename(image_path)
    name, ext = os.path.splitext(filename)
    output_path = os.path.join(output_folder, f"{name}_annotated{ext}")
    img.save(output_path)
    return output_path