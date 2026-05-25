# barcode_ai_system/core/annotator.py
"""
自动标注器 - 模块化标注系统
"""

import json
import os
from pathlib import Path
from typing import Dict, Any, List, Optional
from PIL import Image, ImageDraw, ImageFont
import cv2
from datetime import datetime

from ..utils.path_resolver import get_output_path, get_resource_path
from ..config.settings import get_config, get_setting
from .detector import get_detector

class AutoAnnotator:
    """自动标注器"""
    
    def __init__(self):
        self.config = get_config()
        self.detector = get_detector()
    
    def annotate_single_image(self, image_path: str, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """标注单张图片"""
        if output_dir is None:
            output_dir = str(get_output_path())
        
        # 确保输出目录存在
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # 获取检测结果
        success, result, is_fallback, bbox, conf = self.detector.detect_single_image(image_path)
        
        # 提取元数据
        metadata = self._extract_metadata(image_path)
        
        # 过滤元数据（根据配置）
        filtered_metadata = self._filter_metadata(metadata)
        
        # 构建标注结果
        annotation_result = {
            'image_path': image_path,
            'detection': {
                'success': success,
                'result': result,
                'is_fallback': is_fallback,
                'bbox': bbox,
                'confidence': conf
            },
            'metadata': filtered_metadata,
            'annotation_time': datetime.now().isoformat()
        }
        
        # 保存结果
        if self.config.get('annotation.save_annotated_images', True):
            annotated_path = self._save_annotated_image(image_path, bbox, filtered_metadata, output_dir)
            annotation_result['annotated_image'] = annotated_path
        
        if self.config.get('annotation.save_annotations_json', True):
            json_path = self._save_annotation_json(annotation_result, output_dir)
            annotation_result['annotation_file'] = json_path
        
        return annotation_result
    
    def _extract_metadata(self, image_path: str) -> Dict[str, Any]:
        """提取图像元数据"""
        metadata = {
            'file_size_mb': round(os.path.getsize(image_path) / (1024*1024), 2),
            'capture_time': None,
            'device_model': None,
            'resolution': None,
            'exposure': None,
            'iso': None,
            'focal_length': None,
            'orientation': None,
            'custom_fields': {}
        }
        
        try:
            from PIL.ExifTags import TAGS
            pil_img = Image.open(image_path)
            
            # EXIF数据
            exif_data = pil_img._getexif()
            if exif_data:
                for tag_id, value in exif_data.items():
                    tag = TAGS.get(tag_id, tag_id)
                    
                    if tag == "DateTime":
                        metadata["capture_time"] = value
                    elif tag == "Model":
                        metadata["device_model"] = value
                    elif tag == "ExposureTime":
                        metadata["exposure"] = str(value)
                    elif tag == "ISOSpeedRatings":
                        metadata["iso"] = value
                    elif tag == "FocalLength":
                        metadata["focal_length"] = str(value)
                    elif tag == "Orientation":
                        metadata["orientation"] = value
            
            # 分辨率
            img_cv = cv2.imread(image_path)
            if img_cv is not None:
                h, w = img_cv.shape[:2]
                metadata["resolution"] = f"{w}x{h}"
        
        except Exception as e:
            print(f"元数据提取失败: {e}")
        
        return metadata
    
    def _filter_metadata(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """根据配置过滤元数据"""
        labels_config = self.config.get('labels', {})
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
    
    def _save_annotated_image(self, original_path: str, bbox: Optional[List[int]], 
                            metadata: Dict[str, Any], output_dir: str) -> str:
        """保存带标注的图像"""
        img = Image.open(original_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        
        # 绘制检测框
        if bbox:
            x1, y1, x2, y2 = bbox
            draw.rectangle([x1, y1, x2, y2], outline="lime", width=3)
        
        # 添加元数据文本
        if metadata:
            meta_text = "\n".join([f"{k}: {v}" for k, v in metadata.items() if v is not None])
            if meta_text:
                try:
                    font = ImageFont.load_default()
                except:
                    font = ImageFont.load_default()
                
                # 绘制背景矩形
                text_bbox = draw.textbbox((10, 10), meta_text, font=font)
                draw.rectangle(text_bbox, fill="black")
                draw.text((10, 10), meta_text, fill="white", font=font)
        
        # 保存图像
        original_name = Path(original_path).stem
        output_path = Path(output_dir) / f"{original_name}_annotated.jpg"
        img.save(output_path)
        return str(output_path)
    
    def _save_annotation_json(self, annotation_result: Dict[str, Any], output_dir: str) -> str:
        """保存JSON标注文件"""
        image_name = Path(annotation_result['image_path']).stem
        output_path = Path(output_dir) / f"{image_name}_annotation.json"
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(annotation_result, f, ensure_ascii=False, indent=2, default=str)
        
        return str(output_path)
    
    def batch_annotate(self, input_dir: str, output_dir: Optional[str] = None) -> Dict[str, Any]:
        """批量标注"""
        if output_dir is None:
            output_dir = str(get_output_path() / 'batch_annotated')
        
        # 收集图像文件
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
        image_paths = []
        
        for ext in image_extensions:
            image_paths.extend(Path(input_dir).glob(f"*{ext}"))
            image_paths.extend(Path(input_dir).glob(f"*{ext.upper()}"))
        
        results = {
            'total': len(image_paths),
            'processed': 0,
            'success': 0,
            'failed': 0,
            'results': []
        }
        
        for img_path in image_paths:
            try:
                annotation = self.annotate_single_image(str(img_path), output_dir)
                results['results'].append(annotation)
                results['processed'] += 1
                
                if annotation['detection']['success']:
                    results['success'] += 1
                else:
                    results['failed'] += 1
                    
            except Exception as e:
                results['failed'] += 1
                results['results'].append({
                    'image_path': str(img_path),
                    'error': str(e)
                })
        
        return results

# 全局标注器实例
annotator = AutoAnnotator()

def get_annotator() -> AutoAnnotator:
    """获取标注器实例"""
    return annotator

__all__ = [
    'AutoAnnotator',
    'annotator',
    'get_annotator'
]