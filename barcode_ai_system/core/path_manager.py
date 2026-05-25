# core/path_manager.py
import os
import sys
from pathlib import Path
import platform

class PathManager:
    """统一路径管理器"""
    
    def __init__(self):
        # 项目根目录（自动检测）
        self.project_root = self._find_project_root()
        
        # 构建所有路径
        self.paths = {
            # 核心目录
            'root': self.project_root,
            'models': self.project_root / 'models',
            'configs': self.project_root / 'configs',
            'data': self.project_root / 'data',
            'outputs': self.project_root / 'outputs',
            'logs': self.project_root / 'logs',
            'temp': self.project_root / 'temp',
            
            # GUI相关
            'gui': self.project_root / 'gui',
            
            # 文件路径
            'config_file': self.project_root / 'configs' / 'config.json',
            'model_weights': self.project_root / 'models' / 'best.pt',
            'log_file': self.project_root / 'logs' / 'app.log',
            
            # 输出子目录
            'annotated_output': self.project_root / 'outputs' / 'annotated',
            'batch_output': self.project_root / 'outputs' / 'batch_processed'
        }
        
        # 确保关键目录存在
        self._ensure_directories()
    
    def _find_project_root(self):
        """智能查找项目根目录"""
        # 方法1: 从当前文件向上查找
        current_path = Path(__file__).resolve()
        for parent in current_path.parents:
            # 检查是否包含项目特征（如 models 目录或 __init__.py）
            if (parent / 'models').exists() or (parent / '__init__.py').exists():
                return parent
        
        # 方法2: 从执行路径查找
        script_dir = Path(sys.argv[0]).resolve().parent if sys.argv[0] else Path.cwd()
        for parent in [script_dir] + list(script_dir.parents):
            if (parent / 'models').exists():
                return parent
        
        # 方法3: 当前工作目录
        return Path.cwd()
    
    def _ensure_directories(self):
        """确保所有目录存在"""
        for path_key, path_obj in self.paths.items():
            if path_key in ['model_weights', 'config_file', 'log_file']:  # 文件路径跳过
                continue
            path_obj.mkdir(parents=True, exist_ok=True)
    
    def get_path(self, key: str) -> Path:
        """获取指定路径"""
        if key not in self.paths:
            raise KeyError(f"路径键 '{key}' 不存在。可用键: {list(self.paths.keys())}")
        return self.paths[key]
    
    def get_str_path(self, key: str) -> str:
        """获取字符串格式的路径"""
        return str(self.get_path(key))
    
    def exists(self, key: str) -> bool:
        """检查路径是否存在"""
        return self.get_path(key).exists()
    
    def is_file(self, key: str) -> bool:
        """检查是否为文件"""
        path = self.get_path(key)
        return path.is_file()
    
    def is_dir(self, key: str) -> bool:
        """检查是否为目录"""
        path = self.get_path(key)
        return path.is_dir()
    
    def create_if_not_exists(self, key: str):
        """创建路径（如果是目录）"""
        path = self.get_path(key)
        if key not in ['model_weights', 'config_file', 'log_file']:  # 非文件路径
            path.mkdir(parents=True, exist_ok=True)

# 全局路径管理器实例
path_manager = PathManager()

def get_pm():
    """获取路径管理器实例"""
    return path_manager

def get_path(key: str) -> Path:
    """便捷函数：获取路径"""
    return get_pm().get_path(key)

def get_str_path(key: str) -> str:
    """便捷函数：获取字符串路径"""
    return get_pm().get_str_path(key)