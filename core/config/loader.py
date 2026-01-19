# core/config/loader.py
"""
配置加载器 - 统一管理所有配置参数
Configuration Loader - Unified configuration management
"""
from __future__ import annotations
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


class Config:
    """配置类，提供类型安全的配置访问"""
    
    def __init__(self, config_dict: Dict[str, Any]):
        self._data = config_dict
        
    def get(self, key: str, default: Any = None) -> Any:
        """获取配置值，支持点号分隔的嵌套键"""
        keys = key.split('.')
        value = self._data
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        return value
    
    def __getitem__(self, key: str) -> Any:
        return self.get(key)
    
    def __contains__(self, key: str) -> bool:
        return self.get(key) is not None


def load_config(config_path: str) -> Config:
    """
    从YAML文件加载配置
    
    Args:
        config_path: 配置文件路径
        
    Returns:
        Config对象
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    
    with open(config_path, 'r', encoding='utf-8') as f:
        config_dict = yaml.safe_load(f) or {}
    
    # 处理环境变量替换
    config_dict = _resolve_env_vars(config_dict)
    
    return Config(config_dict)


def _resolve_env_vars(obj: Any) -> Any:
    """递归解析环境变量"""
    if isinstance(obj, dict):
        return {k: _resolve_env_vars(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [_resolve_env_vars(item) for item in obj]
    elif isinstance(obj, str) and obj.startswith('${') and obj.endswith('}'):
        # 支持 ${VAR_NAME} 或 ${VAR_NAME:default_value} 格式
        var_expr = obj[2:-1]
        if ':' in var_expr:
            var_name, default_value = var_expr.split(':', 1)
            return os.getenv(var_name.strip(), default_value.strip())
        else:
            return os.getenv(var_expr.strip(), obj)
    return obj


def merge_configs(*configs: Config) -> Config:
    """合并多个配置，后面的配置会覆盖前面的"""
    def deep_merge(base: dict, update: dict) -> dict:
        """深度合并字典"""
        result = base.copy()
        for key, value in update.items():
            if key in result and isinstance(result[key], dict) and isinstance(value, dict):
                result[key] = deep_merge(result[key], value)
            else:
                result[key] = value
        return result
    
    merged = {}
    for config in configs:
        merged = deep_merge(merged, config._data)
    return Config(merged)