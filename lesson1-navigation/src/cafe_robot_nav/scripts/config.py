# ============================================================================
# config.py - lesson1 配置（从项目根目录统一配置导入）
# ============================================================================
#
# 使用方式：
#   from config import Config
#   print(Config.LASER_SCAN_TOPIC)
# ============================================================================

import importlib.util
import os

# 通过绝对路径加载根目录的 config.py（避免同名冲突）
_root_config_path = os.path.join(
    os.path.dirname(__file__), '..', '..', '..', '..', 'config.py'
)
_spec = importlib.util.spec_from_file_location('root_config', os.path.abspath(_root_config_path))
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)

Config = _module.Config
