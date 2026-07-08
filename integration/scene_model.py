"""
scene_model.py — 数据采集 + 场景理解模块

功能:
    1. 加载空间点位数据，构建场景拓扑图
    2. 采集导航代价数据（距离、耗时、成功率）
    3. 构建空间可达性矩阵
    4. 提供场景语义嵌入（用于 RL 状态表示）
    5. 支持在线数据更新（导航完成后自动记录）

使用:
    from scene_model import SceneModel

    scene = SceneModel(points_file='points.txt')
    scene.build_graph()
    cost = scene.get_navigation_cost('bar', 'table3')
    state_vec = scene.get_state_vector(current_loc='bar', tasks=[...])
"""

import math
import json
import os
import time
import numpy as np
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple


# ------------------------------------------------------------------ #
#  数据结构
# ------------------------------------------------------------------ #

@dataclass
class LocationInfo:
    """位置点信息。"""
    name: str
    x: float
    y: float
    yaw: float
    zone: str = ''
    semantic_tags: List[str] = field(default_factory=list)

    @property
    def coord(self) -> Tuple[float, float, float]:
        return (self.x, self.y, self.yaw)


@dataclass
class NavRecord:
    """单次导航记录。"""
    from_loc: str
    to_loc: str
    distance: float
    duration: float
    success: bool
    timestamp: float = 0.0


# ------------------------------------------------------------------ #
#  场景语义标签
# ------------------------------------------------------------------ #

ZONE_MAP = {
    'home': 'waiting_area',
    'bar': 'service_area',
    'table1': 'dining_area',
    'table2': 'dining_area',
    'table3': 'dining_area',
    'table4': 'dining_area',
    'table5': 'dining_area',
    'table6': 'dining_area',
}

SEMANTIC_MAP = {
    'home': ['home_base', 'waiting', 'idle'],
    'bar': ['coffee_station', 'pickup', 'service'],
    'table1': ['dining', 'window_side', 'customer'],
    'table2': ['dining', 'corner', 'customer'],
    'table3': ['dining', 'entrance', 'customer'],
    'table4': ['dining', 'wall_side', 'customer'],
    'table5': ['dining', 'center', 'customer'],
    'table6': ['dining', 'back', 'customer'],
}


# ------------------------------------------------------------------ #
#  SceneModel 核心类
# ------------------------------------------------------------------ #

class SceneModel:
    """
    场景理解模型：数据采集 + 空间图 + 语义嵌入。

    核心能力:
        - build_graph(): 从点位数据构建空间拓扑图
        - record_navigation(): 记录导航数据（在线采集）
        - get_navigation_cost(): 获取两点间导航代价
        - get_state_vector(): 生成 RL 状态向量
        - get_spatial_embedding(): 获取位置的空间嵌入
    """

    # 位置名称到索引的映射
    LOCATION_NAMES = ['home', 'bar', 'table1', 'table2',
                      'table3', 'table4', 'table5', 'table6']
    NUM_LOCATIONS = len(LOCATION_NAMES)

    def __init__(self, points_file: str = None):
        self.locations: Dict[str, LocationInfo] = {}
        self.nav_records: List[NavRecord] = []
        self._distance_matrix = None
        self._cost_matrix = None
        self._adjacency = None
        self._embedding_matrix = None

        if points_file and os.path.exists(points_file):
            self.load_points(points_file)

    # -------------------------------------------------------------- #
    #  数据加载
    # -------------------------------------------------------------- #

    def load_points(self, path: str):
        """解析 points.txt，构建位置信息。"""
        self.locations.clear()
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(':')
                name = parts[0].strip()
                coords = parts[1].strip().split(',')
                x, y, yaw_deg = float(coords[0]), float(coords[1]), float(coords[2])
                zone = ZONE_MAP.get(name, 'unknown')
                tags = SEMANTIC_MAP.get(name, [])
                self.locations[name] = LocationInfo(
                    name=name, x=x, y=y,
                    yaw=math.radians(yaw_deg),
                    zone=zone, semantic_tags=tags,
                )
        print(f'[SceneModel] 已加载 {len(self.locations)} 个位置点')

    # -------------------------------------------------------------- #
    #  场景图构建
    # -------------------------------------------------------------- #

    def build_graph(self):
        """构建空间拓扑图：距离矩阵 + 可达性矩阵 + 嵌入矩阵。"""
        n = self.NUM_LOCATIONS
        self._distance_matrix = np.zeros((n, n))
        self._cost_matrix = np.zeros((n, n))
        self._adjacency = np.ones((n, n), dtype=np.float32)

        for i, name_i in enumerate(self.LOCATION_NAMES):
            for j, name_j in enumerate(self.LOCATION_NAMES):
                if i == j:
                    continue
                loc_i = self.locations.get(name_i)
                loc_j = self.locations.get(name_j)
                if loc_i is None or loc_j is None:
                    continue
                dist = self._euclidean(loc_i, loc_j)
                yaw_diff = abs(loc_j.yaw - loc_i.yaw)
                cost = dist + 0.5 * yaw_diff
                self._distance_matrix[i][j] = dist
                self._cost_matrix[i][j] = cost

        # 用历史导航数据修正代价矩阵
        self._update_cost_from_records()

        # 构建空间嵌入矩阵
        self._build_embedding_matrix()

        print('[SceneModel] 场景图构建完成')
        print(f'  位置数: {n}')
        print(f'  平均距离: {np.mean(self._distance_matrix[self._distance_matrix > 0]):.2f}m')
        print(f'  平均代价: {np.mean(self._cost_matrix[self._cost_matrix > 0]):.2f}')

    def _euclidean(self, loc_a: LocationInfo, loc_b: LocationInfo) -> float:
        """计算两点间欧氏距离。"""
        return math.sqrt((loc_a.x - loc_b.x) ** 2 + (loc_a.y - loc_b.y) ** 2)

    def _update_cost_from_records(self):
        """用历史导航记录修正代价矩阵。"""
        if not self.nav_records:
            return
        record_map = defaultdict(list)
        for r in self.nav_records:
            key = (r.from_loc, r.to_loc)
            record_map[key].append(r)
        for (from_loc, to_loc), records in record_map.items():
            i = self._loc_index(from_loc)
            j = self._loc_index(to_loc)
            if i is None or j is None:
                continue
            successes = [r for r in records if r.success]
            if successes:
                avg_duration = np.mean([r.duration for r in successes])
                avg_distance = np.mean([r.distance for r in successes])
                success_rate = len(successes) / len(records)
                self._cost_matrix[i][j] = avg_duration * (1.0 + 0.5 * (1.0 - success_rate))
                self._distance_matrix[i][j] = avg_distance

    def _build_embedding_matrix(self):
        """构建空间嵌入矩阵：每个位置一个嵌入向量。"""
        n = self.NUM_LOCATIONS
        dim = 16
        self._embedding_matrix = np.zeros((n, dim), dtype=np.float32)
        for i, name in enumerate(self.LOCATION_NAMES):
            loc = self.locations.get(name)
            if loc is None:
                continue
            # 位置编码 (sinusoidal)
            for d in range(dim // 4):
                freq = 1.0 / (10000.0 ** (2.0 * d / (dim // 4)))
                self._embedding_matrix[i][4 * d] = math.sin(loc.x * freq)
                self._embedding_matrix[i][4 * d + 1] = math.cos(loc.x * freq)
                self._embedding_matrix[i][4 * d + 2] = math.sin(loc.y * freq)
                self._embedding_matrix[i][4 * d + 3] = math.cos(loc.y * freq)
            # 区域 one-hot
            zone_idx = self._zone_index(loc.zone)
            if zone_idx is not None and zone_idx < dim:
                self._embedding_matrix[i][zone_idx] = 1.0
        # L2 归一化
        norms = np.linalg.norm(self._embedding_matrix, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self._embedding_matrix = self._embedding_matrix / norms

    # -------------------------------------------------------------- #
    #  数据采集
    # -------------------------------------------------------------- #

    def record_navigation(self, from_loc: str, to_loc: str,
                          distance: float, duration: float, success: bool):
        """记录一次导航数据（在线采集）。"""
        record = NavRecord(
            from_loc=from_loc, to_loc=to_loc,
            distance=distance, duration=duration,
            success=success, timestamp=time.time(),
        )
        self.nav_records.append(record)
        print(f'[SceneModel] 记录导航: {from_loc}→{to_loc} '
              f'距离={distance:.2f}m 耗时={duration:.1f}s 成功={success}')

    def save_records(self, path: str):
        """保存导航记录到 JSON 文件。"""
        data = [asdict(r) for r in self.nav_records]
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f'[SceneModel] 已保存 {len(data)} 条导航记录到 {path}')

    def load_records(self, path: str):
        """从 JSON 文件加载导航记录。"""
        if not os.path.exists(path):
            return
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        for d in data:
            self.nav_records.append(NavRecord(**d))
        print(f'[SceneModel] 已加载 {len(data)} 条历史导航记录')

    # -------------------------------------------------------------- #
    #  查询接口
    # -------------------------------------------------------------- #

    def get_navigation_cost(self, from_loc: str, to_loc: str) -> float:
        """获取两点间导航代价。"""
        i = self._loc_index(from_loc)
        j = self._loc_index(to_loc)
        if i is None or j is None or self._cost_matrix is None:
            loc_a = self.locations.get(from_loc)
            loc_b = self.locations.get(to_loc)
            if loc_a and loc_b:
                return self._euclidean(loc_a, loc_b)
            return float('inf')
        return float(self._cost_matrix[i][j])

    def get_distance(self, from_loc: str, to_loc: str) -> float:
        """获取两点间距离。"""
        i = self._loc_index(from_loc)
        j = self._loc_index(to_loc)
        if i is None or j is None or self._distance_matrix is None:
            loc_a = self.locations.get(from_loc)
            loc_b = self.locations.get(to_loc)
            if loc_a and loc_b:
                return self._euclidean(loc_a, loc_b)
            return float('inf')
        return float(self._distance_matrix[i][j])

    def get_spatial_embedding(self, loc_name: str) -> np.ndarray:
        """获取位置的空间嵌入向量。"""
        i = self._loc_index(loc_name)
        if i is None or self._embedding_matrix is None:
            return np.zeros(16, dtype=np.float32)
        return self._embedding_matrix[i].copy()

    def get_state_vector(self, current_loc: str,
                         holding: int = 0,
                         task_targets: List[str] = None) -> np.ndarray:
        """
        生成 RL 状态向量。

        参数:
            current_loc: 当前位置名称
            holding: 持杯状态 (0=空, 1=热杯, 2=冰杯)
            task_targets: 待完成任务的目标位置列表

        返回:
            状态向量 (numpy array)
        """
        n = self.NUM_LOCATIONS
        # 当前位置 one-hot (8维)
        loc_onehot = np.zeros(n, dtype=np.float32)
        i = self._loc_index(current_loc)
        if i is not None:
            loc_onehot[i] = 1.0

        # 持杯状态 one-hot (3维)
        hold_onehot = np.zeros(3, dtype=np.float32)
        hold_onehot[min(holding, 2)] = 1.0

        # 任务目标 one-hot (8维)
        task_onehot = np.zeros(n, dtype=np.float32)
        if task_targets:
            for t in task_targets:
                j = self._loc_index(t)
                if j is not None:
                    task_onehot[j] = 1.0

        # 到所有位置的距离特征 (8维)
        dist_features = np.zeros(n, dtype=np.float32)
        if self._distance_matrix is not None:
            ci = self._loc_index(current_loc)
            if ci is not None:
                max_dist = np.max(self._distance_matrix) + 1e-8
                dist_features = self._distance_matrix[ci] / max_dist

        # 空间嵌入 (16维)
        spatial_emb = self.get_spatial_embedding(current_loc)

        # 拼接: 8 + 3 + 8 + 8 + 16 = 43维
        state = np.concatenate([
            loc_onehot, hold_onehot, task_onehot,
            dist_features, spatial_emb,
        ])
        return state

    def get_nearby_locations(self, loc_name: str, max_dist: float = 5.0) -> List[Tuple[str, float]]:
        """获取指定位置附近的地点（按距离排序）。"""
        result = []
        for name in self.LOCATION_NAMES:
            if name == loc_name:
                continue
            dist = self.get_distance(loc_name, name)
            if dist <= max_dist:
                result.append((name, dist))
        result.sort(key=lambda x: x[1])
        return result

    def get_location_coord(self, name: str) -> Optional[Tuple[float, float, float]]:
        """获取位置坐标。"""
        loc = self.locations.get(name)
        if loc:
            return loc.coord
        return None

    # -------------------------------------------------------------- #
    #  辅助方法
    # -------------------------------------------------------------- #

    def _loc_index(self, name: str) -> Optional[int]:
        """位置名称 → 索引。"""
        try:
            return self.LOCATION_NAMES.index(name)
        except ValueError:
            return None

    def _zone_index(self, zone: str) -> Optional[int]:
        """区域名称 → 索引。"""
        zones = ['waiting_area', 'service_area', 'dining_area', 'unknown']
        try:
            return zones.index(zone)
        except ValueError:
            return None

    def print_cost_matrix(self):
        """打印代价矩阵。"""
        if self._cost_matrix is None:
            print('[SceneModel] 代价矩阵未构建，请先调用 build_graph()')
            return
        print('\n=== 导航代价矩阵 ===')
        header = '        ' + '  '.join(f'{n:>8s}' for n in self.LOCATION_NAMES)
        print(header)
        for i, name in enumerate(self.LOCATION_NAMES):
            row = f'{name:>8s}'
            for j in range(self.NUM_LOCATIONS):
                val = self._cost_matrix[i][j]
                row += f'  {val:>8.2f}'
            print(row)
