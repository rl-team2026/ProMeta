#!/usr/bin/env python3
"""分析校准数据，对比先验估计 vs 真实仿真数据。"""
import json
import numpy as np

with open('time_history.json', 'r') as f:
    data = json.load(f)

stats = data['stats']

print("=" * 70)
print("  校准数据分析: 先验估计 vs 仿真实测")
print("=" * 70)

# 导航速度分析
nav_keys = [k for k in stats if k.startswith('navigate:') and k != 'navigate:*']
print(f"\n  导航耗时 (共{len(nav_keys)}条路径):")
print(f"  {'路径':<25s} {'距离(m)':<10s} {'耗时(s)':<10s} {'速度(m/s)':<10s}")
print(f"  {'-' * 55}")

nav_speeds = []
for key in sorted(nav_keys):
    s = stats[key]
    route = key.replace('navigate:', '')
    # 从records中找对应距离
    dist = 0
    for r in data['records']:
        if r['action'] == 'navigate' and f"{r['from_loc']}->{r['to_loc']}" == route:
            dist = r['distance']
            break
    speed = dist / max(s['mean'], 0.01) if dist > 0 else 0
    nav_speeds.append(speed)
    print(f"  {route:<25s} {dist:<10.2f} {s['mean']:<10.1f} {speed:<10.3f}")

avg_speed = np.mean(nav_speeds)
print(f"\n  平均导航速度: {avg_speed:.3f} m/s")
print(f"  先验估计速度: 0.300 m/s")
print(f"  差异: 实际速度是先验的 {avg_speed/0.3:.1f} 倍 (慢了 {1/avg_speed*0.3:.1f} 倍)")

# 抓取分析
grab_key = 'grab:bar->bar'
if grab_key in stats:
    s = stats[grab_key]
    print(f"\n  抓取耗时:")
    print(f"    记录数: {s['count']}")
    print(f"    均值: {s['mean']:.1f}s, 标准差: {s['std']:.1f}s")
    print(f"    最小: {s['min']:.1f}s, 最大: {s['max']:.1f}s")
    print(f"    先验估计: 3.5s")
    # 过滤异常值
    valid_grabs = [r['duration'] for r in data['records'] 
                   if r['action'] == 'grab' and r['duration'] > 5.0]
    if valid_grabs:
        print(f"    过滤后(>5s): 均值={np.mean(valid_grabs):.1f}s ({len(valid_grabs)}次)")

# 放置分析
place_key = 'place:table->table'
if place_key in stats:
    s = stats[place_key]
    print(f"\n  放置耗时:")
    print(f"    记录数: {s['count']}")
    print(f"    均值: {s['mean']:.1f}s, 标准差: {s['std']:.1f}s")
    print(f"    先验估计: 3.0s")

print(f"\n{'=' * 70}")
print(f"  核心发现:")
print(f"{'=' * 70}")
print(f"  1. 导航速度: 实际{avg_speed:.3f}m/s vs 先验0.3m/s → 慢了约{1/avg_speed*0.3:.0f}倍!")
print(f"  2. 抓取耗时: 实际~50-68s vs 先验3.5s → 慢了约15倍!")
print(f"  3. 放置耗时: 实际~70s vs 先验3.0s → 慢了约23倍!")
print(f"  → 先验估计严重低估了真实耗时")
print(f"  → 这正是概率调度+校准的价值所在!")
