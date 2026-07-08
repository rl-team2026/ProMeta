import numpy as np

nav_data = {
    'home->bar': (4.69, 82.98),
    'bar->table1': (2.96, 60.43),
    'bar->table2': (1.66, 42.09),
    'bar->table3': (4.92, 77.68),
    'bar->table4': (6.75, 88.59),
    'bar->table5': (4.90, 96.31),
    'bar->table6': (5.49, 78.37),
    'table1->table2': (3.86, 58.64),
    'table2->table3': (3.70, 61.76),
    'table4->table5': (3.68, 58.64),
    'table5->table6': (3.94, 59.40),
    'table1->table4': (8.32, 122.88),
    'table3->table6': (8.39, 120.25),
}

speeds = []
for route, (dist, dur) in sorted(nav_data.items()):
    speed = dist / dur
    speeds.append(speed)

avg_speed = np.mean(speeds)
grab_valid = [51.22, 68.24]
place_data = [69.72, 73.24, 72.05]

print("=" * 60)
print("  Calibration Analysis: Prior vs Real")
print("=" * 60)
print(f"\n  Navigation speed: real={avg_speed:.4f}m/s, prior=0.3000m/s")
print(f"  Real is {0.3/avg_speed:.1f}x SLOWER than prior")
print(f"\n  Grab duration: real={np.mean(grab_valid):.1f}s, prior=3.5s")
print(f"  Real is {np.mean(grab_valid)/3.5:.1f}x SLOWER than prior")
print(f"\n  Place duration: real={np.mean(place_data):.1f}s, prior=3.0s")
print(f"  Real is {np.mean(place_data)/3.0:.1f}x SLOWER than prior")
print(f"\n  => Prior estimates severely underestimate real time!")
print(f"  => This is exactly why calibration matters!")
