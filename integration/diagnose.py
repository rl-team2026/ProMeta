"""诊断脚本: 检查 RL 模型是否真正学到了时间感知策略。

用法: python diagnose.py

预期输出 (如果 RL 学到了时间感知):
  spatial_aware 选 table2 → table5@47s 超时
  RL 选 table5 → table5@43s 满足 → 策略不同!

如果输出相同:
  - 检查模型文件存在: ls -la cafe_dqn_model*.pth
  - 确认用最新代码重新训练过
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rl_agent import CafeRLEnv, DQNAgent, DeliveryTask
from task_planner import TaskPlanner


def main():
    print('=' * 70)
    print('  RL 时间感知诊断')
    print('=' * 70)

    # 1. 检查模型文件
    model_path = 'cafe_dqn_model_revision.pth'
    best_path = 'cafe_dqn_model_revision_best.pth'

    print(f'\n[1] 模型文件检查:')
    print(f'    {model_path}: {"存在" if os.path.exists(model_path) else "不存在!"}')
    print(f'    {best_path}: {"存在" if os.path.exists(best_path) else "不存在!"}')

    if not os.path.exists(model_path) and not os.path.exists(best_path):
        print('\n   ⚠️  没有找到模型文件! RL 将回退到贪心策略, 与 spatial_aware 完全相同。')
        print('   请先运行: python rl_delivery.py --mode train --episodes 10000')
        return

    # 2. 初始化 (显式加载 RL 模型)
    state_dim = 64
    action_dim = CafeRLEnv.NUM_ACTIONS

    rl_agent = None
    if os.path.exists(model_path):
        rl_agent = DQNAgent(state_dim, action_dim)
        rl_agent.load_model(model_path)
        print('    模型已加载到 DQNAgent')
    elif os.path.exists(best_path):
        rl_agent = DQNAgent(state_dim, action_dim)
        rl_agent.load_model(best_path)
        print('    已加载 best 模型')

    planner = TaskPlanner(rl_agent=rl_agent)
    env = CafeRLEnv(max_steps=80)

    # 3. 核心测试场景: 场景7 时空冲突
    tasks = [
        DeliveryTask(task_id=0, cup_type='ice', target_table=5, deadline=45),
        DeliveryTask(task_id=1, cup_type='hot', target_table=2, deadline=90),
    ]

    print(f'\n[2] 测试场景:')
    for t in tasks:
        print(f'    {t.target_name}: 咖啡={t.cup_type}, deadline={t.deadline}s')

    # 4. spatial_aware
    print(f'\n[3] spatial_aware (纯空间):')
    sa_plan = planner.schedule_spatial_aware(tasks)
    for s in sa_plan.steps:
        print(f'    {s.description}')
    print(f'    总距离: {sa_plan.total_distance:.2f}m')

    # 5. RL (with model if available)
    print(f'\n[4] RL (Q-Network):')
    print(f'    模型已加载: {"是" if planner.rl_agent else "否 (回退到贪心)"}')

    rl_plan = planner.schedule_with_rl(tasks)
    for s in rl_plan.steps:
        print(f'    {s.description}')
    print(f'    总距离: {rl_plan.total_distance:.2f}m')
    print(f'    策略: {rl_plan.strategy}')

    # 6. 模拟 step-by-step 显示 Q 值 (如果模型存在)
    if planner.rl_agent:
        print(f'\n[5] Q-Network 决策详情:')
        state = env.reset(tasks=tasks)
        done = False
        step = 0
        while not done and step < 20:
            mask = env.get_action_mask()
            current_loc = env.current_loc
            elapsed = env.elapsed_time

            # 打印 Q 值
            q_values = planner.rl_agent.get_q_values(state)
            valid_actions = []
            for a in range(env.action_dim):
                if mask[a]:
                    valid_actions.append((a, CafeRLEnv.ACTION_NAMES[a], q_values[a]))

            print(f'\n    Step {step}: 位置={current_loc}, 已用时={elapsed:.1f}s')
            print(f'    携带杯: {[(t, c, tb) for t, c, tb in env.carried_cups]}')
            print(f'    Q值 (不含时间):')
            for a, name, q in sorted(valid_actions, key=lambda x: -x[2]):
                print(f'      {name:8s}: {q:.3f}')

            # 贪心动作 vs Q-network 动作
            greedy_a = planner._greedy_action(state, mask)
            qnet_a = planner.rl_agent.select_action(state, mask, training=False)

            print(f'    贪心动作为: {CafeRLEnv.ACTION_NAMES[greedy_a]}')
            print(f'    Q-Net 动作为: {CafeRLEnv.ACTION_NAMES[qnet_a]}')
            marker = '★ 不同!' if greedy_a != qnet_a else '  相同'
            print(f'    → {marker}')

            action = qnet_a
            next_state, reward, done, info = env.step(action)
            print(f'    奖励: {reward:.2f}, done={done}, events={info.get("events", [])}')
            state = next_state
            step += 1

        print(f'\n    最终已用时间: {env.elapsed_time:.1f}s')
        print(f'    完成任务: {env.completed_count}/{len(tasks)}')

        # 检查 deadline 满足情况
        for task in tasks:
            if hasattr(task, 'deadline') and task.deadline > 0:
                status = '✓' if env.elapsed_time <= task.deadline else '✗'
                print(f'    {task.target_name}: {status} (deadline={task.deadline}s)')

    # 7. 两种路径的 deadline 模拟对比
    print(f'\n[6] 两种路径 deadline 模拟对比:')
    print(f'    (模拟时间基于 NAV_SPEED={env.NAV_SPEED}m/s, GRAB={env.GRAB_TIME}s, PLACE={env.PLACE_TIME}s)')

    def simulate_path(route, all_tasks_map):
        """模拟给定路线的时间消耗, 返回每个任务完成时间。"""
        t = 0.0
        completion = {}
        loc = 'home'
        carried = []

        for step in route:
            if step[0] == 'nav':
                dist = env._get_distance(loc, step[1])
                t += dist / max(env.NAV_SPEED, 0.01)
                loc = step[1]
                if loc == 'bar':
                    for cup_type, tbl in step[2]:
                        carried.append((cup_type, tbl))
                    t += env.GRAB_TIME * len(step[2])
                elif loc.startswith('table'):
                    for cup_type, tbl in carried:
                        if f'table{tbl}' == loc:
                            t += env.PLACE_TIME
                            completion[f'table{tbl}'] = t
                            carried.remove((cup_type, tbl))
                            break
            elif step[0] == 'home':
                dist = env._get_distance(loc, 'home')
                t += dist / max(env.NAV_SPEED, 0.01)
        return completion

    all_tasks = {t.target_name: t for t in tasks}

    # 路径A: bar → table2 → table5 (空间优先)
    path_a = [
        ('nav', 'bar', [('hot', 2), ('ice', 5)]),
        ('nav', 'table2', []),
        ('nav', 'table5', []),
        ('home', 'home', []),
    ]
    comp_a = simulate_path(path_a, all_tasks)

    # 路径B: bar → table5 → table2 (时间优先)
    path_b = [
        ('nav', 'bar', [('hot', 2), ('ice', 5)]),
        ('nav', 'table5', []),
        ('nav', 'table2', []),
        ('home', 'home', []),
    ]
    comp_b = simulate_path(path_b, all_tasks)

    print(f'\n    路径A (空间优先: 先送table2):')
    for tbl, ct in comp_a.items():
        dl = all_tasks[tbl].deadline
        status = '✓' if ct <= dl else '✗ 超时!'
        print(f'      {tbl}: 完成@{ct:.1f}s, deadline={dl:.0f}s → {status}')

    print(f'\n    路径B (时间优先: 先送table5):')
    for tbl, ct in comp_b.items():
        dl = all_tasks[tbl].deadline
        status = '✓' if ct <= dl else '✗ 超时!'
        print(f'      {tbl}: 完成@{ct:.1f}s, deadline={dl:.0f}s → {status}')

    a_ok = all(ct <= all_tasks[tbl].deadline for tbl, ct in comp_a.items())
    b_ok = all(ct <= all_tasks[tbl].deadline for tbl, ct in comp_b.items())

    print(f'\n    路径A (空间优先): {"全部满足 ✓" if a_ok else "有超时 ✗"}')
    print(f'    路径B (时间优先): {"全部满足 ✓" if b_ok else "有超时 ✗"}')

    if not a_ok and b_ok:
        print(f'\n    ★ 路径B 能同时满足两个 deadline, 而路径A 会超时!')
        print(f'    ★ RL 应该学会选择路径B (先送 table5)')

    # 8. 对比结论
    print(f'\n{"=" * 70}')
    print('  诊断结论:')
    sa_steps_desc = [s.description for s in sa_plan.steps]
    rl_steps_desc = [s.description for s in rl_plan.steps]
    if sa_steps_desc == rl_steps_desc:
        print('  ❌ RL 与 spatial_aware 路径完全相同!')
        if not planner.rl_agent:
            print('     原因: 模型文件不存在, RL 回退到贪心策略')
            print('     解决: python rl_delivery.py --mode train --episodes 10000')
        else:
            print('     原因: 旧模型用有 bug 的奖励函数训练 (bonus 误触发)')
            print('     旧bug: deadline_satisfied_bonus 检查所有已完成任务而非仅刚配送的')
            print('     导致: RL 以为选 table2→table5 也能拿 bonus, 不学时间优先')
            print('     解决:')
            print('       1) 删除旧模型: rm cafe_dqn_model*.pth')
            print('       2) 用修复后的代码重新训练:')
            print('          python rl_agent.py --mode train --episodes 10000')
    else:
        print('  ✅ RL 与 spatial_aware 路径不同! 时间感知生效!')
    print('=' * 70)


if __name__ == '__main__':
    main()
