#!/usr/bin/env python3
"""单元测试：验证三种阵型在 N=1..5 时的偏移量"""

import sys
import os
import math

# 添加模块路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'formation_change'))
from formation_strategy import RadialFormation, TriangleFormation, VFormation, CircleFormation


def test_radial():
    """测试 Radial 阵型"""
    r = RadialFormation(radius=6.0, angle_range_deg=120.0, direction='rear')

    # N=1: 正后方
    off = r.get_offsets_for_followers(1)
    assert len(off) == 1
    assert abs(off[0][0] - (-6.0)) < 1e-6, f"Expected dx=-6.0, got {off[0][0]}"
    assert abs(off[0][1]) < 1e-6, f"Expected dy=0.0, got {off[0][1]}"
    print("  Radial N=1: OK")

    # N=2: 左右对称
    off = r.get_offsets_for_followers(2)
    assert len(off) == 2
    assert off[0][1] > 0, f"#0 should be left (dy>0), got {off[0]}"
    assert off[1][1] < 0, f"#1 should be right (dy<0), got {off[1]}"
    print("  Radial N=2: OK")

    # N=4: 弧形均匀分布
    off = r.get_offsets_for_followers(4)
    assert len(off) == 4
    dists = [math.hypot(o[0], o[1]) for o in off]
    for d in dists:
        assert abs(d - 6.0) < 1e-6, f"Radius should be 6.0, got {d}"
    # 角度应该在 120°~240° 范围内（后方）
    for o in off:
        angle = math.atan2(o[1], o[0])
        # 统一到 [0, 2π)
        if angle < 0:
            angle += 2 * math.pi
        assert math.radians(120) - 1e-6 <= angle <= math.radians(240) + 1e-6, \
            f"Angle {math.degrees(angle):.1f}° not in rear sector"
    print("  Radial N=4: OK")

    # N=5
    off = r.get_offsets_for_followers(5)
    assert len(off) == 5
    middle = off[2]
    assert abs(middle[1]) < 1e-6, f"Middle should be centered, got y={middle[1]}"
    print("  Radial N=5: OK")


def test_triangle():
    """测试 Triangle 阵型"""
    t = TriangleFormation(lateral_distance=6.0, longitudinal_distance=3.0)

    # N=1: 正后方
    off = t.get_offsets_for_followers(1)
    assert len(off) == 1
    assert off[0][0] < 0, "Should be behind leader"
    assert abs(off[0][1]) < 1e-6, "N=1 should be centered"
    print("  Triangle N=1: OK")

    # N=2: 对称一排
    off = t.get_offsets_for_followers(2)
    assert len(off) == 2
    assert off[0][1] > 0, f"#0 should be left (dy>0): {off[0]}"
    assert off[1][1] < 0, f"#1 should be right (dy<0): {off[1]}"
    assert abs(off[0][1] + off[1][1]) < 1e-6, f"Should be symmetric: {off[0][1]}, {off[1][1]}"
    print("  Triangle N=2: OK")

    # N=3: 第一排左右 + 第二排左侧
    off = t.get_offsets_for_followers(3)
    assert len(off) == 3
    assert off[0][1] == -off[1][1], f"Layer 0 should be symmetric: {off[0][1]} vs {off[1][1]}"
    assert off[0][0] > off[2][0], f"Layer 0 should be closer: {off[0]} vs {off[2]}"
    print("  Triangle N=3: OK")

    # N=4: 两排对称
    off = t.get_offsets_for_followers(4)
    assert len(off) == 4
    assert off[0][0] == off[1][0], "Same layer should have same dx"
    assert off[2][0] == off[3][0], "Same layer should have same dx"
    assert off[0][0] > off[2][0], "Layer 0 should be closer than layer 1"
    print("  Triangle N=4: OK")

    # N=5: 两排+左侧
    off = t.get_offsets_for_followers(5)
    assert len(off) == 5
    assert off[0][1] == -off[1][1], f"Layer 0 should be symmetric: {off[0][1]} vs {off[1][1]}"
    print("  Triangle N=5: OK")


def test_v():
    """测试 V 阵型"""
    v = VFormation(angle_deg=45.0, distance=3.0)

    # N=1: 正后方
    off = v.get_offsets_for_followers(1)
    assert len(off) == 1
    assert off[0][0] < 0, "Should be behind leader"
    assert abs(off[0][1]) < 1e-6, "N=1 should be centered"
    print("  V N=1: OK")

    # N=2: 对称
    off = v.get_offsets_for_followers(2)
    assert len(off) == 2
    assert off[0][1] > 0, f"#0 should be left (dy>0): {off[0]}"
    assert off[1][1] < 0, f"#1 should be right (dy<0): {off[1]}"
    assert abs(off[0][0] - off[1][0]) < 1e-6, f"Same dx: {off[0][0]} vs {off[1][0]}"
    # 角度应该在射线上（相对于 -x 轴的角度 = 45°，即 atan2(|dy|,|dx|) = 45°）
    angle0 = math.atan2(abs(off[0][1]), abs(off[0][0]))
    angle1 = math.atan2(abs(off[1][1]), abs(off[1][0]))
    expected = math.radians(45)
    assert abs(angle0 - expected) < 1e-6, f"Angle {math.degrees(angle0)} != 45"
    assert abs(angle1 - expected) < 1e-6, f"Angle {math.degrees(angle1)} != 45"
    print("  V N=2: OK")

    # N=4: 两条射线上交替
    off = v.get_offsets_for_followers(4)
    assert len(off) == 4
    # #0 和 #2 是同侧(左), #1 和 #3 是同侧(右)
    assert off[0][1] > 0 and off[2][1] > 0, "Both #0 and #2 should be left"
    assert off[1][1] < 0 and off[3][1] < 0, "Both #1 and #3 should be right"
    # 确认在射线上: dy/dx = tan(angle) 或 -tan(angle)
    for i, o in enumerate(off):
        actual_angle = abs(math.atan2(abs(o[1]), abs(o[0])))
        assert abs(actual_angle - math.radians(45)) < 1e-6, f"#{i} not on ray: {o}"
    print("  V N=4: OK")

    # N=3: 左1, 右1, 左2
    off = v.get_offsets_for_followers(3)
    assert len(off) == 3
    assert off[0][1] > 0 and off[2][1] > 0, "Left side indices 0 and 2"
    assert off[1][1] < 0, "Right side index 1"
    dist0 = math.hypot(off[0][0], off[0][1])
    dist2 = math.hypot(off[2][0], off[2][1])
    assert dist2 > dist0, f"Left #2({dist2:.2f}) should be farther than #0({dist0:.2f})"
    print("  V N=3: OK")

    # N=5
    off = v.get_offsets_for_followers(5)
    assert len(off) == 5
    assert off[0][1] > 0 and off[2][1] > 0 and off[4][1] > 0, "Left indices: 0,2,4"
    assert off[1][1] < 0 and off[3][1] < 0, "Right indices: 1,3"
    print("  V N=5: OK")


def test_front_direction():
    """测试 Radial front 方向"""
    r = RadialFormation(radius=6.0, angle_range_deg=90.0, direction='front')
    off = r.get_offsets_for_followers(3)
    assert len(off) == 3
    assert off[1][0] > 0, f"Center should be in front (dx>0): {off[1][0]}"
    print("  Radial front: OK")


def test_both_direction():
    """测试 Radial both 方向"""
    r = RadialFormation(radius=6.0, angle_range_deg=180.0, direction='both')
    off = r.get_offsets_for_followers(4)
    assert len(off) == 4
    print("  Radial both: OK")


def test_circle():
    """测试 Circle 阵型"""
    c = CircleFormation(radius=6.0)

    # N=1: 正前方
    off = c.get_offsets_for_followers(1)
    assert len(off) == 1
    assert abs(off[0][0] - 6.0) < 1e-6, f"Expected dx=6.0, got {off[0][0]}"
    assert abs(off[0][1]) < 1e-6, f"Expected dy=0.0, got {off[0][1]}"
    print("  Circle N=1: OK")

    # N=2: 对称两点
    off = c.get_offsets_for_followers(2)
    assert len(off) == 2
    assert off[0][0] > 0 and off[1][0] < 0, f"N=2: positions should be opposite: {off}"
    assert abs(off[0][0] + off[1][0]) < 1e-6, "Should be opposite on x"
    assert abs(off[0][1] + off[1][1]) < 1e-6, "Should be opposite on y"
    print("  Circle N=2: OK")

    # N=4: 四等分圆
    off = c.get_offsets_for_followers(4)
    assert len(off) == 4
    for o in off:
        dist = math.hypot(o[0], o[1])
        assert abs(dist - 6.0) < 1e-6, f"Radius should be 6.0, got {dist}"
    # 验证角度均匀：相邻角度差应为 90°
    angles = [math.atan2(o[1], o[0]) for o in off]
    angles.sort()
    for i in range(4):
        diff = (angles[(i + 1) % 4] - angles[i]) % (2 * math.pi)
        assert abs(diff - math.pi / 2) < 1e-6, f"Angles not uniform: {angles}"
    print("  Circle N=4: OK")

    # N=5: 五等分
    off = c.get_offsets_for_followers(5)
    assert len(off) == 5
    for o in off:
        assert abs(math.hypot(o[0], o[1]) - 6.0) < 1e-6
    angles = sorted(math.atan2(o[1], o[0]) for o in off)
    for i in range(5):
        diff = (angles[(i + 1) % 5] - angles[i]) % (2 * math.pi)
        assert abs(diff - 2 * math.pi / 5) < 1e-6, f"Angles not uniform: {angles}"
    print("  Circle N=5: OK")


if __name__ == '__main__':
    print("Testing RadialFormation...")
    test_radial()
    test_front_direction()
    test_both_direction()

    print("\nTesting TriangleFormation...")
    test_triangle()

    print("\nTesting VFormation...")
    test_v()

    print("\nTesting CircleFormation...")
    test_circle()

    print("\n✓ All tests passed!")
