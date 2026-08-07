import os
import sys
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def _load_spawn_poses():
    """从 sitl_multi_drone.launch.py 中解析 SPAWN_POSES 字典。

    使用正则匹配 Python 字面量字典，避免导入 launch 等外部模块。
    解析失败时返回空字典（后续代码以 (0, 0) 作为默认值）。
    """
    import re
    launch_dir = os.path.dirname(os.path.abspath(__file__))
    sitl_file = os.path.join(launch_dir, 'sitl_multi_drone.launch.py')
    try:
        with open(sitl_file, 'r') as f:
            source = f.read()
        # 匹配 SPAWN_POSES = { ... } 块（支持多行）
        m = re.search(r'SPAWN_POSES\s*=\s*\{', source)
        if not m:
            return {}
        # 从 { 开始，找到匹配的 }
        start = m.end() - 1  # 指向 {
        depth = 0
        end = start
        for i in range(start, len(source)):
            if source[i] == '{':
                depth += 1
            elif source[i] == '}':
                depth -= 1
                if depth == 0:
                    end = i + 1
                    break
        dict_str = source[start:end]
        # 安全 eval：仅允许数字、元组、冒号、逗号、空白
        result = {}
        for item in re.findall(r'(\d+)\s*:\s*\(([^)]+)\)', dict_str):
            drone_id = int(item[0])
            coords = tuple(float(x.strip()) for x in item[1].split(','))
            result[drone_id] = coords
        return result
    except Exception:
        return {}


def generate_launch_description():
    # 在此手动修改无人机 ID 列表，需要增加数量时直接添加数字即可
    drone_ids = [1, 2, 4, 5, 6, 7]
    leader_id = 1

    # 自动从 sitl_multi_drone.launch.py 读取 spawn 偏移（世界坐标）
    spawn_offsets = _load_spawn_poses()

    config_file = os.path.join(
        get_package_share_directory('formation_change'),
        'config',
        'drone_params.yaml'
    )

    nodes = []
    for drone_id in drone_ids:
        role = 'leader' if drone_id == leader_id else 'follower'
        namespace = f'/px4_{drone_id}'

        # Gazebo ENU 偏移 → PX4 NED 偏移
        # ENU (x, y, z_up) → NED (x, -y, -z_down)
        # 即 spawn_offset_x_ned = x_enu, spawn_offset_y_ned = -y_enu
        offset = spawn_offsets.get(drone_id, (0.0, 0.0))
        spawn_offset_x = float(offset[1]) if len(offset) >= 1 else 0.0
        spawn_offset_y = -float(offset[0]) if len(offset) >= 2 else 0.0
        spawn_offset_z = 0.0

        node = Node(
            package='formation_change',
            executable='drone_node',
            name=f'drone_{drone_id}',
            namespace=namespace,
            parameters=[
                config_file,
                {
                    'drone_id': drone_id,
                    'role': role,
                    'leader_id': leader_id,
                    'total_drones': len(drone_ids),
                    'drone_ids': drone_ids,
                    'spawn_offset_x': spawn_offset_x,
                    'spawn_offset_y': spawn_offset_y,
                    'spawn_offset_z': spawn_offset_z,
                }
            ],
            output='screen'
        )
        nodes.append(node)

    return LaunchDescription(nodes)
