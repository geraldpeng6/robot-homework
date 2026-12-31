"""机器人参数，换机型只换这一份。关节顺序：左前、右前、左后、右后，每条腿 髋侧摆、大腿、小腿。
（宇树 SDK 的顺序是 右前、左前、右后、左后，上真机在接口层换序：SDK[i] = 我们[SDK_ORDER[i]]。）
出处：[U] unitreerobotics/unitree_ros@aba18f4 go2_description.urdf 的 <limit effort velocity lower upper>
      [L] unitreerobotics/unitree_rl_lab@4960b84 unitree_actuators.py 的 UnitreeActuatorCfg_Go2HV"""
import numpy as np
XML = __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "moxing/go2.xml")   # menagerie 3b78155 原样拷来，BSD-3（moxing/LICENSE）
SDK_ORDER = [3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8]
HIPX, HIPY, L1, L2, L3 = .1934, .0465, .0955, .213, .213             # [U] 髋座前后/左右、髋偏、大腿、小腿，米
TAU = np.tile([23.7, 23.7, 45.43], 4)                                # [U] 峰值力矩，牛·米
VEL = np.tile([30.1, 30.1, 15.70], 4)                                # [U] 最高转速，弧度/秒
QLO = np.array([-1.0472, -1.5708, -2.7227]*2 + [-1.0472, -.5236, -2.7227]*2)  # [U]
QHI = np.array([1.0472, 3.4907, -.83776]*2 + [1.0472, 4.5379, -.83776]*2)     # [U]
# 力矩-转速曲线 [L]：同向 20.2、反向 23.4，13.5 rad/s 起往下掉，30 rad/s 掉到 0。
# [L] 把 12 个关节当成一样；膝多一级减速，这里按 [U] 的比例 45.43/23.7=1.917 换算（换算是我们的推断，没查到官方膝部曲线）。
LEGI = np.array([.034, .030, .016])   # 摆腿时髋侧、大腿、小腿各自的转动惯量，kg·m²（menagerie 模型在站姿算的，含转子折算 .01）
B0 = .5                                # 关节阻尼，牛·米·秒/弧度：只当初值，走起来现场量（宇树写 .1，menagerie 写 2，差 20 倍）
_g = np.tile([1, 1, 45.43/23.7], 4)
Y1, Y2, X1, X2 = 20.2*_g, 23.4*_g, 13.5/_g, 30/_g
