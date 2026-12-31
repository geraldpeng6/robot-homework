"""robot_lab with a tuned outer loop: speed command x1.1, stiffer heading, heading control kept on after the stop; gyro bias measured for 2 s, as in zou4.py."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wang; P = wang.zuo("robot_lab", bei=1.1, hk=2, ting=True, pa=2)
