#!/usr/bin/env python3
import math

class PathPlanner:
    @staticmethod
    def square(side_length: float, height: float, start_at_origin: bool = True):
        z = -abs(height)
        points = [
            [0.0, 0.0, z],
            [side_length, 0.0, z],
            [side_length, side_length, z],
            [0.0, side_length, z]
        ]
        if not start_at_origin:
            return points[1:] + [points[0]]
        return points

    @staticmethod
    def triangle(side_length: float, height: float, start_at_origin: bool = True):
        z = -abs(height)
        points = [
            [0.0, 0.0, z],
            [side_length, 0.0, z],
            [side_length / 2.0, side_length * math.sqrt(3) / 2.0, z]
        ]
        if not start_at_origin:
            return points[1:] + [points[0]]
        return points

    @staticmethod
    def custom_path(waypoints: list, height: float):
        z = -abs(height)
        return [[x, y, z] for x, y in waypoints]