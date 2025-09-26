# -*- coding: utf-8 -*-
"""
结果分析器
分析优化结果并生成报告
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta

class ResultAnalyzer:
    """结果分析器"""
    
    def __init__(self, optimizer, solution):
        """初始化分析器"""
        self.optimizer = optimizer
        self.solution = solution
        self.routes = self._parse_routes()
    
    def _parse_routes(self):
        """解析路径信息"""
        if not self.solution or 'routes' not in self.solution:
            return {}
        
        parsed_routes = {}
        
        for uav_idx, route_segments in self.solution['routes'].items():
            if len(route_segments) <= 1:  # 跳过没有实际路径的UAV
                continue
            
            # 按路径顺序排序
            sorted_route = self._sort_route(route_segments)
            
            # 解析路径详情
            route_details = []
            for i, (from_node, to_node) in enumerate(sorted_route):
                detail = self._get_route_detail(from_node, to_node, uav_idx, i)
                if detail:
                    route_details.append(detail)
            
            if route_details:
                parsed_routes[uav_idx] = route_details
        
        return parsed_routes
    
    def _sort_route(self, route_segments):
        """对路径段进行排序"""
        if not route_segments:
            return []
        
        # 找到起点（from_node = 0）
        sorted_route = []
        current_segments = route_segments.copy()
        
        # 找起点
        start_segment = None
        for segment in current_segments:
            if segment[0] == 0:
                start_segment = segment
                break
        
        if not start_segment:
            return route_segments  # 如果找不到起点，返回原始顺序
        
        sorted_route.append(start_segment)
        current_segments.remove(start_segment)
        current_node = start_segment[1]
        
        # 按顺序连接路径
        while current_segments and current_node != 2 * self.optimizer.N + 1:
            next_segment = None
            for segment in current_segments:
                if segment[0] == current_node:
                    next_segment = segment
                    break
            
            if next_segment:
                sorted_route.append(next_segment)
                current_segments.remove(next_segment)
                current_node = next_segment[1]
            else:
                break
        
        return sorted_route
    
    def _get_route_detail(self, from_node, to_node, uav_idx, sequence):
        """获取路径段详情"""
        uav_id = self.optimizer.uav_list[uav_idx - 1]
        uav_info = self.optimizer.uavs[uav_id]
        
        # 确定位置信息
        if from_node == 0:
            from_location = uav_info[1]  # 起始位置
            from_type = "起点"
            from_order = None
        elif from_node <= self.optimizer.N:
            order_id = self.optimizer.order_list[from_node - 1]
            from_location = self.optimizer.orders[order_id][3]  # 取货位置
            from_type = "取货"
            from_order = order_id
        else:
            order_id = self.optimizer.order_list[from_node - self.optimizer.N - 1]
            from_location = self.optimizer.orders[order_id][7]  # 送货位置
            from_type = "送货"
            from_order = order_id
        
        if to_node == 2 * self.optimizer.N + 1:
            to_location = uav_info[2]  # 结束位置
            to_type = "终点"
            to_order = None
        elif to_node <= self.optimizer.N:
            order_id = self.optimizer.order_list[to_node - 1]
            to_location = self.optimizer.orders[order_id][3]  # 取货位置
            to_type = "取货"
            to_order = order_id
        else:
            order_id = self.optimizer.order_list[to_node - self.optimizer.N - 1]
            to_location = self.optimizer.orders[order_id][7]  # 送货位置
            to_type = "送货"
            to_order = order_id
        
        # 计算距离和时间
        distance = self.optimizer.distance_matrix.get((from_location, to_location), 0)
        # 时间 = 距离(米) / 速度(km/h) * 3.6 = 时间(秒)
        travel_time = distance / uav_info[8] * 3.6  # 转换为秒
        
        # 获取到达时间（如果可用）
        arrival_time = None
        if hasattr(self.optimizer, 'a') and (to_node, uav_idx) in self.optimizer.a:
            arrival_time = self.optimizer.a[to_node, uav_idx].x
        
        return {
            'sequence': sequence,
            'uav_id': uav_id,
            'from_node': from_node,
            'to_node': to_node,
            'from_location': from_location,
            'to_location': to_location,
            'from_type': from_type,
            'to_type': to_type,
            'from_order': from_order,
            'to_order': to_order,
            'distance_m': distance,
            'travel_time_s': travel_time,
            'arrival_time_s': arrival_time
        }
    
    def generate_detailed_report(self, filename):
        """生成详细的Excel报告"""
        print(f"正在生成详细报告: {filename}")
        
        with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
            # 1. 路径详情表
            self._write_route_details(writer)
            
            # 2. UAV利用率表
            self._write_uav_utilization(writer)
            
            # 3. 订单分配表
            self._write_order_assignment(writer)
            
            # 4. 性能指标表
            self._write_performance_metrics(writer)
            
            # 5. 约束验证表
            self._write_constraint_validation(writer)
    
    def _write_route_details(self, writer):
        """写入路径详情"""
        route_data = []
        
        for uav_idx, route_details in self.routes.items():
            for detail in route_details:
                # 转换时间为可读格式
                if detail['arrival_time_s'] is not None:
                    arrival_time = self.optimizer.earliest_date + timedelta(seconds=detail['arrival_time_s'])
                    arrival_time_str = arrival_time.strftime('%Y-%m-%d %H:%M:%S')
                else:
                    arrival_time_str = "N/A"
                
                route_data.append({
                    'UAV_ID': detail['uav_id'],
                    '序号': detail['sequence'],
                    '起始位置': detail['from_location'],
                    '目标位置': detail['to_location'],
                    '起始类型': detail['from_type'],
                    '目标类型': detail['to_type'],
                    '相关订单': detail['to_order'] or detail['from_order'] or "无",
                    '距离(米)': round(detail['distance_m'], 2),
                    '飞行时间(分钟)': round(detail['travel_time_s'] / 60, 2),
                    '到达时间': arrival_time_str
                })
        
        if route_data:
            df = pd.DataFrame(route_data)
            df.to_excel(writer, sheet_name='路径详情', index=False)
    
    def _write_uav_utilization(self, writer):
        """写入UAV利用率"""
        uav_data = []
        
        for uav_id, uav_info in self.optimizer.uavs.items():
            uav_idx = uav_info[0]
            
            # 检查是否被使用
            is_used = uav_idx in self.routes and len(self.routes[uav_idx]) > 0
            
            if is_used:
                route_details = self.routes[uav_idx]
                total_distance = sum(detail['distance_m'] for detail in route_details)
                total_time = sum(detail['travel_time_s'] for detail in route_details)
                
                # 计算载重利用率
                carried_orders = set()
                for detail in route_details:
                    if detail['to_order']:
                        carried_orders.add(detail['to_order'])
                
                total_weight = sum(
                    self.optimizer.orders[order_id][2] 
                    for order_id in carried_orders
                )
                payload_utilization = total_weight / uav_info[9] * 100  # MaxPayload
                
            else:
                total_distance = 0
                total_time = 0
                payload_utilization = 0
                carried_orders = set()
            
            uav_data.append({
                'UAV_ID': uav_id,
                '是否使用': "是" if is_used else "否",
                '总飞行距离(km)': round(total_distance / 1000, 2),
                '总飞行时间(小时)': round(total_time / 3600, 2),
                '最大载重(kg)': uav_info[9],
                '实际载重(kg)': round(sum(self.optimizer.orders[order_id][2] for order_id in carried_orders), 2) if carried_orders else 0,
                '载重利用率(%)': round(payload_utilization, 2),
                '服务订单数': len(carried_orders),
                '噪声水平(dB)': uav_info[11]
            })
        
        df = pd.DataFrame(uav_data)
        df.to_excel(writer, sheet_name='UAV利用率', index=False)
    
    def _write_order_assignment(self, writer):
        """写入订单分配"""
        order_data = []
        
        for order_id, order_info in self.optimizer.orders.items():
            # 找到处理该订单的UAV
            assigned_uav = None
            for uav_idx, route_details in self.routes.items():
                for detail in route_details:
                    if detail['to_order'] == order_id or detail['from_order'] == order_id:
                        assigned_uav = detail['uav_id']
                        break
                if assigned_uav:
                    break
            
            order_data.append({
                '订单ID': order_id,
                '货物重量(kg)': order_info[2],
                '取货地点': order_info[3],
                '送货地点': order_info[7],
                '货物类型': order_info[11],
                '分配UAV': assigned_uav or "未分配",
                '取货时间窗': f"{self._format_time(order_info[5])} - {self._format_time(order_info[6])}",
                '送货时间窗': f"{self._format_time(order_info[9])} - {self._format_time(order_info[10])}"
            })
        
        df = pd.DataFrame(order_data)
        df.to_excel(writer, sheet_name='订单分配', index=False)
    
    def _write_performance_metrics(self, writer):
        """写入性能指标"""
        metrics = self._calculate_performance_metrics()
        
        metrics_data = [
            {'指标': '总时间（目标函数）', '值': f"{metrics['total_cost']:.2f}", '单位': '秒'},
            {'指标': '总飞行距离', '值': f"{metrics['total_distance']:.2f}", '单位': 'km'},
            {'指标': '总飞行时间', '值': f"{metrics['total_time']:.2f}", '单位': '小时'},
            {'指标': '使用UAV数量', '值': str(metrics['used_uavs']), '单位': '架'},
            {'指标': '服务订单数量', '值': str(metrics['served_orders']), '单位': '个'},
            {'指标': '平均载重利用率', '值': f"{metrics['avg_payload_utilization']:.2f}", '单位': '%'},
            {'指标': '订单完成率', '值': f"{metrics['order_completion_rate']:.2f}", '单位': '%'}
        ]
        
        df = pd.DataFrame(metrics_data)
        df.to_excel(writer, sheet_name='性能指标', index=False)
    
    def _write_constraint_validation(self, writer):
        """写入约束验证结果"""
        is_valid, violations = self.validate_solution()
        
        validation_data = [
            {'约束类型': '解的可行性', '状态': '通过' if is_valid else '违反', '详情': '所有约束满足' if is_valid else f'违反{len(violations)}个约束'}
        ]
        
        if violations:
            for violation in violations:
                validation_data.append({
                    '约束类型': violation['type'],
                    '状态': '违反',
                    '详情': violation['description']
                })
        
        df = pd.DataFrame(validation_data)
        df.to_excel(writer, sheet_name='约束验证', index=False)
    
    def _format_time(self, seconds):
        """格式化时间"""
        if seconds is None:
            return "N/A"
        time = self.optimizer.earliest_date + timedelta(seconds=seconds)
        return time.strftime('%H:%M')
    
    def _calculate_performance_metrics(self):
        """计算性能指标"""
        total_cost = self.solution.get('objective', 0)
        total_distance = 0
        total_time = 0
        used_uavs = len(self.routes)
        served_orders = set()
        total_payload_utilization = 0
        
        for uav_idx, route_details in self.routes.items():
            for detail in route_details:
                total_distance += detail['distance_m']
                total_time += detail['travel_time_s']
                if detail['to_order']:
                    served_orders.add(detail['to_order'])
        
        # 计算平均载重利用率
        if used_uavs > 0:
            for uav_idx in self.routes.keys():
                uav_id = self.optimizer.uav_list[uav_idx - 1]
                max_payload = self.optimizer.uavs[uav_id][9]
                
                carried_orders = set()
                for detail in self.routes[uav_idx]:
                    if detail['to_order']:
                        carried_orders.add(detail['to_order'])
                
                if carried_orders:
                    total_weight = sum(
                        self.optimizer.orders[order_id][2] 
                        for order_id in carried_orders
                    )
                    total_payload_utilization += (total_weight / max_payload) * 100
            
            avg_payload_utilization = total_payload_utilization / used_uavs
        else:
            avg_payload_utilization = 0
        
        order_completion_rate = (len(served_orders) / len(self.optimizer.orders)) * 100
        
        return {
            'total_cost': total_cost,
            'total_distance': total_distance / 1000,  # 转换为km
            'total_time': total_time / 3600,  # 转换为小时
            'used_uavs': used_uavs,
            'served_orders': len(served_orders),
            'avg_payload_utilization': avg_payload_utilization,
            'order_completion_rate': order_completion_rate
        }
    
    def print_summary(self):
        """打印结果摘要"""
        metrics = self._calculate_performance_metrics()
        
        print("\n" + "=" * 50)
        print("优化结果摘要")
        print("=" * 50)
        print(f"总时间（目标函数）: {metrics['total_cost']:.2f} 秒")
        print(f"总飞行距离: {metrics['total_distance']:.2f} km")
        print(f"总飞行时间: {metrics['total_time']:.2f} 小时")
        print(f"使用UAV数量: {metrics['used_uavs']} 架")
        print(f"服务订单数量: {metrics['served_orders']} 个")
        print(f"平均载重利用率: {metrics['avg_payload_utilization']:.2f}%")
        print(f"订单完成率: {metrics['order_completion_rate']:.2f}%")
        print("=" * 50)
    
    def validate_solution(self):
        """验证解的可行性"""
        violations = []
        
        # 检查每个订单是否都被服务
        served_orders = set()
        for route_details in self.routes.values():
            for detail in route_details:
                if detail['to_order']:
                    served_orders.add(detail['to_order'])
        
        unserved_orders = set(self.optimizer.orders.keys()) - served_orders
        if unserved_orders:
            violations.append({
                'type': '订单服务约束',
                'description': f'未服务订单: {list(unserved_orders)}'
            })
        
        # 检查载重约束
        for uav_idx, route_details in self.routes.items():
            uav_id = self.optimizer.uav_list[uav_idx - 1]
            max_payload = self.optimizer.uavs[uav_id][9]
            
            carried_orders = set()
            for detail in route_details:
                if detail['to_order']:
                    carried_orders.add(detail['to_order'])
            
            total_weight = sum(
                self.optimizer.orders[order_id][2] 
                for order_id in carried_orders
            )
            
            if total_weight > max_payload:
                violations.append({
                    'type': '载重约束',
                    'description': f'UAV {uav_id} 超载: {total_weight:.2f}kg > {max_payload:.2f}kg'
                })
        
        return len(violations) == 0, violations
