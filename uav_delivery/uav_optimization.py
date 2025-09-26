# -*- coding: utf-8 -*-
"""
UAV Logistics Delivery Optimization Model
Based on PDPTW problem, considering UAV payload, speed, noise and other constraints
"""

from gurobipy import *
import pandas as pd
import math
import datetime
from collections import OrderedDict

class UAVDeliveryOptimizer:
    def __init__(self, data_file):
        """Initialize optimizer"""
        self.data_file = data_file
        self.locations = OrderedDict()
        self.uavs = OrderedDict()
        self.orders = OrderedDict()
        self.distance_matrix = {}
        self.additional_constraints = []  # Store additional constraints added by agents

    def read_data(self):
        """Read Excel data"""
        print("Reading data...")

        # Read location data
        locations_df = pd.read_excel(self.data_file, sheet_name='Locations')
        count = 1
        for _, row in locations_df.iterrows():
            self.locations[row['LocationID']] = [
                count, row['Latitude'], row['Longitude'], row['NodeType']
            ]
            count += 1

        # Read UAV data
        uavs_df = pd.read_excel(self.data_file, sheet_name='UAVs')
        count = 1
        earliest_date = None
        
        for _, row in uavs_df.iterrows():
            start_time = pd.to_datetime(row['StartTime'])
            end_time = pd.to_datetime(row['EndTime'])
            
            if earliest_date is None:
                earliest_date = start_time
            else:
                if start_time < earliest_date:
                    earliest_date = start_time
                if end_time < earliest_date:
                    earliest_date = end_time
            
            self.uavs[row['UAVID']] = [
                count, row['StartLocation'], row['EndLocation'],
                start_time, end_time, row['MaxDistance'], row['MaxTime'],
                row['ServiceType'], row['MaxSpeed'], row['MaxPayload'],
                row['CostPerKm'], row['NoiseLevel']
            ]
            count += 1
        
        # 读取订单数据
        orders_df = pd.read_excel(self.data_file, sheet_name='Orders')
        count = 1
        
        for _, row in orders_df.iterrows():
            pickup_start = pd.to_datetime(row['PickupStartTime'])
            pickup_end = pd.to_datetime(row['PickupEndTime'])
            delivery_start = pd.to_datetime(row['DeliveryStartTime'])
            delivery_end = pd.to_datetime(row['DeliveryEndTime'])
            
            self.orders[row['OrderID']] = [
                count, [], row['Weight'], row['PickupLocation'],
                row['PickupServiceTime'], pickup_start, pickup_end,
                row['DeliveryLocation'], row['DeliveryServiceTime'],
                delivery_start, delivery_end, row['CargoType']
            ]
            count += 1
        
        self.earliest_date = earliest_date
        return earliest_date
    
    def preprocess_data(self):
        """预处理时间数据"""
        print("正在预处理数据...")
        
        # 处理UAV时间
        for uav_id in self.uavs.keys():
            self.uavs[uav_id][3] = (self.uavs[uav_id][3] - self.earliest_date).total_seconds()
            self.uavs[uav_id][4] = (self.uavs[uav_id][4] - self.earliest_date).total_seconds()
        
        # 处理订单时间
        for order_id in self.orders.keys():
            order = self.orders[order_id]
            order[5] = max(0, (order[5] - self.earliest_date).total_seconds())
            order[6] = max(0, (order[6] - self.earliest_date).total_seconds())
            order[9] = max(0, (order[9] - self.earliest_date).total_seconds())
            order[10] = max(0, (order[10] - self.earliest_date).total_seconds())
            
            # 确定可服务该订单的UAV
            compatible_uavs = []
            for uav_id in self.uavs.keys():
                # 检查载重能力
                if self.uavs[uav_id][9] >= order[2]:  # MaxPayload >= Weight
                    compatible_uavs.append(uav_id)
            order[1] = compatible_uavs
    
    def calculate_distance(self, lng1, lat1, lng2, lat2):
        """计算两点间的球面距离（米）"""
        RADIUS = 6378137
        PI = math.pi
        return 2 * RADIUS * math.asin(math.sqrt(
            pow(math.sin(PI * (lat1 - lat2) / 360), 2) +
            math.cos(PI * lat1 / 180) * math.cos(PI * lat2 / 180) *
            pow(math.sin(PI * (lng1 - lng2) / 360), 2)
        ))
    
    def construct_distance_matrix(self):
        """构建距离矩阵"""
        print("正在构建距离矩阵...")
        
        for loc1 in self.locations.keys():
            for loc2 in self.locations.keys():
                self.distance_matrix[loc1, loc2] = self.calculate_distance(
                    self.locations[loc1][2], self.locations[loc1][1],
                    self.locations[loc2][2], self.locations[loc2][1]
                )
    
    def add_constraint(self, constraint_func, description=""):
        """添加额外约束的接口"""
        self.additional_constraints.append({
            'function': constraint_func,
            'description': description
        })
        print(f"已添加约束: {description}")
    
    def build_model(self):
        """构建优化模型"""
        print("正在构建优化模型...")
        
        # 初始化变量索引
        xindex = {}  # 路径变量
        qindex = {}  # 载重变量
        windex = {}  # 等待时间变量
        aindex = {}  # 到达时间变量
        
        time_matrix = {}  # 时间矩阵
        xobjcof = {}     # 目标函数系数
        
        N = len(self.orders)
        order_list = list(self.orders.keys())
        uav_list = list(self.uavs.keys())
        
        # 构建变量索引和系数
        for uav_id in self.uavs.keys():
            uav_idx = self.uavs[uav_id][0]
            
            # 为每个节点创建变量
            for i in range(1, 2*N + 1):
                if i <= N and uav_id in self.orders[order_list[i-1]][1]:
                    aindex[i, uav_idx] = 0
                    qindex[i, uav_idx] = self.uavs[uav_id][9]  # MaxPayload
                    windex[i, uav_idx] = 0
                if i > N and uav_id in self.orders[order_list[i-N-1]][1]:
                    aindex[i, uav_idx] = 0
                    qindex[i, uav_idx] = self.uavs[uav_id][9]
                    windex[i, uav_idx] = 0
                
                # 构建路径变量和系数
                for j in range(1, 2*N + 1):
                    if i != j:
                        if self._is_valid_path(i, j, uav_id, N, order_list):
                            distance = self._get_path_distance(i, j, N, order_list)
                            xindex[i, j, uav_idx] = distance
                            # 修改目标函数为最短时间（秒）
                            # 时间 = 距离(米) / 速度(km/h) / 1000 * 3600 = 距离(米) / 速度(km/h) * 3.6
                            travel_time = distance / self.uavs[uav_id][8] * 3.6  # 飞行时间（秒）
                            xobjcof[i, j, uav_idx] = travel_time  # 目标函数系数改为时间
                            time_matrix[i, j, uav_idx] = travel_time
            
            # 起点和终点
            aindex[0, uav_idx] = 0
            qindex[0, uav_idx] = self.uavs[uav_id][9]
            windex[0, uav_idx] = 0
            
            aindex[2*N+1, uav_idx] = 0
            qindex[2*N+1, uav_idx] = self.uavs[uav_id][9]
            windex[2*N+1, uav_idx] = 0
            
            # 起点到终点的直接路径
            start_loc = self.uavs[uav_id][1]
            end_loc = self.uavs[uav_id][2]
            distance = self.distance_matrix[start_loc, end_loc]
            travel_time = distance / self.uavs[uav_id][8] * 3.6
            xindex[0, 2*N+1, uav_idx] = distance
            xobjcof[0, 2*N+1, uav_idx] = travel_time  # 目标函数改为时间
            time_matrix[0, 2*N+1, uav_idx] = travel_time
            
            # 起点到各取货点
            for i in range(1, N+1):
                if uav_id in self.orders[order_list[i-1]][1]:
                    pickup_loc = self.orders[order_list[i-1]][3]
                    distance = self.distance_matrix[start_loc, pickup_loc]
                    travel_time = distance / self.uavs[uav_id][8] * 3.6
                    xindex[0, i, uav_idx] = distance
                    xobjcof[0, i, uav_idx] = travel_time  # 目标函数改为时间
                    time_matrix[0, i, uav_idx] = travel_time
            
            # 各送货点到终点
            for i in range(N+1, 2*N+1):
                if uav_id in self.orders[order_list[i-N-1]][1]:
                    delivery_loc = self.orders[order_list[i-N-1]][7]
                    distance = self.distance_matrix[delivery_loc, end_loc]
                    travel_time = distance / self.uavs[uav_id][8] * 3.6
                    xindex[i, 2*N+1, uav_idx] = distance
                    xobjcof[i, 2*N+1, uav_idx] = travel_time  # 目标函数改为时间
                    time_matrix[i, 2*N+1, uav_idx] = travel_time
        
        # 创建Gurobi模型
        self.model = Model("UAV_Delivery")
        
        # 创建变量
        self.x = self.model.addVars(xobjcof.keys(), obj=xobjcof, vtype=GRB.BINARY, name='x')
        self.a = self.model.addVars(aindex.keys(), vtype=GRB.CONTINUOUS, name='a')
        self.q = self.model.addVars(qindex.keys(), vtype=GRB.CONTINUOUS, name='q')
        self.w = self.model.addVars(windex.keys(), vtype=GRB.CONTINUOUS, name='w')
        
        # 存储索引以供约束使用
        self.xindex = xindex
        self.qindex = qindex
        self.aindex = aindex
        self.windex = windex
        self.time_matrix = time_matrix
        self.N = N
        self.order_list = order_list
        self.uav_list = uav_list
        
        return True

    def _is_valid_path(self, i, j, uav_id, N, order_list):
        """检查路径是否有效"""
        # 检查UAV是否能服务这些订单
        if i <= N and uav_id not in self.orders[order_list[i-1]][1]:
            return False
        if j <= N and uav_id not in self.orders[order_list[j-1]][1]:
            return False
        if i > N and uav_id not in self.orders[order_list[i-N-1]][1]:
            return False
        if j > N and uav_id not in self.orders[order_list[j-N-1]][1]:
            return False
        return True

    def _get_path_distance(self, i, j, N, order_list):
        """获取路径距离"""
        if i <= N and j <= N:
            # 取货点到取货点
            loc1 = self.orders[order_list[i-1]][3]
            loc2 = self.orders[order_list[j-1]][3]
        elif i <= N and j > N:
            # 取货点到送货点
            loc1 = self.orders[order_list[i-1]][3]
            loc2 = self.orders[order_list[j-N-1]][7]
        elif i > N and j <= N:
            # 送货点到取货点
            loc1 = self.orders[order_list[i-N-1]][7]
            loc2 = self.orders[order_list[j-1]][3]
        else:
            # 送货点到送货点
            loc1 = self.orders[order_list[i-N-1]][7]
            loc2 = self.orders[order_list[j-N-1]][7]

        return self.distance_matrix[loc1, loc2]

    def add_constraints(self):
        """添加所有约束"""
        print("正在添加约束...")

        N = self.N

        # (1) 每个订单都必须被服务
        for i in range(1, N + 1):
            self.model.addConstr(self.x.sum(i, '*', '*') == 1)

        # (2) 取货和送货必须由同一架UAV完成
        for i in self.aindex.keys():
            if i[0] >= 1 and i[0] <= N:
                self.model.addConstr(
                    self.x.sum(i[0], '*', i[1]) == self.x.sum(i[0] + N, '*', i[1])
                )

        # (3) 流平衡约束
        for uav_id in self.uavs.keys():
            uav_idx = self.uavs[uav_id][0]
            # 起点
            self.model.addConstr(self.x.sum(0, '*', uav_idx) == 1)
            # 终点
            self.model.addConstr(self.x.sum('*', 2*N+1, uav_idx) == 1)
            # 中间节点
            for i in range(1, 2*N + 1):
                self.model.addConstr(
                    self.x.sum(i, '*', uav_idx) == self.x.sum('*', i, uav_idx)
                )

        # (4) 载重约束
        for i in self.xindex.keys():
            uav_id = self.uav_list[i[2]-1]
            max_payload = self.uavs[uav_id][9]

            if i[0] == 0:  # 从起点出发
                self.model.addConstr(
                    self.q[i[1], i[2]] >= self.q[i[0], i[2]] +
                    2*max_payload*self.x[i] - 2*max_payload
                )
            elif i[0] <= N:  # 从取货点出发
                weight = self.orders[self.order_list[i[0]-1]][2]
                self.model.addConstr(
                    self.q[i[1], i[2]] >= self.q[i[0], i[2]] +
                    2*max_payload*self.x[i] + weight - 2*max_payload
                )
            else:  # 从送货点出发
                weight = self.orders[self.order_list[i[0]-N-1]][2]
                self.model.addConstr(
                    self.q[i[1], i[2]] >= self.q[i[0], i[2]] +
                    2*max_payload*self.x[i] - weight - 2*max_payload
                )

        # (5) 最大载重约束
        for i in self.qindex.keys():
            self.model.addConstr(self.q[i] <= self.qindex[i])

        # (6) 时间约束
        for i in self.xindex.keys():
            uav_id = self.uav_list[i[2]-1]
            max_time = self.uavs[uav_id][4]  # 最大服务时间

            if i[0] == 0:  # 从起点出发
                self.model.addConstr(
                    self.a[i[1], i[2]] >= self.a[i[0], i[2]] + self.w[i[0], i[2]] +
                    2*max_time*self.x[i] - 2*max_time + self.time_matrix[i]
                )
            elif i[0] <= N:  # 从取货点出发
                service_time = self.orders[self.order_list[i[0]-1]][4] * 60  # 转换为秒
                self.model.addConstr(
                    self.a[i[1], i[2]] >= self.a[i[0], i[2]] + self.w[i[0], i[2]] +
                    service_time + 2*max_time*self.x[i] - 2*max_time + self.time_matrix[i]
                )
            else:  # 从送货点出发
                service_time = self.orders[self.order_list[i[0]-N-1]][8] * 60  # 转换为秒
                self.model.addConstr(
                    self.a[i[1], i[2]] >= self.a[i[0], i[2]] + self.w[i[0], i[2]] +
                    service_time + 2*max_time*self.x[i] - 2*max_time + self.time_matrix[i]
                )

        # (7) 时间窗约束
        for i in self.aindex.keys():
            if i[0] == 0 or i[0] == 2*N + 1:  # UAV时间窗
                uav_id = self.uav_list[i[1]-1]
                self.model.addConstr(self.a[i] + self.w[i] >= self.uavs[uav_id][3])
                self.model.addConstr(self.a[i] + self.w[i] <= self.uavs[uav_id][4])
            elif i[0] <= N:  # 取货时间窗
                order = self.orders[self.order_list[i[0]-1]]
                self.model.addConstr(self.a[i] + self.w[i] >= order[5])
                self.model.addConstr(self.a[i] + self.w[i] <= order[6])
            else:  # 送货时间窗
                order = self.orders[self.order_list[i[0]-N-1]]
                self.model.addConstr(self.a[i] + self.w[i] >= order[9])
                self.model.addConstr(self.a[i] + self.w[i] <= order[10])

        # (8) 最大飞行距离约束
        for uav_id in self.uavs.keys():
            uav_idx = self.uavs[uav_id][0]
            max_distance = self.uavs[uav_id][5]  # MaxDistance (km)
            self.model.addConstr(
                0.001 * self.x.prod(self.xindex, '*', '*', uav_idx) <= max_distance
            )

        # (9) 最大飞行时间约束
        for uav_id in self.uavs.keys():
            uav_idx = self.uavs[uav_id][0]
            max_time = self.uavs[uav_id][6] * 3600  # MaxTime (转换为秒)
            self.model.addConstr(
                self.a[2*N+1, uav_idx] - self.a[0, uav_idx] <= max_time
            )

        # (10) 先取货后送货约束
        for i in self.aindex.keys():
            if i[0] >= 1 and i[0] <= N:
                order = self.orders[self.order_list[i[0]-1]]
                service_time = order[4] * 60  # 取货服务时间
                travel_time = self.time_matrix.get((i[0], i[0]+N, i[1]), 0)
                self.model.addConstr(
                    self.a[i] + self.w[i] + service_time + travel_time <=
                    self.a[i[0]+N, i[1]]
                )

        # 添加智能体定义的额外约束
        for constraint in self.additional_constraints:
            constraint['function'](self)
            print(f"已应用约束: {constraint['description']}")

    def solve(self, time_limit=600):
        """求解模型"""
        print("正在求解模型...")

        self.model.params.TimeLimit = time_limit
        self.model.write('uav_delivery/uav_delivery.lp')
        self.model.optimize()

        if self.model.status == GRB.OPTIMAL:
            print("找到最优解!")
            return self._extract_solution()
        elif self.model.status == GRB.TIME_LIMIT:
            print("达到时间限制，返回当前最优解")
            return self._extract_solution()
        else:
            print("未找到可行解")
            return None

    def _extract_solution(self):
        """提取求解结果"""
        solution = {
            'routes': {},
            'objective': 0,
            'status': self.model.status
        }

        # 检查是否有可行解
        if self.model.status == GRB.OPTIMAL or self.model.status == GRB.TIME_LIMIT:
            try:
                solution['objective'] = self.model.objVal
            except:
                solution['objective'] = 0

            # 提取路径信息
            for i in self.xindex.keys():
                try:
                    if self.x[i].x > 0.5:
                        uav_idx = i[2]
                        if uav_idx not in solution['routes']:
                            solution['routes'][uav_idx] = []
                        solution['routes'][uav_idx].append((i[0], i[1]))
                except:
                    continue

        return solution
