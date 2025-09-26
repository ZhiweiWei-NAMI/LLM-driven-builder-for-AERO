# -*- coding: utf-8 -*-
"""
UAV物流派送数据生成脚本
生成包含节点信息、UAV信息和订单信息的Excel文件
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_uav_delivery_data():
    """生成UAV物流派送的测试数据"""
    
    # 设置随机种子以确保结果可重现
    random.seed(42)
    np.random.seed(42)
    
    # 1. 生成节点数据（Locations）
    locations_data = []
    
    # 基础坐标范围（上海市区）
    base_lat = 31.2304
    base_lng = 121.4737
    
    # 节点类型
    node_types = ['居民区', '商业区', '学校']
    
    # 生成15个节点
    for i in range(1, 16):
        # 随机生成坐标（在基础坐标附近）
        lat = base_lat + random.uniform(-0.1, 0.1)
        lng = base_lng + random.uniform(-0.1, 0.1)
        
        # 随机分配节点类型
        node_type = random.choice(node_types)
        
        locations_data.append({
            'LocationID': f'L{i}',
            'Latitude': lat,
            'Longitude': lng,
            'NodeType': node_type
        })
    
    # 2. 生成UAV数据（Vehicles）
    uavs_data = []
    
    # UAV基本参数
    uav_configs = [
        {'type': 'Light', 'max_payload': 5.0, 'max_speed': 15.0, 'noise_level': 45.0, 'max_distance': 50.0, 'max_time': 4.0},
        {'type': 'Medium', 'max_payload': 10.0, 'max_speed': 20.0, 'noise_level': 55.0, 'max_distance': 80.0, 'max_time': 6.0},
        {'type': 'Heavy', 'max_payload': 20.0, 'max_speed': 25.0, 'noise_level': 65.0, 'max_distance': 100.0, 'max_time': 8.0}
    ]
    
    # 生成5架UAV
    for i in range(1, 6):
        config = random.choice(uav_configs)
        
        # 服务时间窗（早上7点到晚上8点）
        start_time = datetime(2024, 1, 1, 7, 0, 0)
        end_time = datetime(2024, 1, 1, 20, 0, 0)
        
        uavs_data.append({
            'UAVID': f'UAV{i}',
            'StartLocation': 'L1',  # 所有UAV从L1出发
            'EndLocation': 'L1',    # 所有UAV回到L1
            'StartTime': start_time,
            'EndTime': end_time,
            'MaxDistance': config['max_distance'],
            'MaxTime': config['max_time'],
            'ServiceType': 'all',   # 可服务所有类型订单
            'MaxSpeed': config['max_speed'],
            'MaxPayload': config['max_payload'],
            'CostPerKm': 2.0,
            'NoiseLevel': config['noise_level']
        })
    
    # 3. 生成订单数据（Orders）
    orders_data = []
    
    # 货物类型
    cargo_types = ['food', 'medicine', 'electronics', 'documents']
    
    # 生成12个订单
    for i in range(1, 13):
        # 随机选择取货和送货地点（不能相同）
        pickup_loc = f'L{random.randint(2, 15)}'
        delivery_loc = f'L{random.randint(2, 15)}'
        while delivery_loc == pickup_loc:
            delivery_loc = f'L{random.randint(2, 15)}'
        
        # 随机生成货物重量
        weight = round(random.uniform(0.5, 15.0), 1)
        
        # 随机选择货物类型
        cargo_type = random.choice(cargo_types)
        
        # 时间窗设置
        pickup_start = datetime(2024, 1, 1, 8, 0, 0) + timedelta(hours=random.randint(0, 8))
        pickup_end = pickup_start + timedelta(hours=random.randint(2, 6))
        delivery_start = pickup_start + timedelta(hours=1)
        delivery_end = pickup_end + timedelta(hours=2)
        
        # 服务时间（分钟）
        pickup_service_time = random.randint(2, 5)
        delivery_service_time = random.randint(2, 5)
        
        orders_data.append({
            'OrderID': f'O{i}',
            'CargoType': cargo_type,
            'Weight': weight,
            'PickupLocation': pickup_loc,
            'PickupServiceTime': pickup_service_time,
            'PickupStartTime': pickup_start,
            'PickupEndTime': pickup_end,
            'DeliveryLocation': delivery_loc,
            'DeliveryServiceTime': delivery_service_time,
            'DeliveryStartTime': delivery_start,
            'DeliveryEndTime': delivery_end
        })
    
    return locations_data, uavs_data, orders_data

def save_to_excel(locations_data, uavs_data, orders_data, filename='uav_delivery_data.xlsx'):
    """将数据保存到Excel文件"""
    
    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
        # 保存节点数据
        locations_df = pd.DataFrame(locations_data)
        locations_df.to_excel(writer, sheet_name='Locations', index=False)
        
        # 保存UAV数据
        uavs_df = pd.DataFrame(uavs_data)
        uavs_df.to_excel(writer, sheet_name='UAVs', index=False)
        
        # 保存订单数据
        orders_df = pd.DataFrame(orders_data)
        orders_df.to_excel(writer, sheet_name='Orders', index=False)
    
    print(f"数据已保存到 {filename}")
    print(f"节点数量: {len(locations_data)}")
    print(f"UAV数量: {len(uavs_data)}")
    print(f"订单数量: {len(orders_data)}")

if __name__ == "__main__":
    # 生成数据
    locations_data, uavs_data, orders_data = generate_uav_delivery_data()
    
    # 保存到Excel文件
    save_to_excel(locations_data, uavs_data, orders_data, 'uav_delivery/uav_delivery_data.xlsx')
    
    # 打印部分数据预览
    print("\n节点数据预览:")
    for i, loc in enumerate(locations_data[:3]):
        print(f"  {loc}")
    
    print("\nUAV数据预览:")
    for i, uav in enumerate(uavs_data[:2]):
        print(f"  {uav}")
    
    print("\n订单数据预览:")
    for i, order in enumerate(orders_data[:3]):
        print(f"  {order}")
