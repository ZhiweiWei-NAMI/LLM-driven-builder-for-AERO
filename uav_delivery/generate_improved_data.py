# -*- coding: utf-8 -*-
"""
生成改进的复杂场景数据
增加低噪声UAV确保噪声约束下有可行解
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime, timedelta

def generate_improved_scenario():
    """生成改进的复杂场景数据"""
    
    # 设置随机种子
    random.seed(123)
    np.random.seed(123)
    
    # 1. 生成节点数据（10个节点）
    locations_data = []
    
    # 基础坐标（上海市区）
    base_lat = 31.2304
    base_lng = 121.4737
    
    # 节点类型分布
    node_types = ['居民区', '商业区', '学校', '居民区', '商业区', 
                  '居民区', '学校', '居民区', '商业区', '居民区']
    
    for i in range(1, 11):
        lat = base_lat + random.uniform(-0.05, 0.05)
        lng = base_lng + random.uniform(-0.05, 0.05)
        
        locations_data.append({
            'LocationID': f'L{i}',
            'Latitude': lat,
            'Longitude': lng,
            'NodeType': node_types[i-1]
        })
    
    # 2. 生成8个UAV数据（增加低噪声备用UAV）
    uavs_data = [
        # 低噪声UAV（适合学校和居民区）
        {
            'UAVID': 'UAV1', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 50.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 25.0, 'MaxPayload': 8.0, 'CostPerKm': 2.0, 'NoiseLevel': 45.0
        },
        {
            'UAVID': 'UAV2', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 60.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 30.0, 'MaxPayload': 10.0, 'CostPerKm': 2.5, 'NoiseLevel': 48.0
        },
        {
            'UAVID': 'UAV3', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 55.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 28.0, 'MaxPayload': 9.0, 'CostPerKm': 2.2, 'NoiseLevel': 47.0
        },
        {
            'UAVID': 'UAV4', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 65.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 32.0, 'MaxPayload': 11.0, 'CostPerKm': 2.8, 'NoiseLevel': 51.0
        },
        # 中等噪声UAV
        {
            'UAVID': 'UAV5', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 70.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 35.0, 'MaxPayload': 12.0, 'CostPerKm': 3.0, 'NoiseLevel': 55.0
        },
        {
            'UAVID': 'UAV6', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 80.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 40.0, 'MaxPayload': 15.0, 'CostPerKm': 3.5, 'NoiseLevel': 60.0
        },
        # 高性能但高噪声UAV（仅适合商业区）
        {
            'UAVID': 'UAV7', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 100.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 45.0, 'MaxPayload': 20.0, 'CostPerKm': 4.0, 'NoiseLevel': 65.0
        },
        {
            'UAVID': 'UAV8', 'StartLocation': 'L1', 'EndLocation': 'L1',
            'StartTime': datetime(2024, 1, 1, 8, 0), 'EndTime': datetime(2024, 1, 1, 18, 0),
            'MaxDistance': 90.0, 'MaxTime': 8.0, 'ServiceType': 'all',
            'MaxSpeed': 42.0, 'MaxPayload': 18.0, 'CostPerKm': 3.8, 'NoiseLevel': 63.0
        }
    ]
    
    # 3. 生成15个订单（分布在不同时间段）
    orders_data = []
    cargo_types = ['food', 'medicine', 'electronics', 'documents']
    
    # 早上时段订单（8:00-10:00）
    for i in range(1, 6):
        pickup_loc = f'L{random.randint(2, 10)}'
        delivery_loc = f'L{random.randint(2, 10)}'
        while delivery_loc == pickup_loc:
            delivery_loc = f'L{random.randint(2, 10)}'
        
        weight = round(random.uniform(1.0, 6.0), 1)
        cargo_type = random.choice(cargo_types)
        
        pickup_start = datetime(2024, 1, 1, 8, 30) + timedelta(minutes=random.randint(0, 90))
        pickup_end = pickup_start + timedelta(hours=1)
        delivery_start = pickup_start + timedelta(minutes=30)
        delivery_end = pickup_end + timedelta(hours=1)
        
        orders_data.append({
            'OrderID': f'O{i}',
            'CargoType': cargo_type,
            'Weight': weight,
            'PickupLocation': pickup_loc,
            'PickupServiceTime': random.randint(2, 4),
            'PickupStartTime': pickup_start,
            'PickupEndTime': pickup_end,
            'DeliveryLocation': delivery_loc,
            'DeliveryServiceTime': random.randint(2, 4),
            'DeliveryStartTime': delivery_start,
            'DeliveryEndTime': delivery_end
        })
    
    # 中午时段订单（10:00-14:00）
    for i in range(6, 11):
        pickup_loc = f'L{random.randint(2, 10)}'
        delivery_loc = f'L{random.randint(2, 10)}'
        while delivery_loc == pickup_loc:
            delivery_loc = f'L{random.randint(2, 10)}'
        
        weight = round(random.uniform(2.0, 8.0), 1)
        cargo_type = random.choice(cargo_types)
        
        pickup_start = datetime(2024, 1, 1, 10, 0) + timedelta(minutes=random.randint(0, 240))
        pickup_end = pickup_start + timedelta(hours=1)
        delivery_start = pickup_start + timedelta(minutes=30)
        delivery_end = pickup_end + timedelta(hours=1)
        
        orders_data.append({
            'OrderID': f'O{i}',
            'CargoType': cargo_type,
            'Weight': weight,
            'PickupLocation': pickup_loc,
            'PickupServiceTime': random.randint(2, 5),
            'PickupStartTime': pickup_start,
            'PickupEndTime': pickup_end,
            'DeliveryLocation': delivery_loc,
            'DeliveryServiceTime': random.randint(2, 5),
            'DeliveryStartTime': delivery_start,
            'DeliveryEndTime': delivery_end
        })
    
    # 下午时段订单（14:00-17:00）
    for i in range(11, 16):
        pickup_loc = f'L{random.randint(2, 10)}'
        delivery_loc = f'L{random.randint(2, 10)}'
        while delivery_loc == pickup_loc:
            delivery_loc = f'L{random.randint(2, 10)}'
        
        weight = round(random.uniform(1.5, 10.0), 1)
        cargo_type = random.choice(cargo_types)
        
        pickup_start = datetime(2024, 1, 1, 14, 0) + timedelta(minutes=random.randint(0, 180))
        pickup_end = pickup_start + timedelta(hours=1)
        delivery_start = pickup_start + timedelta(minutes=30)
        delivery_end = pickup_end + timedelta(hours=1)
        
        orders_data.append({
            'OrderID': f'O{i}',
            'CargoType': cargo_type,
            'Weight': weight,
            'PickupLocation': pickup_loc,
            'PickupServiceTime': random.randint(2, 5),
            'PickupStartTime': pickup_start,
            'PickupEndTime': pickup_end,
            'DeliveryLocation': delivery_loc,
            'DeliveryServiceTime': random.randint(2, 5),
            'DeliveryStartTime': delivery_start,
            'DeliveryEndTime': delivery_end
        })
    
    return locations_data, uavs_data, orders_data

def save_improved_data():
    """保存改进的复杂场景数据"""
    locations_data, uavs_data, orders_data = generate_improved_scenario()
    
    filename = 'uav_delivery/improved_scenario_data.xlsx'
    with pd.ExcelWriter(filename, engine='xlsxwriter') as writer:
        pd.DataFrame(locations_data).to_excel(writer, sheet_name='Locations', index=False)
        pd.DataFrame(uavs_data).to_excel(writer, sheet_name='UAVs', index=False)
        pd.DataFrame(orders_data).to_excel(writer, sheet_name='Orders', index=False)
    
    print(f"改进的复杂场景数据已保存到 {filename}")
    print(f"节点数量: {len(locations_data)}")
    print(f"UAV数量: {len(uavs_data)}")
    print(f"订单数量: {len(orders_data)}")
    
    # 打印UAV噪声分析
    print("\nUAV噪声水平分析:")
    low_noise = [uav for uav in uavs_data if uav['NoiseLevel'] <= 52]
    medium_noise = [uav for uav in uavs_data if 52 < uav['NoiseLevel'] <= 62]
    high_noise = [uav for uav in uavs_data if uav['NoiseLevel'] > 62]
    
    print(f"  低噪声UAV (≤52dB): {len(low_noise)}架 - 可进入学校和居民区")
    for uav in low_noise:
        print(f"    {uav['UAVID']}: {uav['NoiseLevel']}dB, 载重{uav['MaxPayload']}kg")
    
    print(f"  中等噪声UAV (52-62dB): {len(medium_noise)}架 - 可进入居民区和商业区")
    for uav in medium_noise:
        print(f"    {uav['UAVID']}: {uav['NoiseLevel']}dB, 载重{uav['MaxPayload']}kg")
    
    print(f"  高噪声UAV (>62dB): {len(high_noise)}架 - 仅可进入商业区")
    for uav in high_noise:
        print(f"    {uav['UAVID']}: {uav['NoiseLevel']}dB, 载重{uav['MaxPayload']}kg")
    
    # 载重分析
    total_weight = sum(order['Weight'] for order in orders_data)
    total_capacity = sum(uav['MaxPayload'] for uav in uavs_data)
    low_noise_capacity = sum(uav['MaxPayload'] for uav in low_noise)
    
    print(f"\n载重分析:")
    print(f"  订单总重量: {total_weight:.1f}kg")
    print(f"  UAV总载重: {total_capacity:.1f}kg")
    print(f"  低噪声UAV总载重: {low_noise_capacity:.1f}kg")
    print(f"  低噪声载重覆盖率: {low_noise_capacity/total_weight*100:.1f}%")

if __name__ == "__main__":
    save_improved_data()
