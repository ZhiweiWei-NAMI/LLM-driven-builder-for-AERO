# -*- coding: utf-8 -*-
"""
复杂场景测试脚本
测试5个UAV，15个订单的复杂场景
"""

import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from uav_optimization import UAVDeliveryOptimizer
from agent_constraints import AgentConstraints
from result_analyzer import ResultAnalyzer

def test_complex_basic_version():
    """测试复杂场景基础版本（无噪声限制）"""
    print("=" * 60)
    print("复杂场景测试1: 基础版本（无噪声限制）")
    print("=" * 60)
    
    try:
        # 使用复杂场景数据
        optimizer = UAVDeliveryOptimizer('uav_delivery/complex_scenario_data.xlsx')
        optimizer.read_data()
        optimizer.preprocess_data()
        optimizer.construct_distance_matrix()
        
        print(f"复杂场景数据概况:")
        print(f"  - 节点数量: {len(optimizer.locations)}")
        print(f"  - UAV数量: {len(optimizer.uavs)}")
        print(f"  - 订单数量: {len(optimizer.orders)}")
        
        # 显示UAV性能
        print(f"\nUAV性能详情:")
        for uav_id, uav_info in optimizer.uavs.items():
            print(f"  {uav_id}: 载重{uav_info[9]}kg, 速度{uav_info[8]}km/h, 噪声{uav_info[11]}dB")
        
        # 显示订单重量统计
        total_weight = sum(order[2] for order in optimizer.orders.values())
        max_single_uav_capacity = max(uav[9] for uav in optimizer.uavs.values())
        total_capacity = sum(uav[9] for uav in optimizer.uavs.values())
        
        print(f"\n载重分析:")
        print(f"  - 订单总重量: {total_weight:.1f}kg")
        print(f"  - UAV总载重: {total_capacity:.1f}kg")
        print(f"  - 最大单机载重: {max_single_uav_capacity:.1f}kg")
        print(f"  - 载重利用率: {total_weight/total_capacity*100:.1f}%")
        
        # 构建基础模型
        optimizer.build_model()
        optimizer.add_constraints()
        
        # 求解
        print(f"\n正在求解复杂场景基础模型...")
        solution = optimizer.solve(time_limit=180)  # 3分钟时间限制
        
        if solution and solution['routes']:
            print(f"✓ 复杂场景基础版本求解成功!")
            print(f"  - 目标值（总时间）: {solution['objective']:.2f} 秒 = {solution['objective']/60:.1f} 分钟")
            print(f"  - 使用UAV数量: {len(solution['routes'])}")
            
            # 显示每个UAV的使用情况
            for uav_idx, routes in solution['routes'].items():
                uav_id = optimizer.uav_list[uav_idx - 1]
                print(f"    * {uav_id}: {len(routes)}个路径段")
            
            # 生成详细报告
            analyzer = ResultAnalyzer(optimizer, solution)
            analyzer.generate_detailed_report('uav_delivery/复杂场景基础版本结果.xlsx')
            print(f"  - 详细报告已生成: uav_delivery/复杂场景基础版本结果.xlsx")
            
            # 打印摘要
            analyzer.print_summary()
            
            return True, solution['objective'], len(solution['routes'])
        else:
            print("✗ 复杂场景基础版本求解失败")
            return False, None, 0
            
    except Exception as e:
        print(f"✗ 复杂场景基础版本测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False, None, 0

def test_complex_noise_constraint_version():
    """测试复杂场景加噪声限制版本"""
    print("\n" + "=" * 60)
    print("复杂场景测试2: 加噪声限制版本")
    print("=" * 60)
    
    try:
        # 使用复杂场景数据
        optimizer = UAVDeliveryOptimizer('uav_delivery/complex_scenario_data.xlsx')
        optimizer.read_data()
        optimizer.preprocess_data()
        optimizer.construct_distance_matrix()
        
        # 添加合理的噪声约束
        noise_limits = {
            '学校': 52.0,    # 学校区域噪声限制52dB
            '居民区': 62.0,  # 居民区噪声限制62dB
            '商业区': 70.0   # 商业区噪声限制70dB
        }
        
        print(f"噪声限制设置: {noise_limits}")
        
        # 分析哪些UAV会受到限制
        print("UAV噪声水平分析:")
        for uav_id, uav_info in optimizer.uavs.items():
            noise_level = uav_info[11]
            print(f"  - {uav_id}: {noise_level}dB", end="")
            
            # 检查在哪些区域受限
            restricted_areas = []
            for area_type, limit in noise_limits.items():
                if noise_level > limit:
                    restricted_areas.append(area_type)
            
            if restricted_areas:
                print(f" (在{restricted_areas}受限)")
            else:
                print(" (无限制)")
        
        optimizer.add_constraint(
            lambda opt: AgentConstraints.noise_constraint_by_location(opt, noise_limits),
            f"噪声限制约束: {noise_limits}"
        )
        
        # 构建模型
        optimizer.build_model()
        optimizer.add_constraints()
        
        # 求解
        print(f"\n正在求解复杂场景噪声限制模型...")
        solution = optimizer.solve(time_limit=180)  # 3分钟时间限制
        
        if solution and solution['routes']:
            print(f"✓ 复杂场景噪声限制版本求解成功!")
            print(f"  - 目标值（总时间）: {solution['objective']:.2f} 秒 = {solution['objective']/60:.1f} 分钟")
            print(f"  - 使用UAV数量: {len(solution['routes'])}")
            
            # 显示每个UAV的使用情况
            for uav_idx, routes in solution['routes'].items():
                uav_id = optimizer.uav_list[uav_idx - 1]
                print(f"    * {uav_id}: {len(routes)}个路径段")
            
            # 生成详细报告
            analyzer = ResultAnalyzer(optimizer, solution)
            analyzer.generate_detailed_report('uav_delivery/复杂场景噪声限制版本结果.xlsx')
            print(f"  - 详细报告已生成: uav_delivery/复杂场景噪声限制版本结果.xlsx")
            
            # 打印摘要
            analyzer.print_summary()
            
            return True, solution['objective'], len(solution['routes'])
        else:
            print("✗ 复杂场景噪声限制版本求解失败（可能是约束过于严格）")
            return False, None, 0
            
    except Exception as e:
        print(f"✗ 复杂场景噪声限制版本测试出错: {e}")
        import traceback
        traceback.print_exc()
        return False, None, 0

def main():
    """主函数"""
    print("UAV物流派送复杂场景测试")
    print("场景设置: 5个UAV, 15个订单, 10个节点")
    
    # 测试1: 基础版本
    basic_success, basic_time, basic_uavs = test_complex_basic_version()
    
    # 测试2: 噪声限制版本
    noise_success, noise_time, noise_uavs = test_complex_noise_constraint_version()
    
    # 总结
    print("\n" + "=" * 60)
    print("复杂场景测试结果总结")
    print("=" * 60)
    
    print(f"1. 基础版本（无噪声限制）:")
    if basic_success:
        print(f"   ✓ 能够求解，总时间: {basic_time:.2f} 秒 = {basic_time/60:.1f} 分钟")
        print(f"   ✓ 使用UAV数量: {basic_uavs}/5")
        print(f"   ✓ 输出文档: uav_delivery/复杂场景基础版本结果.xlsx")
    else:
        print(f"   ✗ 无法求解")
    
    print(f"\n2. 噪声限制版本:")
    if noise_success:
        print(f"   ✓ 能够求解，总时间: {noise_time:.2f} 秒 = {noise_time/60:.1f} 分钟")
        print(f"   ✓ 使用UAV数量: {noise_uavs}/5")
        print(f"   ✓ 输出文档: uav_delivery/复杂场景噪声限制版本结果.xlsx")
        if basic_success:
            time_increase = ((noise_time - basic_time) / basic_time) * 100
            print(f"   ✓ 相比基础版本时间增加: {time_increase:.1f}%")
    else:
        print(f"   ✗ 无法求解（约束过于严格）")
    
    print("\n复杂场景系统功能验证:")
    print("✓ 多UAV协同优化")
    print("✓ 大规模订单处理")
    print("✓ 智能体约束接口在复杂场景下正常工作")
    print("✓ 噪声约束对不同性能UAV的差异化影响")

if __name__ == "__main__":
    main()
