# -*- coding: utf-8 -*-
"""
UAV Delivery Trajectory Visualization Script
Displays trajectories and path information using different markers based on UAV noise levels
"""

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
from datetime import datetime
import seaborn as sns

# Set font for academic style
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif']
plt.rcParams['font.size'] = 10
plt.rcParams['axes.unicode_minus'] = False

class UAVVisualization:
    def __init__(self):
        """Initialize visualization class"""
        self.location_data = None
        self.uav_data = None
        self.basic_result = None
        self.noise_result = None

        # Define noise level markers and colors
        self.noise_markers = {
            'low': {'marker': 'o', 'color': '#2E8B57', 'label': '<55dB (Low Noise)', 'size': 80},
            'medium': {'marker': 's', 'color': '#FF8C00', 'label': '55-60dB (Medium Noise)', 'size': 80},
            'high': {'marker': '^', 'color': '#DC143C', 'label': '61-70dB (High Noise)', 'size': 80}
        }

        # Define location type colors and markers for better distinction
        self.location_styles = {
            '居民区': {'color': '#FF6B6B', 'marker': 'o', 'size': 100},
            '商业区': {'color': '#4ECDC4', 'marker': 's', 'size': 100},
            '学校': {'color': '#45B7D1', 'marker': '^', 'size': 100},
            '医院': {'color': '#96CEB4', 'marker': 'P', 'size': 100},
            '工业区': {'color': '#FFEAA7', 'marker': 'D', 'size': 100},
            '其他': {'color': '#DDA0DD', 'marker': 'v', 'size': 100},
            # English equivalents
            'Residential': {'color': '#FF6B6B', 'marker': 'o', 'size': 100},
            'Commercial': {'color': '#4ECDC4', 'marker': 's', 'size': 100},
            'School': {'color': '#45B7D1', 'marker': '^', 'size': 100},
            'Hospital': {'color': '#96CEB4', 'marker': 'P', 'size': 100},
            'Industrial': {'color': '#FFEAA7', 'marker': 'D', 'size': 100},
            'Other': {'color': '#DDA0DD', 'marker': 'v', 'size': 100}
        }

        # Define UAV line styles for better distinction
        self.uav_line_styles = [
            {'linestyle': '-', 'linewidth': 2.5},      # solid
            {'linestyle': '--', 'linewidth': 2.5},     # dashed
            {'linestyle': '-.', 'linewidth': 2.5},     # dash-dot
            {'linestyle': ':', 'linewidth': 3.0},      # dotted (thicker for visibility)
            {'linestyle': '-', 'linewidth': 3.5},      # thick solid
            {'linestyle': '--', 'linewidth': 3.5},     # thick dashed
            {'linestyle': '-.', 'linewidth': 3.5},     # thick dash-dot
            {'linestyle': ':', 'linewidth': 4.0},      # thick dotted
        ]
    
    def load_data(self):
        """Load all data files"""
        try:
            # Load location information
            self.location_data = pd.read_excel('improved_scenario_data.xlsx')
            print(f"Loaded location data: {len(self.location_data)} locations")

            # Load UAV information
            self.uav_data = pd.read_excel('improved_scenario_data.xlsx', sheet_name='UAVs')
            print(f"Loaded UAV data: {len(self.uav_data)} UAVs")

            # Load solution results
            self.basic_result = pd.read_excel('基础版本求解结果_最短时间.xlsx')
            self.noise_result = pd.read_excel('噪声限制版本求解结果_最短时间.xlsx')
            print(f"Loaded basic version results: {len(self.basic_result)} records")
            print(f"Loaded noise-constrained version results: {len(self.noise_result)} records")

            return True
        except Exception as e:
            print(f"Data loading failed: {e}")
            return False
    
    def classify_noise_level(self, noise_level):
        """Classify noise level"""
        if noise_level < 55:
            return 'low'
        elif 55 <= noise_level <= 60:
            return 'medium'
        else:
            return 'high'

    def get_location_info(self, location_id):
        """Get location information"""
        location = self.location_data[self.location_data['LocationID'] == location_id]
        if not location.empty:
            return location.iloc[0]
        return None
    
    def get_uav_model(self, uav_id):
        """Get UAV model information"""
        uav_info = self.uav_data[self.uav_data['UAVID'] == uav_id]
        if not uav_info.empty:
            # Try to get model from UAV data, fallback to generic naming
            if 'Model' in uav_info.columns:
                return uav_info.iloc[0]['Model']
            elif 'Type' in uav_info.columns:
                return uav_info.iloc[0]['Type']
            else:
                # Generate model name based on noise level
                noise_level = uav_info.iloc[0]['NoiseLevel']
                if noise_level < 55:
                    return 'Quiet-UAV'
                elif noise_level <= 60:
                    return 'Standard-UAV'
                else:
                    return 'Heavy-UAV'
        return 'Unknown-UAV'

    def translate_node_type(self, node_type):
        """Translate Chinese node types to English"""
        translation_map = {
            '居民区': 'Residential',
            '商业区': 'Commercial',
            '学校': 'School',
            '医院': 'Hospital',
            '工业区': 'Industrial',
            '其他': 'Other'
        }
        return translation_map.get(node_type, node_type)

    def plot_trajectory(self, result_data, title, ax, show_uav_labels=True):
        """Plot single trajectory figure"""
        # Get all involved UAVs
        uav_ids = result_data['UAV_ID'].unique()

        # Calculate total flight time for this version
        total_flight_time = result_data['飞行时间(分钟)'].sum()

        # Plot trajectories for each UAV
        for i, uav_id in enumerate(uav_ids):
            uav_routes = result_data[result_data['UAV_ID'] == uav_id].sort_values('序号')

            # Get UAV noise level
            uav_info = self.uav_data[self.uav_data['UAVID'] == uav_id]
            if uav_info.empty:
                continue

            noise_level = uav_info.iloc[0]['NoiseLevel']
            noise_category = self.classify_noise_level(noise_level)
            marker_info = self.noise_markers[noise_category]

            # Get UAV model for academic labeling
            uav_model = self.get_uav_model(uav_id)

            # Get line style for this UAV
            line_style = self.uav_line_styles[i % len(self.uav_line_styles)]

            # Get trajectory coordinates
            lats, lons = [], []

            for _, route in uav_routes.iterrows():
                start_loc = self.get_location_info(route['起始位置'])
                end_loc = self.get_location_info(route['目标位置'])

                if start_loc is not None:
                    if not lats or (lats[-1] != start_loc['Latitude'] or lons[-1] != start_loc['Longitude']):
                        lats.append(start_loc['Latitude'])
                        lons.append(start_loc['Longitude'])

                if end_loc is not None:
                    lats.append(end_loc['Latitude'])
                    lons.append(end_loc['Longitude'])

            # Plot trajectory lines with different line styles
            if len(lats) > 1:
                if show_uav_labels:
                    label = f"{uav_model} ({noise_level:.0f}dB)"
                else:
                    label = f"{uav_model}"

                ax.plot(lons, lats,
                       linestyle=line_style['linestyle'],
                       linewidth=line_style['linewidth'],
                       color=marker_info['color'],
                       alpha=0.8,
                       label=label)

        # Plot all locations with different shapes for each type
        for _, location in self.location_data.iterrows():
            node_type = location['NodeType']
            style = self.location_styles.get(node_type, self.location_styles.get('其他',
                                           {'color': '#DDA0DD', 'marker': 'v', 'size': 100}))

            ax.scatter(location['Longitude'], location['Latitude'],
                      marker=style['marker'], s=style['size'], color=style['color'], alpha=0.8,
                      edgecolors='black', linewidth=1.2, zorder=5)

            # Add location labels (academic style - only ID)
            ax.annotate(f"{location['LocationID']}",
                       (location['Longitude'], location['Latitude']),
                       xytext=(3, 3), textcoords='offset points',
                       fontsize=9, ha='left', va='bottom', weight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='gray'))

        # Add total flight time to title
        title_with_time = f"{title}\nTotal Flight Time: {total_flight_time:.1f} min"
        ax.set_title(title_with_time, fontsize=12, fontweight='bold', pad=15)
        ax.set_xlabel('Longitude (°)', fontsize=11)
        ax.set_ylabel('Latitude (°)', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')

        # Create UAV legend in upper right corner (only UAV trajectories)
        uav_legend = ax.legend(loc='upper right', fontsize=8, title='UAV Types',
                              framealpha=0.9, fancybox=True, shadow=True)

        # Create separate location type legend elements (only for existing types in data)
        location_legend_elements = []
        unique_node_types = self.location_data['NodeType'].unique()
        # Filter out unwanted types and only show main categories
        main_types = ['居民区', '商业区', '学校', '医院']  # Only show these main types
        for node_type in unique_node_types:
            if node_type in main_types:  # Only include main types
                style = self.location_styles.get(node_type, self.location_styles.get('其他',
                                               {'color': '#DDA0DD', 'marker': 'v', 'size': 100}))
                # Translate node types to English
                english_type = self.translate_node_type(node_type)
                location_legend_elements.append(
                    plt.Line2D([0], [0], marker=style['marker'], color='w',
                              markerfacecolor=style['color'], markersize=10, alpha=0.8,
                              markeredgecolor='black', markeredgewidth=1.2, label=english_type)
                )

        # Add location legend in lower right corner (separate from UAV legend)
        if location_legend_elements:  # Only add if there are elements
            location_legend = ax.legend(handles=location_legend_elements,
                                       loc='lower right', fontsize=8, title='Location Types',
                                       framealpha=0.9, fancybox=True, shadow=True)
            # Add both legends to the plot
            ax.add_artist(uav_legend)

    def create_trajectory_visualization(self):
        """Create dedicated trajectory visualization with three subplots"""
        if not self.load_data():
            return

        # Create figure with three subplots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

        # Subplot 1: Basic version (no noise constraints)
        self.plot_trajectory(self.basic_result, 'Basic Version\n(No Noise Constraints)', ax1, show_uav_labels=True)

        # Subplot 2: Noise-constrained version
        self.plot_trajectory(self.noise_result, 'Noise-Constrained Version\n(With Noise Limits)', ax2, show_uav_labels=True)

        # Subplot 3: Comparison
        self.plot_trajectory_comparison_academic(ax3)

        plt.tight_layout()
        plt.savefig('uav_trajectory_comparison.png', dpi=300, bbox_inches='tight', facecolor='white')
        plt.show()

        print("Trajectory visualization completed! Saved as 'uav_trajectory_comparison.png'")

    def plot_trajectory_comparison_academic(self, ax):
        """Plot academic-style trajectory comparison"""
        # Calculate total flight times for both versions
        basic_total_time = self.basic_result['飞行时间(分钟)'].sum()
        noise_total_time = self.noise_result['飞行时间(分钟)'].sum()

        # Plot all locations first with different shapes for each type
        for _, location in self.location_data.iterrows():
            node_type = location['NodeType']
            style = self.location_styles.get(node_type, self.location_styles.get('其他',
                                           {'color': '#DDA0DD', 'marker': 'v', 'size': 100}))

            ax.scatter(location['Longitude'], location['Latitude'],
                      marker=style['marker'], s=style['size'], color=style['color'], alpha=0.8,
                      edgecolors='black', linewidth=1.2, zorder=5)

            # Add location labels
            ax.annotate(f"{location['LocationID']}",
                       (location['Longitude'], location['Latitude']),
                       xytext=(3, 3), textcoords='offset points',
                       fontsize=9, ha='left', va='bottom', weight='bold',
                       bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='gray'))

        # Plot basic version trajectories with distinct line styles
        basic_uavs = self.basic_result['UAV_ID'].unique()
        for i, uav_id in enumerate(basic_uavs):
            uav_routes = self.basic_result[self.basic_result['UAV_ID'] == uav_id].sort_values('序号')
            lats, lons = self.get_trajectory_coords(uav_routes)
            uav_model = self.get_uav_model(uav_id)

            # Get line style for this UAV
            line_style = self.uav_line_styles[i % len(self.uav_line_styles)]

            if len(lats) > 1:
                color = plt.cm.Set1(i % 9)  # Use colormap for distinct colors
                ax.plot(lons, lats,
                       linestyle='--',  # Always dashed for basic version
                       linewidth=line_style['linewidth'],
                       color=color, alpha=0.7,
                       label=f'{uav_model} (Basic)', zorder=3)

        # Plot noise-constrained version trajectories with distinct line styles
        noise_uavs = self.noise_result['UAV_ID'].unique()
        for i, uav_id in enumerate(noise_uavs):
            uav_routes = self.noise_result[self.noise_result['UAV_ID'] == uav_id].sort_values('序号')
            lats, lons = self.get_trajectory_coords(uav_routes)
            uav_model = self.get_uav_model(uav_id)

            # Get line style for this UAV
            line_style = self.uav_line_styles[i % len(self.uav_line_styles)]

            if len(lats) > 1:
                color = plt.cm.Set1(i % 9)  # Use same colormap for consistency
                ax.plot(lons, lats,
                       linestyle='-',  # Always solid for noise-constrained version
                       linewidth=line_style['linewidth'],
                       color=color, alpha=0.9,
                       label=f'{uav_model} (Noise-Constrained)', zorder=4)

        # Add flight time comparison to title
        title_with_times = (f'Trajectory Comparison\n'
                           f'Basic: {basic_total_time:.1f} min vs '
                           f'Noise-Constrained: {noise_total_time:.1f} min')
        ax.set_title(title_with_times, fontsize=12, fontweight='bold', pad=15)
        ax.set_xlabel('Longitude (°)', fontsize=11)
        ax.set_ylabel('Latitude (°)', fontsize=11)
        ax.grid(True, alpha=0.3, linestyle='--')

        # Create UAV legend in upper right corner (only UAV trajectories)
        uav_legend = ax.legend(loc='upper right', fontsize=7, title='UAV Trajectories',
                              framealpha=0.9, fancybox=True, shadow=True)

        # Create separate location type legend elements (only for existing types in data)
        location_legend_elements = []
        unique_node_types = self.location_data['NodeType'].unique()
        # Filter out unwanted types and only show main categories
        main_types = ['居民区', '商业区', '学校', '医院']  # Only show these main types
        for node_type in unique_node_types:
            if node_type in main_types:  # Only include main types
                style = self.location_styles.get(node_type, self.location_styles.get('其他',
                                               {'color': '#DDA0DD', 'marker': 'v', 'size': 100}))
                english_type = self.translate_node_type(node_type)
                location_legend_elements.append(
                    plt.Line2D([0], [0], marker=style['marker'], color='w',
                              markerfacecolor=style['color'], markersize=10, alpha=0.8,
                              markeredgecolor='black', markeredgewidth=1.2, label=english_type)
                )

        # Add location legend in lower right corner (separate from UAV legend)
        if location_legend_elements:  # Only add if there are elements
            location_legend = ax.legend(handles=location_legend_elements,
                                       loc='lower right', fontsize=7, title='Location Types',
                                       framealpha=0.9, fancybox=True, shadow=True)
            # Add both legends to the plot
            ax.add_artist(uav_legend)

    def create_comprehensive_visualization(self):
        """创建综合可视化图表"""
        if not self.load_data():
            return

        # 创建图表
        fig = plt.figure(figsize=(20, 15))

        # 子图1: 基础版本轨迹
        ax1 = plt.subplot(2, 3, 1)
        self.plot_trajectory(self.basic_result, '基础版本求解轨迹', ax1)

        # 子图2: 噪声限制版本轨迹
        ax2 = plt.subplot(2, 3, 2)
        self.plot_trajectory(self.noise_result, '噪声限制版本求解轨迹', ax2)

        # 子图3: 轨迹对比图
        ax3 = plt.subplot(2, 3, 3)
        self.plot_trajectory_comparison(ax3)

        # 子图4: UAV噪声等级分布
        ax4 = plt.subplot(2, 3, 4)
        self.plot_noise_distribution(ax4)

        # 子图5: 飞行时间对比
        ax5 = plt.subplot(2, 3, 5)
        self.plot_flight_time_comparison(ax5)

        # 子图6: 性能指标对比
        ax6 = plt.subplot(2, 3, 6)
        self.plot_performance_metrics(ax6)

        plt.tight_layout()
        plt.savefig('uav_delivery_visualization.png', dpi=300, bbox_inches='tight')
        plt.show()

    def plot_trajectory_comparison(self, ax):
        """Plot trajectory comparison figure (legacy method)"""
        # Plot all locations
        for _, location in self.location_data.iterrows():
            node_type = location['NodeType']
            color = self.location_colors.get(node_type, self.location_colors.get('其他', '#DDA0DD'))

            ax.scatter(location['Longitude'], location['Latitude'],
                      marker='D', s=120, color=color, alpha=0.7,
                      edgecolors='black', linewidth=1.5)

            # Add location labels
            ax.annotate(f"{location['LocationID']}",
                       (location['Longitude'], location['Latitude']),
                       xytext=(5, 5), textcoords='offset points',
                       fontsize=10, ha='left', va='bottom',
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Plot basic version trajectories (dashed lines)
        for uav_id in self.basic_result['UAV_ID'].unique():
            uav_routes = self.basic_result[self.basic_result['UAV_ID'] == uav_id].sort_values('序号')
            lats, lons = self.get_trajectory_coords(uav_routes)
            uav_model = self.get_uav_model(uav_id)
            if len(lats) > 1:
                ax.plot(lons, lats, '--', color='blue', alpha=0.6, linewidth=2, label=f'Basic-{uav_model}')

        # Plot noise-constrained version trajectories (solid lines)
        for uav_id in self.noise_result['UAV_ID'].unique():
            uav_routes = self.noise_result[self.noise_result['UAV_ID'] == uav_id].sort_values('序号')
            lats, lons = self.get_trajectory_coords(uav_routes)
            uav_model = self.get_uav_model(uav_id)
            if len(lats) > 1:
                ax.plot(lons, lats, '-', color='red', alpha=0.8, linewidth=2, label=f'Noise-Constrained-{uav_model}')

        ax.set_title('Trajectory Comparison', fontsize=14, fontweight='bold')
        ax.set_xlabel('Longitude (°)', fontsize=12)
        ax.set_ylabel('Latitude (°)', fontsize=12)
        ax.grid(True, alpha=0.3)
        ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)

    def get_trajectory_coords(self, uav_routes):
        """Get trajectory coordinates"""
        lats, lons = [], []
        for _, route in uav_routes.iterrows():
            start_loc = self.get_location_info(route['起始位置'])
            end_loc = self.get_location_info(route['目标位置'])

            if start_loc is not None:
                if not lats or (lats[-1] != start_loc['Latitude'] or lons[-1] != start_loc['Longitude']):
                    lats.append(start_loc['Latitude'])
                    lons.append(start_loc['Longitude'])

            if end_loc is not None:
                lats.append(end_loc['Latitude'])
                lons.append(end_loc['Longitude'])
        return lats, lons

    def plot_noise_distribution(self, ax):
        """绘制噪声等级分布"""
        noise_levels = self.uav_data['NoiseLevel']
        noise_categories = [self.classify_noise_level(nl) for nl in noise_levels]
        category_counts = pd.Series(noise_categories).value_counts()

        colors = [self.noise_markers[cat]['color'] for cat in category_counts.index]
        labels = [self.noise_markers[cat]['label'] for cat in category_counts.index]

        bars = ax.bar(labels, category_counts.values, color=colors, alpha=0.7)
        ax.set_title('UAV噪声等级分布', fontsize=14, fontweight='bold')
        ax.set_ylabel('UAV数量', fontsize=12)

        # 添加数值标签
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}', ha='center', va='bottom')

    def plot_flight_time_comparison(self, ax):
        """绘制飞行时间对比"""
        # 计算每个版本的总飞行时间
        basic_time = self.basic_result.groupby('UAV_ID')['飞行时间(分钟)'].sum()
        noise_time = self.noise_result.groupby('UAV_ID')['飞行时间(分钟)'].sum()

        # 创建对比数据
        all_uavs = set(basic_time.index) | set(noise_time.index)
        basic_values = [basic_time.get(uav, 0) for uav in sorted(all_uavs)]
        noise_values = [noise_time.get(uav, 0) for uav in sorted(all_uavs)]

        x = np.arange(len(all_uavs))
        width = 0.35

        bars1 = ax.bar(x - width/2, basic_values, width, label='基础版本', alpha=0.7, color='skyblue')
        bars2 = ax.bar(x + width/2, noise_values, width, label='噪声限制版本', alpha=0.7, color='lightcoral')

        ax.set_title('UAV飞行时间对比', fontsize=14, fontweight='bold')
        ax.set_xlabel('UAV ID', fontsize=12)
        ax.set_ylabel('总飞行时间 (分钟)', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(sorted(all_uavs))
        ax.legend()

        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                if height > 0:
                    ax.text(bar.get_x() + bar.get_width()/2., height,
                           f'{height:.1f}', ha='center', va='bottom', fontsize=8)

    def plot_performance_metrics(self, ax):
        """绘制性能指标对比"""
        # 计算性能指标
        basic_total_distance = self.basic_result['距离(米)'].sum()
        noise_total_distance = self.noise_result['距离(米)'].sum()
        basic_total_time = self.basic_result['飞行时间(分钟)'].sum()
        noise_total_time = self.noise_result['飞行时间(分钟)'].sum()

        metrics = ['总距离 (km)', '总时间 (min)', 'UAV数量']
        basic_values = [basic_total_distance/1000, basic_total_time, len(self.basic_result['UAV_ID'].unique())]
        noise_values = [noise_total_distance/1000, noise_total_time, len(self.noise_result['UAV_ID'].unique())]

        x = np.arange(len(metrics))
        width = 0.35

        bars1 = ax.bar(x - width/2, basic_values, width, label='基础版本', alpha=0.7, color='lightgreen')
        bars2 = ax.bar(x + width/2, noise_values, width, label='噪声限制版本', alpha=0.7, color='orange')

        ax.set_title('整体性能指标对比', fontsize=14, fontweight='bold')
        ax.set_ylabel('数值', fontsize=12)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics)
        ax.legend()

        # 添加数值标签
        for bars in [bars1, bars2]:
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.1f}', ha='center', va='bottom', fontsize=8)
    
    def create_detailed_route_info(self):
        """创建详细的路径信息表"""
        print("\n=== 详细路径信息 ===")
        
        for version_name, result_data in [('基础版本', self.basic_result), ('噪声限制版本', self.noise_result)]:
            print(f"\n{version_name}:")
            print("-" * 50)
            
            for uav_id in result_data['UAV_ID'].unique():
                uav_routes = result_data[result_data['UAV_ID'] == uav_id].sort_values('序号')
                uav_info = self.uav_data[self.uav_data['UAVID'] == uav_id].iloc[0]
                
                print(f"\n{uav_id} (噪声等级: {uav_info['NoiseLevel']}dB):")
                total_distance = uav_routes['距离(米)'].sum()
                total_time = uav_routes['飞行时间(分钟)'].sum()
                
                print(f"  总距离: {total_distance:.2f}米")
                print(f"  总飞行时间: {total_time:.2f}分钟")
                print("  路径详情:")
                
                for _, route in uav_routes.iterrows():
                    start_info = self.get_location_info(route['起始位置'])
                    end_info = self.get_location_info(route['目标位置'])
                    
                    print(f"    {route['起始位置']}({start_info['NodeType'] if start_info is not None else 'Unknown'}) -> "
                          f"{route['目标位置']}({end_info['NodeType'] if end_info is not None else 'Unknown'}) "
                          f"[{route['距离(米)']:.1f}m, {route['飞行时间(分钟)']:.1f}min]")

if __name__ == "__main__":
    # Create visualization object
    visualizer = UAVVisualization()

    # Generate trajectory visualization (main focus)
    visualizer.create_trajectory_visualization()

    # Generate comprehensive visualization (optional)
    # visualizer.create_comprehensive_visualization()

    # Output detailed route information
    # visualizer.create_detailed_route_info()

    print("\nVisualization completed! Trajectory comparison saved as 'uav_trajectory_comparison.png'")
