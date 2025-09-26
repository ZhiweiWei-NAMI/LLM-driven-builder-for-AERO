# -*- coding: utf-8 -*-
"""
Intelligent Agent Constraint Interface
Allows intelligent agents to dynamically add new constraint conditions
"""

from gurobipy import *

class AgentConstraints:
    """Intelligent Agent Constraint Manager"""

    @staticmethod
    def noise_constraint_by_location(optimizer, location_noise_limits):
        """
        Limit noise levels based on location type

        Args:
            optimizer: UAVDeliveryOptimizer instance
            location_noise_limits: Dictionary in format {'node_type': max_noise_level}
                Example: {'School': 50.0, 'Residential': 55.0, 'Commercial': 65.0}
        """
        print(f"Adding noise constraint: {location_noise_limits}")

        # Add noise constraints for each location and UAV combination
        for i in optimizer.xindex.keys():
            uav_idx = i[2]
            uav_id = optimizer.uav_list[uav_idx - 1]
            uav_noise = optimizer.uavs[uav_id][11]  # NoiseLevel

            # Determine the location that the current path passes through
            if i[0] == 0:  # Starting point
                location = optimizer.uavs[uav_id][1]
            elif i[0] <= optimizer.N:  # Pickup point
                location = optimizer.orders[optimizer.order_list[i[0]-1]][3]
            elif i[0] == 2*optimizer.N + 1:  # End point
                location = optimizer.uavs[uav_id][2]
            else:  # Delivery point
                location = optimizer.orders[optimizer.order_list[i[0]-optimizer.N-1]][7]

            # Get location type
            location_type = optimizer.locations[location][3]

            # If this location type has noise restrictions
            if location_type in location_noise_limits:
                max_noise = location_noise_limits[location_type]
                if uav_noise > max_noise:
                    # Add constraint: if UAV noise exceeds limit, cannot pass through this location
                    optimizer.model.addConstr(optimizer.x[i] == 0)

    @staticmethod
    def time_based_noise_constraint(optimizer, quiet_hours, max_noise_in_quiet_hours):
        """
        Limit noise levels during specific time periods

        Args:
            optimizer: UAVDeliveryOptimizer instance
            quiet_hours: Quiet time periods in format [(start_hour, end_hour), ...]
                Example: [(22, 6), (12, 14)]  # 22:00-6:00 and 12:00-14:00
            max_noise_in_quiet_hours: Maximum noise level during quiet hours
        """
        print(f"Adding time-based noise constraint: quiet hours {quiet_hours}, max noise {max_noise_in_quiet_hours}dB")

        # Convert quiet hours to seconds
        quiet_periods_seconds = []
        for start_hour, end_hour in quiet_hours:
            start_seconds = start_hour * 3600
            if end_hour < start_hour:  # Cross-day case
                end_seconds = (24 + end_hour) * 3600
            else:
                end_seconds = end_hour * 3600
            quiet_periods_seconds.append((start_seconds, end_seconds))

        # Add noise constraints for each arrival time
        for i in optimizer.aindex.keys():
            uav_idx = i[1]
            uav_id = optimizer.uav_list[uav_idx - 1]
            uav_noise = optimizer.uavs[uav_id][11]  # NoiseLevel

            if uav_noise > max_noise_in_quiet_hours:
                # Add constraints for each quiet time period
                for start_time, end_time in quiet_periods_seconds:
                    # If arrival time is within quiet hours, not allowed
                    # Use big-M method for linearization
                    M = 86400  # Seconds in a day

                    # Create binary variable to indicate if within quiet hours
                    in_quiet_period = optimizer.model.addVar(vtype=GRB.BINARY,
                                                            name=f'quiet_{i[0]}_{i[1]}_{start_time}')

                    # If within quiet hours, then in_quiet_period = 1
                    optimizer.model.addConstr(
                        optimizer.a[i] >= start_time - M * (1 - in_quiet_period)
                    )
                    optimizer.model.addConstr(
                        optimizer.a[i] <= end_time + M * (1 - in_quiet_period)
                    )

                    # If within quiet hours, no paths can pass through this point
                    for j in optimizer.xindex.keys():
                        if j[0] == i[0] and j[2] == i[1]:  # Paths departing from this point
                            optimizer.model.addConstr(
                                optimizer.x[j] <= 1 - in_quiet_period
                            )
                        if j[1] == i[0] and j[2] == i[1]:  # Paths arriving at this point
                            optimizer.model.addConstr(
                                optimizer.x[j] <= 1 - in_quiet_period
                            )

    @staticmethod
    def payload_efficiency_constraint(optimizer, min_efficiency=0.7):
        """
        Payload efficiency constraint: require UAV payload utilization not lower than specified value

        Args:
            optimizer: UAVDeliveryOptimizer instance
            min_efficiency: Minimum payload efficiency (between 0-1)
        """
        print(f"Adding payload efficiency constraint: minimum efficiency {min_efficiency}")

        for uav_id in optimizer.uavs.keys():
            uav_idx = optimizer.uavs[uav_id][0]
            max_payload = optimizer.uavs[uav_id][9]

            # Calculate total weight carried by this UAV
            total_weight = 0
            for i in range(1, optimizer.N + 1):
                if uav_id in optimizer.orders[optimizer.order_list[i-1]][1]:
                    weight = optimizer.orders[optimizer.order_list[i-1]][2]
                    # Create binary variable to indicate if this order is assigned to this UAV
                    order_assigned = optimizer.model.addVar(vtype=GRB.BINARY,
                                                           name=f'assigned_{i}_{uav_idx}')

                    # If any path of this order is selected, then the order is assigned to this UAV
                    optimizer.model.addConstr(
                        order_assigned <= optimizer.x.sum(i, '*', uav_idx)
                    )
                    optimizer.model.addConstr(
                        order_assigned >= optimizer.x.sum(i, '*', uav_idx)
                    )

                    total_weight += weight * order_assigned

            # If UAV is used, payload efficiency must meet requirements
            uav_used = optimizer.model.addVar(vtype=GRB.BINARY, name=f'used_{uav_idx}')
            optimizer.model.addConstr(uav_used <= optimizer.x.sum(0, '*', uav_idx))
            optimizer.model.addConstr(uav_used >= optimizer.x.sum(0, '*', uav_idx))

            # Payload efficiency constraint
            optimizer.model.addConstr(
                total_weight >= min_efficiency * max_payload * uav_used
            )

    @staticmethod
    def weather_constraint(optimizer, weather_conditions):
        """
        Weather constraint: limit UAV usage based on weather conditions

        Args:
            optimizer: UAVDeliveryOptimizer instance
            weather_conditions: Dictionary in format {'UAV_type': 'weather_restrictions'}
                Example: {'Light': ['rain', 'snow'], 'Medium': ['snow'], 'Heavy': []}
        """
        print(f"Adding weather constraint: {weather_conditions}")

        # Assume current weather conditions (in real applications, can be obtained from weather API)
        current_weather = 'rain'  # Example: currently raining

        for uav_id in optimizer.uavs.keys():
            # Determine UAV type based on payload capacity
            max_payload = optimizer.uavs[uav_id][9]
            if max_payload <= 5:
                uav_type = 'Light'
            elif max_payload <= 15:
                uav_type = 'Medium'
            else:
                uav_type = 'Heavy'

            # If current weather is in the restriction list for this UAV type
            if uav_type in weather_conditions and current_weather in weather_conditions[uav_type]:
                uav_idx = optimizer.uavs[uav_id][0]
                # Prohibit all paths for this UAV
                for i in optimizer.xindex.keys():
                    if i[2] == uav_idx:
                        optimizer.model.addConstr(optimizer.x[i] == 0)

    @staticmethod
    def priority_constraint(optimizer, priority_orders, priority_uavs):
        """
        Priority constraint: priority orders must be handled by priority UAVs

        Args:
            optimizer: UAVDeliveryOptimizer instance
            priority_orders: Priority order list, example: ['O1', 'O3']
            priority_uavs: Priority UAV list, example: ['UAV1', 'UAV2']
        """
        print(f"Adding priority constraint: priority orders {priority_orders}, priority UAVs {priority_uavs}")

        # Get indices of priority UAVs
        priority_uav_indices = []
        for uav_id in priority_uavs:
            if uav_id in optimizer.uavs:
                priority_uav_indices.append(optimizer.uavs[uav_id][0])

        # Add constraints for each priority order
        for order_id in priority_orders:
            if order_id in optimizer.orders:
                order_idx = optimizer.orders[order_id][0]

                # This order can only be handled by priority UAVs
                for uav_id in optimizer.uavs.keys():
                    uav_idx = optimizer.uavs[uav_id][0]
                    if uav_idx not in priority_uav_indices:
                        # Non-priority UAVs cannot handle priority orders
                        for j in range(1, 2*optimizer.N + 1):
                            if (order_idx, j, uav_idx) in optimizer.xindex:
                                optimizer.model.addConstr(optimizer.x[order_idx, j, uav_idx] == 0)

    @staticmethod
    def distance_penalty_constraint(optimizer, penalty_distance=30.0, penalty_factor=2.0):
        """
        Distance penalty constraint: add penalty for paths exceeding specified distance

        Args:
            optimizer: UAVDeliveryOptimizer instance
            penalty_distance: Penalty distance threshold (kilometers)
            penalty_factor: Penalty factor
        """
        print(f"Adding distance penalty constraint: paths exceeding {penalty_distance}km penalty factor {penalty_factor}")

        # Modify objective function coefficients
        for i in optimizer.xindex.keys():
            distance_km = optimizer.xindex[i] / 1000  # Convert to kilometers
            if distance_km > penalty_distance:
                # Add penalty cost
                current_cost = optimizer.x[i].obj
                optimizer.x[i].obj = current_cost * penalty_factor
