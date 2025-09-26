# UAV Logistics Delivery Optimization System

A UAV logistics delivery system based on Gurobi optimizer, supporting dynamic constraint addition by intelligent agents.

## System Features

### 1. Core Functions
- ✅ **UAV Logistics Delivery Optimization**: UAV delivery route optimization based on PDPTW problem
- ✅ **Multi-UAV Coordination**: Support for collaborative operations of multiple UAVs
- ✅ **Payload and Speed Constraints**: Consider physical limitations of UAVs
- ✅ **Time Window Constraints**: Support pickup and delivery time windows
- ✅ **Node Type Classification**: Different area types such as residential areas, commercial areas, schools, etc.

### 2. UAV Characteristics Modeling
- **Payload Capacity**: Each UAV has maximum payload limitations
- **Flight Speed**: Different UAVs have different flight speeds
- **Noise Level**: Consider the impact of UAV flight noise on the environment
- **Flight Distance and Time Limits**: Physical constraints such as battery endurance
- **Service Type**: Configurable cargo types that UAVs can handle

### 3. Intelligent Agent Constraint Interface 🤖
The system provides an open interface that allows intelligent agents to dynamically add constraints based on real-time conditions:

#### 3.1 Noise Constraints
```python
# Limit noise levels based on location type
noise_limits = {'School': 50.0, 'Residential': 55.0, 'Commercial': 65.0}
optimizer.add_constraint(
    lambda opt: AgentConstraints.noise_constraint_by_location(opt, noise_limits),
    "Noise limitation constraint"
)
```

#### 3.2 Time-based Noise Constraints
```python
# Limit noise during specific time periods
quiet_hours = [(22, 6), (12, 14)]  # 22:00-6:00 and 12:00-14:00
optimizer.add_constraint(
    lambda opt: AgentConstraints.time_based_noise_constraint(opt, quiet_hours, 50.0),
    "Quiet hours noise constraint"
)
```

#### 3.3 Payload Efficiency Constraints
```python
# Require UAV payload utilization not lower than specified value
optimizer.add_constraint(
    lambda opt: AgentConstraints.payload_efficiency_constraint(opt, 0.7),
    "Payload efficiency requirement 70%"
)
```

#### 3.4 Priority Constraints
```python
# Priority orders must be handled by priority UAVs
priority_orders = ['O1', 'O2']
priority_uavs = ['UAV1', 'UAV2']
optimizer.add_constraint(
    lambda opt: AgentConstraints.priority_constraint(opt, priority_orders, priority_uavs),
    "Emergency order priority handling"
)
```

#### 3.5 Weather Constraints
```python
# Limit UAV usage based on weather conditions
weather_conditions = {'Light': ['rain', 'snow'], 'Medium': ['snow'], 'Heavy': []}
optimizer.add_constraint(
    lambda opt: AgentConstraints.weather_constraint(opt, weather_conditions),
    "Weather limitation constraint"
)
```

## File Structure

```
uav_delivery/
├── generate_data.py          # Data generation script
├── uav_optimization.py       # Core optimization model
├── agent_constraints.py      # Intelligent agent constraint interface
├── result_analyzer.py        # Result analyzer
├── main.py                   # Main program (full functionality)
├── demo_simple.py            # Simplified demo script
├── test_basic.py             # Basic functionality test
├── uav_delivery_data.xlsx    # Complete test data
├── simple_data.xlsx          # Simplified test data
└── README.md                 # This document
```

## Quick Start

### 1. Environment Requirements
```bash
pip install gurobipy pandas numpy xlsxwriter xlrd
```

### 2. Run Demo
```bash
# Simplified demo (recommended)
python uav_delivery/demo_simple.py

# Full functionality demo
python uav_delivery/main.py

# Basic functionality test
python uav_delivery/test_basic.py
```

### 3. Generate Test Data
```bash
python uav_delivery/generate_data.py
```

## Data Format

### Location Data (Locations)
| Field | Type | Description |
|-------|------|-------------|
| LocationID | string | Location ID |
| Latitude | float | Latitude |
| Longitude | float | Longitude |
| NodeType | string | Node type (Residential/Commercial/School) |

### UAV Data (UAVs)
| Field | Type | Description |
|-------|------|-------------|
| UAVID | string | UAV ID |
| StartLocation | string | Starting location |
| EndLocation | string | Ending location |
| StartTime | datetime | Service start time |
| EndTime | datetime | Service end time |
| MaxDistance | float | Maximum flight distance (km) |
| MaxTime | float | Maximum flight time (hours) |
| MaxSpeed | float | Maximum speed (km/h) |
| MaxPayload | float | Maximum payload (kg) |
| NoiseLevel | float | Noise level (dB) |

### Order Data (Orders)
| Field | Type | Description |
|-------|------|-------------|
| OrderID | string | Order ID |
| CargoType | string | Cargo type |
| Weight | float | Cargo weight (kg) |
| PickupLocation | string | Pickup location |
| PickupServiceTime | int | Pickup service time (minutes) |
| PickupStartTime | datetime | Pickup time window start |
| PickupEndTime | datetime | Pickup time window end |
| DeliveryLocation | string | Delivery location |
| DeliveryServiceTime | int | Delivery service time (minutes) |
| DeliveryStartTime | datetime | Delivery time window start |
| DeliveryEndTime | datetime | Delivery time window end |

## Intelligent Agent Integration Example

Intelligent agents can interact with the system in the following ways:

```python
from uav_optimization import UAVDeliveryOptimizer
from agent_constraints import AgentConstraints

# Initialize optimizer
optimizer = UAVDeliveryOptimizer('data.xlsx')
optimizer.read_data()
optimizer.preprocess_data()
optimizer.construct_distance_matrix()

# Agent perceives environmental changes and dynamically adds constraints
if agent.detect_noise_sensitive_area():
    noise_limits = agent.get_noise_limits()
    optimizer.add_constraint(
        lambda opt: AgentConstraints.noise_constraint_by_location(opt, noise_limits),
        "Noise limitation detected by agent"
    )

if agent.detect_weather_change():
    weather_conditions = agent.get_weather_conditions()
    optimizer.add_constraint(
        lambda opt: AgentConstraints.weather_constraint(opt, weather_conditions),
        "Weather change detected by agent"
    )

# Build and solve model
optimizer.build_model()
optimizer.add_constraints()
solution = optimizer.solve()
```

## Example Output

```
UAV Logistics Delivery Intelligent Optimization System Demo
============================================================

Basic Functionality Demo
============================================================
✓ Data loading completed
  - Number of nodes: 5
  - Number of UAVs: 2
  - Number of orders: 3

✓ Basic model solved successfully!
  - Objective value: 23.43
  - Number of UAVs used: 2
  - UAV1: 7 path segments
  - UAV2: 1 path segment

Intelligent Agent Constraint Functionality Demo
============================================================
✓ Priority constraint model solved successfully, objective value: 29.29
```

## Technical Features

1. **Modular Design**: Core optimization, constraint management, and result analysis are separated
2. **Extensibility**: Easy to add new constraint types and UAV characteristics
3. **Real-time**: Support dynamic constraint addition, adapting to real-time scenario changes
4. **Robustness**: Comprehensive error handling and solution validation mechanisms
5. **Visualization**: Generate detailed Excel reports and analysis results

## Application Scenarios

- 🏥 **Medical Supply Delivery**: Emergency medicine delivery, considering hospital noise restrictions
- 🍕 **Food Delivery**: Hot food delivery, considering time windows and payload constraints
- 📦 **E-commerce Logistics**: Package delivery, considering residential area noise restrictions
- 🚨 **Emergency Rescue**: Rescue supply delivery, priority constraints
- 🏫 **Campus Delivery**: School area delivery, strict noise control

## Extension Development

The system is designed with an extensible architecture that can easily add:
- New constraint types
- New UAV characteristics
- New optimization objectives
- New environmental sensing capabilities
- New intelligent agent decision logic
