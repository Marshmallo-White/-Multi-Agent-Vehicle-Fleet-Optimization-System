import pygame
import math
import random
import heapq

class Taxi:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.angle = 0  # degrees
        self.speed = 0
        self.max_speed = 5
        self.acceleration = 0.1
        self.rotation_speed = 3
        self.length = 40
        self.width = 20
        self.crashed = False
        self.taxi_color = (255, 200, 0)  # Yellow for taxi
        
        # Passenger-related attributes
        self.has_passenger = False
        self.passenger = None
        self.pickup_radius = 30  # How close taxi needs to be to pick up passengers
        
        # Taxi behavior
        self.target_x = None
        self.target_y = None
        self.path = []  # List of waypoints for navigation
        self.current_waypoint = 0  # Index of current waypoint in path
        self.state = "idle"  # idle, seeking_passenger, to_destination, parking, parked
        
        # Create hitbox points
        self.hitbox_radius = max(self.length, self.width) / 2
        
        # Pathfinding attributes
        self.road_nodes = []  # Will store road intersection points
        self.node_spacing = 50  # Distance between road nodes
    
    def update(self, buildings, roads, passengers):
        """Update taxi position and handle passenger interactions"""
        # Store buildings for parking behavior
        self.buildings = buildings
        
        # Store roads for pathfinding
        self.roads = roads
        
        # Algorithmic movement (will be replaced with RL later)
        self.move_algorithmically(passengers)
        
        # Calculate new position based on current speed and angle
        angle_rad = math.radians(self.angle)
        new_x = self.x + self.speed * math.cos(angle_rad)
        new_y = self.y - self.speed * math.sin(angle_rad)
        
        # Check for collisions
        if not self.would_collide(new_x, new_y, buildings):
            self.x = new_x
            self.y = new_y
            
            # Check if car is on a road
            if not self.is_on_road(roads):
                # Off-road penalty: reduce speed and try to steer back to road
                self.speed *= 0.7
                self.find_nearest_road_and_steer(roads)
        else:
            # Handle collision with bouncy effect
            self.handle_building_collision(buildings)
            self.crashed = True
        
        # Keep taxi on screen
        screen_width, screen_height = pygame.display.get_surface().get_size()
        self.x = max(0, min(screen_width, self.x))
        self.y = max(0, min(screen_height, self.y))
        
        # Check for passenger pickup
        if not self.has_passenger:
            for passenger in passengers:
                if passenger.status == "waiting":
                    distance = math.sqrt((self.x - passenger.x)**2 + (self.y - passenger.y)**2)
                    if distance < self.pickup_radius:
                        self.pickup_passenger(passenger)
                        break
    
    def move_algorithmically(self, passengers):
        """Algorithm for taxi movement using A* pathfinding"""
        # If no target, set a new one
        if self.target_x is None or self.target_y is None:
            if not self.has_passenger:
                # Find closest waiting passenger
                closest_passenger = None
                min_distance = float('inf')
                
                for passenger in passengers:
                    if passenger.status == "waiting":
                        distance = math.sqrt((self.x - passenger.x)**2 + (self.y - passenger.y)**2)
                        if distance < min_distance:
                            min_distance = distance
                            closest_passenger = passenger
                
                if closest_passenger:
                    self.target_x = closest_passenger.x
                    self.target_y = closest_passenger.y
                    self.state = "seeking_passenger"
                    # Generate a path to the passenger using A*
                    self.generate_path((self.target_x, self.target_y))
                else:
                    # No passengers to pick up, find a parking spot
                    self.find_parking_spot()
            else:
                # We have a passenger, go to their destination
                self.target_x = self.passenger.destination_x
                self.target_y = self.passenger.destination_y
                self.state = "to_destination"
                # Generate a path to the destination using A*
                self.generate_path((self.target_x, self.target_y))
        
        # Move toward target
        if self.target_x is not None and self.target_y is not None:
            # If we're in parked state and not seeking any passengers, stay parked
            if self.state == "parked" and not any(p.status == "waiting" for p in passengers):
                self.speed = 0
            else:
                # Follow the path if we have one
                if self.path and self.current_waypoint < len(self.path):
                    self.follow_path()
                else:
                    # Fallback to direct movement if no path is available
                    self.move_toward_target()
    
    def find_parking_spot(self):
        """Find a suitable parking spot near a building in the center"""
        # Get screen dimensions and center point
        screen_width, screen_height = pygame.display.get_surface().get_size()
        center_x, center_y = screen_width // 2, screen_height // 2
        
        # Change state to parking
        if self.state != "parking" and self.state != "parked":
            self.state = "parking"
            
            # Define a radius from center to look for parking spots
            parking_radius = min(screen_width, screen_height) // 3
            
            # Get all buildings from the simulation
            # We'll need access through update() instead
            buildings = self.get_city_buildings()
            
            if buildings:
                # Find buildings near the center
                center_buildings = []
                for building in buildings:
                    # Calculate distance from building center to map center
                    building_center_x = building.x + building.width // 2
                    building_center_y = building.y + building.height // 2
                    distance = math.sqrt((center_x - building_center_x)**2 + (center_y - building_center_y)**2)
                    
                    if distance < parking_radius:
                        center_buildings.append(building)
                
                if center_buildings:
                    # Choose a random building from the center area
                    building = random.choice(center_buildings)
                    
                    # Find a spot to park along one of the building sides
                    building_sides = [
                        (building.x - self.length - 5, building.y + building.height // 2),  # Left
                        (building.x + building.width + 5, building.y + building.height // 2),  # Right
                        (building.x + building.width // 2, building.y - self.length - 5),  # Top
                        (building.x + building.width // 2, building.y + building.height + 5)  # Bottom
                    ]
                    
                    # Choose the side that's closest to us
                    closest_side = None
                    min_dist = float('inf')
                    for side in building_sides:
                        dist = math.sqrt((self.x - side[0])**2 + (self.y - side[1])**2)
                        if dist < min_dist:
                            min_dist = dist
                            closest_side = side
                    
                    if closest_side:
                        self.target_x, self.target_y = closest_side
                    else:
                        # Fallback to building center
                        self.target_x = building.x + building.width // 2
                        self.target_y = building.y + building.height // 2
                else:
                    # No buildings in center, park at center
                    self.target_x = center_x + random.uniform(-50, 50)
                    self.target_y = center_y + random.uniform(-50, 50)
            else:
                # No buildings found, park at center
                self.target_x = center_x
                self.target_y = center_y
        
        elif self.state == "parking" and self.is_near_target(20):
            # Once we've reached the parking spot
            self.state = "parked"
            self.speed = 0
        
        elif self.state == "parked":
            # Stay parked, don't move
            self.speed = 0
    
    def get_city_buildings(self):
        """Get the buildings list stored during update"""
        if hasattr(self, 'buildings'):
            return self.buildings
        return []
    
    def is_near_target(self, threshold=10):
        """Check if the taxi is near its target"""
        if self.target_x is None or self.target_y is None:
            return False
        
        dist = math.sqrt((self.x - self.target_x)**2 + (self.y - self.target_y)**2)
        return dist <= threshold
    
    def move_toward_target(self):
        """Move the taxi toward the current target"""
        # Calculate angle to target
        dx = self.target_x - self.x
        dy = self.target_y - self.y
        target_angle = math.degrees(math.atan2(-dy, dx)) % 360
        
        # Calculate the shortest angle to turn
        angle_diff = (target_angle - self.angle) % 360
        if angle_diff > 180:
            angle_diff -= 360
        
        # Adjust the taxi's angle toward the target
        if abs(angle_diff) > 3:  # Only adjust if the difference is significant
            turn_direction = 1 if angle_diff > 0 else -1
            self.angle = (self.angle + turn_direction * self.rotation_speed) % 360
            
            # Slow down while turning sharply
            if abs(angle_diff) > 20:
                self.speed = max(1, self.speed * 0.95)
        else:
            # We're pointed at the target, accelerate
            if self.speed < self.max_speed:
                self.speed += self.acceleration
        
        # Check if we've reached the target
        distance_to_target = math.sqrt(dx**2 + dy**2)
        if distance_to_target < 30:  # Target reached
            if self.state == "seeking_passenger" and not self.has_passenger:
                # We reached a passenger but somehow didn't pick them up
                # Clear target and try again next frame
                self.target_x = None
                self.target_y = None
            elif self.state == "to_destination" and self.has_passenger:
                # Let the passenger check if they've reached their destination
                # Clear target for next task
                self.target_x = None
                self.target_y = None
                
    def follow_path(self):
        """Move the taxi along its calculated path"""
        if not self.path or self.current_waypoint >= len(self.path):
            return
        
        # Get current waypoint
        waypoint = self.path[self.current_waypoint]
        
        # Calculate direction to waypoint
        dx = waypoint[0] - self.x
        dy = waypoint[1] - self.y
        
        # Calculate target angle in degrees
        target_angle = math.degrees(math.atan2(-dy, dx)) % 360  # Negate dy for pygame coords
        
        # Find the shortest rotation direction
        angle_diff = (target_angle - self.angle) % 360
        if angle_diff > 180:
            angle_diff -= 360
        
        # Rotate towards waypoint
        if abs(angle_diff) > 3:  # Apply rotation only if the difference is significant
            turn_direction = 1 if angle_diff > 0 else -1
            self.angle = (self.angle + turn_direction * self.rotation_speed) % 360
            
            # Slow down for sharp turns
            if abs(angle_diff) > 45:
                self.speed = max(0.5, self.speed - self.acceleration)
            else:
                # Accelerate if pointing roughly in the right direction
                self.speed = min(self.speed + self.acceleration, 
                             self.max_speed * (1 - abs(angle_diff) / 90))
        else:
            # Moving straight ahead
            self.speed = min(self.speed + self.acceleration, self.max_speed)
        
        # Check if we've reached the waypoint
        distance_to_waypoint = math.sqrt(dx*dx + dy*dy)
        if distance_to_waypoint < 30:  # If close enough to waypoint
            # Move to next waypoint
            self.current_waypoint += 1
            
            # If we've reached the end of the path
            if self.current_waypoint >= len(self.path):
                if (self.state == "seeking_passenger" or self.state == "to_destination"):
                    # We've reached our destination, will be handled in update
                    pass
    
    def generate_path(self, destination):
        """Generate a path from current position to destination using A* algorithm"""
        # Clear previous path
        self.path = []
        self.current_waypoint = 0
        
        # Store the roads for pathfinding
        if not hasattr(self, 'roads'):
            # Store roads for pathfinding if not already stored
            self.roads = []
        
        # Generate road nodes if we don't have them or refresh them periodically
        if not self.road_nodes or random.random() < 0.05:  # 5% chance to refresh nodes
            self.generate_road_nodes()
        
        # First ensure we're on a road
        start_pos = (self.x, self.y)
        # Find the nearest point on a road
        nearest_road_point = self.find_nearest_point_on_road(start_pos)
        if nearest_road_point:
            start_pos = nearest_road_point
            
        # Do the same for destination
        end_pos = destination
        nearest_dest_road_point = self.find_nearest_point_on_road(end_pos)
        if nearest_dest_road_point:
            end_pos = nearest_dest_road_point
        
        # Find nearest road nodes to our adjusted points
        start_node = self.find_nearest_node(start_pos)
        end_node = self.find_nearest_node(end_pos)
        
        if not start_node or not end_node:
            # Fallback: path through nearest road points
            if nearest_road_point and nearest_dest_road_point:
                self.path = [nearest_road_point, nearest_dest_road_point, destination]
            else:
                self.path = [destination]
            return
        
        # A* algorithm
        open_set = []
        closed_set = set()
        g_score = {start_node: 0}
        f_score = {start_node: self.heuristic(start_node, end_node)}
        came_from = {}
        
        heapq.heappush(open_set, (f_score[start_node], id(start_node), start_node))
        
        while open_set:
            _, _, current = heapq.heappop(open_set)
            
            if current == end_node:
                # Reconstruct path
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.reverse()
                
                # Add start, intermediate nodes, and final destination
                self.path = [start_pos] + path + [end_pos]
                return
            
            closed_set.add(current)
            
            for neighbor in self.get_neighbors(current):
                if neighbor in closed_set:
                    continue
                
                temp_g_score = g_score[current] + self.distance(current, neighbor)
                
                if neighbor not in g_score or temp_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = temp_g_score
                    f_score[neighbor] = temp_g_score + self.heuristic(neighbor, end_node)
                    
                    # Check if neighbor is already in open set
                    in_open_set = False
                    for i, (_, _, node) in enumerate(open_set):
                        if node == neighbor:
                            in_open_set = True
                            break
                            
                    if not in_open_set:
                        heapq.heappush(open_set, (f_score[neighbor], id(neighbor), neighbor))
        
        # If no path found, fallback to direct path
        self.path = [destination]
    
    def generate_road_nodes(self):
        """Generate nodes at road intersections and along roads"""
        # Reset nodes
        self.road_nodes = []
        
        # Get screen dimensions
        screen_width, screen_height = pygame.display.get_surface().get_size()
        
        # Get roads
        roads = []
        if hasattr(self, 'roads'):
            roads = self.roads
        
        if roads:
            # First pass: Add nodes along each road at regular intervals
            for road in roads:
                # For horizontal roads, place nodes at regular intervals
                if road.width > road.height:  # Horizontal road
                    y = road.y + road.height // 2
                    for x in range(road.x, road.x + road.width, self.node_spacing):
                        self.road_nodes.append((x, y))
                else:  # Vertical road
                    x = road.x + road.width // 2
                    for y in range(road.y, road.y + road.height, self.node_spacing):
                        self.road_nodes.append((x, y))
            
            # Second pass: Add intersection nodes (where roads cross)
            for road1 in roads:
                for road2 in roads:
                    # Skip checking against self
                    if road1 == road2:
                        continue
                        
                    # Check if one road is horizontal and one is vertical
                    is_h1 = road1.width > road1.height
                    is_h2 = road2.width > road2.height
                    
                    if is_h1 != is_h2:  # One horizontal, one vertical
                        h_road = road1 if is_h1 else road2
                        v_road = road2 if is_h1 else road1
                        
                        # Check if they actually intersect
                        h_left, h_right = h_road.x, h_road.x + h_road.width
                        h_top, h_bottom = h_road.y, h_road.y + h_road.height
                        v_left, v_right = v_road.x, v_road.x + v_road.width
                        v_top, v_bottom = v_road.y, v_road.y + v_road.height
                        
                        if (h_left <= v_left + v_road.width <= h_right and 
                            v_top <= h_top + h_road.height <= v_bottom):
                            # Roads intersect, add an intersection node
                            int_x = v_left + v_road.width // 2
                            int_y = h_top + h_road.height // 2
                            self.road_nodes.append((int_x, int_y))
        else:
            # Fallback grid if no roads are available
            for x in range(0, screen_width, 100):
                for y in range(0, screen_height, 100):
                    self.road_nodes.append((x, y))
    
    def find_nearest_node(self, position):
        """Find the nearest road node to a given position"""
        nearest_node = None
        min_distance = float('inf')
        
        for node in self.road_nodes:
            dist = self.distance(position, node)
            if dist < min_distance:
                min_distance = dist
                nearest_node = node
        
        return nearest_node
    
    def get_neighbors(self, node):
        """Get neighboring nodes that are connected by roads"""
        neighbors = []
        max_neighbor_dist = self.node_spacing * 1.5  # Allow some flexibility
        
        # Check all nodes within reasonable distance
        for other_node in self.road_nodes:
            if other_node == node:
                continue
            
            dist = self.distance(node, other_node)
            if dist <= max_neighbor_dist:
                # Simple check - if both nodes are on roads, they're connected
                # A more sophisticated system would check if the path between them follows roads
                neighbors.append(other_node)
        
        return neighbors
    
    def distance(self, p1, p2):
        """Calculate Euclidean distance between two points"""
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def heuristic(self, node, goal):
        """Heuristic function for A* algorithm (Euclidean distance)"""
        return self.distance(node, goal)
    
    def pickup_passenger(self, passenger):
        """Pick up a waiting passenger"""
        passenger.pickup(self)
        self.has_passenger = True
        self.passenger = passenger
        
        # Clear the current target and set new one to the destination
        self.target_x = passenger.destination_x
        self.target_y = passenger.destination_y
        self.state = "to_destination"
        

        
    def find_nearest_road_and_steer(self, roads):
        """Find the nearest road and steer towards it when off-road"""
        nearest_point = self.find_nearest_point_on_road((self.x, self.y))
        
        if nearest_point:
            # Calculate direction to the nearest road
            dx = nearest_point[0] - self.x
            dy = nearest_point[1] - self.y
            
            # Calculate target angle to road
            target_angle = math.degrees(math.atan2(-dy, dx)) % 360
            
            # Calculate the shortest angle to turn
            angle_diff = (target_angle - self.angle) % 360
            if angle_diff > 180:
                angle_diff -= 360
            
            # Steer gradually toward the road
            turn_factor = 2.0  # Adjust for more aggressive steering when off-road
            if abs(angle_diff) > 3:
                turn_direction = 1 if angle_diff > 0 else -1
                self.angle = (self.angle + turn_direction * self.rotation_speed * turn_factor) % 360
                
    def find_nearest_point_on_road(self, position):
        """Find the nearest point on any road"""
        if not hasattr(self, 'roads') or not self.roads:
            return None
            
        x, y = position
        nearest_point = None
        min_distance = float('inf')
        
        for road in self.roads:
            # For horizontal roads
            if road.height < road.width:  # Horizontal road
                road_y = road.y + road.height // 2
                # Check if x is within the road bounds
                if road.x <= x <= road.x + road.width:
                    # Point is directly above/below the road
                    projected_x = x
                else:
                    # Point is to the left or right of the road
                    projected_x = max(road.x, min(x, road.x + road.width))
                
                dist = math.sqrt((x - projected_x)**2 + (y - road_y)**2)
                if dist < min_distance:
                    min_distance = dist
                    nearest_point = (projected_x, road_y)
            else:  # Vertical road
                road_x = road.x + road.width // 2
                # Check if y is within the road bounds
                if road.y <= y <= road.y + road.height:
                    # Point is directly left/right of the road
                    projected_y = y
                else:
                    # Point is above or below the road
                    projected_y = max(road.y, min(y, road.y + road.height))
                    
                dist = math.sqrt((x - road_x)**2 + (y - projected_y)**2)
                if dist < min_distance:
                    min_distance = dist
                    nearest_point = (road_x, projected_y)
        
        return nearest_point
    
    def would_collide(self, new_x, new_y, buildings):
        """Check if new position would cause collision with buildings"""
        # Create a hitbox at the proposed position
        hitbox = self.get_hitbox(new_x, new_y)
        
        # Check for collisions with buildings
        for building in buildings:
            if hitbox.colliderect(building):
                return True
        
        return False
    
    def handle_building_collision(self, buildings):
        """Handle collision with buildings with a bouncy repulsion effect"""
        hitbox = self.get_hitbox()
        collision_detected = False
        
        # Check for collisions with buildings
        for building in buildings:
            if hitbox.colliderect(building):
                collision_detected = True
                
                # Calculate collision normal vector (direction to push the taxi)
                # Determine which side of the building we're closest to
                taxi_center_x = self.x
                taxi_center_y = self.y
                
                # Find the closest point on the building to the taxi center
                closest_x = max(building.left, min(taxi_center_x, building.right))
                closest_y = max(building.top, min(taxi_center_y, building.bottom))
                
                # Calculate normal vector
                dx = taxi_center_x - closest_x
                dy = taxi_center_y - closest_y
                
                # Normalize the vector
                distance = math.sqrt(dx*dx + dy*dy)
                if distance > 0:
                    dx /= distance
                    dy /= distance
                else:
                    # If taxi center is exactly on the closest point, push directly right
                    dx, dy = 1, 0
                
                # Apply repulsion force
                repulsion_force = 5.0  # Adjust as needed
                self.x += dx * repulsion_force
                self.y += dy * repulsion_force
                
                # Reverse part of the speed (bounce effect)
                self.speed = -self.speed * 0.5
                
                # Add some angular deviation to help the taxi find a way around
                self.angle = (self.angle + random.uniform(-30, 30)) % 360
        
        return collision_detected
    
    def is_on_road(self, roads):
        """Check if the taxi is currently on a road"""
        for road in roads:
            try:
                if road.collidepoint(int(self.x), int(self.y)):
                    return True
            except (TypeError, AttributeError):
                # Manual collision check
                if (road.x <= int(self.x) <= road.x + road.width and 
                    road.y <= int(self.y) <= road.y + road.height):
                    return True
        return False
    
    def get_hitbox(self, x=None, y=None):
        """Get the collision hitbox for the taxi"""
        if x is None:
            x = self.x
        if y is None:
            y = self.y
            
        # Create a rectangle for collision
        half_length = self.length / 2
        half_width = self.width / 2
        
        # Simplified hitbox - just a rectangle aligned with car rotation
        return pygame.Rect(x - half_length, y - half_width, self.length, self.width)
    
    def draw(self, screen, camera_offset=(0, 0)):
        """Draw the taxi and passenger indicator if applicable"""
        # Create taxi surface with transparent background
        taxi_surface = pygame.Surface((self.length, self.width), pygame.SRCALPHA)
        
        # Taxi body
        taxi_color = self.taxi_color if not self.crashed else (150, 100, 0)
        pygame.draw.rect(taxi_surface, taxi_color, (0, 0, self.length, self.width))
        
        # Windshield
        pygame.draw.rect(taxi_surface, (200, 200, 255), (self.length - 15, 2, 10, self.width - 4))
        
        # Taxi sign
        pygame.draw.rect(taxi_surface, (255, 255, 255), (self.length // 2 - 5, -3, 10, 6))
        
        # Wheels
        wheel_width = 6
        wheel_length = 10
        pygame.draw.rect(taxi_surface, (0, 0, 0), (5, -2, wheel_length, wheel_width))
        pygame.draw.rect(taxi_surface, (0, 0, 0), (5, self.width - wheel_width + 2, wheel_length, wheel_width))
        pygame.draw.rect(taxi_surface, (0, 0, 0), (self.length - 15, -2, wheel_length, wheel_width))
        pygame.draw.rect(taxi_surface, (0, 0, 0), (self.length - 15, self.width - wheel_width + 2, wheel_length, wheel_width))
        
        # Rotate taxi surface
        rotated_taxi = pygame.transform.rotate(taxi_surface, self.angle)
        
        # Get the rectangle for positioning
        taxi_rect = rotated_taxi.get_rect(center=(self.x + camera_offset[0], self.y + camera_offset[1]))
        
        # Draw the taxi
        screen.blit(rotated_taxi, taxi_rect.topleft)
        
        # Draw passenger indicator (blue dot on top of taxi) if carrying a passenger
        if self.has_passenger:
            pygame.draw.circle(
                screen, 
                (0, 0, 255),  # Blue for passenger
                (self.x + camera_offset[0], self.y + camera_offset[1]), 
                8  # Slightly larger than passenger radius
            )
        
        # Reset crashed flag after drawing
        self.crashed = False
