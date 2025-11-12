import pygame
import math
import random
import numpy as np

class TaxiRL:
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
        
        # RL-related attributes
        self.state = None
        self.action = None
        self.reward = 0
        self.total_reward = 0
        self.distance_traveled = 0
        self.passengers_delivered = 0
        
        # For exploration during early training
        self.random_move_timer = 0
        self.random_move_interval = 60  # frames between random moves
        
        # Create hitbox
        self.hitbox_radius = max(self.length, self.width) / 2
        
        # Add movement history to detect circling patterns
        self.position_history = []  # Store recent positions
        self.position_history_max = 60  # Store last 60 positions (1 second at 60fps)
        self.last_progress_direction = None  # Track last meaningful progress direction
    
    def update(self, buildings, roads, passengers, rl_action=None):
        """Update taxi position and handle passenger interactions"""
        # Store previous position to calculate distance traveled
        prev_x, prev_y = self.x, self.y
        self.reward = 0  # Reset reward for this step

        # --- For reward shaping: Track previous distances ---
        prev_pickup_distance = None
        prev_dest_distance = None
        # Compute previous distance to nearest waiting passenger
        if not self.has_passenger:
            min_distance = float('inf')
            for passenger in passengers:
                if passenger.status == "waiting":
                    distance = math.sqrt((prev_x - passenger.x)**2 + (prev_y - passenger.y)**2)
                    if distance < min_distance:
                        min_distance = distance
            if min_distance != float('inf'):
                prev_pickup_distance = min_distance
        # Compute previous distance to destination if carrying passenger
        if self.has_passenger and self.passenger:
            dest_x, dest_y = self.passenger.destination_x, self.passenger.destination_y
            prev_dest_distance = math.sqrt((prev_x - dest_x)**2 + (prev_y - dest_y)**2)

        # Take action from RL model if provided, otherwise use random movement
        if rl_action is not None:
            self.take_rl_action(rl_action)
        else:
            self.random_movement()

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
                self.speed *= 0.9
                self.reward -= 0.2  # Increased penalty for being off-road
        else:
            self.speed = -self.speed * 0.5
            self.crashed = True
            self.reward -= 0.5  # Penalty for collision

        # Keep taxi on screen and add penalty for hitting borders
        screen_width, screen_height = pygame.display.get_surface().get_size()
        if self.x <= 0 or self.x >= screen_width or self.y <= 0 or self.y >= screen_height:
            self.reward -= 1.0  # Significant penalty for hitting the map border
            self.speed = -self.speed * 0.5
            self.crashed = True
        self.x = max(0, min(screen_width, self.x))
        self.y = max(0, min(screen_height, self.y))

        # Passenger pickup/drop-off handled in their respective methods
        if not self.has_passenger:
            self.check_passenger_pickup(passengers)
        else:
            # Call drop_off_passenger for taxis that have passengers
            self.drop_off_passenger()

        # Update position history
        self.position_history.append((self.x, self.y))
        if len(self.position_history) > self.position_history_max:
            self.position_history.pop(0)

        # --- Reward shaping: Enhanced rewards for purposeful movement ---
        # After movement, compute new distances
        if not self.has_passenger:
            min_distance = float('inf')
            nearest_passenger_pos = None
            for passenger in passengers:
                if passenger.status == "waiting":
                    distance = math.sqrt((self.x - passenger.x)**2 + (self.y - passenger.y)**2)
                    if distance < min_distance:
                        min_distance = distance
                        nearest_passenger_pos = (passenger.x, passenger.y)
        
            if prev_pickup_distance is not None and min_distance != float('inf'):
                distance_delta = prev_pickup_distance - min_distance
                
                # Set progress direction if moving toward a target
                if distance_delta > 0.5 and nearest_passenger_pos:
                    direction = math.atan2(nearest_passenger_pos[1] - self.y, nearest_passenger_pos[0] - self.x)
                    self.last_progress_direction = direction
                
                if distance_delta > 0:
                    # Increased reward for moving toward passenger
                    self.reward += 0.8 * distance_delta  
                elif distance_delta < -5:  # Only penalize if moving significantly away
                    # Penalty for moving away from passenger
                    self.reward -= 0.4 * abs(distance_delta)
    
        if self.has_passenger and self.passenger:
            dest_x, dest_y = self.passenger.destination_x, self.passenger.destination_y
            curr_dest_distance = math.sqrt((self.x - dest_x)**2 + (self.y - dest_y)**2)
            
            # Set progress direction if moving toward destination
            if prev_dest_distance and prev_dest_distance - curr_dest_distance > 0.5:
                direction = math.atan2(dest_y - self.y, dest_x - self.x)
                self.last_progress_direction = direction
                
            if prev_dest_distance is not None:
                distance_delta = prev_dest_distance - curr_dest_distance
                if distance_delta > 0:
                    # Increased reward for moving toward destination
                    self.reward += 1.5 * distance_delta  
                elif distance_delta < -5:  # Only penalize if moving significantly away
                    # Penalty for moving away from destination
                    self.reward -= 0.5 * abs(distance_delta)

        # Calculate actual distance traveled
        distance_moved = math.sqrt((self.x - prev_x)**2 + (self.y - prev_y)**2)
        
        # ---- Detect circular patterns ----
        if len(self.position_history) >= 30:  # Need enough history to detect patterns
            # Check if we've come back near a previous position (potentially in a circle)
            circular_pattern_detected = False
            circle_radius = 0
            
            # Check positions from 1 second ago (should be ~60 frames back)
            check_positions = [pos for pos in self.position_history[:-25]] 
            
            for old_pos in check_positions:
                # Calculate distance to old position
                dist_to_old = math.sqrt((self.x - old_pos[0])**2 + (self.y - old_pos[1])**2)
                
                # If we're close to a previous position and have moved at least a bit
                if dist_to_old < 50 and distance_moved > 0.5:
                    # We might be in a circle
                    circular_pattern_detected = True
                    circle_radius = max(circle_radius, dist_to_old)
        
            # Apply stronger penalty for circular patterns
            if circular_pattern_detected:
                # Scale penalty with speed - higher speeds get more penalty
                circle_penalty = 0.1 + (self.speed / self.max_speed) * 0.4
                
                # Also scale with circle size - larger circles get smaller penalties
                # but we still want to discourage them
                radius_factor = max(0.3, 1.0 - (circle_radius / 200))
                circle_penalty *= radius_factor
                
                self.reward -= circle_penalty
                
                # If we've established a direction of progress before,
                # check if we're now going the wrong way
                if self.last_progress_direction is not None:
                    current_direction = math.atan2(-math.sin(angle_rad), math.cos(angle_rad))
                    direction_diff = abs(current_direction - self.last_progress_direction) % (2 * math.pi)
                    if direction_diff > math.pi:
                        direction_diff = 2 * math.pi - direction_diff
                        
                    # If we're going in a significantly different direction than our progress
                    if direction_diff > math.pi / 2:  # More than 90 degrees off
                        self.reward -= 0.15  # Additional penalty
    
        # Penalty for high-speed circling behavior
        if distance_moved > 0:
            # Check if taxi might be circling (high speed but staying in same general area)
            if self.speed > self.max_speed * 0.6:  # If moving at high speed
                # Additional penalty for circling at high speeds without making progress
                angle_change = abs(angle_rad - math.radians(self.angle)) % (2 * math.pi)
                if angle_change > 0.3:  # If turning significantly while at high speed
                    self.reward -= 0.3  # Penalty for potential circling behavior
    
        # Penalty for being still
        if distance_moved < 1e-2:
            if not self.has_passenger:
                self.reward -= 0.15  # Increased penalty for not moving
            else:
                self.reward -= 0.25  # Higher penalty for not moving with passenger
    
        # Small reward for moderate, efficient travel
        if distance_moved > 0.5 and self.speed < self.max_speed * 0.8:
            self.reward += 0.05  # Reward for moving at moderate speed

        # Update total reward
        self.total_reward += self.reward

    def random_movement(self):
        """Simple random movement for initial training"""
        self.random_move_timer += 1
        
        if self.random_move_timer >= self.random_move_interval:
            # Random speed change
            if random.random() < 0.5:
                self.speed += random.uniform(-1, 1)
                self.speed = max(0, min(self.max_speed, self.speed))
            
            # Random turn
            if random.random() < 0.3:
                self.angle += random.uniform(-20, 20)
            
            self.random_move_timer = 0
    
    def take_rl_action(self, action):
        """Take action from RL model"""
        # action[0] is acceleration/deceleration [-1,1]
        # action[1] is steering [-1,1]
        
        # Update speed - add minimum speed to prevent getting stuck
        speed_change = action[0] * self.acceleration * 2
        
        # Add a small boost to make sure taxis don't get stuck at zero speed
        if self.speed < 0.1 and action[0] > 0:
            speed_change += 0.05  # Give an extra push when trying to accelerate from standstill
        
        self.speed += speed_change
        self.speed = max(0, min(self.max_speed, self.speed))
        
        # Only allow steering when the taxi is moving AND limit steering at high speeds
        if self.speed > 0.1:
            # Reduce steering intensity at higher speeds to prevent circling
            max_rotation = self.rotation_speed * (1.0 - self.speed / (self.max_speed * 1.5))
            max_rotation = max(0.5, max_rotation)  # Ensure minimum steering capability
            
            # Update angle - scale steering based on speed for better control
            steering = action[1] * max_rotation
            self.angle += steering
            self.angle %= 360
            
            # Add direction persistence to prevent random direction changes
            if abs(steering) > 1.0 and random.random() < 0.2:
                # Occasionally discourage large steering changes
                self.reward -= 0.05
    
    def check_passenger_pickup(self, passengers):
        """Check if taxi can pick up a passenger and give reward if successful"""
        for passenger in passengers:
            if passenger.status == "waiting":
                distance = math.sqrt((self.x - passenger.x)**2 + (self.y - passenger.y)**2)
                if distance < self.pickup_radius:
                    self.has_passenger = True
                    self.passenger = passenger
                    passenger.status = "in_taxi"
                    self.reward += 50.0  # Significantly increased reward for pickup
                    break

    def drop_off_passenger(self):
        """Drop off the passenger if at destination and give reward if successful"""
        if self.has_passenger and self.passenger:
            dest_x, dest_y = self.passenger.destination_x, self.passenger.destination_y
            distance = math.sqrt((self.x - dest_x)**2 + (self.y - dest_y)**2)
            if distance < self.pickup_radius:
                self.has_passenger = False
                self.passenger.status = "delivered"
                self.passenger = None
                self.passengers_delivered += 1
                self.reward += 200.0  # Massively increased reward for drop-off

    def get_state(self, city_grid, passengers, all_taxis):
        """Get state representation for RL with directional information"""
        state = []
        
        # Taxi position and orientation
        # Normalize positions by screen dimensions
        screen_width, screen_height = pygame.display.get_surface().get_size()
        state.append(self.x / screen_width)
        state.append(self.y / screen_height)
        
        # Normalize angle to [0,1]
        state.append(self.angle / 360.0)
        
        # Speed (normalized)
        state.append(self.speed / self.max_speed)
        
        # Passenger status
        state.append(1.0 if self.has_passenger else 0.0)
        
        # Information about nearest waiting passenger
        if not self.has_passenger:
            nearest_passenger = None
            min_distance = float('inf')
            
            for passenger in passengers:
                if passenger.status == "waiting":
                    distance = math.sqrt((self.x - passenger.x)**2 + (self.y - passenger.y)**2)
                    if distance < min_distance:
                        min_distance = distance
                        nearest_passenger = passenger
            
            if nearest_passenger:
                # Normalize distance
                diagonal = math.sqrt(screen_width**2 + screen_height**2)
                nearest_distance = min_distance / diagonal
                
                # Add normalized direction vector to passenger (new!)
                dx = nearest_passenger.x - self.x
                dy = nearest_passenger.y - self.y
                # Normalize direction
                magnitude = math.sqrt(dx*dx + dy*dy)
                if magnitude > 0:
                    dx /= magnitude
                    dy /= magnitude
                
                state.append(nearest_distance)
                state.append(dx)  # Direction vector x component
                state.append(dy)  # Direction vector y component
            else:
                # No passengers waiting
                state.append(1.0)  # Max distance
                state.append(0.0)  # No direction
                state.append(0.0)
        else:
            # Not looking for passengers
            state.append(1.0)  # Max distance
            state.append(0.0)  # No direction
            state.append(0.0)
        
        # Information about destination for passenger in taxi
        if self.has_passenger and self.passenger:
            # Calculate distance to destination
            dest_x, dest_y = self.passenger.destination_x, self.passenger.destination_y
            distance = math.sqrt((self.x - dest_x)**2 + (self.y - dest_y)**2)
            
            # Normalize distance
            diagonal = math.sqrt(screen_width**2 + screen_height**2)
            dest_distance = distance / diagonal
            
            # Add normalized direction vector to destination (new!)
            dx = dest_x - self.x
            dy = dest_y - self.y
            # Normalize direction
            magnitude = math.sqrt(dx*dx + dy*dy)
            if magnitude > 0:
                dx /= magnitude
                dy /= magnitude
            
            state.append(dest_distance)
            state.append(dx)  # Direction vector x component
            state.append(dy)  # Direction vector y component
        else:
            # No destination (not carrying a passenger)
            state.append(1.0)  # Max distance
            state.append(0.0)  # No direction
            state.append(0.0)
        
        # Ray casting to detect obstacles/roads
        num_rays = 8
        ray_length = 100
        
        for i in range(num_rays):
            angle = (self.angle + i * (360 / num_rays)) % 360
            ray_angle_rad = math.radians(angle)
            
            # Cast ray to find distance to obstacles
            ray_x = self.x
            ray_y = self.y
            
            hit_found = False
            for j in range(ray_length):
                ray_x += math.cos(ray_angle_rad)
                ray_y -= math.sin(ray_angle_rad)
                
                # Convert to integers for collision detection
                ray_x_int, ray_y_int = int(ray_x), int(ray_y)
                
                # Check for collision with buildings
                for building in city_grid.buildings:
                    try:
                        if building.collidepoint(ray_x_int, ray_y_int):
                            # Found obstacle, normalize distance
                            ray_distance = j / ray_length
                            state.append(ray_distance)
                            hit_found = True
                            break
                    except (TypeError, AttributeError):
                        # Manual collision check
                        if (building.x <= ray_x_int <= building.x + building.width and 
                            building.y <= ray_y_int <= building.y + building.height):
                            ray_distance = j / ray_length
                            state.append(ray_distance)
                            hit_found = True
                            break
                            
                if hit_found:
                    break
            
            if not hit_found:
                # No obstacle found in this direction
                state.append(1.0)
        
        # Info about nearest other taxi
        nearest_taxi_dist = 1.0
        if len(all_taxis) > 1:
            min_taxi_dist = float('inf')
            for taxi in all_taxis:
                if taxi is not self:
                    distance = math.sqrt((self.x - taxi.x)**2 + (self.y - taxi.y)**2)
                    if distance < min_taxi_dist:
                        min_taxi_dist = distance
            
            # Normalize distance
            diagonal = math.sqrt(screen_width**2 + screen_height**2)
            nearest_taxi_dist = min_taxi_dist / diagonal
        
        state.append(nearest_taxi_dist)
        
        return np.array(state, dtype=np.float32)
    
    def reset_rewards(self):
        """Reset reward for new timestep"""
        self.reward = 0
    
    def would_collide(self, new_x, new_y, buildings):
        """Check if new position would cause collision with buildings"""
        car_rect = self.get_hitbox(new_x, new_y)
        
        for building in buildings:
            if car_rect.colliderect(building):
                return True
        return False
    
    def is_on_road(self, roads):
        """Check if the taxi is currently on a road"""
        # Convert coordinates to integers for pygame collision detection
        x_int, y_int = int(self.x), int(self.y)
        
        for road in roads:
            try:
                if road.collidepoint(x_int, y_int):
                    return True
            except (TypeError, AttributeError):
                # Fall back to manual collision check if pygame method fails
                if (road.x <= x_int <= road.x + road.width and 
                    road.y <= y_int <= road.y + road.height):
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
        
        # Ensure coordinates are integers for pygame.Rect
        rect_x = int(x - half_length)
        rect_y = int(y - half_width)
        
        # Simplified hitbox - just a rectangle aligned with car rotation
        return pygame.Rect(rect_x, rect_y, self.length, self.width)
    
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
            center_pos = (int(self.x + camera_offset[0]), int(self.y + camera_offset[1]))
            pygame.draw.circle(
                screen, 
                (0, 0, 255),  # Blue for passenger
                center_pos, 
                8  # Slightly larger than passenger radius
            )
        
        # Reset crashed flag after drawing
        self.crashed = False
