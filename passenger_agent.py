import pygame
import random
import math

class Passenger:
    """
    Passenger class representing a person waiting for a taxi
    """
    def __init__(self, x, y, city_grid):
        self.x = x
        self.y = y
        self.radius = 5
        self.color = (0, 0, 255)  # Blue for waiting passenger
        self.status = "waiting"  # waiting, in_taxi, delivered
        self.taxi = None  # Reference to the taxi that picked up the passenger
        
        # Generate a random destination on a road
        self.destination_x, self.destination_y = self.generate_random_destination(city_grid)
        
    def generate_random_destination(self, city_grid):
        """Generate a random destination point along a road"""
        # Get a random road
        road = random.choice(city_grid.roads)
        
        # Generate a point along that road
        if road.width > road.height:  # Horizontal road
            x = random.randint(road.left, road.right)
            y = road.top + road.height // 2
        else:  # Vertical road
            x = road.left + road.width // 2
            y = random.randint(road.top, road.bottom)
            
        return x, y
    
    def update(self):
        """Update passenger state based on current status"""
        if self.status == "in_taxi" and self.taxi:
            # Update position to follow taxi
            self.x = self.taxi.x
            self.y = self.taxi.y
            
            # Check if reached destination (within a certain radius)
            distance_to_dest = math.sqrt(
                (self.x - self.destination_x)**2 + 
                (self.y - self.destination_y)**2
            )
            
            if distance_to_dest < 20:  # Arrived at destination
                self.status = "delivered"
                self.taxi.has_passenger = False
                self.taxi = None
    
    def draw(self, screen, camera_offset=(0, 0)):
        """Draw the passenger and destination"""
        # Only draw if the passenger is waiting or in a taxi
        if self.status != "delivered":
            # Draw the passenger (blue dot)
            if self.status == "waiting":
                pygame.draw.circle(
                    screen, 
                    self.color, 
                    (self.x + camera_offset[0], self.y + camera_offset[1]), 
                    self.radius
                )
            
        # Always draw the destination (red dot)
        pygame.draw.circle(
            screen, 
            (255, 0, 0),  # Red for destination
            (self.destination_x + camera_offset[0], self.destination_y + camera_offset[1]), 
            self.radius
        )
        
        # Draw a line connecting passenger to destination if waiting
        if self.status == "waiting":
            pygame.draw.line(
                screen,
                (100, 100, 255),  # Light blue line
                (self.x + camera_offset[0], self.y + camera_offset[1]),
                (self.destination_x + camera_offset[0], self.destination_y + camera_offset[1]),
                1  # Line width
            )
    
    def pickup(self, taxi):
        """Called when a taxi picks up this passenger"""
        self.status = "in_taxi"
        self.taxi = taxi
        taxi.has_passenger = True

def generate_random_passenger(city_grid):
    """Helper function to generate a passenger at a random road location"""
    # Get a random road
    road = random.choice(city_grid.roads)
    
    # Generate a position along that road
    if road.width > road.height:  # Horizontal road
        x = random.randint(road.left, road.right)
        y = road.top + road.height // 2
    else:  # Vertical road
        x = road.left + road.width // 2
        y = random.randint(road.top, road.bottom)
        
    return Passenger(x, y, city_grid)
