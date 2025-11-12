import pygame
import sys
import random
import math
from city_grid import CityGrid, Camera
from taxi_agent import Taxi
from passenger_agent import Passenger, generate_random_passenger

class Simulation:
    def __init__(self, width=1280, height=960):
        # Initialize pygame
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Taxi Fleet Optimization Simulation")
        
        # Create city
        self.city = CityGrid(width, height)
        self.camera = Camera(self.city.width, self.city.height, width, height)
        
        # Create initial taxis
        self.taxis = []
        self.num_taxis = 5
        self.initialize_taxis()
        
        # Passenger management
        self.passengers = []
        self.passenger_spawn_timer = 0
        self.passenger_spawn_rate = 180  # Frames between spawns (3 seconds at 60 FPS)
        self.max_passengers = 10
        
        # Statistics
        self.passengers_delivered = 0
        self.total_distance_traveled = 0
        
        # Game clock
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont(None, 24)
    
    def initialize_taxis(self):
        """Create initial taxis at different road positions"""
        for i in range(self.num_taxis):
            # Place taxis on random road positions
            road = random.choice(self.city.roads)
            
            if road.width > road.height:  # Horizontal road
                x = random.randint(road.left, road.right)
                y = road.top + road.height // 2
            else:  # Vertical road
                x = road.left + road.width // 2
                y = random.randint(road.top, road.bottom)
                
            self.taxis.append(Taxi(x, y))
    
    def spawn_passenger(self):
        """Spawn a new passenger if conditions are met"""
        if len(self.passengers) < self.max_passengers:
            new_passenger = generate_random_passenger(self.city)
            self.passengers.append(new_passenger)
    
    def update(self):
        """Update simulation state"""
        # Update passenger spawn timer
        self.passenger_spawn_timer += 1
        if self.passenger_spawn_timer >= self.passenger_spawn_rate:
            self.spawn_passenger()
            self.passenger_spawn_timer = 0
        
        # Update taxis
        for taxi in self.taxis:
            # Store previous position to calculate distance traveled
            prev_x, prev_y = taxi.x, taxi.y
            
            # Update taxi
            taxi.update(self.city.buildings, self.city.roads, self.passengers)
            
            # Calculate distance traveled
            dx = taxi.x - prev_x
            dy = taxi.y - prev_y
            distance = math.sqrt(dx*dx + dy*dy)
            self.total_distance_traveled += distance
        
        # Detect and resolve taxi collisions
        self.detect_taxi_collisions()
        
        # Update passengers
        for passenger in self.passengers[:]:  # Copy the list to safely remove elements
            passenger.update()
            
            # Remove delivered passengers
            if passenger.status == "delivered":
                self.passengers.remove(passenger)
                self.passengers_delivered += 1
    
    def detect_taxi_collisions(self):
        """Detect and resolve collisions between taxis (DISABLED: allow taxis to pass through each other)"""
        pass  # No collision handling, taxis pass through each other
    
    def handle_events(self):
        """Handle user input and events"""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            
            # Handle key events for camera movement
            keys = pygame.key.get_pressed()
            pan_speed = 15
            if keys[pygame.K_LEFT]:
                self.camera.pan(pan_speed, 0)
            if keys[pygame.K_RIGHT]:
                self.camera.pan(-pan_speed, 0)
            if keys[pygame.K_UP]:
                self.camera.pan(0, pan_speed)
            if keys[pygame.K_DOWN]:
                self.camera.pan(0, -pan_speed)
        
        return True
    
    def draw(self):
        """Draw the simulation"""
        # Draw city
        city_surface = pygame.Surface((self.city.width, self.city.height))
        self.city.draw(city_surface)
        
        # Draw passengers (on the city surface, with camera offset applied later)
        for passenger in self.passengers:
            if passenger.status != "in_taxi":  # Only draw passengers that aren't in taxis
                passenger.draw(city_surface)
        
        # Draw taxis (on the city surface, with camera offset applied later)
        for taxi in self.taxis:
            taxi.draw(city_surface)
        
        # Apply camera offset and draw the city
        self.screen.blit(city_surface, self.camera.offset)
        
        # Draw statistics
        self.draw_stats()
        
        # Update the display
        pygame.display.flip()
    
    def draw_stats(self):
        """Draw statistics on the screen"""
        stats_bg = pygame.Rect(10, 10, 300, 80)
        pygame.draw.rect(self.screen, (0, 0, 0, 128), stats_bg)
        
        # Display stats as text
        y_offset = 15
        for text in [
            f"Taxis: {self.num_taxis}",
            f"Waiting Passengers: {sum(1 for p in self.passengers if p.status == 'waiting')}",
            f"Passengers Delivered: {self.passengers_delivered}",
            f"Total Distance: {self.total_distance_traveled:.1f}"
        ]:
            text_surface = self.font.render(text, True, (255, 255, 255))
            self.screen.blit(text_surface, (20, y_offset))
            y_offset += 20
    
    def run(self):
        """Main simulation loop"""
        running = True
        while running:
            # Handle events
            running = self.handle_events()
            
            # Update simulation
            self.update()
            
            # Draw everything
            self.draw()
            
            # Cap the frame rate
            self.clock.tick(60)
        
        # Clean up
        pygame.quit()
        sys.exit()


if __name__ == "__main__":
    # Start the simulation
    sim = Simulation()
    sim.run()
