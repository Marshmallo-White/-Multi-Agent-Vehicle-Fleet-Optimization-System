import pygame
import random

# Color definitions
WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GRAY = (100, 100, 100)
YELLOW = (255, 255, 0)
BUILDING_COLORS = [(60, 60, 60), (70, 70, 70), (80, 80, 80)]
BORDER_COLOR = (50, 50, 50)

class CityGrid:
    """
    A city grid with only roads (no buildings or grass background)
    """
    def __init__(self, width=1280, height=960):
        self.block_size = 160
        self.road_width = 40
        
        # Calculate how many full blocks fit in each dimension
        self.h_blocks = width // self.block_size
        self.v_blocks = height // self.block_size
        
        # Adjust width and height to match exact block counts
        self.width = self.h_blocks * self.block_size
        self.height = self.v_blocks * self.block_size
        
        # Grid configuration
        self.building_padding = 15
        self.border_width = 5
        
        # Generate city elements
        self.roads = self.create_roads()
        self.buildings = []  # No buildings
        self.road_markings = self.create_road_markings()
        self.border = self.create_border()
        
        # Generate road nodes for navigation
        self.road_nodes = self.create_road_nodes()

    def create_border(self):
        """Create a border around the entire city"""
        return pygame.Rect(0, 0, self.width, self.height)
    
    def create_road_nodes(self):
        """Create nodes at road intersections for navigation"""
        nodes = []
        
        # Add nodes at each intersection of roads
        for h in range(self.v_blocks + 1):
            y = h * self.block_size + self.road_width // 2
            if h == self.v_blocks:
                y = self.height - self.road_width // 2
                
            for v in range(self.h_blocks + 1):
                x = v * self.block_size + self.road_width // 2
                if v == self.h_blocks:
                    x = self.width - self.road_width // 2
                    
                nodes.append((x, y))
        
        return nodes

    def create_roads(self):
        """Create a grid of roads with consistent spacing"""
        roads = []
        
        # Horizontal roads
        for i in range(self.v_blocks + 1):
            y = i * self.block_size
            # Adjust the last road to be exactly at the edge
            if i == self.v_blocks:
                y = self.height - self.road_width
            roads.append(pygame.Rect(0, y, self.width, self.road_width))
        
        # Vertical roads
        for i in range(self.h_blocks + 1):
            x = i * self.block_size
            # Adjust the last road to be exactly at the edge
            if i == self.h_blocks:
                x = self.width - self.road_width
            roads.append(pygame.Rect(x, 0, self.road_width, self.height))
            
        return roads

    def create_buildings(self):
        """Create buildings in between roads with proper spacing"""
        buildings = []
        
        # Calculate available space for buildings
        building_area = self.block_size - self.road_width
        building_size = building_area - 2*self.building_padding
        
        # Place buildings in blocks
        for row in range(self.v_blocks):
            for col in range(self.h_blocks):
                # Calculate the position of this block's top-left corner
                block_x = col * self.block_size 
                block_y = row * self.block_size
                
                # Calculate the inner block area (after the roads)
                inner_x = block_x + self.road_width
                inner_y = block_y + self.road_width
                
                # Calculate max inner block coordinates
                max_inner_x = (col + 1) * self.block_size
                max_inner_y = (row + 1) * self.block_size
                
                # Ensure we don't exceed right/bottom edges
                if col == self.h_blocks - 1:
                    max_inner_x = self.width - self.road_width
                if row == self.v_blocks - 1:
                    max_inner_y = self.height - self.road_width
                
                # Calculate actual building area dimensions
                inner_width = max_inner_x - inner_x
                inner_height = max_inner_y - inner_y
                
                # Create 2x2 buildings per block
                sub_building_width = (inner_width - 3*self.building_padding) // 2
                sub_building_height = (inner_height - 3*self.building_padding) // 2
                
                for i in range(2):
                    for j in range(2):
                        b_x = inner_x + self.building_padding + i*(sub_building_width + self.building_padding)
                        b_y = inner_y + self.building_padding + j*(sub_building_height + self.building_padding)
                        
                        # Add the building
                        buildings.append(pygame.Rect(b_x, b_y, sub_building_width, sub_building_height))
                            
        return buildings

    def create_road_markings(self):
        """Create dashed road markings"""
        markings = []
        
        # Horizontal markings
        for road in self.roads:
            if road.height == self.road_width:  # Horizontal road
                y = road.y + self.road_width//2 - 2
                for x in range(30, self.width, 60):
                    marking_width = 30
                    # Ensure markings don't exceed the road
                    if x + marking_width > self.width:
                        marking_width = self.width - x
                    if marking_width > 0:
                        markings.append(pygame.Rect(x, y, marking_width, 4))
        
        # Vertical markings
        for road in self.roads:
            if road.width == self.road_width:  # Vertical road
                x = road.x + self.road_width//2 - 2
                for y in range(30, self.height, 60):
                    marking_height = 30
                    # Ensure markings don't exceed the road
                    if y + marking_height > self.height:
                        marking_height = self.height - y
                    if marking_height > 0:
                        markings.append(pygame.Rect(x, y, 4, marking_height))
                    
        return markings

    def draw(self, screen):
        """Draw all city elements (no buildings, no grass, road color background)"""
        screen.fill(GRAY)  # Fill with road color for background
        
        # Draw border
        pygame.draw.rect(screen, BORDER_COLOR, self.border, self.border_width)
        
        # Draw roads
        for road in self.roads:
            pygame.draw.rect(screen, GRAY, road)
            
        # Draw road markings
        for marking in self.road_markings:
            pygame.draw.rect(screen, YELLOW, marking)
        # (No buildings drawn)
    
    def get_random_road_position(self):
        """Return a random position on a road"""
        road = random.choice(self.roads)
        
        if road.width > road.height:  # Horizontal road
            x = random.randint(road.left, road.right)
            y = road.top + road.height // 2
        else:  # Vertical road
            x = road.left + road.width // 2
            y = random.randint(road.top, road.bottom)
            
        return x, y

class Camera:
    """Simple camera system for panning with bounds checking"""
    def __init__(self, width, height, screen_width, screen_height):
        self.offset = (0, 0)
        self.width = width
        self.height = height
        self.screen_width = screen_width
        self.screen_height = screen_height
        
    def pan(self, dx, dy):
        self.offset = (
            max(-(self.width - self.screen_width), min(0, self.offset[0] + dx)),
            max(-(self.height - self.screen_height), min(0, self.offset[1] + dy))
        )
    
    def apply(self, x, y):
        """Apply camera offset to coordinates"""
        return (x + self.offset[0], y + self.offset[1])
    
    def apply_rect(self, rect):
        """Apply camera offset to a rect"""
        return pygame.Rect(
            rect.x + self.offset[0],
            rect.y + self.offset[1],
            rect.width,
            rect.height
        )
