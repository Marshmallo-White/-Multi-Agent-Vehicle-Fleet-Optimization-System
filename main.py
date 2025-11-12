import sys
import pygame

def main():
    """Entry point for the taxi fleet optimization project"""
    # Default to algorithmic mode
    mode = "algo"
    accelerated = False
    
    # Check for command line arguments
    if len(sys.argv) > 1:
        arg = sys.argv[1].lower()
        if arg in ["rl", "reinforcement"]:
            mode = "rl"
        elif arg in ["fast", "accelerated", "turbo"]:
            mode = "rl"
            accelerated = True
    
    # Initialize pygame for menu
    pygame.init()
    screen = pygame.display.set_mode((400, 300))
    pygame.display.set_caption("Taxi Fleet Optimization")
    font = pygame.font.SysFont(None, 36)
    small_font = pygame.font.SysFont(None, 24)
    
    # Menu colors
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GRAY = (100, 100, 100)
    LIGHT_GRAY = (200, 200, 200)
    
    # Menu loop
    running = True
    while running:
        screen.fill(GRAY)
        
        # Draw title
        title = font.render("Taxi Fleet Optimization", True, WHITE)
        screen.blit(title, (50, 30))
        
        # Draw subtitle
        subtitle = small_font.render("Select simulation mode:", True, WHITE)
        screen.blit(subtitle, (120, 80))
        
        # Draw buttons
        algo_button = pygame.Rect(50, 120, 300, 50)
        rl_button = pygame.Rect(50, 190, 300, 50)
        
        # Check if mouse is over buttons and adjust color
        mouse_pos = pygame.mouse.get_pos()
        
        # Algorithmic button
        if algo_button.collidepoint(mouse_pos):
            pygame.draw.rect(screen, LIGHT_GRAY, algo_button)
        else:
            pygame.draw.rect(screen, WHITE, algo_button)
            
        # RL button
        if rl_button.collidepoint(mouse_pos):
            pygame.draw.rect(screen, LIGHT_GRAY, rl_button)
        else:
            pygame.draw.rect(screen, WHITE, rl_button)
        
        # Button text
        algo_text = font.render("Algorithmic Mode", True, BLACK)
        rl_text = font.render("Reinforcement Learning", True, BLACK)
        
        screen.blit(algo_text, (85, 130))
        screen.blit(rl_text, (60, 200))
        
        # Handle events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
                sys.exit()
                
            if event.type == pygame.MOUSEBUTTONDOWN:
                if algo_button.collidepoint(event.pos):
                    mode = "algo"
                    running = False
                elif rl_button.collidepoint(event.pos):
                    mode = "rl"
                    running = False
        
        pygame.display.flip()
    
    # Start the selected simulation mode
    if mode == "algo":
        from simulation import Simulation
        print("Starting simulation with algorithmic movement...")
        sim = Simulation()
        sim.run()
    else:
        from simulation_rl import SimulationRL
        if accelerated:
            print("Starting ACCELERATED reinforcement learning training...")
            sim = SimulationRL(training_mode=True)
            sim.train(accelerated=True)
        else:
            print("Starting simulation with reinforcement learning...")
            sim = SimulationRL()
            sim.run()

if __name__ == "__main__":
    # Print usage info if no args provided
    if len(sys.argv) <= 1:
        print("\nUsage: python main.py [mode]")
        print("  Modes:")
        print("    algo       - Run simulation with algorithmic movement")
        print("    rl         - Run simulation with reinforcement learning")
        print("    fast       - Run accelerated training (headless, max GPU utilization)\n")
    
    main()
