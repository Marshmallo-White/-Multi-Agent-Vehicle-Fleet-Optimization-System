import pygame
import sys
import random
import math
import numpy as np
import os
import glob
import re
from city_grid import CityGrid, Camera
from taxi_agent_rl import TaxiRL
from passenger_agent import Passenger, generate_random_passenger
from maddpg import MADDPG

class SimulationRL:
    def __init__(self, width=1280, height=960, training_mode=False):
        # Initialize pygame
        pygame.init()
        self.width = width
        self.height = height
        self.screen = pygame.display.set_mode((width, height))
        pygame.display.set_caption("Taxi Fleet Optimization - RL Mode")
        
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
        
        # RL parameters
        self.training_mode = training_mode
        
        # Define state and action dimensions
        self.state_dim = 20  # Updated to match new state vector with directional information
        self.action_dim = 2  # [acceleration, steering]
        
        # Initialize MADDPG
        self.maddpg = MADDPG(self.state_dim, self.action_dim, self.num_taxis)
        
        # Training params
        self.episode = 0
        self.max_episodes = 10000
        self.max_steps = 10000
        self.step_count = 0
        self.episode_rewards = []
        self.exploration_noise = 0.5  # Increased initial exploration noise
        self.min_exploration_noise = 0.1  # Set minimum exploration noise
        self.noise_decay = 0.9995  # Slower decay factor for exploration noise
        
        # Create models directory
        os.makedirs("models", exist_ok=True)
        
        # Auto-load the most recent model if it exists
        self.latest_model_path = self.find_latest_model()
        if self.latest_model_path:
            try:
                # Extract episode number from filename
                episode_match = re.search(r'episode_(\d+)', self.latest_model_path)
                if episode_match:
                    self.episode = int(episode_match.group(1))
                    print(f"Loaded model from episode {self.episode}")
                
                # Load the model
                self.maddpg.load(self.latest_model_path)
                print(f"Successfully loaded model: {self.latest_model_path}")
                
                # Adjust exploration noise based on episode
                # Decay the noise as if we've been training all this time
                self.exploration_noise *= self.noise_decay ** self.episode
                print(f"Adjusted exploration noise to {self.exploration_noise:.4f}")
            except Exception as e:
                print(f"Error loading model: {e}")
                # Reset episode if loading failed
                self.episode = 0
    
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
                
            self.taxis.append(TaxiRL(x, y))
    
    def spawn_passenger(self):
        """Spawn a new passenger if conditions are met"""
        if len(self.passengers) < self.max_passengers:
            new_passenger = generate_random_passenger(self.city)
            self.passengers.append(new_passenger)
    
    def update(self):
        """Update simulation state"""
        # Reset rewards at start of step
        for taxi in self.taxis:
            taxi.reset_rewards()
        
        # Update passenger spawn timer
        self.passenger_spawn_timer += 1
        if self.passenger_spawn_timer >= self.passenger_spawn_rate:
            self.spawn_passenger()
            self.passenger_spawn_timer = 0
        
        # Collect states for all taxis
        states = []
        for taxi in self.taxis:
            state = taxi.get_state(self.city, self.passengers, self.taxis)
            states.append(state)
        
        # Get actions from MADDPG for each taxi
        actions = self.maddpg.get_actions(states, max(self.exploration_noise, self.min_exploration_noise))
        
        # Update taxis
        for i, taxi in enumerate(self.taxis):
            # Store previous position to calculate distance traveled
            prev_x, prev_y = taxi.x, taxi.y
            
            # Update taxi with RL action
            taxi.update(self.city.buildings, self.city.roads, self.passengers, actions[i])
            
            # Calculate distance traveled
            dx = taxi.x - prev_x
            dy = taxi.y - prev_y
            distance = math.sqrt(dx*dx + dy*dy)
            self.total_distance_traveled += distance
        
        # Update passengers
        for passenger in self.passengers[:]:  # Copy the list to safely remove elements
            passenger.update()
            
            # Remove delivered passengers
            if passenger.status == "delivered":
                self.passengers.remove(passenger)
                self.passengers_delivered += 1
        
        # Handle RL learning
        if self.training_mode:
            # Get next states
            next_states = []
            for taxi in self.taxis:
                next_state = taxi.get_state(self.city, self.passengers, self.taxis)
                next_states.append(next_state)
            
            # Get rewards and done flags
            rewards = [taxi.reward for taxi in self.taxis]
            
            # Track total rewards per episode for better learning signals
            episode_reward = sum(rewards)
            
            # More meaningful done flags based on passenger delivery or timeout
            dones = [False for _ in self.taxis]
            
            # Add experience to replay buffer
            self.maddpg.buffer.add(states, actions, rewards, next_states, dones)
            
            # Learn from experiences - more frequent updates
            if self.step_count % 5 == 0:  # Learn every 5 steps (was 10)
                critic_loss, actor_loss = self.maddpg.learn()
            
            # Update step count
            self.step_count += 1
            
            # Decay exploration noise but maintain minimum
            self.exploration_noise = max(self.min_exploration_noise, self.exploration_noise * self.noise_decay)
            
            # Save model periodically
            save_interval = 5000  # More frequent saving (was 10000)
            if self.step_count % save_interval == 0:
                save_path = f"models/episode_{self.episode}"  
                self.maddpg.save(save_path)
                print(f"Model saved to {save_path}")
    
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
        
        # Draw passengers
        for passenger in self.passengers:
            passenger.draw(city_surface)
        
        # Draw taxis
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
        stats_bg = pygame.Rect(10, 10, 300, 100)
        pygame.draw.rect(self.screen, (0, 0, 0, 128), stats_bg)
        
        # Display stats as text
        y_offset = 15
        for text in [
            f"Taxis: {self.num_taxis}",
            f"Waiting Passengers: {sum(1 for p in self.passengers if p.status == 'waiting')}",
            f"Passengers Delivered: {self.passengers_delivered}",
            f"Total Distance: {self.total_distance_traveled:.1f}",
            f"Training: {'ON' if self.training_mode else 'OFF'}"
        ]:
            text_surface = self.font.render(text, True, (255, 255, 255))
            self.screen.blit(text_surface, (20, y_offset))
            y_offset += 20
    
    def run(self):
        """Main simulation loop for interactive mode"""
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
    
    def find_latest_model(self):
        """Find the most recent model directory to load"""
        models_dir = "models"
        if not os.path.exists(models_dir):
            print(f"Models directory '{models_dir}' not found. Starting from scratch.")
            return None

        potential_dirs = [d for d in os.listdir(models_dir) 
                          if os.path.isdir(os.path.join(models_dir, d)) and d.startswith("episode_")]
        
        if not potential_dirs:
            print("No saved model directories found starting with 'episode_'. Starting from scratch.")
            return None
        
        # Extract episode numbers and find the highest
        latest_model_dir = None
        highest_episode = -1
        
        for dir_name in potential_dirs:
            try:
                episode_match = re.search(r'episode_(\d+)', dir_name)
                if episode_match:
                    episode_num = int(episode_match.group(1))
                    if episode_num > highest_episode:
                        highest_episode = episode_num
                        latest_model_dir = os.path.join(models_dir, dir_name)
            except Exception as e:
                print(f"Error parsing directory name {dir_name}: {e}")
                pass # Ignore directories that don't match the pattern or cause errors
        
        if latest_model_dir:
            print(f"Found latest model directory: {latest_model_dir} (Episode {highest_episode})")
            return latest_model_dir
        else:
            print("No valid model directories found. Starting from scratch.")
            return None
    
    def train(self, accelerated=False):
        """Training loop for reinforcement learning
        
        Args:
            accelerated: If True, runs in high-performance mode with minimal rendering
                       and maximum GPU utilization
        """
        self.training_mode = True
        
        # Continue from the last episode if a model was loaded
        start_episode = self.episode
        
        if accelerated:
            print(f"Starting ACCELERATED training from episode {start_episode}")
            return self.train_accelerated(start_episode)
        else:
            print(f"Starting normal training from episode {start_episode}")
        
        for episode in range(start_episode, self.max_episodes):
            self.episode = episode
            self.reset_environment()
            
            episode_reward = 0
            
            for step in range(self.max_steps):
                # Update simulation
                self.update()
                
                # Sum rewards across all taxis
                step_reward = sum(taxi.reward for taxi in self.taxis)
                episode_reward += step_reward
                
                # Occasional rendering during training for visualization
                if episode % 10 == 0 and step % 100 == 0:
                    self.draw()
                    pygame.display.flip()
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT:
                            pygame.quit()
                            return
                
                # Check if all passengers are delivered and there are no more waiting
                if len(self.passengers) == 0 and step > 100:
                    break
            
            # Track episode rewards
            self.episode_rewards.append(episode_reward)
            
            # Print progress
            print(f"Episode {episode}, Reward: {episode_reward:.2f}, " 
                 f"Passengers: {self.passengers_delivered}, "
                 f"Exploration: {self.exploration_noise:.4f}")
            
            # Save model
            if episode % 100 == 0:
                save_path = f"models/episode_{episode}"  
                self.maddpg.save(save_path)
                print(f"Model saved to {save_path}")
                
    def train_accelerated(self, start_episode):
        """High-performance training loop that maximizes GPU utilization
        
        This mode runs with minimal rendering and focuses on maximum 
        training throughput for faster learning.
        """
        import time
        from tqdm import tqdm  # For progress bars
        
        # Optimize batch size for GPU training
        original_batch_size = self.maddpg.batch_size
        self.maddpg.batch_size = 512  # Larger batch size for better GPU utilization
        
        # Adjust training parameters for acceleration
        learning_interval = 25       # Learn less frequently but more intensively
        updates_per_learn = 5        # Multiple updates per learning step
        saving_interval = 50         # Save model more frequently
        time_start = time.time()
        
        print("============================================")
        print(" ACCELERATED TRAINING MODE ACTIVATED ")
        print("============================================")
        print(f"Batch size: {self.maddpg.batch_size} | Learning interval: {learning_interval}")
        print(f"Updates per learn: {updates_per_learn} | Saving interval: {saving_interval}")
        print("Note: Visuals are disabled to maximize training speed")
        
        try:
            # Main training loop
            for episode in tqdm(range(start_episode, self.max_episodes), desc="Training episodes"):
                self.episode = episode
                self.reset_environment()
                
                episode_reward = 0
                step_progress = tqdm(range(self.max_steps), desc=f"Episode {episode} steps", leave=False)
                
                for step in step_progress:
                    # Update simulation without rendering
                    self.update()
                    
                    # Sum rewards across all taxis
                    step_reward = sum(taxi.reward for taxi in self.taxis)
                    episode_reward += step_reward
                    
                    # More intensive learning
                    if step % learning_interval == 0 and len(self.maddpg.buffer) >= self.maddpg.batch_size:
                        avg_critic_loss = 0
                        avg_actor_loss = 0
                        
                        # Multiple learning updates per interval
                        for _ in range(updates_per_learn):
                            critic_loss, actor_loss = self.maddpg.learn()
                            avg_critic_loss += critic_loss / updates_per_learn
                            avg_actor_loss += actor_loss / updates_per_learn
                        
                        step_progress.set_postfix({
                            'reward': f"{step_reward:.2f}", 
                            'critic_loss': f"{avg_critic_loss:.4f}",
                            'actor_loss': f"{avg_actor_loss:.4f}"
                        })
                    
                    # Check if all passengers are delivered
                    if len(self.passengers) == 0 and step > 100:
                        break
                
                # Track episode rewards
                self.episode_rewards.append(episode_reward)
                
                # Update exploration noise
                self.exploration_noise *= self.noise_decay
                
                # Print progress
                elapsed = time.time() - time_start
                hours, remainder = divmod(elapsed, 3600)
                minutes, seconds = divmod(remainder, 60)
                
                # Periodically save the model (more frequently than normal mode)
                if episode % saving_interval == 0 or episode == self.max_episodes - 1:
                    save_path = f"models/episode_{episode}"  
                    self.maddpg.save(save_path)
                    print(f" Episode {episode}, Reward: {episode_reward:.2f}, Passengers: {self.passengers_delivered}, "  
                          f"Exploration: {self.exploration_noise:.4f}, Time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
            
        except KeyboardInterrupt:
            print("\nTraining interrupted by user")
        
        finally:
            # Restore original batch size
            self.maddpg.batch_size = original_batch_size
            
            # Final save
            final_save_path = f"models/episode_{self.episode}"  
            self.maddpg.save(final_save_path)
            print(f"\nTraining complete. Final model saved to {final_save_path}")
            
            # Training statistics
            total_time = time.time() - time_start
            hours, remainder = divmod(total_time, 3600)
            minutes, seconds = divmod(remainder, 60)
            
            episodes_completed = self.episode - start_episode + 1
            time_per_episode = total_time / max(1, episodes_completed)
            
            print(f"\n TRAINING SUMMARY")
            print(f"Total training time: {int(hours)}h {int(minutes)}m {int(seconds)}s")
            print(f"Episodes completed: {episodes_completed}")
            print(f"Time per episode: {time_per_episode:.2f}s")
            print(f"Passengers delivered: {self.passengers_delivered}")
            print(f"Final exploration noise: {self.exploration_noise:.6f}")
    
    def reset_environment(self):
        """Reset the environment for a new training episode"""
        # Clear passengers
        self.passengers = []
        
        # Reset taxis to random positions
        self.taxis = []
        self.initialize_taxis()
        
        # Reset statistics
        self.passengers_delivered = 0
        self.total_distance_traveled = 0
        self.passenger_spawn_timer = 0
        
        # Spawn initial passengers
        for _ in range(5):
            self.spawn_passenger()

if __name__ == "__main__":
    # Run in interactive mode by default
    sim = SimulationRL(training_mode=False)
    
    # To run training mode:
    # sim.train()
    
    # Run interactive simulation
    sim.run()
