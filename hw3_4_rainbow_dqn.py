import copy
import random
import numpy as np
import torch
from Gridworld import Gridworld

action_set = {
    0: 'u',
    1: 'd',
    2: 'l',
    3: 'r',
}

class NoisyLinear(torch.nn.Module):
    """
    Rainbow Component: NoisyNets for parametric exploration.
    Adds factorized Gaussian noise directly to linear layer weights.
    """
    def __init__(self, in_features, out_features, std_init=0.5):
        super(NoisyLinear, self).__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.std_init = std_init

        self.weight_mu = torch.nn.Parameter(torch.empty(out_features, in_features))
        self.weight_sigma = torch.nn.Parameter(torch.empty(out_features, in_features))
        self.bias_mu = torch.nn.Parameter(torch.empty(out_features))
        self.bias_sigma = torch.nn.Parameter(torch.empty(out_features))

        self.register_buffer('weight_epsilon', torch.empty(out_features, in_features))
        self.register_buffer('bias_epsilon', torch.empty(out_features))

        self.reset_parameters()
        self.reset_noise()

    def reset_parameters(self):
        mu_range = 1 / np.sqrt(self.in_features)
        self.weight_mu.data.uniform_(-mu_range, mu_range)
        self.weight_sigma.data.fill_(self.std_init / np.sqrt(self.in_features))
        self.bias_mu.data.uniform_(-mu_range, mu_range)
        self.bias_sigma.data.fill_(self.std_init / np.sqrt(self.out_features))

    def reset_noise(self):
        epsilon_in = self.scale_noise(self.in_features)
        epsilon_out = self.scale_noise(self.out_features)
        self.weight_epsilon.copy_(epsilon_out.outer(epsilon_in))
        self.bias_epsilon.copy_(epsilon_out)

    def scale_noise(self, size):
        x = torch.randn(size)
        return x.sign().mul_(x.abs().sqrt_())

    def forward(self, input):
        if self.training:
            return torch.nn.functional.linear(
                input, 
                self.weight_mu + self.weight_sigma * self.weight_epsilon,
                self.bias_mu + self.bias_sigma * self.bias_epsilon
            )
        else:
            return torch.nn.functional.linear(input, self.weight_mu, self.bias_mu)


class RainbowDuelingQNetwork(torch.nn.Module):
    """
    Integrated Rainbow Architecture combining:
    1. Dueling Streams (State-Value & Advantage)
    2. NoisyNets in hidden representations
    """
    def __init__(self):
        super(RainbowDuelingQNetwork, self).__init__()
        self.feature_layer = torch.nn.Sequential(
            torch.nn.Linear(64, 150),
            torch.nn.ReLU()
        )
        self.value_stream_noisy1 = NoisyLinear(150, 100)
        self.value_stream_noisy2 = NoisyLinear(100, 1)
        
        self.advantage_stream_noisy1 = NoisyLinear(150, 100)
        self.advantage_stream_noisy2 = NoisyLinear(100, 4)

    def forward(self, state):
        features = self.feature_layer(state)
        
        v_hidden = torch.nn.functional.relu(self.value_stream_noisy1(features))
        values = self.value_stream_noisy2(v_hidden)
        
        a_hidden = torch.nn.functional.relu(self.advantage_stream_noisy1(features))
        advantages = self.advantage_stream_noisy2(a_hidden)
        
        qvals = values + (advantages - advantages.mean(dim=-1, keepdim=True))
        return qvals

    def reset_noise(self):
        self.value_stream_noisy1.reset_noise()
        self.value_stream_noisy2.reset_noise()
        self.advantage_stream_noisy1.reset_noise()
        self.advantage_stream_noisy2.reset_noise()


class PrioritizedReplayBuffer:
    """
    Rainbow Component: Prioritized Experience Replay Buffer.
    Samples transitions with probability proportional to absolute TD error.
    Corrects bias using Importance Sampling (IS) weights.
    """
    def __init__(self, capacity=1000, alpha=0.6, beta=0.4):
        self.capacity = capacity
        self.alpha = alpha
        self.beta = beta
        self.buffer = []
        self.priorities = np.zeros((capacity,), dtype=np.float32)
        self.pos = 0

    def append(self, transition):
        max_prio = self.priorities.max() if self.buffer else 1.0
        if len(self.buffer) < self.capacity:
            self.buffer.append(transition)
        else:
            self.buffer[self.pos] = transition
        
        self.priorities[self.pos] = max_prio
        self.pos = (self.pos + 1) % self.capacity

    def sample(self, batch_size):
        if len(self.buffer) == 0:
            return []
        probs = self.priorities[:len(self.buffer)] ** self.alpha
        probs /= probs.sum()
        
        indices = np.random.choice(len(self.buffer), batch_size, p=probs)
        samples = [self.buffer[idx] for idx in indices]
        
        total = len(self.buffer)
        weights = (total * probs[indices]) ** (-self.beta)
        weights /= weights.max()
        
        state, action, reward, next_state, done = zip(*samples)
        return (
            torch.cat(state),
            torch.tensor(action, dtype=torch.long),
            torch.tensor(reward, dtype=torch.float),
            torch.cat(next_state),
            torch.tensor(done, dtype=torch.float),
            indices,
            torch.tensor(weights, dtype=torch.float)
        )

    def update_priorities(self, batch_indices, batch_priorities):
        for idx, prio in zip(batch_indices, batch_priorities):
            self.priorities[idx] = prio + 1e-5

    def __len__(self):
        return len(self.buffer)


def evaluate_rainbow_policy(model, mode='random', num_games=100, noise_scale=100.0, max_moves=30):
    """Evaluates the trained Rainbow model on Random Mode test games."""
    model.eval()
    wins = 0
    for _ in range(num_games):
        test_game = Gridworld(size=4, mode=mode)
        state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/noise_scale
        state = torch.from_numpy(state_).float()
        status = 1
        moves = 0
        while status == 1:
            with torch.no_grad():
                qval = model(state)
            qval_ = qval.data.numpy()
            # Action selection is fully greedy during test phase
            action_ = np.argmax(qval_)
            action = action_set[action_]
            test_game.makeMove(action)
            state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/noise_scale
            state = torch.from_numpy(state_).float()
            reward = test_game.reward()
            if reward != -1:
                if reward > 0:
                    status = 2 # won
                else:
                    status = 0 # lost
            moves += 1
            if moves > max_moves:
                break
        if status == 2:
            wins += 1
    return (wins / num_games) * 100.0


def train_rainbow_dqn(epochs=1500, mode='random'):
    """
    Main training loop for Rainbow DQN incorporating:
    1. Double Q-learning Target
    2. Dueling Network
    3. NoisyNets Exploration
    4. Prioritized Experience Replay (PER)
    """
    print(f"\n--- Training Rainbow DQN ({mode} mode) for {epochs} epochs ---")
    model = RainbowDuelingQNetwork()
    target_model = copy.deepcopy(model)
    target_model.load_state_dict(model.state_dict())
    
    loss_fn = torch.nn.MSELoss(reduction='none') # Don't average immediately to apply IS weights
    learning_rate = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    gamma = 0.9
    losses = []
    
    buffer = PrioritizedReplayBuffer(capacity=1000)
    batch_size = 200
    max_moves = 50
    sync_freq = 500
    step_count = 0
    
    for i in range(epochs):
        game = Gridworld(size=4, mode=mode)
        state1_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        state1 = torch.from_numpy(state1_).float()
        status = 1
        mov = 0
        
        # Resample noise at start of episode
        model.reset_noise()
        target_model.reset_noise()
        
        while status == 1:
            step_count += 1
            mov += 1
            
            # Action selection uses NoisyNets directly without epsilon greedy logic
            with torch.no_grad():
                qval = model(state1)
            action_ = torch.argmax(qval).item()
            
            action = action_set[action_]
            game.makeMove(action)
            state2_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
            state2 = torch.from_numpy(state2_).float()
            reward = game.reward()
            done = True if reward != -1 else False
            
            # Append transition to PER buffer
            buffer.append((state1, action_, reward, state2, done))
            state1 = state2
            
            if len(buffer) >= batch_size:
                # Sample batch based on PER probabilities
                states, actions, rewards, next_states, dones, indices, weights = buffer.sample(batch_size)
                
                # Double DQN logic: Choose action using online net
                Q1_next = model(next_states)
                best_actions = torch.argmax(Q1_next, dim=1)
                
                # Evaluate action using target net
                with torch.no_grad():
                    Q2_next = target_model(next_states)
                target_qvals = Q2_next.gather(dim=1, index=best_actions.unsqueeze(dim=1)).squeeze()
                
                Y = rewards + gamma * ((1 - dones) * target_qvals)
                
                Q1 = model(states)
                X = Q1.gather(dim=1, index=actions.long().unsqueeze(dim=1)).squeeze()
                
                # Element-wise TD error for updating PER priorities
                elementwise_loss = loss_fn(X, Y.detach())
                
                # Update buffer priorities with absolute TD errors
                td_errors = torch.abs(X.detach() - Y.detach()).numpy()
                buffer.update_priorities(indices, td_errors)
                
                # Apply Importance Sampling weights to training loss
                loss = (elementwise_loss * weights).mean()
                
                optimizer.zero_grad()
                loss.backward()
                losses.append(loss.item())
                optimizer.step()
                
                # Resample noise per step for exploratory stability
                model.reset_noise()
                target_model.reset_noise()
                
                if step_count % sync_freq == 0:
                    target_model.load_state_dict(model.state_dict())
                    
            if reward != -1 or mov > max_moves:
                status = 0
                mov = 0
                
        if (i + 1) % 300 == 0:
            avg_loss = np.mean(losses[-50:]) if losses else 0.0
            print(f"Epoch {i+1}/{epochs} | Rainbow DQN Loss: {avg_loss:.4f} | Buffer Size: {len(buffer)}")
            
    return model, losses

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    print("==================================================")
    print("HW3-4 (Bonus): Rainbow DQN for Random Mode GridWorld")
    print("Components Integrated: Double Q-learning, Dueling Net, NoisyNets, PER Buffer")
    print("==================================================")
    
    rainbow_model, rainbow_losses = train_rainbow_dqn(epochs=1500, mode='random')
    win_rate = evaluate_rainbow_policy(rainbow_model, mode='random', num_games=100)
    
    print(f"\n--> Rainbow DQN Evaluation Success Rate: {win_rate:.2f}%\n")
