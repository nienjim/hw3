import copy
import random
import numpy as np
import torch
from collections import deque
from Gridworld import Gridworld

action_set = {
    0: 'u',
    1: 'd',
    2: 'l',
    3: 'r',
}

# Standard Q-Network used for Double DQN
def create_standard_model():
    l1 = 64
    l2 = 150
    l3 = 100
    l4 = 4
    model = torch.nn.Sequential(
        torch.nn.Linear(l1, l2),
        torch.nn.ReLU(),
        torch.nn.Linear(l2, l3),
        torch.nn.ReLU(),
        torch.nn.Linear(l3, l4)
    )
    return model

# Dueling Q-Network Architecture
class DuelingQNetwork(torch.nn.Module):
    def __init__(self):
        super(DuelingQNetwork, self).__init__()
        self.feature_layer = torch.nn.Sequential(
            torch.nn.Linear(64, 150),
            torch.nn.ReLU()
        )
        self.value_stream = torch.nn.Sequential(
            torch.nn.Linear(150, 100),
            torch.nn.ReLU(),
            torch.nn.Linear(100, 1)
        )
        self.advantage_stream = torch.nn.Sequential(
            torch.nn.Linear(150, 100),
            torch.nn.ReLU(),
            torch.nn.Linear(100, 4)
        )

    def forward(self, state):
        features = self.feature_layer(state)
        values = self.value_stream(features)
        advantages = self.advantage_stream(features)
        # Combine streams with identifiability constraint (subtracting mean advantage)
        qvals = values + (advantages - advantages.mean(dim=-1, keepdim=True))
        return qvals

def evaluate_policy(model, mode='player', num_games=100, noise_scale=100.0, max_moves=30):
    """Evaluates the given model on test games and returns win percentage."""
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

def train_double_dqn(epochs=1500, mode='player'):
    """Trains a Double DQN model using an online network and a decoupled target network."""
    print(f"\n--- Training Double DQN ({mode} mode) for {epochs} epochs ---")
    model = create_standard_model()
    target_model = copy.deepcopy(model)
    target_model.load_state_dict(model.state_dict())
    
    loss_fn = torch.nn.MSELoss()
    learning_rate = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    gamma = 0.9
    epsilon = 0.3
    losses = []
    
    mem_size = 1000
    batch_size = 200
    replay = deque(maxlen=mem_size)
    max_moves = 50
    sync_freq = 500 # synchronize target network every 500 updates
    step_count = 0
    
    for i in range(epochs):
        game = Gridworld(size=4, mode=mode)
        state1_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        state1 = torch.from_numpy(state1_).float()
        status = 1
        mov = 0
        while status == 1:
            step_count += 1
            mov += 1
            qval = model(state1)
            qval_ = qval.data.numpy()
            if random.random() < epsilon:
                action_ = np.random.randint(0,4)
            else:
                action_ = np.argmax(qval_)
            
            action = action_set[action_]
            game.makeMove(action)
            state2_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
            state2 = torch.from_numpy(state2_).float()
            reward = game.reward()
            done = True if reward != -1 else False
            
            exp = (state1, action_, reward, state2, done)
            replay.append(exp)
            state1 = state2
            
            if len(replay) > batch_size:
                minibatch = random.sample(replay, batch_size)
                state1_batch = torch.cat([s1 for (s1,a,r,s2,d) in minibatch])
                action_batch = torch.Tensor([a for (s1,a,r,s2,d) in minibatch])
                reward_batch = torch.Tensor([r for (s1,a,r,s2,d) in minibatch])
                state2_batch = torch.cat([s2 for (s1,a,r,s2,d) in minibatch])
                done_batch = torch.Tensor([d for (s1,a,r,s2,d) in minibatch])
                
                # Double DQN Update Logic:
                # 1. Select best action using main online network
                Q1_next = model(state2_batch)
                best_actions = torch.argmax(Q1_next, dim=1)
                
                # 2. Evaluate value of best action using target network
                with torch.no_grad():
                    Q2_next = target_model(state2_batch)
                target_qvals = Q2_next.gather(dim=1, index=best_actions.unsqueeze(dim=1)).squeeze()
                
                Y = reward_batch + gamma * ((1 - done_batch) * target_qvals)
                
                Q1 = model(state1_batch)
                X = Q1.gather(dim=1, index=action_batch.long().unsqueeze(dim=1)).squeeze()
                loss = loss_fn(X, Y.detach())
                
                optimizer.zero_grad()
                loss.backward()
                losses.append(loss.item())
                optimizer.step()
                
                # Periodic Synchronization
                if step_count % sync_freq == 0:
                    target_model.load_state_dict(model.state_dict())
                    
            if reward != -1 or mov > max_moves:
                status = 0
                mov = 0
                
        if (i + 1) % 300 == 0:
            avg_loss = np.mean(losses[-50:]) if losses else 0.0
            print(f"Epoch {i+1}/{epochs} | Double DQN Loss: {avg_loss:.4f} | Buffer Size: {len(replay)}")
            
    return model, losses

def train_dueling_dqn(epochs=1500, mode='player'):
    """Trains a Dueling DQN model using separated state-value and advantage streams."""
    print(f"\n--- Training Dueling DQN ({mode} mode) for {epochs} epochs ---")
    model = DuelingQNetwork()
    # Using target network for stability as well
    target_model = copy.deepcopy(model)
    target_model.load_state_dict(model.state_dict())
    
    loss_fn = torch.nn.MSELoss()
    learning_rate = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    gamma = 0.9
    epsilon = 0.3
    losses = []
    
    mem_size = 1000
    batch_size = 200
    replay = deque(maxlen=mem_size)
    max_moves = 50
    sync_freq = 500
    step_count = 0
    
    for i in range(epochs):
        game = Gridworld(size=4, mode=mode)
        state1_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        state1 = torch.from_numpy(state1_).float()
        status = 1
        mov = 0
        while status == 1:
            step_count += 1
            mov += 1
            qval = model(state1)
            qval_ = qval.data.numpy()
            if random.random() < epsilon:
                action_ = np.random.randint(0,4)
            else:
                action_ = np.argmax(qval_)
            
            action = action_set[action_]
            game.makeMove(action)
            state2_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
            state2 = torch.from_numpy(state2_).float()
            reward = game.reward()
            done = True if reward != -1 else False
            
            exp = (state1, action_, reward, state2, done)
            replay.append(exp)
            state1 = state2
            
            if len(replay) > batch_size:
                minibatch = random.sample(replay, batch_size)
                state1_batch = torch.cat([s1 for (s1,a,r,s2,d) in minibatch])
                action_batch = torch.Tensor([a for (s1,a,r,s2,d) in minibatch])
                reward_batch = torch.Tensor([r for (s1,a,r,s2,d) in minibatch])
                state2_batch = torch.cat([s2 for (s1,a,r,s2,d) in minibatch])
                done_batch = torch.Tensor([d for (s1,a,r,s2,d) in minibatch])
                
                Q1 = model(state1_batch)
                with torch.no_grad():
                    Q2_next = target_model(state2_batch)
                    
                Y = reward_batch + gamma * ((1 - done_batch) * torch.max(Q2_next, dim=1)[0])
                X = Q1.gather(dim=1, index=action_batch.long().unsqueeze(dim=1)).squeeze()
                loss = loss_fn(X, Y.detach())
                
                optimizer.zero_grad()
                loss.backward()
                losses.append(loss.item())
                optimizer.step()
                
                if step_count % sync_freq == 0:
                    target_model.load_state_dict(model.state_dict())
                    
            if reward != -1 or mov > max_moves:
                status = 0
                mov = 0
                
        if (i + 1) % 300 == 0:
            avg_loss = np.mean(losses[-50:]) if losses else 0.0
            print(f"Epoch {i+1}/{epochs} | Dueling DQN Loss: {avg_loss:.4f} | Buffer Size: {len(replay)}")
            
    return model, losses

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    print("==================================================")
    print("HW3-2: Enhanced DQN Variants (Player Mode)")
    print("==================================================")
    
    # 1. Double DQN
    double_model, double_losses = train_double_dqn(epochs=1500, mode='player')
    double_win_rate = evaluate_policy(double_model, mode='player', num_games=100)
    print(f"--> Double DQN Evaluation Success Rate: {double_win_rate:.2f}%\n")
    
    # 2. Dueling DQN
    dueling_model, dueling_losses = train_dueling_dqn(epochs=1500, mode='player')
    dueling_win_rate = evaluate_policy(dueling_model, mode='player', num_games=100)
    print(f"--> Dueling DQN Evaluation Success Rate: {dueling_win_rate:.2f}%\n")
    
    print("Comparison Summary:")
    print(f"Double DQN Win Rate : {double_win_rate:.2f}%")
    print(f"Dueling DQN Win Rate: {dueling_win_rate:.2f}%")
