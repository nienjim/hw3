import numpy as np
import torch
import random
from collections import deque
from Gridworld import Gridworld

action_set = {
    0: 'u',
    1: 'd',
    2: 'l',
    3: 'r',
}

def create_model():
    """Creates the standard standard Q-network architecture."""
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

def test_model(model, mode='static', display=True, noise_scale=10.0, max_moves=15):
    """Evaluates a single episode of Gridworld using a greedy policy."""
    i = 0
    test_game = Gridworld(mode=mode)
    state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/noise_scale
    state = torch.from_numpy(state_).float()
    if display:
        print("Initial State:")
        print(test_game.display())
    status = 1
    while status == 1:
        with torch.no_grad():
            qval = model(state)
        qval_ = qval.data.numpy()
        action_ = np.argmax(qval_)
        action = action_set[action_]
        if display:
            print('Move #: %s; Taking action: %s' % (i, action))
        test_game.makeMove(action)
        state_ = test_game.board.render_np().reshape(1,64) + np.random.rand(1,64)/noise_scale
        state = torch.from_numpy(state_).float()
        if display:
            print(test_game.display())
        reward = test_game.reward()
        if reward != -1:
            if reward > 0:
                status = 2
                if display:
                    print("Game won! Reward: %s" % (reward,))
            else:
                status = 0
                if display:
                    print("Game LOST. Reward: %s" % (reward,))
        i += 1
        if i > max_moves:
            if display:
                print("Game lost; too many moves.")
            break
    
    win = True if status == 2 else False
    return win

def evaluate_policy(model, mode='static', num_games=100, noise_scale=10.0, max_moves=15):
    """Evaluates the model over multiple test games and computes win percentage."""
    wins = 0
    for _ in range(num_games):
        if test_model(model, mode=mode, display=False, noise_scale=noise_scale, max_moves=max_moves):
            wins += 1
    win_perc = (wins / num_games) * 100.0
    return win_perc

def train_naive_dqn(epochs=1000, mode='static'):
    """Trains a Naive DQN model without experience replay buffer."""
    print(f"\n--- Training Naive DQN ({mode} mode) for {epochs} epochs ---")
    model = create_model()
    loss_fn = torch.nn.MSELoss()
    learning_rate = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    gamma = 0.9
    epsilon = 1.0
    losses = []
    
    for i in range(epochs):
        game = Gridworld(size=4, mode=mode)
        state_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
        state = torch.from_numpy(state_).float()
        status = 1
        while status == 1:
            qval = model(state)
            qval_ = qval.data.numpy()
            if random.random() < epsilon:
                action_ = np.random.randint(0,4)
            else:
                action_ = np.argmax(qval_)
            
            action = action_set[action_]
            game.makeMove(action)
            state2_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/10.0
            state2 = torch.from_numpy(state2_).float()
            reward = game.reward()
            
            with torch.no_grad():
                newQ = model(state2.reshape(1,64))
            maxQ = torch.max(newQ)
            
            if reward == -1:
                Y = reward + (gamma * maxQ)
            else:
                Y = reward
            Y = torch.Tensor([Y]).detach()
            X = qval.squeeze()[action_]
            loss = loss_fn(X, Y)
            
            optimizer.zero_grad()
            loss.backward()
            losses.append(loss.item())
            optimizer.step()
            state = state2
            if reward != -1:
                status = 0
        if epsilon > 0.1:
            epsilon -= (1.0 / epochs)
            
        if (i + 1) % 200 == 0:
            print(f"Epoch {i+1}/{epochs} | Last Loss: {loss.item():.4f} | Epsilon: {epsilon:.2f}")
            
    return model, losses

def train_experience_replay_dqn(epochs=1000, mode='static'):
    """Trains a DQN model utilizing an Experience Replay Buffer."""
    print(f"\n--- Training Experience Replay DQN ({mode} mode) for {epochs} epochs ---")
    model = create_model()
    loss_fn = torch.nn.MSELoss()
    learning_rate = 1e-3
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    
    gamma = 0.9
    epsilon = 0.3 # use smaller fixed epsilon or exponential decay
    losses = []
    
    mem_size = 1000
    batch_size = 200
    replay = deque(maxlen=mem_size)
    max_moves = 50
    
    for i in range(epochs):
        game = Gridworld(size=4, mode=mode)
        state1_ = game.board.render_np().reshape(1,64) + np.random.rand(1,64)/100.0
        state1 = torch.from_numpy(state1_).float()
        status = 1
        mov = 0
        while status == 1:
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
                    Q2 = model(state2_batch)
                
                Y = reward_batch + gamma * ((1 - done_batch) * torch.max(Q2, dim=1)[0])
                X = Q1.gather(dim=1, index=action_batch.long().unsqueeze(dim=1)).squeeze()
                loss = loss_fn(X, Y.detach())
                
                optimizer.zero_grad()
                loss.backward()
                losses.append(loss.item())
                optimizer.step()
                
            if reward != -1 or mov > max_moves:
                status = 0
                mov = 0
                
        if (i + 1) % 200 == 0:
            avg_loss = np.mean(losses[-50:]) if losses else 0.0
            print(f"Epoch {i+1}/{epochs} | Avg Replay Loss: {avg_loss:.4f} | Buffer Size: {len(replay)}")
            
    return model, losses

if __name__ == "__main__":
    # Ensure reproducibility
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)
    
    print("==================================================")
    print("HW3-1: Naive DQN vs Experience Replay (Static Mode)")
    print("==================================================")
    
    # 1. Train and evaluate Naive DQN
    naive_model, naive_losses = train_naive_dqn(epochs=1000, mode='static')
    naive_win_rate = evaluate_policy(naive_model, mode='static', num_games=100, noise_scale=10.0)
    print(f"--> Naive DQN Evaluation Success Rate: {naive_win_rate:.2f}%\n")
    
    # 2. Train and evaluate Experience Replay DQN
    replay_model, replay_losses = train_experience_replay_dqn(epochs=1000, mode='static')
    replay_win_rate = evaluate_policy(replay_model, mode='static', num_games=100, noise_scale=100.0)
    print(f"--> Experience Replay DQN Evaluation Success Rate: {replay_win_rate:.2f}%\n")
    
    # Demonstrate a single visual episode for the replay model
    print("Visualizing a sample evaluation run using trained Experience Replay policy:")
    test_model(replay_model, mode='static', display=True, noise_scale=100.0)
