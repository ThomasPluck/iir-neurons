"""
FIR-IIR RTRL Agent for MinAtar (Policy Gradient Only)

Architecture:
    CNN (stateless) -> FIR-IIR Layers (RTRL) -> Policy Head (immediate gradients)

Key design choices:
    - REINFORCE policy gradient with reward scaling
    - RTRL eligibility traces for FIR-IIR layers (temporal credit assignment)
    - Policy head uses immediate gradients (stateless)
    - CNN also gets gradients via backprop (stateless)
    - IIR filter coefficients clamped for stability (poles inside unit circle)
"""

import jax
import jax.numpy as jnp
from jax import random, lax, jit
from flax import struct
from typing import Tuple, Any, NamedTuple
import time
import gymnax


# ============================================================================
# Configuration
# ============================================================================

@struct.dataclass
class Config:
    """Training configuration"""
    lr: float = 1e-4
    entropy_coef: float = 0.01


# ============================================================================
# Data Structures
# ============================================================================

@struct.dataclass
class FIRIIRParams:
    """FIR-IIR layer parameters"""
    W: jnp.ndarray      # (out, in)
    b: jnp.ndarray      # (out,)
    a0: jnp.ndarray     # (out,) AR coefficients
    a1: jnp.ndarray
    b0: jnp.ndarray     # (out,) MA coefficients
    b1: jnp.ndarray


@struct.dataclass
class FIRIIRState:
    """FIR-IIR layer state + eligibility traces"""
    # Neuron state
    z_curr: jnp.ndarray
    z_prev: jnp.ndarray
    y_curr: jnp.ndarray
    y_prev: jnp.ndarray
    x_prev: jnp.ndarray
    x_prev2: jnp.ndarray
    # RTRL eligibility traces (same IIR dynamics)
    e_W_curr: jnp.ndarray
    e_W_prev: jnp.ndarray
    e_b_curr: jnp.ndarray
    e_b_prev: jnp.ndarray
    e_a0_curr: jnp.ndarray
    e_a0_prev: jnp.ndarray
    e_a1_curr: jnp.ndarray
    e_a1_prev: jnp.ndarray
    e_b0_curr: jnp.ndarray
    e_b0_prev: jnp.ndarray
    e_b1_curr: jnp.ndarray
    e_b1_prev: jnp.ndarray


@struct.dataclass
class CNNParams:
    """Stateless CNN encoder"""
    conv1_w: jnp.ndarray
    conv1_b: jnp.ndarray
    conv2_w: jnp.ndarray
    conv2_b: jnp.ndarray


@struct.dataclass
class HeadParams:
    """Policy head only"""
    policy_w: jnp.ndarray
    policy_b: jnp.ndarray


@struct.dataclass
class NetworkParams:
    cnn: CNNParams
    firiir: Tuple[FIRIIRParams, ...]
    heads: HeadParams


@struct.dataclass
class NetworkState:
    firiir: Tuple[FIRIIRState, ...]


class Transition(NamedTuple):
    done: jnp.ndarray
    reward: jnp.ndarray
    log_prob: jnp.ndarray
    entropy: jnp.ndarray
    actor_loss: jnp.ndarray


# ============================================================================
# Initialization
# ============================================================================

def init_firiir_params(key, in_dim, out_dim, init_scale=0.01):
    k1, k2, k3, k4, k5, k6 = random.split(key, 6)
    return FIRIIRParams(
        W=random.normal(k1, (out_dim, in_dim)) * init_scale,
        b=jnp.zeros(out_dim),
        # Filter params: uniform [-0.5, 0.5] for interesting dynamics
        a0=random.uniform(k2, (out_dim,), minval=-0.01, maxval=0.01),
        a1=random.uniform(k3, (out_dim,), minval=-0.01, maxval=0.01),
        b0=random.uniform(k4, (out_dim,), minval=-0.01, maxval=0.01),
        b1=random.uniform(k1, (out_dim,), minval=-0.01, maxval=0.01),
    )


def init_firiir_state(in_dim, out_dim):
    return FIRIIRState(
        z_curr=jnp.zeros(out_dim),
        z_prev=jnp.zeros(out_dim),
        y_curr=jnp.zeros(out_dim),
        y_prev=jnp.zeros(out_dim),
        x_prev=jnp.zeros(in_dim),
        x_prev2=jnp.zeros(in_dim),
        e_W_curr=jnp.zeros((out_dim, in_dim)),
        e_W_prev=jnp.zeros((out_dim, in_dim)),
        e_b_curr=jnp.zeros(out_dim),
        e_b_prev=jnp.zeros(out_dim),
        e_a0_curr=jnp.zeros(out_dim),
        e_a0_prev=jnp.zeros(out_dim),
        e_a1_curr=jnp.zeros(out_dim),
        e_a1_prev=jnp.zeros(out_dim),
        e_b0_curr=jnp.zeros(out_dim),
        e_b0_prev=jnp.zeros(out_dim),
        e_b1_curr=jnp.zeros(out_dim),
        e_b1_prev=jnp.zeros(out_dim),
    )


def init_cnn_params(key, in_channels=4):
    k1, k2 = random.split(key)
    return CNNParams(
        conv1_w=random.normal(k1, (3, 3, in_channels, 16)) * 0.1,
        conv1_b=jnp.zeros(16),
        conv2_w=random.normal(k2, (3, 3, 16, 32)) * 0.1,
        conv2_b=jnp.zeros(32),
    )


def init_head_params(key, hidden_dim, num_actions):
    return HeadParams(
        policy_w=random.normal(key, (num_actions, hidden_dim)) * 0.01,
        policy_b=jnp.zeros(num_actions),
    )


def init_network(key, obs_shape, hidden_dims, num_actions, config):
    keys = random.split(key, 4)
    
    in_channels = obs_shape[-1]
    cnn = init_cnn_params(keys[0], in_channels)
    
    # CNN output: 10x10 -> 8x8 -> 6x6, 32 channels = 1152
    cnn_out_dim = 6 * 6 * 32
    
    # FIR-IIR layers
    layer_dims = [cnn_out_dim] + list(hidden_dims)
    firiir_params = []
    firiir_states = []
    for i, (d_in, d_out) in enumerate(zip(layer_dims[:-1], layer_dims[1:])):
        k = random.fold_in(keys[1], i)
        firiir_params.append(init_firiir_params(k, d_in, d_out))
        firiir_states.append(init_firiir_state(d_in, d_out))
    
    # Heads
    heads = init_head_params(keys[2], hidden_dims[-1], num_actions)
    
    params = NetworkParams(cnn=cnn, firiir=tuple(firiir_params), heads=heads)
    state = NetworkState(firiir=tuple(firiir_states))
    
    return params, state


def reset_state(params):
    """Reset recurrent state (call on episode boundary)"""
    firiir_states = []
    for p in params.firiir:
        in_dim, out_dim = p.W.shape[1], p.W.shape[0]
        firiir_states.append(init_firiir_state(in_dim, out_dim))
    return NetworkState(firiir=tuple(firiir_states))


# ============================================================================
# Forward Pass
# ============================================================================

def cnn_forward(params, obs):
    """Stateless CNN: (H,W,C) -> (flat,)
    
    Returns activations at each layer for gradient computation
    """
    x = obs[None, ...]  # add batch
    
    # Conv1
    conv1_out = lax.conv_general_dilated(x, params.conv1_w, (1,1), 'VALID',
                                  dimension_numbers=('NHWC','HWIO','NHWC'))
    conv1_out = conv1_out + params.conv1_b
    relu1_out = jax.nn.relu(conv1_out)
    
    # Conv2
    conv2_out = lax.conv_general_dilated(relu1_out, params.conv2_w, (1,1), 'VALID',
                                  dimension_numbers=('NHWC','HWIO','NHWC'))
    conv2_out = conv2_out + params.conv2_b
    relu2_out = jax.nn.relu(conv2_out)
    
    flat_out = relu2_out.reshape(-1)
    
    # Store activations for backprop
    activations = {
        'input': x,
        'conv1': conv1_out,
        'relu1': relu1_out,
        'conv2': conv2_out,
        'relu2': relu2_out,
        'flat': flat_out
    }
    
    return flat_out, activations


def firiir_forward(params, state, x):
    """FIR-IIR layer with RTRL eligibility trace update
    
    Dynamics: y[t+1] = z[t+1] + b0*z[t] + b1*z[t-1] - a0*y[t] - a1*y[t-1]
    where z[t+1] = W @ x[t] + b
    
    Eligibility traces follow same IIR dynamics (key insight!)
    """
    # Clamp filter coefficients for stability (poles inside unit circle)
    a0 = jnp.clip(params.a0, -0.95, 0.95)
    a1 = jnp.clip(params.a1, -0.95, 0.95)
    b0 = params.b0
    b1 = params.b1
    
    # Forward dynamics
    z_new = params.W @ x + params.b
    y_new = z_new + b0*state.z_curr + b1*state.z_prev - a0*state.y_curr - a1*state.y_prev
    
    # === RTRL eligibility trace updates ===
    # Key: traces follow same IIR recurrence as neurons
    
    # Weight traces: drive = x[t] + b0*x[t-1] + b1*x[t-2]
    drive_W = x[None,:] + b0[:,None]*state.x_prev[None,:] + b1[:,None]*state.x_prev2[None,:]
    e_W_new = drive_W - a0[:,None]*state.e_W_curr - a1[:,None]*state.e_W_prev
    
    # Bias traces: drive = 1 + b0 + b1
    drive_b = 1.0 + b0 + b1
    e_b_new = drive_b - a0*state.e_b_curr - a1*state.e_b_prev
    
    # Filter param traces
    e_a0_new = -state.y_curr - a0*state.e_a0_curr - a1*state.e_a0_prev
    e_a1_new = -state.y_prev - a0*state.e_a1_curr - a1*state.e_a1_prev
    e_b0_new = state.z_curr - a0*state.e_b0_curr - a1*state.e_b0_prev
    e_b1_new = state.z_prev - a0*state.e_b1_curr - a1*state.e_b1_prev
    
    new_state = FIRIIRState(
        z_curr=z_new, z_prev=state.z_curr,
        y_curr=y_new, y_prev=state.y_curr,
        x_prev=x, x_prev2=state.x_prev,
        e_W_curr=e_W_new, e_W_prev=state.e_W_curr,
        e_b_curr=e_b_new, e_b_prev=state.e_b_curr,
        e_a0_curr=e_a0_new, e_a0_prev=state.e_a0_curr,
        e_a1_curr=e_a1_new, e_a1_prev=state.e_a1_curr,
        e_b0_curr=e_b0_new, e_b0_prev=state.e_b0_curr,
        e_b1_curr=e_b1_new, e_b1_prev=state.e_b1_curr,
    )
    
    return y_new, new_state


def network_forward(params, state, obs, config):
    """Full forward pass
    
    Returns: policy_logits, hidden, new_state
    """
    # CNN encoder
    h, _ = cnn_forward(params.cnn, obs)
    
    # FIR-IIR recurrent layers
    new_firiir = []
    for p, s in zip(params.firiir, state.firiir):
        y, new_s = firiir_forward(p, s, h)
        h = jnp.tanh(y)
        new_firiir.append(new_s)
    
    new_state = NetworkState(firiir=tuple(new_firiir))
    
    # Policy head (softmax for action distribution)
    policy_logits = params.heads.policy_w @ h + params.heads.policy_b
    
    return policy_logits, h, new_state


# ============================================================================
# Learning
# ============================================================================


def apply_updates(params, state, hidden, policy_logits, action,
                  reward, config, obs):
    """Apply updates: RTRL to FIR-IIR layers, backprop to CNN and policy head
    
    Policy gradient: grad = reward * (π - one_hot(action))
    """
    
    lr = config.lr
    
    # === Policy gradient ===
    
    policy_probs = jax.nn.softmax(policy_logits)
    # REINFORCE gradient: (π - one_hot)
    policy_grad = (policy_probs - jax.nn.one_hot(action, policy_probs.shape[0]))
    
    # Entropy gradient: d(-H)/d(logits) = π * (log π + 1)
    # We want to maximize entropy, so subtract this
    entropy_grad = policy_probs * (jnp.log(policy_probs + 1e-8) + 1.0)
    
    # Combined: policy gradient scaled by reward + entropy regularization
    total_policy_grad = reward * policy_grad - config.entropy_coef * entropy_grad
    
    # === Policy head updates (immediate gradients) ===
    
    new_policy_w = params.heads.policy_w - lr * jnp.outer(total_policy_grad, hidden)
    new_policy_b = params.heads.policy_b - lr * total_policy_grad
    
    new_heads = HeadParams(
        policy_w=new_policy_w, 
        policy_b=new_policy_b,
    )
    
    # === Backprop gradient to hidden layer ===
    # d(loss)/d(hidden) = policy_w.T @ d(loss)/d(logits)
    L = params.heads.policy_w.T @ total_policy_grad
    
    # === FIR-IIR updates (RTRL) ===
    
    new_firiir = []
    for i in range(len(params.firiir) - 1, -1, -1):
        p = params.firiir[i]
        s = state.firiir[i]
        h_out = jnp.tanh(s.y_curr)
        
        # Chain through tanh
        tanh_deriv = 1.0 - h_out**2
        d_pre = L * tanh_deriv
        
        # RTRL gradient = error * eligibility
        new_p = FIRIIRParams(
            W=p.W - lr * d_pre[:,None] * s.e_W_curr,
            b=p.b - lr * d_pre * s.e_b_curr,
            a0=p.a0 - lr * d_pre * s.e_a0_curr,
            a1=p.a1 - lr * d_pre * s.e_a1_curr,
            b0=p.b0 - lr * d_pre * s.e_b0_curr,
            b1=p.b1 - lr * d_pre * s.e_b1_curr,
        )
        new_firiir.insert(0, new_p)
        
        # Backprop learning signal to previous layer
        L = p.W.T @ d_pre
    
    # === CNN updates (use JAX autodiff via VJP) ===
    
    # Define a function that maps CNN params to output
    def cnn_output_fn(cnn_params):
        out, _ = cnn_forward(cnn_params, obs)
        return out
    
    # Get VJP function: gives us gradient w.r.t CNN params given gradient w.r.t output
    _, vjp_fn = jax.vjp(cnn_output_fn, params.cnn)
    (cnn_grads,) = vjp_fn(L)
    
    # Apply gradients
    new_cnn = CNNParams(
        conv1_w=params.cnn.conv1_w - lr * cnn_grads.conv1_w,
        conv1_b=params.cnn.conv1_b - lr * cnn_grads.conv1_b,
        conv2_w=params.cnn.conv2_w - lr * cnn_grads.conv2_w,
        conv2_b=params.cnn.conv2_b - lr * cnn_grads.conv2_b,
    )
    
    return NetworkParams(
        cnn=new_cnn,
        firiir=tuple(new_firiir),
        heads=new_heads,
    )

# ============================================================================
# Training Step
# ============================================================================

@struct.dataclass
class TrainState:
    params: NetworkParams
    net_state: NetworkState
    env_state: Any
    obs: jnp.ndarray
    key: jnp.ndarray
    # Tracking
    step: int
    episode: int
    episode_reward: float
    total_reward: float
    total_actor_loss: float


def make_train_step(env, env_params, config):
    
    def train_step(train_state):
        params = train_state.params
        net_state = train_state.net_state
        obs = train_state.obs
        key = train_state.key
        
        key, k_action, k_env = random.split(key, 3)
        
        # Forward
        policy_logits, hidden, new_net_state = network_forward(
            params, net_state, obs, config
        )
        
        # Sample action
        action = random.categorical(k_action, policy_logits)
        log_prob = jax.nn.log_softmax(policy_logits)[action]
        entropy = -jnp.sum(jax.nn.softmax(policy_logits) * jax.nn.log_softmax(policy_logits))
        
        # Env step
        next_obs, next_env_state, reward, done, info = env.step(
            k_env, train_state.env_state, action, env_params
        )
        
        # Inject -1 penalty at episode end (REPLACE reward)
        reward = jnp.where(done, -1.0, reward)
        
        # Apply updates (pass obs for CNN gradients)
        new_params = apply_updates(
            params, new_net_state, hidden, policy_logits, action,
            reward, config, obs
        )
        
        # Reset state on episode end
        new_net_state = jax.lax.cond(
            done,
            lambda _: reset_state(new_params),
            lambda _: new_net_state,
            None
        )
        
        # Loss for logging
        actor_loss = -log_prob * -reward - config.entropy_coef * entropy
        
        # Update tracking
        new_episode_reward = jnp.where(done, 0.0, train_state.episode_reward + reward)
        completed_reward = train_state.episode_reward + reward
        new_total_reward = train_state.total_reward + jnp.where(done, completed_reward, 0.0)
        
        transition = Transition(
            done=done, reward=reward, log_prob=log_prob,
            entropy=entropy, actor_loss=actor_loss,
        )
        
        new_train_state = TrainState(
            params=new_params,
            net_state=new_net_state,
            env_state=next_env_state,
            obs=next_obs,
            key=key,
            step=train_state.step + 1,
            episode=train_state.episode + done.astype(jnp.int32),
            episode_reward=new_episode_reward,
            total_reward=new_total_reward,
            total_actor_loss=train_state.total_actor_loss + actor_loss,
        )
        
        return new_train_state, transition
    
    return train_step


# ============================================================================
# Main
# ============================================================================

def train(env_name='Breakout-MinAtar', num_steps=500_000, hidden_dims=(128, 128),
          lr=1e-4, entropy_coef = 0.01, seed=42, log_interval=5000):
    
    print("=" * 60)
    print("FIR-IIR RTRL Agent (Policy Gradient Only)")
    print("=" * 60)
    
    config = Config(lr=lr, entropy_coef=entropy_coef)
    
    # Environment
    env, env_params = gymnax.make(env_name)
    num_actions = env.action_space(env_params).n
    obs_shape = env.observation_space(env_params).shape
    
    print(f"Environment: {env_name}")
    print(f"Obs shape: {obs_shape}, Actions: {num_actions}")
    print(f"Hidden dims: {hidden_dims}")
    print(f"LR: {lr}, Entropy Coefficient: {entropy_coef}")
    print()
    
    # Initialize
    key = random.PRNGKey(seed)
    key, k_init, k_reset = random.split(key, 3)
    
    params, net_state = init_network(k_init, obs_shape, hidden_dims, num_actions, config)
    obs, env_state = env.reset(k_reset, env_params)
    
    # Count params
    n_params = sum(x.size for x in jax.tree_util.tree_leaves(params))
    print(f"Parameters: {n_params:,}")
    print()
    
    train_state = TrainState(
        params=params, net_state=net_state, env_state=env_state, obs=obs, key=key,
        step=0, episode=0, episode_reward=0.0, total_reward=0.0,
        total_actor_loss=0.0,
    )
    
    # JIT
    print("JIT compiling...")
    train_step = jit(make_train_step(env, env_params, config))
    _ = train_step(train_state)
    print("Done.\n")
    
    # Training loop
    print("Training...")
    t0 = time.time()
    last_ep, last_reward = 0, 0.0
    last_actor, last_step = 0.0, 0
    
    for step in range(num_steps):
        train_state, trans = train_step(train_state)
        
        if (step + 1) % log_interval == 0:
            dt = time.time() - t0
            eps = train_state.episode - last_ep
            rew = (train_state.total_reward - last_reward) / max(eps, 1)
            
            steps_interval = (step + 1) - last_step
            actor_l = (train_state.total_actor_loss - last_actor) / steps_interval
            
            print(f"Step {step+1:7d} | Ep {train_state.episode:5d} | "
                  f"Rew {rew:6.2f} | Actor Loss {actor_l:8.4f} | "
                  f"SPS {(step+1)/dt:6.0f}")
            
            last_ep, last_reward = train_state.episode, train_state.total_reward
            last_actor, last_step = train_state.total_actor_loss, step + 1
    
    print()
    print("=" * 60)
    print(f"Done! Episodes: {train_state.episode}, Avg reward: "
          f"{train_state.total_reward / max(train_state.episode, 1):.2f}")
    print(f"Time: {time.time() - t0:.1f}s")
    print("=" * 60)
    
    return train_state.params


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--env', default='Breakout-MinAtar')
    p.add_argument('--steps', type=int, default=10_000_000)
    p.add_argument('--hidden', type=int, nargs='+', default=[128, 128])
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--entropy', type=float, default=0)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--log-interval', type=int, default=5000)
    args = p.parse_args()
    
    train(args.env, args.steps, tuple(args.hidden), args.lr, args.entropy,
          args.seed, args.log_interval)