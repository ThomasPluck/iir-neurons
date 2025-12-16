"""
FIR-IIR Neuron Model with Full RTRL

Neuron dynamics:
    z[t+1] = W @ x[t] + b
    y[t+1] = z[t+1] + b0*z[t] + b1*z[t-1] - a0*y[t] - a1*y[t-1]

Filter parameters (a0, a1, b0, b1) are per-neuron, not per-synapse.

RTRL eligibility traces follow the same IIR dynamics:
    e_y^θ[t+1] = I_y^θ[t+1] + b0*I_z^θ[t] + b1*I_z^θ[t-1] - a0*e_y^θ[t] - a1*e_y^θ[t-1]

Where I^θ is the immediate Jacobian (direct sensitivity at that timestep).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
import time


class FIRIIRLayer(nn.Module):
    """
    Feed-forward layer with per-neuron IIR temporal filtering.
    
    Each neuron i has:
        - Weights w_ij from inputs j
        - Bias b_i  
        - Filter params: a0_i, a1_i (AR), b0_i, b1_i (MA on z)
        - State buffers: z[t], z[t-1], y[t], y[t-1]
    
    Dynamics:
        z[t+1] = Σ_j w_ij * x_j[t] + b_i
        y[t+1] = z[t+1] + b0*z[t] + b1*z[t-1] - a0*y[t] - a1*y[t-1]
    """
    
    def __init__(self, in_features, out_features, init_scale=0.01):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        
        # Weights and biases
        self.W = nn.Parameter(torch.randn(out_features, in_features) * init_scale)
        self.b = nn.Parameter(torch.zeros(out_features))
        
        # Filter parameters (per neuron) - initialize small for stability
        # AR coefficients (feedback on y)
        self.a0 = nn.Parameter(torch.zeros(out_features))
        self.a1 = nn.Parameter(torch.zeros(out_features))
        # MA coefficients (feedforward on z history)
        self.b0 = nn.Parameter(torch.zeros(out_features))
        self.b1 = nn.Parameter(torch.zeros(out_features))
        
        # Placeholders for state buffers (set in init_state)
        self._state_initialized = False
        
    def init_state(self, batch_size, device):
        """Initialize all state and eligibility buffers"""
        
        # === State buffers ===
        self.z_curr = torch.zeros(batch_size, self.out_features, device=device)
        self.z_prev = torch.zeros(batch_size, self.out_features, device=device)
        self.y_curr = torch.zeros(batch_size, self.out_features, device=device)
        self.y_prev = torch.zeros(batch_size, self.out_features, device=device)
        
        # Input history for driving terms: x[t-1], x[t-2]
        self.x_prev = torch.zeros(batch_size, self.in_features, device=device)
        self.x_prev2 = torch.zeros(batch_size, self.in_features, device=device)
        
        # === Eligibility traces ===
        # Each trace needs current and previous for the IIR recurrence
        
        # For W: shape (batch, out_features, in_features)
        self.e_W_curr = torch.zeros(batch_size, self.out_features, self.in_features, device=device)
        self.e_W_prev = torch.zeros(batch_size, self.out_features, self.in_features, device=device)
        
        # For bias b: shape (batch, out_features)
        self.e_b_curr = torch.zeros(batch_size, self.out_features, device=device)
        self.e_b_prev = torch.zeros(batch_size, self.out_features, device=device)
        
        # For filter params: shape (batch, out_features)
        self.e_a0_curr = torch.zeros(batch_size, self.out_features, device=device)
        self.e_a0_prev = torch.zeros(batch_size, self.out_features, device=device)
        self.e_a1_curr = torch.zeros(batch_size, self.out_features, device=device)
        self.e_a1_prev = torch.zeros(batch_size, self.out_features, device=device)
        self.e_b0_curr = torch.zeros(batch_size, self.out_features, device=device)
        self.e_b0_prev = torch.zeros(batch_size, self.out_features, device=device)
        self.e_b1_curr = torch.zeros(batch_size, self.out_features, device=device)
        self.e_b1_prev = torch.zeros(batch_size, self.out_features, device=device)
        
        self._state_initialized = True
        
    def forward(self, x):
        """
        Forward pass: compute output and update eligibility traces.
        
        Args:
            x: (batch, in_features) - input at time t
            
        Returns:
            y: (batch, out_features) - output at time t+1
        """
        assert self._state_initialized, "Call init_state() before forward()"
        
        # Compute new preactivation: z[t+1] = W @ x[t] + b
        z_new = F.linear(x, self.W, self.b)
        
        # Compute filtered output (IIR dynamics)
        # y[t+1] = z[t+1] + b0*z[t] + b1*z[t-1] - a0*y[t] - a1*y[t-1]
        y_new = (z_new 
                 + self.b0 * self.z_curr 
                 + self.b1 * self.z_prev
                 - self.a0 * self.y_curr 
                 - self.a1 * self.y_prev)
        
        # Update eligibility traces (must happen before buffer shifts!)
        self._update_eligibility(x)
        
        # Shift state buffers
        self.z_prev = self.z_curr.clone()
        self.z_curr = z_new
        self.y_prev = self.y_curr.clone()
        self.y_curr = y_new
        
        # Shift input buffers
        self.x_prev2 = self.x_prev.clone()
        self.x_prev = x.clone()
        
        return y_new
    
    def forward_linear(self, x):
        """
        Linear-only forward pass (no IIR dynamics, no state updates).
        
        Used for optimizer-trained gradient paths where we want gradients
        to flow through W and b but not through temporal dynamics.
        
        Args:
            x: (batch, in_features) - input
            
        Returns:
            z: (batch, out_features) - linear output W @ x + b
        """
        return F.linear(x, self.W, self.b)
    
    def _update_eligibility(self, x):
        """
        Update eligibility traces using full RTRL.
        
        The key insight: eligibility traces follow the same IIR dynamics as the neuron!
        
        e_y^θ[t+1] = I^θ[t+1] + b0*I_z^θ[t] + b1*I_z^θ[t-1] - a0*e^θ[t] - a1*e^θ[t-1]
        
        Where I^θ is the immediate Jacobian.
        """
        # Get filter coefficients (detached for manual grad computation)
        a0 = self.a0.detach()
        a1 = self.a1.detach()
        b0 = self.b0.detach()
        b1 = self.b1.detach()
        
        # =====================================================
        # Weight eligibility: e_W[i,j] tracks dy_i/dw_ij
        # =====================================================
        # Immediate Jacobians:
        #   I_z^{w_ij}[t+1] = x_j[t]  (current input)
        #   I_z^{w_ij}[t]   = x_j[t-1] (previous input)  
        #   I_z^{w_ij}[t-1] = x_j[t-2] (two steps ago)
        #
        # Driving term for W[i,j]: x_j[t] + b0_i*x_j[t-1] + b1_i*x_j[t-2]
        # Shape: (batch, out, in)
        
        drive_W = (x.unsqueeze(1)                              # (batch, 1, in)
                   + b0.view(1, -1, 1) * self.x_prev.unsqueeze(1)   # (1, out, 1) * (batch, 1, in)
                   + b1.view(1, -1, 1) * self.x_prev2.unsqueeze(1))
        
        e_W_new = (drive_W 
                   - a0.view(1, -1, 1) * self.e_W_curr 
                   - a1.view(1, -1, 1) * self.e_W_prev)
        
        # =====================================================
        # Bias eligibility: e_b[i] tracks dy_i/db_i
        # =====================================================
        # Immediate Jacobians: I_z^{b_i} = 1 (always)
        # Driving term: 1 + b0 + b1
        
        drive_b = 1.0 + b0 + b1  # (out,)
        e_b_new = (drive_b.unsqueeze(0)  # (1, out)
                   - a0.unsqueeze(0) * self.e_b_curr 
                   - a1.unsqueeze(0) * self.e_b_prev)
        
        # =====================================================
        # Filter parameter eligibilities
        # =====================================================
        
        # For b0: I_y^{b0_i}[t+1] = z_i[t], I_z^{b0} = 0
        # Driving term: z[t] (stored as z_curr before update)
        e_b0_new = self.z_curr - a0 * self.e_b0_curr - a1 * self.e_b0_prev
        
        # For b1: I_y^{b1_i}[t+1] = z_i[t-1]
        # Driving term: z[t-1]
        e_b1_new = self.z_prev - a0 * self.e_b1_curr - a1 * self.e_b1_prev
        
        # For a0: I_y^{a0_i}[t+1] = -y_i[t]
        # Driving term: -y[t]
        e_a0_new = -self.y_curr - a0 * self.e_a0_curr - a1 * self.e_a0_prev
        
        # For a1: I_y^{a1_i}[t+1] = -y_i[t-1]
        # Driving term: -y[t-1]
        e_a1_new = -self.y_prev - a0 * self.e_a1_curr - a1 * self.e_a1_prev
        
        # =====================================================
        # Shift eligibility buffers
        # =====================================================
        self.e_W_prev = self.e_W_curr
        self.e_W_curr = e_W_new
        
        self.e_b_prev = self.e_b_curr
        self.e_b_curr = e_b_new
        
        self.e_a0_prev = self.e_a0_curr
        self.e_a0_curr = e_a0_new
        
        self.e_a1_prev = self.e_a1_curr
        self.e_a1_curr = e_a1_new
        
        self.e_b0_prev = self.e_b0_curr
        self.e_b0_curr = e_b0_new
        
        self.e_b1_prev = self.e_b1_curr
        self.e_b1_curr = e_b1_new
        
    def get_rtrl_grads(self, error):
        """
        Compute parameter gradients from eligibility traces and error signal.
        
        Args:
            error: (batch, out_features) - dL/dy at the current timestep
            
        Returns:
            dict of gradients for each parameter
        """
        batch_size = error.shape[0]
        
        # grad_θ = E[error * eligibility]
        # For W: need to contract batch and output dims
        grad_W = torch.einsum('bo,boi->oi', error, self.e_W_curr) / batch_size
        
        # For vectors: element-wise multiply and average over batch
        grad_b = (error * self.e_b_curr).mean(0)
        grad_a0 = (error * self.e_a0_curr).mean(0)
        grad_a1 = (error * self.e_a1_curr).mean(0)
        grad_b0 = (error * self.e_b0_curr).mean(0)
        grad_b1 = (error * self.e_b1_curr).mean(0)
        
        return {
            'W': grad_W,
            'b': grad_b,
            'a0': grad_a0,
            'a1': grad_a1,
            'b0': grad_b0,
            'b1': grad_b1
        }
    
    def apply_grads(self, grads, lr):
        """Apply gradients with learning rate"""
        with torch.no_grad():
            self.W -= lr * grads['W']
            self.b -= lr * grads['b']
            self.a0 -= lr * grads['a0']
            self.a1 -= lr * grads['a1']
            self.b0 -= lr * grads['b0']
            self.b1 -= lr * grads['b1']
            
    def get_param_count(self):
        """Return parameter counts"""
        return {
            'W': self.W.numel(),
            'b': self.b.numel(),
            'filter': self.a0.numel() * 4,  # a0, a1, b0, b1
            'total': self.W.numel() + self.b.numel() + self.a0.numel() * 4
        }


class FIRIIRNetwork(nn.Module):
    """
    Network with FIRIIR hidden layers and linear output.
    
    Architecture:
        Input -> [FIRIIRLayer -> Nonlinearity] x N -> Linear -> Output
    """
    
    def __init__(self, input_size, hidden_sizes, output_size, nonlinearity='tanh'):
        super().__init__()
        
        self.nonlinearity = nonlinearity
        
        # Build hidden layers
        layer_sizes = [input_size] + hidden_sizes
        self.hidden_layers = nn.ModuleList([
            FIRIIRLayer(layer_sizes[i], layer_sizes[i+1])
            for i in range(len(hidden_sizes))
        ])
        
        # Output layer (standard linear, no temporal dynamics)
        self.output = nn.Linear(hidden_sizes[-1], output_size)
        
    def _apply_nonlinearity(self, x):
        if self.nonlinearity == 'tanh':
            return torch.tanh(x)
        elif self.nonlinearity == 'relu':
            return F.relu(x)
        elif self.nonlinearity == 'none':
            return x
        else:
            raise ValueError(f"Unknown nonlinearity: {self.nonlinearity}")
    
    def _nonlinearity_deriv(self, y):
        """Derivative of nonlinearity given output y"""
        if self.nonlinearity == 'tanh':
            return 1.0 - y ** 2
        elif self.nonlinearity == 'relu':
            return (y > 0).float()
        elif self.nonlinearity == 'none':
            return torch.ones_like(y)
        else:
            raise ValueError(f"Unknown nonlinearity: {self.nonlinearity}")
        
    def init_state(self, batch_size, device):
        """Initialize state for all layers"""
        for layer in self.hidden_layers:
            layer.init_state(batch_size, device)
            
    def forward_step(self, x):
        """
        Single timestep forward pass.
        
        Returns:
            h: final hidden state (after nonlinearity)
            pre_activations: list of pre-nonlinearity outputs (for backprop)
        """
        pre_activations = []
        h = x
        for layer in self.hidden_layers:
            y = layer(h)
            pre_activations.append(y)
            h = self._apply_nonlinearity(y)
        return h, pre_activations
    
    def forward_sequence(self, x_seq):
        """
        Process full sequence.
        
        Args:
            x_seq: (batch, seq_len, input_size)
            
        Returns:
            h_final: final hidden state
            all_pre_acts: pre-activations at each timestep (for online updates)
        """
        batch_size, seq_len, _ = x_seq.shape
        device = x_seq.device
        
        self.init_state(batch_size, device)
        
        all_h = []
        for t in range(seq_len):
            h, pre_acts = self.forward_step(x_seq[:, t, :])
            all_h.append(h)
            
        return h, all_h  # Return final and all hidden states
    
    def classify(self, h):
        """Get class logits from hidden state"""
        return self.output(h)
    
    def get_total_params(self):
        """Count total parameters"""
        total = 0
        for layer in self.hidden_layers:
            total += layer.get_param_count()['total']
        total += self.output.weight.numel() + self.output.bias.numel()
        return total


def train_epoch(model, train_loader, lr_hidden, lr_output, device, clip_grad=1.0):
    """
    Train for one epoch with full RTRL.
    
    Credit assignment:
        - Spatial: backprop through output layer to get error signal
        - Temporal: RTRL eligibility traces within each layer
    """
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        batch_size = data.shape[0]
        
        # Reshape MNIST for sequential processing
        # Row-by-row: (batch, 1, 28, 28) -> (batch, 28, 28) = 28 timesteps of 28 features
        data = data.view(batch_size, 28, 28)
        
        # Forward pass through sequence
        h_final, all_h = model.forward_sequence(data)
        
        # Classification
        logits = model.classify(h_final)
        loss = F.cross_entropy(logits, target)
        
        # ========================================
        # Backward pass
        # ========================================
        
        # 1. Update output layer with standard backprop
        model.output.zero_grad()
        loss.backward()
        
        with torch.no_grad():
            # Gradient clipping for output layer
            if clip_grad > 0:
                grad_norm = torch.norm(model.output.weight.grad)
                if grad_norm > clip_grad:
                    model.output.weight.grad *= clip_grad / grad_norm
                    model.output.bias.grad *= clip_grad / grad_norm
            
            model.output.weight -= lr_output * model.output.weight.grad
            model.output.bias -= lr_output * model.output.bias.grad
        
        # 2. Compute error signal for hidden layer
        with torch.no_grad():
            # dL/d(logits) = softmax(logits) - one_hot(target)
            probs = F.softmax(logits.detach(), dim=1)
            d_logits = probs.clone()
            d_logits.scatter_add_(1, target.unsqueeze(1), 
                                   torch.full((batch_size, 1), -1.0, device=device))
            
            # dL/d(h_final) = dL/d(logits) @ W_output
            d_h = d_logits @ model.output.weight
            
            # Chain through nonlinearity: dL/d(y) = dL/d(h) * σ'(y)
            # where h = σ(y)
            d_y = d_h * model._nonlinearity_deriv(h_final)
            
            # Get RTRL gradients and apply
            for layer in model.hidden_layers:
                grads = layer.get_rtrl_grads(d_y)
                
                # Optional gradient clipping
                if clip_grad > 0:
                    grad_norm = torch.norm(grads['W'])
                    if grad_norm > clip_grad:
                        scale = clip_grad / grad_norm
                        for k in grads:
                            grads[k] *= scale
                
                layer.apply_grads(grads, lr_hidden)
        
        # Tracking
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == target).sum().item()
        total += batch_size
        
        if batch_idx % 200 == 0:
            print(f'  Batch {batch_idx:4d}/{len(train_loader)}, '
                  f'Loss: {loss.item():.4f}, '
                  f'Acc: {100*correct/total:.2f}%')
    
    return total_loss / len(train_loader), correct / total


def evaluate(model, test_loader, device):
    """Evaluate on test set"""
    model.eval()
    correct = 0
    total = 0
    total_loss = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            batch_size = data.shape[0]
            data = data.view(batch_size, 28, 28)
            
            h_final, _ = model.forward_sequence(data)
            logits = model.classify(h_final)
            
            loss = F.cross_entropy(logits, target)
            total_loss += loss.item() * batch_size
            
            pred = logits.argmax(dim=1)
            correct += (pred == target).sum().item()
            total += batch_size
    
    return total_loss / total, correct / total


def main():
    # ========================================
    # Hyperparameters
    # ========================================
    input_size = 28        # Row width (processing row-by-row)
    hidden_sizes = [128, 128]   # Hidden layer sizes
    output_size = 10       # MNIST classes
    
    batch_size = 32
    lr_hidden = 5e-3       # Learning rate for FIRIIR layers
    lr_output = 5e-2       # Learning rate for output layer
    epochs = 20
    clip_grad = 100.0        # Gradient clipping threshold
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    
    # ========================================
    # Data
    # ========================================
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.1307,), (0.3081,))
    ])
    
    train_dataset = datasets.MNIST('./data', train=True, download=True, transform=transform)
    test_dataset = datasets.MNIST('./data', train=False, transform=transform)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=2)
    
    # ========================================
    # Model
    # ========================================
    model = FIRIIRNetwork(input_size, hidden_sizes, output_size, nonlinearity='tanh').to(device)
    
    print(f'\nModel Architecture:')
    print(f'  Input: {input_size}')
    print(f'  Hidden: {hidden_sizes}')
    print(f'  Output: {output_size}')
    print(f'  Nonlinearity: tanh')
    print(f'  Total parameters: {model.get_total_params():,}')
    
    for i, layer in enumerate(model.hidden_layers):
        counts = layer.get_param_count()
        print(f'\n  Layer {i} parameters:')
        print(f'    W: {layer.W.shape} ({counts["W"]:,})')
        print(f'    b: {layer.b.shape} ({counts["b"]:,})')
        print(f'    Filter (a0,a1,b0,b1): ({counts["filter"]:,})')
    
    # ========================================
    # Training
    # ========================================
    print(f'\nTraining for {epochs} epochs...')
    print(f'  Batch size: {batch_size}')
    print(f'  LR (hidden): {lr_hidden}')
    print(f'  LR (output): {lr_output}')
    print(f'  Gradient clip: {clip_grad}')
    print()
    
    best_test_acc = 0
    
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        
        print(f'Epoch {epoch}/{epochs}')
        train_loss, train_acc = train_epoch(
            model, train_loader, lr_hidden, lr_output, device, clip_grad
        )
        
        test_loss, test_acc = evaluate(model, test_loader, device)
        
        elapsed = time.time() - t0
        
        if test_acc > best_test_acc:
            best_test_acc = test_acc
            marker = ' *'
        else:
            marker = ''
        
        print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc*100:.2f}%')
        print(f'  Test Loss:  {test_loss:.4f}, Test Acc:  {test_acc*100:.2f}%{marker}')
        print(f'  Time: {elapsed:.1f}s')
        
        # Print filter parameter stats
        layer = model.hidden_layers[0]
        print(f'  Filter stats: a0=[{layer.a0.min():.3f}, {layer.a0.max():.3f}], '
              f'b0=[{layer.b0.min():.3f}, {layer.b0.max():.3f}]')
        print()
    
    print(f'Best test accuracy: {best_test_acc*100:.2f}%')


if __name__ == '__main__':
    main()