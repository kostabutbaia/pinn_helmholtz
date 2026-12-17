import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from anim import create_anim_gif_text
from plotter import make_plot

RESULTS_DIR = Path(__file__).parent.parent / 'results' / 'gaussian_1d'


def run():
    N = 150
    k = 20
    epochs = 5000
    num_hidden_nodes = 20
    A = 800
    sigma = 0.001
    lambda_b = 1.0

    x_space = np.linspace(0, 1, N)
    x_points = torch.tensor(x_space.reshape(-1, 1), dtype=torch.float32, requires_grad=True)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.omega = 30
            self.fc1 = nn.Linear(1, num_hidden_nodes)
            self.fc2 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc3 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc4 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc5 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc6 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc7 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc8 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.out = nn.Linear(num_hidden_nodes, 1)
            self.apply(self._init_weights)

        def _init_weights(self, m):
            if isinstance(m, nn.Linear):
                m.weight.data.uniform_(-1 / self.omega, 1 / self.omega)
                m.bias.data.uniform_(-1 / self.omega, 1 / self.omega)

        def forward(self, u):
            u = self.omega * u
            u = torch.sin(self.fc1(u))
            u = torch.sin(self.fc2(u))
            u = torch.sin(self.fc3(u))
            u = torch.sin(self.fc4(u))
            u = torch.sin(self.fc5(u))
            u = torch.sin(self.fc6(u))
            u = torch.sin(self.fc7(u))
            u = torch.sin(self.fc8(u))
            u = self.out(u)
            return u

    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def loss_fn(X, u_pred):
        u_x = torch.autograd.grad(u_pred, X, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, X, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        pde_loss = torch.mean((u_xx + k**2 * u_pred + A * torch.exp(-((X - 0.5)**2) / sigma))**2)
        b1 = model(torch.tensor([[0.0]], dtype=torch.float32))
        b2 = model(torch.tensor([[1.0]], dtype=torch.float32))
        boundary_loss = b1**2 + b2**2
        return pde_loss + lambda_b * boundary_loss

    losses = []
    frames = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        u_pred = model(x_points)
        loss = loss_fn(x_points, u_pred)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        if epoch % 100 == 0:
            frames.append(u_pred.detach().numpy())
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

    plt.figure()
    plt.plot(range(epochs), losses)
    plt.grid()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig(RESULTS_DIR / 'loss.png')
    plt.close()

    text = (
        f"PINN: 1D Helmholtz on [0,1]\n"
        f"u'' + k^2 u = -A exp(-(x-0.5)^2/sigma)\n"
        f"BC: u(0)=0, u(1)=0\n"
        f"k={k}, A={A}, sigma={sigma}\n\n"
        f"Network: 8 hidden layers, {num_hidden_nodes} nodes\n"
        f"Activation: sin, SIREN init (omega={model.omega})\n"
        f"Adam: {epochs} epochs\n"
        f"Final loss: {losses[-1]:.6f}"
    )

    make_plot(x_space, frames[-1], text, 'x', 'u(x)', '')
    create_anim_gif_text(str(RESULTS_DIR / f'training_{epochs}'), text, 1, frames, x_space)
    print(f"Results saved to {RESULTS_DIR}")
