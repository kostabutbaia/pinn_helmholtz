import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from matplotlib import cm

from anim import create_gif_contour
from plotter import make_contour_plot
from utils import get_all_points

RESULTS_DIR = Path(__file__).parent.parent / 'results' / 'adaptive_gradient'


def run():
    N = 30
    k = 20
    epochs = 50000
    num_hidden_nodes = 15
    A = 800
    sigma = 0.001
    lr_lambda = 0.001

    x_space = np.linspace(0, 1, N)
    y_space = np.linspace(0, 1, N)
    x_train, y_train = get_all_points(x_space, y_space)

    def mask(x):
        return torch.exp(x)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.omega = 30
            self.fc1 = nn.Linear(2, num_hidden_nodes)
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

        def forward(self, x, y):
            u = torch.cat([x, y], dim=1)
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
    lambda_pde = torch.tensor(0.0, requires_grad=True)
    lambda_b = torch.tensor(0.0, requires_grad=True)

    def loss_fn(X, Y, u_pred):
        u_x = torch.autograd.grad(u_pred, X, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, X, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        u_y = torch.autograd.grad(u_pred, Y, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, Y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]
        pde_loss = torch.mean((u_xx + u_yy + k**2 * u_pred + A * torch.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / sigma))**2)
        b1 = model(torch.zeros(len(x_train), 1), y_train)
        b2 = model(torch.full((len(x_train), 1), 1.0), y_train)
        b3 = model(x_train, torch.zeros(len(y_train), 1))
        b4 = model(x_train, torch.full((len(y_train), 1), 1.0))
        boundary_loss = torch.mean(b1**2) + torch.mean(b2**2) + torch.mean(b3**2) + torch.mean(b4**2)
        total = mask(lambda_pde) * pde_loss + mask(lambda_b) * boundary_loss
        return total, pde_loss, boundary_loss

    X_plot, Y_plot = np.meshgrid(x_space, y_space)
    losses = []
    frames = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        u_pred = model(x_train, y_train)
        loss, pde_loss, boundary_loss = loss_fn(x_train, y_train, u_pred)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            lambda_pde -= lambda_pde.grad * lr_lambda
            lambda_b -= lambda_b.grad * lr_lambda
        lambda_pde.grad.zero_()
        lambda_b.grad.zero_()
        if epoch % 100 == 0:
            frame = []
            for i, row in enumerate(X_plot):
                lst = [model(torch.tensor([[x]], dtype=torch.float32),
                             torch.tensor([[Y_plot[i][0]]], dtype=torch.float32)).item() for x in row]
                frame.append(np.array(lst))
            frames.append(np.array(frame))
            print(f"Epoch {epoch}: loss={loss.item():.6f}, m(lp)={mask(lambda_pde).item():.4f}, m(lb)={mask(lambda_b).item():.4f}")

    plt.figure()
    plt.plot(range(epochs), losses)
    plt.grid()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig(RESULTS_DIR / 'loss.png')
    plt.close()

    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot_surface(X_plot, Y_plot, frames[-1], cmap=cm.coolwarm)
    plt.savefig(RESULTS_DIR / 'solution_3d.png')
    plt.close()

    text = (
        f"PINN: 2D Helmholtz, Gradient-Based Adaptive Lambda\n"
        f"u_xx + u_yy + k^2 u = -A exp(-r^2/sigma)\n"
        f"k={k}, A={A}, sigma={sigma}\n\n"
        f"Loss = m(lambda_pde)*L_pde + m(lambda_b)*L_bc\n"
        f"m(lambda) = exp(lambda),  lr_lambda={lr_lambda}\n"
        f"Adam: {epochs} epochs\n"
        f"Final loss: {losses[-1]:.6f}"
    )

    make_contour_plot(X_plot, Y_plot, frames[-1], text, False, str(RESULTS_DIR / 'solution.png'))
    create_gif_contour(str(RESULTS_DIR / f'training_{epochs}'), X_plot, Y_plot, frames, text)
    print(f"Results saved to {RESULTS_DIR}")
