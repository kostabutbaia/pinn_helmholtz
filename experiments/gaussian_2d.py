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

RESULTS_DIR = Path(__file__).parent.parent / 'results' / 'gaussian_2d'


def run():
    N = 80
    k = 40
    epochs = 5000
    epochs_lbfgs = 1000
    num_hidden_nodes = 50
    A = 800
    sigma = 0.001

    x_space = np.linspace(0, 1, N)
    y_space = np.linspace(0, 1, N)
    x_train, y_train = get_all_points(x_space, y_space)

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
            u = x * (x - 1) * y * (y - 1) * u
            return u

    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    call_count = [0]

    def loss_fn(X, Y, u_pred):
        call_count[0] += 1
        u_x = torch.autograd.grad(u_pred, X, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, X, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        u_y = torch.autograd.grad(u_pred, Y, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, Y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]
        pde_loss = torch.mean((u_xx + u_yy + k**2 * u_pred + A * torch.exp(-((X - 0.5)**2 + (Y - 0.5)**2) / sigma))**2)
        if call_count[0] % 100 == 0:
            print(f'  pde_loss: {pde_loss.item():.6f}')
        return pde_loss

    X_plot, Y_plot = np.meshgrid(x_space, y_space)
    losses = []
    frames = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        u_pred = model(x_train, y_train)
        loss = loss_fn(x_train, y_train, u_pred)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        if epoch % 100 == 0:
            frame = []
            for i, row in enumerate(X_plot):
                lst = [model(torch.tensor([[x]], dtype=torch.float32),
                             torch.tensor([[Y_plot[i][0]]], dtype=torch.float32)).item() for x in row]
                frame.append(np.array(lst))
            frames.append(np.array(frame))
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

    lbfgs_count = [0]

    def closure():
        lbfgs_count[0] += 1
        l_bfgs.zero_grad()
        u_pred = model(x_train, y_train)
        loss = loss_fn(x_train, y_train, u_pred)
        loss.backward()
        if lbfgs_count[0] % 100 == 0:
            frame = []
            for i, row in enumerate(X_plot):
                lst = [model(torch.tensor([[x]], dtype=torch.float32),
                             torch.tensor([[Y_plot[i][0]]], dtype=torch.float32)).item() for x in row]
                frame.append(np.array(lst))
            frames.append(np.array(frame))
        return loss

    l_bfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=epochs_lbfgs, history_size=10)
    print('Starting L-BFGS fine-tuning...')
    l_bfgs.step(closure)
    print('L-BFGS complete.')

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
        f"PINN: 2D Helmholtz on [0,1]x[0,1]\n"
        f"u_xx + u_yy + k^2 u = -A exp(-r^2/sigma)\n"
        f"BC: u=0 (enforced via output factorization)\n"
        f"k={k}, A={A}, sigma={sigma}\n\n"
        f"Network: 8 hidden layers, {num_hidden_nodes} nodes\n"
        f"Activation: sin, SIREN init (omega={model.omega})\n"
        f"Adam: {epochs} + L-BFGS: {epochs_lbfgs}\n"
        f"Final loss: {losses[-1]:.6f}"
    )

    make_contour_plot(X_plot, Y_plot, frames[-1], text, False, str(RESULTS_DIR / 'solution.png'))
    create_gif_contour(str(RESULTS_DIR / f'training_{epochs}'), X_plot, Y_plot, frames, text)
    print(f"Results saved to {RESULTS_DIR}")
