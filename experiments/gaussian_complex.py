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

RESULTS_DIR = Path(__file__).parent.parent / 'results' / 'gaussian_complex'


def run():
    L = 1.0
    N = 30
    epochs = 50000
    epochs_lbfgs = 10000
    num_hidden_nodes = 40
    A = 800
    sigma = 0.001
    a = 40**2  # real part of k^2
    b = 0      # imaginary part of k^2 (coupling)

    x_space = np.linspace(0, L, N)
    y_space = np.linspace(0, L, N)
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
            self.out = nn.Linear(num_hidden_nodes, 2)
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
            u = x * (x - L) * y * (y - L) * u
            return u[:, 0:1], u[:, 1:2]

    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    call_count = [0]

    def loss_fn(X, Y, u_real, u_imag):
        call_count[0] += 1
        u_x_r = torch.autograd.grad(u_real, X, grad_outputs=torch.ones_like(u_real), create_graph=True)[0]
        u_xx_r = torch.autograd.grad(u_x_r, X, grad_outputs=torch.ones_like(u_x_r), create_graph=True)[0]
        u_y_r = torch.autograd.grad(u_real, Y, grad_outputs=torch.ones_like(u_real), create_graph=True)[0]
        u_yy_r = torch.autograd.grad(u_y_r, Y, grad_outputs=torch.ones_like(u_y_r), create_graph=True)[0]
        u_x_i = torch.autograd.grad(u_imag, X, grad_outputs=torch.ones_like(u_imag), create_graph=True)[0]
        u_xx_i = torch.autograd.grad(u_x_i, X, grad_outputs=torch.ones_like(u_x_i), create_graph=True)[0]
        u_y_i = torch.autograd.grad(u_imag, Y, grad_outputs=torch.ones_like(u_imag), create_graph=True)[0]
        u_yy_i = torch.autograd.grad(u_y_i, Y, grad_outputs=torch.ones_like(u_y_i), create_graph=True)[0]
        loss_r = torch.mean((u_xx_r + u_yy_r + a * u_real - b * u_imag
                             + A * torch.exp(-((X - L/2)**2 + (Y - L/2)**2) / sigma))**2)
        loss_i = torch.mean((u_xx_i + u_yy_i + a * u_imag + b * u_real)**2)
        total = loss_r + loss_i
        if call_count[0] % 100 == 0:
            print(f'  total_loss: {total.item():.6f}')
        return total

    X_plot, Y_plot = np.meshgrid(x_space, y_space)
    losses = []
    frames = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        u_real, u_imag = model(x_train, y_train)
        loss = loss_fn(x_train, y_train, u_real, u_imag)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        if epoch % 100 == 0:
            frame = []
            for i, row in enumerate(X_plot):
                lst = []
                for x in row:
                    ur, _ = model(torch.tensor([[x]], dtype=torch.float32),
                                  torch.tensor([[Y_plot[i][0]]], dtype=torch.float32))
                    lst.append(ur.item())
                frame.append(np.array(lst))
            frames.append(np.array(frame))
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

    lbfgs_count = [0]

    def closure():
        lbfgs_count[0] += 1
        l_bfgs.zero_grad()
        u_real, u_imag = model(x_train, y_train)
        loss = loss_fn(x_train, y_train, u_real, u_imag)
        losses.append(loss.item())
        loss.backward()
        if lbfgs_count[0] % 100 == 0:
            frame = []
            for i, row in enumerate(X_plot):
                lst = []
                for x in row:
                    ur, _ = model(torch.tensor([[x]], dtype=torch.float32),
                                  torch.tensor([[Y_plot[i][0]]], dtype=torch.float32))
                    lst.append(ur.item())
                frame.append(np.array(lst))
            frames.append(np.array(frame))
        return loss

    l_bfgs = torch.optim.LBFGS(model.parameters(), lr=0.1, max_iter=epochs_lbfgs, history_size=10)
    print('Starting L-BFGS fine-tuning...')
    l_bfgs.step(closure)
    print('L-BFGS complete.')

    plt.figure()
    plt.plot(range(len(losses)), losses)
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
        f"PINN: Complex 2D Helmholtz on [0,1]x[0,1]\n"
        f"u_xx + u_yy + k^2 u = -A exp(-r^2/sigma)\n"
        f"k^2 = {a} + {b}i  (a={a}, b={b})\n"
        f"BC: u=0 (enforced via output factorization)\n\n"
        f"Network: 8 hidden layers, {num_hidden_nodes} nodes\n"
        f"Activation: sin, SIREN init (omega={model.omega})\n"
        f"Adam: {epochs} + L-BFGS: {epochs_lbfgs}\n"
        f"Final loss: {losses[-1]:.6f}"
    )

    make_contour_plot(X_plot, Y_plot, frames[-1], text, False, str(RESULTS_DIR / 'solution_real.png'))
    create_gif_contour(str(RESULTS_DIR / f'training_{epochs}'), X_plot, Y_plot, frames, text)
    print(f"Results saved to {RESULTS_DIR}")
