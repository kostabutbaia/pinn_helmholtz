import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from plotter import make_contour_plot
from utils import get_all_points

RESULTS_DIR = Path(__file__).parent.parent / 'results' / 'sine_bc'


def run():
    N = 30
    k = 15
    epochs = 3000
    num_hidden_nodes = 50

    x_space = np.linspace(0, 1, N)
    y_space = np.linspace(0, 1, N)

    x_points = torch.linspace(0, 1, N).view(-1, 1)
    y_points = torch.linspace(0, 1, N).view(-1, 1)

    x_train, y_train = get_all_points(x_space, y_space)

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(2, num_hidden_nodes)
            self.fc2 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc3 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc4 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc5 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc6 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.out = nn.Linear(num_hidden_nodes, 1)
            self.apply(self._init_weights)

        def _init_weights(self, m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

        def forward(self, x, y):
            u = torch.cat([x, y], dim=1)
            u = torch.sin(self.fc1(u))
            u = torch.sin(self.fc2(u))
            u = torch.sin(self.fc3(u))
            u = torch.sin(self.fc4(u))
            u = torch.sin(self.fc5(u))
            u = torch.sin(self.fc6(u))
            u = self.out(u)
            u = x * (x - 1) * y * u
            return u

    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    def loss_fn(X, Y, u_pred):
        u_x = torch.autograd.grad(u_pred, X, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_xx = torch.autograd.grad(u_x, X, grad_outputs=torch.ones_like(u_x), create_graph=True)[0]
        u_y = torch.autograd.grad(u_pred, Y, grad_outputs=torch.ones_like(u_pred), create_graph=True)[0]
        u_yy = torch.autograd.grad(u_y, Y, grad_outputs=torch.ones_like(u_y), create_graph=True)[0]
        pde_loss = torch.mean((u_xx + u_yy + k**2 * u_pred)**2)
        b1 = model(torch.zeros(len(x_points), 1), y_points)
        b2 = model(torch.full((len(x_points), 1), 1.0), y_points)
        b3 = model(x_points, torch.zeros(len(y_points), 1))
        b4 = torch.sin(2 * np.pi * x_points) - model(x_points, torch.full((len(y_points), 1), 1.0))
        boundary_loss = torch.mean(b1**2) + torch.mean(b2**2) + torch.mean(b3**2) + 30 * torch.mean(b4**2)
        return pde_loss + boundary_loss

    losses = []
    for epoch in range(epochs):
        optimizer.zero_grad()
        u_pred = model(x_train, y_train)
        loss = loss_fn(x_train, y_train, u_pred)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        if epoch % 100 == 0:
            print(f"Epoch {epoch}: Loss = {loss.item():.6f}")

    plt.figure()
    plt.plot(range(epochs), losses)
    plt.grid()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Training Loss')
    plt.savefig(RESULTS_DIR / 'loss.png')
    plt.close()

    X_plot, Y_plot = np.meshgrid(x_space, y_space)
    U_plot = []
    for i, row in enumerate(X_plot):
        lst = []
        for x in row:
            val = model(
                torch.tensor([[x]], dtype=torch.float32),
                torch.tensor([[Y_plot[i][0]]], dtype=torch.float32)
            ).item()
            lst.append(val)
        U_plot.append(np.array(lst))
    U_plot = np.array(U_plot)

    text = (
        f"PINN: 2D Helmholtz on [0,1]x[0,1]\n"
        f"u_xx + u_yy + k^2 u = 0, k={k}\n"
        f"BC: u(x,0)=0, u(x,1)=sin(2*pi*x)\n"
        f"    u(0,y)=0, u(1,y)=0\n\n"
        f"Network: 6 hidden layers, {num_hidden_nodes} nodes\n"
        f"Activation: sin, Xavier init\n"
        f"Adam epochs: {epochs}\n"
        f"Final loss: {losses[-1]:.6f}"
    )

    make_contour_plot(X_plot, Y_plot, U_plot, text, False, str(RESULTS_DIR / 'solution.png'))
    print(f"Results saved to {RESULTS_DIR}")
