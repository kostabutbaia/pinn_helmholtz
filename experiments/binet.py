import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

from plotter import make_contour_plot
from utils import split_array_N
from scipy.special import hankel1

RESULTS_DIR = Path(__file__).parent.parent / 'results' / 'binet'


def run():
    num_hidden_nodes = 50
    k = 15
    N = 50
    N_TRAIN = 50
    epochs = 1000
    plot_points_num = 25

    cords = torch.linspace(0.0001, 0.9999, N)
    ones = torch.full((N, 1), 1.0)
    zeros = torch.zeros(N, 1)
    train_cords = torch.linspace(0, 1, N_TRAIN)
    ones_train = torch.full((N_TRAIN, 1), 1.0)
    zeros_train = torch.zeros(N_TRAIN, 1)
    dy = 1.0 / (N - 1)

    X_plot = torch.linspace(0.1, 0.9, plot_points_num)
    Y_plot = torch.linspace(0.1, 0.9, plot_points_num)
    X_plot, Y_plot = torch.meshgrid(X_plot, Y_plot, indexing='ij')
    points_tensor = torch.stack([X_plot.flatten(), Y_plot.flatten()], dim=1)

    top_bp = torch.column_stack((cords, ones.squeeze()))
    bottom_bp = torch.column_stack((cords, zeros.squeeze()))
    left_bp = torch.column_stack((zeros.squeeze(), cords))
    right_bp = torch.column_stack((ones.squeeze(), cords))
    boundary_points = torch.cat([top_bp, bottom_bp, left_bp, right_bp])

    top_bt = torch.column_stack((train_cords, ones_train.squeeze()))
    bottom_bt = torch.column_stack((train_cords, zeros_train.squeeze()))
    left_bt = torch.column_stack((zeros_train.squeeze(), train_cords))
    right_bt = torch.column_stack((ones_train.squeeze(), train_cords))
    train_boundary_points = torch.cat([top_bt, bottom_bt, left_bt, right_bt])

    top_n = torch.column_stack((zeros.squeeze(), ones.squeeze()))
    bottom_n = torch.column_stack((zeros.squeeze(), -ones.squeeze()))
    left_n = torch.column_stack((-ones.squeeze(), zeros.squeeze()))
    right_n = torch.column_stack((ones.squeeze(), zeros.squeeze()))
    normals = torch.cat([top_n, bottom_n, left_n, right_n])

    def boundary_condition(points):
        result = torch.zeros(points.shape[0])
        for i, point in enumerate(points):
            if abs(point[1].item() - 1.0) < 0.001:
                result[i] = torch.sin(2 * np.pi * point[0])
        return result

    def fundamental_normal_derivative(x, y):
        r = torch.norm(x - y, dim=-1)
        hankel_prime = -(1j / 4) * k * torch.tensor(hankel1(1, k * r.detach().numpy()), dtype=torch.cfloat)
        dr_dn = torch.sum((x - y) * normals, dim=1) / (r + 1e-8)
        return hankel_prime * dr_dn

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.boundary_points = boundary_points
            self.dy = dy
            self.fc1 = nn.Linear(2, num_hidden_nodes)
            self.fc2 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc3 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.fc4 = nn.Linear(num_hidden_nodes, num_hidden_nodes)
            self.out = nn.Linear(num_hidden_nodes, 1)
            self.apply(self._init_weights)

        def _init_weights(self, m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    m.bias.data.fill_(0.0)

        def h(self, points):
            h = torch.tanh(self.fc1(points))
            h = torch.tanh(self.fc2(h))
            h = torch.tanh(self.fc3(h))
            h = torch.tanh(self.fc4(h))
            return self.out(h)

        def forward(self, points):
            h_vals = self.h(self.boundary_points).view(-1)
            u_at_points = torch.zeros(points.shape[0], dtype=torch.cfloat)
            for i, point in enumerate(points):
                green_vals = fundamental_normal_derivative(point, self.boundary_points)
                u_at_points[i] = torch.sum(green_vals * h_vals * self.dy)
            return u_at_points.real

    model = Model()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    losses = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        u_pred = model(train_boundary_points)
        bc_values = boundary_condition(train_boundary_points)
        loss = torch.mean((u_pred + 0.5 * model.h(train_boundary_points).view(-1) - bc_values)**2)
        losses.append(loss.item())
        loss.backward()
        optimizer.step()
        if epoch % 100 == 0:
            print(f'Epoch {epoch}: Loss = {loss.item():.6f}')

    plt.figure()
    plt.plot(range(epochs), losses)
    plt.grid()
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.savefig(RESULTS_DIR / 'loss.png')
    plt.close()

    values = model(points_tensor)
    U = split_array_N(values.detach().numpy(), plot_points_num)

    text = (
        f"BINet: 2D Helmholtz on [0,1]x[0,1]\n"
        f"u_xx + u_yy + k^2 u = 0, k={k}\n"
        f"BC: u(x,1)=sin(2*pi*x), u=0 elsewhere\n\n"
        f"Network: 4 hidden layers, {num_hidden_nodes} nodes\n"
        f"Activation: tanh, Xavier init\n"
        f"N_integral={N}, N_train={N_TRAIN}\n"
        f"Adam: {epochs} epochs\n"
        f"Final loss: {losses[-1]:.6f}"
    )

    make_contour_plot(X_plot.numpy(), Y_plot.numpy(), U, text, False, str(RESULTS_DIR / 'solution.png'))
    print(f"Results saved to {RESULTS_DIR}")
