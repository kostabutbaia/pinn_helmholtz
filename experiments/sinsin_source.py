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

RESULTS_DIR = Path(__file__).parent.parent / 'results' / 'sinsin_source'


def run():
    N = 50
    k = 15
    epochs = 5000
    epochs_lbfgs = 3000
    num_hidden_nodes = 15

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
            u = self.out(u)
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
        pde_loss = torch.mean((u_xx + u_yy + k**2 * u_pred - k**2 * torch.sin(k * X) * torch.sin(k * Y))**2)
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

    l_bfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=epochs_lbfgs, history_size=10)

    def closure():
        l_bfgs.zero_grad()
        u_pred = model(x_train, y_train)
        loss = loss_fn(x_train, y_train, u_pred)
        loss.backward()
        return loss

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
        f"u_xx + u_yy + k^2 u = k^2 sin(kx)sin(ky)\n"
        f"BC: u=0 on all boundaries (enforced)\n"
        f"k={k}\n\n"
        f"Network: 4 hidden layers, {num_hidden_nodes} nodes\n"
        f"Activation: sin, Xavier init, omega={model.omega}\n"
        f"Adam: {epochs} epochs + L-BFGS\n"
        f"Final loss: {losses[-1]:.6f}"
    )

    make_contour_plot(X_plot, Y_plot, frames[-1], text, False, str(RESULTS_DIR / 'solution.png'))
    create_gif_contour(str(RESULTS_DIR / f'training_{epochs}'), X_plot, Y_plot, frames, text)
    print(f"Results saved to {RESULTS_DIR}")
