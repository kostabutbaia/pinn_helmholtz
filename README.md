# Physics-Informed Neural Networks for the Helmholtz Equation

This repository implements Physics-Informed Neural Networks (PINNs) to solve the Helmholtz equation in 1D and 2D under various source terms, boundary conditions, and training strategies. It also implements a Boundary Integral Network (BINet) for comparison.

We visualize the training process of the solution via gif animations of the solution at every epoch:

![Description](results/sinsin_source/training_5000.gif)

---

## The Helmholtz Equation

The **Helmholtz equation** is a time-independent wave equation arising in acoustics, electromagnetics, and seismic imaging:

$$\nabla^2 u + k^2 u = f$$

In 2D on the unit square $\Omega = [0,1]^2$ with Dirichlet boundary conditions:

$$\frac{\partial^2 u}{\partial x^2} + \frac{\partial^2 u}{\partial y^2} + k^2 u = f(x,y), \quad (x,y) \in \Omega$$

$$u = g \quad \text{on } \partial\Omega$$

where $k > 0$ is the **wavenumber** and $f$ is a source term.

---

## Physics-Informed Neural Networks (PINNs)

A PINN approximates the solution $u(x,y)$ by a neural network $u_\theta(x,y)$ trained to satisfy both the PDE and boundary conditions. The total loss is:

$$\mathcal{L}(\theta) = \mathcal{L}_{\text{PDE}}(\theta) + \lambda_b \, \mathcal{L}_{\text{BC}}(\theta)$$

**PDE residual loss:**

$$\mathcal{L}_{\text{PDE}} = \frac{1}{N_r} \sum_{i=1}^{N_r} \left( \frac{\partial^2 u_\theta}{\partial x^2}\bigg|_{\mathbf{x}_i} + \frac{\partial^2 u_\theta}{\partial y^2}\bigg|_{\mathbf{x}_i} + k^2 u_\theta(\mathbf{x}_i) - f(\mathbf{x}_i) \right)^2$$

**Boundary condition loss:**

$$\mathcal{L}_{\text{BC}} = \frac{1}{N_b} \sum_{j=1}^{N_b} \left( u_\theta(\mathbf{x}_j) - g(\mathbf{x}_j) \right)^2$$

All derivatives are computed via **automatic differentiation** (PyTorch autograd).

### SIREN Initialization

For high-frequency solutions, the SIREN weight initialization scheme is used:

$$W \sim U\left(-\tfrac{1}{\omega}, \tfrac{1}{\omega}\right), \qquad \omega = 30$$

with the input scaled as $\omega \cdot \mathbf{x}$ before the first layer.

### Boundary Enforcement via Output Factorization

For zero Dirichlet BCs on $[0,1]^2$, the network output is factored as:

$$u_\theta(x, y) = x(x-1)\, y(y-1)\, \hat{u}_\theta(x,y)$$

which guarantees $u_\theta = 0$ on $\partial\Omega$ exactly, eliminating the boundary loss term.

---

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:** PyTorch 2.4.1, NumPy 2.1.1, Matplotlib 3.9.2, SciPy 1.14.1, SymPy 1.13.3

---

## Running Experiments

```bash
python main.py --experiment <name>
```

| Experiment | Command |
|---|---|
| Sine BC | `python main.py -e sine_bc` |
| Sin-Sin source | `python main.py -e sinsin_source` |
| 1D Gaussian | `python main.py -e gaussian_1d` |
| 2D Gaussian | `python main.py -e gaussian_2d` |
| Complex Helmholtz | `python main.py -e gaussian_complex` |
| Adaptive moving avg | `python main.py -e adaptive_moving_avg` |
| Adaptive gradient | `python main.py -e adaptive_gradient` |
| BINet | `python main.py -e binet` |

Results (PNG images and GIF animations) are saved to the corresponding `results/<experiment>/` directory.

---

## Experiments

### 1. Sine Boundary Condition (`sine_bc`)

**Problem:**

$$u_{xx} + u_{yy} + k^2 u = 0 \quad \text{on } [0,1]^2$$

$$u(0,y) = u(1,y) = u(x,0) = 0, \qquad u(x,1) = \sin(2\pi x)$$

**Analytical solution:**

$$u(x,y) = \frac{\sin(2\pi x)\,\sin(my)}{\sin(m)}, \qquad m = \sqrt{k^2 - 4\pi^2}$$

**Setup:** $k=15$, 6 hidden layers of 50 nodes, $\sin$ activation, Xavier initialization, $N=30$ interior grid points, 1000 Adam epochs.

**Boundary enforcement:** The top edge condition $u(x,1)=\sin(2\pi x)$ is included in the loss with a weight of 30. Output factorization $u_\theta = x(x-1)\,y\,\hat{u}_\theta$ automatically enforces the other three zero BCs.

---

### 2. Sin-Sin Source Term (`sinsin_source`)

**Problem:**

$$u_{xx} + u_{yy} + k^2 u = k^2 \sin(kx)\sin(ky) \quad \text{on } [0,1]^2$$

$$u = 0 \quad \text{on } \partial\Omega$$

**Analytical solution:**

$$u(x,y) = \sin(kx)\sin(ky)$$

**Setup:** $k=15$, 4 hidden layers of 15 nodes, SIREN init, $N=50$, Adam (5k epochs) + L-BFGS fine-tuning (15k iterations). Zero BCs enforced via output factorization $u_\theta = x(x-1)\,y(y-1)\,\hat{u}_\theta$.

---

### 3. 1D Gaussian Source (`gaussian_1d`)

**Problem:**

$$\frac{d^2u}{dx^2} + k^2 u = -A\,e^{-(x-0.5)^2/\sigma}, \qquad x \in [0,1]$$

$$u(0) = u(1) = 0$$

**Setup:** $k=20$, $A=800$, $\sigma=0.001$, 8 hidden layers of 20 nodes, SIREN init ($\omega=30$), $N=150$ points, 50k Adam epochs.

---

### 4. 2D Gaussian Source (`gaussian_2d`)

**Problem:**

$$u_{xx} + u_{yy} + k^2 u = -A\,\exp\!\left(-\frac{(x-0.5)^2 + (y-0.5)^2}{\sigma}\right) \quad \text{on } [0,1]^2$$

$$u = 0 \quad \text{on } \partial\Omega$$

**Setup:** $k=40$, $A=800$, $\sigma=0.001$, 8 hidden layers of 50 nodes, SIREN init, $N=80$, Adam (50k) + L-BFGS (10k). Zero BCs enforced via output factorization.

---

### 5. Complex-Valued Helmholtz (`gaussian_complex`)

Extends the Gaussian source experiment to a **complex wavenumber** $k^2 = a + ib$. Writing $u = u_r + iu_i$, the complex PDE splits into a coupled real system:

**Real part:**

$$\nabla^2 u_r + a\,u_r - b\,u_i = -A\,e^{-r^2/\sigma}$$

**Imaginary part:**

$$\nabla^2 u_i + a\,u_i + b\,u_r = 0$$

The network outputs two channels $(u_r, u_i)$ simultaneously. The total loss is $\mathcal{L} = \mathcal{L}_r + \mathcal{L}_i$.

**Setup:** $a = 40^2 = 1600$, $b=0$, 8 hidden layers of 40 nodes, SIREN init, $N=30$, Adam (50k) + L-BFGS (10k).

---

### 6. Adaptive Loss Weights — Moving Average (`adaptive_moving_avg`)

**Motivation:** The optimal $\lambda_b$ balancing PDE and boundary losses changes during training. The learning rate annealing method (Wang et al., 2021) adapts $\lambda_b$ using the ratio of gradient magnitudes:

$$\hat{\lambda}_b = \frac{\max_\theta |\nabla_\theta \mathcal{L}_{\text{PDE}}|}{\text{mean}_\theta |\nabla_\theta \mathcal{L}_{\text{BC}}|}$$

$$\lambda_b^{n+1} = (1 - \alpha)\,\lambda_b^n + \alpha\,\hat{\lambda}_b$$

with exponential moving average parameter $\alpha$.

**Setup:** $k=20$, $\alpha=0.5$, $\lambda_b^0=1$, 8 hidden layers of 15 nodes, 50k Adam epochs.

---

### 7. Adaptive Loss Weights — Gradient Ascent (`adaptive_gradient`)

Treats the loss weights as **learnable parameters** updated via gradient descent/ascent. The weights are parameterized through an exponential mask $m(\lambda) = e^\lambda$ to ensure positivity:

$$\mathcal{L} = m(\lambda_{\text{pde}})\,\mathcal{L}_{\text{PDE}} + m(\lambda_b)\,\mathcal{L}_{\text{BC}}$$

The model weights $\theta$ minimize $\mathcal{L}$ while $\lambda$ is updated by gradient descent:

$$\lambda^{n+1} = \lambda^n - \eta_\lambda \,\nabla_\lambda \mathcal{L}$$

**Setup:** $k=20$, $\lambda_{\text{pde}}^0 = \lambda_b^0 = 0$, $\eta_\lambda = 0.001$, 50k Adam epochs.

---

### 8. Boundary Integral Network (`binet`)

**BINet** replaces the volumetric PINN with a **boundary integral formulation**. For the homogeneous Helmholtz equation, the solution at an interior point $(x,y)$ can be given by using the fundamental solution of the Helmholtz equation $\phi(x,y)$. his method greatly reduces the number of points where the network has to be trained by reducing the dimensionality of the problem by one. 

In our case for solving the 2D dirichlet problem on $\Omega=[0,1]^2$ with boundary condition $g(x)$ defined as $u(x,1)=\sin(2\pi x)$ and zeros on other edges, We can express it’s solution $u(x)$ using the double layer potential along with it’s jump condition on the boundaries. The neural network is trained to learn the density function $h$ which is present in the double layer potential. So the solution on region $\Omega$ can be expressed as

$$\forall x\in\Omega : u\lbrack h\rbrack(x)=\int_{\Omega}h(y)\frac{\partial \phi(x,y)}{\partial n_y}ds_y$$

$$\forall x_0\in\partial\Omega : u\lbrack h\rbrack(x_0)+\frac{1}{2}h(x_0)=g(x_0)$$

$h(x)$ is the unknown boundary density, approximated by a neural network. The PDE is satisfied exactly inside the domain by construction. The training finds the density function by minimizing the loss function:

$$L(\theta)=\frac{1}{N_b}\sum_{i=1}^{N_b}\lbrack u\lbrack h_\theta\rbrack(\bold{x}_i)+\frac{1}{2}h(\bold{x}_i)-g(\bold{x}_i)\rbrack^2$$

**Setup:** $k=15$, $u(x,1)=\sin(2\pi x)$, 4 hidden layers of 50 nodes, $\tanh$ activation, Xavier init, $N=50$ boundary quadrature points, 5000 Adam epochs.

---

## References

1. Raissi, M., Perdikaris, P., & Karniadakis, G. E. (2019). Physics-informed neural networks: A deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. *Journal of Computational Physics*, 378, 686–707.

2. Sitzmann, V., Martel, J., Bergman, A., Lindell, D., & Wetzstein, G. (2020). Implicit neural representations with periodic activation functions. *Advances in Neural Information Processing Systems*, 33.

3. Wang, S., Teng, Y., & Perdikaris, P. (2021). Understanding and mitigating gradient flow pathologies in physics-informed neural networks. *SIAM Journal on Scientific Computing*, 43(5), A3055–A3081.

4. Fukai Chen Xiang Chen Junqing Chen Jun Wang Zuoqiang Shi Guochang Lin, Pipi Hu. Binet: Learning to solve
partial differential equations with boundary integral networks. arXiv:2110.00352, 2021.
